from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from hiero.config import ModelConfig, TrainConfig
from hiero.data import SVLDataset, TiktokenTokenizer, load_svl_examples
from hiero.losses import margin_push, masked_ce, prior_kl, symmetric_pull
from hiero.model import TripleTowerModel


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit the Triple Tower PoC on SVL JSON datasets.")
    parser.add_argument("--data-glob", default=TrainConfig.data_glob)
    parser.add_argument("--out-dir", default=TrainConfig.out_dir)
    parser.add_argument("--run-name", default=TrainConfig.run_name)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--max-prompt-len", type=int, default=TrainConfig.max_prompt_len)
    parser.add_argument("--max-target-len", type=int, default=TrainConfig.max_target_len)
    parser.add_argument("--d-model", type=int, default=ModelConfig.d_model)
    parser.add_argument("--d-n", type=int, default=ModelConfig.d_n)
    parser.add_argument("--k-slots", type=int, default=ModelConfig.k_slots)
    parser.add_argument("--n-primitives", type=int, default=ModelConfig.n_primitives)
    parser.add_argument("--t1-layers", type=int, default=ModelConfig.t1_layers)
    parser.add_argument("--df-layers", type=int, default=ModelConfig.df_layers)
    parser.add_argument("--t2-layers", type=int, default=ModelConfig.t2_layers)
    parser.add_argument("--pull-weight", type=float, default=TrainConfig.pull_weight)
    parser.add_argument("--push-weight", type=float, default=TrainConfig.push_weight)
    parser.add_argument("--prior-weight", type=float, default=TrainConfig.prior_weight)
    parser.add_argument("--transition-weight", type=float, default=TrainConfig.transition_weight)
    parser.add_argument("--render-weight", type=float, default=TrainConfig.render_weight)
    parser.add_argument("--push-margin", type=float, default=TrainConfig.push_margin)
    parser.add_argument("--save-every", type=int, default=TrainConfig.save_every)
    parser.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument(
        "--resume",
        default="",
        help="Path to a checkpoint to resume from, e.g. checkpoints/triple_tower_poc/latest.pt",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)

    tokenizer = TiktokenTokenizer("gpt2")
    examples = load_svl_examples(args.data_glob, keep_only=True)
    if not examples:
        raise SystemExit(f"No kept SVL examples found for pattern: {args.data_glob}")

    dataset = SVLDataset(examples, tokenizer, args.max_prompt_len, args.max_target_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=max(args.max_prompt_len, args.max_target_len),
        d_model=args.d_model,
        d_n=args.d_n,
        k_slots=args.k_slots,
        n_primitives=args.n_primitives,
        t1_layers=args.t1_layers,
        df_layers=args.df_layers,
        t2_layers=args.t2_layers,
    )
    train_cfg = TrainConfig(
        data_glob=args.data_glob,
        out_dir=args.out_dir,
        run_name=args.run_name,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        max_prompt_len=args.max_prompt_len,
        max_target_len=args.max_target_len,
        log_every=args.log_every,
        save_every=args.save_every,
        device=str(device),
        pull_weight=args.pull_weight,
        push_weight=args.push_weight,
        prior_weight=args.prior_weight,
        transition_weight=args.transition_weight,
        render_weight=args.render_weight,
        push_margin=args.push_margin,
    )

    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    global_step = 0
    resume_payload = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise SystemExit(f"Resume checkpoint not found: {resume_path}")
        resume_payload = torch.load(resume_path, map_location=device)
        model_cfg = ModelConfig(**resume_payload["model_cfg"])
        # Keep the resumed architecture exact, but allow the current CLI to set
        # data/epoch/batch/loss knobs for the continued run.
        model_cfg.vocab_size = tokenizer.vocab_size
        print(f"resuming from {resume_path}")

    model = TripleTowerModel(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=train_cfg.weight_decay)

    if resume_payload is not None:
        model.load_state_dict(resume_payload["model"])
        if "optimizer" in resume_payload:
            opt.load_state_dict(resume_payload["optimizer"])
            for group in opt.param_groups:
                group["lr"] = args.lr
        start_epoch = int(resume_payload.get("epoch", 0)) + 1
        global_step = int(resume_payload.get("global_step", 0))

    (out_dir / "config.json").write_text(
        json.dumps({"model": asdict(model_cfg), "train": asdict(train_cfg)}, indent=2),
        encoding="utf-8",
    )

    print(f"device={device}")
    print(f"examples={len(examples)} files={len({e.source_file for e in examples})}")
    print(f"checkpoint_dir={out_dir}")

    if start_epoch > args.epochs:
        print(f"checkpoint already at epoch {start_epoch - 1}; target epochs={args.epochs}")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        pbar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        running: dict[str, float] = {}
        for batch in pbar:
            global_step += 1
            tensors = {
                key: value.to(device)
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
            }

            out = model(tensors["seed_ids"], tensors["seed_mask"], tensors["prev_ids"])
            _, mu_pos, sigma_pos = model.encode_formula(tensors["pos_ids"], tensors["pos_mask"])
            _, mu_neg, sigma_neg = model.encode_formula(tensors["neg_ids"], tensors["neg_mask"])
            _, mu_cont, _ = model.encode_formula(tensors["target_ids"], tensors["target_mask"])

            render = masked_ce(out["logits"], tensors["target_ids"], tensors["target_mask"])
            pull = symmetric_pull(out["mu"], out["sigma"], mu_pos, sigma_pos)
            push = margin_push(out["mu"], mu_neg, args.push_margin)
            prior = prior_kl(out["mu"], out["sigma"])
            transition = F.mse_loss(out["z_final"], mu_cont.detach())

            loss = (
                args.render_weight * render
                + args.pull_weight * pull
                + args.push_weight * push
                + args.prior_weight * prior
                + args.transition_weight * transition
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            opt.step()

            values = {
                "loss": loss.item(),
                "render": render.item(),
                "pull": pull.item(),
                "push": push.item(),
                "prior": prior.item(),
                "transition": transition.item(),
            }
            for key, value in values.items():
                running[key] = 0.95 * running.get(key, value) + 0.05 * value
            pbar.set_postfix({key: f"{value:.3f}" for key, value in running.items()})

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt = {
                "model_cfg": asdict(model_cfg),
                "train_cfg": asdict(train_cfg),
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
            }
            path = out_dir / f"epoch_{epoch:04d}.pt"
            torch.save(ckpt, path)
            torch.save(ckpt, out_dir / "latest.pt")
            print(f"saved {path}")


if __name__ == "__main__":
    main()

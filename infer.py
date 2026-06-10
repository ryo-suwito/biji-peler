from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hiero.config import ModelConfig
from hiero.data import TiktokenTokenizer, pad_ids
from hiero.model import TripleTowerModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate from a trained Triple Tower checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/triple_tower_poc/latest.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--sample-seed", type=int, default=1337)
    parser.add_argument("--epsilon-seed", type=int, default=1337)
    return parser.parse_args()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_cfg = ModelConfig(**checkpoint["model_cfg"])

    tokenizer = TiktokenTokenizer("gpt2")
    model = TripleTowerModel(model_cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    ids = tokenizer.encode(args.prompt, model_cfg.max_seq_len, add_eos=True)
    prompt_ids, prompt_mask = pad_ids(ids, model_cfg.max_seq_len, tokenizer.pad_id)
    prompt_ids = prompt_ids.unsqueeze(0).to(device)
    prompt_mask = prompt_mask.unsqueeze(0).to(device)

    eps_gen = torch.Generator(device=device)
    eps_gen.manual_seed(args.epsilon_seed)
    formula_epsilon = torch.randn(
        1,
        model_cfg.k_slots,
        model_cfg.n_primitives,
        generator=eps_gen,
        device=device,
    )

    torch.manual_seed(args.sample_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.sample_seed)

    out_ids = model.generate(
        prompt_ids,
        prompt_mask,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        formula_epsilon=formula_epsilon,
    )
    print(tokenizer.decode(out_ids).strip())


if __name__ == "__main__":
    main()

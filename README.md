# Triple Tower of Hanoi PoC

Small PyTorch proof-of-concept for:

```text
Prompt Transformer -> Latent Diffuser -> Language Transformer
```

The dataset loader discovers `datasets/*.json` at training startup and uses rows where `qc.keep === true`. Add more SVL JSON files later and rerun training; no code changes are needed.

## Cloud Setup

```bash
bash scripts/setup_cloud.sh
source .venv/bin/activate
```

If your cloud image requires a specific CUDA PyTorch wheel, install that first, then run:

```bash
python -m pip install -r requirements.txt
```

## Train

Overfit the current small SVL corpus:

```bash
python train.py \
  --data-glob "datasets/*.json" \
  --epochs 250 \
  --batch-size 4 \
  --d-model 256 \
  --k-slots 8 \
  --d-n 64 \
  --n-primitives 256
```

Useful A100-ish larger first run:

```bash
python train.py \
  --data-glob "datasets/*.json" \
  --epochs 500 \
  --batch-size 16 \
  --d-model 384 \
  --k-slots 16 \
  --d-n 96 \
  --n-primitives 512 \
  --t1-layers 4 \
  --df-layers 6 \
  --t2-layers 6
```

## Infer

```bash
python infer.py \
  --checkpoint checkpoints/triple_tower_poc/latest.pt \
  --prompt "a boy playing soccer in the field" \
  --epsilon-seed 42 \
  --sample-seed 42
```

Same prompt plus same seeds should produce the same branch. Change `--epsilon-seed` to sample a different formula branch from T1. Change `--sample-seed` to alter token rendering from the same latent branch.

## Losses

The training objective intentionally treats CE as renderer supervision only:

```text
L_render     = CE(T2(DF(T1(seed))), continuation_tokens)
L_pull       = KL(T1(seed), T1(positive))
L_push       = margin(T1(seed), T1(negative))
L_prior      = KL(T1(seed), N(0,I))
L_transition = MSE(DF_final(T1(seed)), stopgrad(T1(continuation)))
```

`L_transition` is the world-model signal: DF predicts the continuation formula, not the literal next token.

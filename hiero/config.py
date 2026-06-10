from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    max_seq_len: int = 192
    d_model: int = 256
    n_heads: int = 4
    t1_layers: int = 3
    df_layers: int = 4
    t2_layers: int = 4
    k_slots: int = 8
    d_n: int = 64
    n_primitives: int = 256
    dropout: float = 0.1


@dataclass
class TrainConfig:
    data_glob: str = "datasets/*.json"
    out_dir: str = "checkpoints"
    run_name: str = "triple_tower_poc"
    batch_size: int = 4
    epochs: int = 250
    lr: float = 3e-4
    weight_decay: float = 0.01
    seed: int = 1337
    max_prompt_len: int = 128
    max_target_len: int = 128
    log_every: int = 10
    save_every: int = 50
    device: str = "auto"
    grad_clip: float = 1.0

    pull_weight: float = 1.0
    push_weight: float = 0.5
    prior_weight: float = 0.03
    transition_weight: float = 1.0
    render_weight: float = 1.0
    push_margin: float = 2.0

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hiero.config import ModelConfig


def causal_mask(size: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)


class PromptTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig, token_embedding: nn.Embedding) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = token_embedding
        self.pos_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 4,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.t1_layers)
        self.slot_queries = nn.Parameter(torch.randn(cfg.k_slots, cfg.d_model) * 0.02)
        self.slot_attn = nn.MultiheadAttention(
            cfg.d_model,
            cfg.n_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.boundary = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_n),
            nn.GELU(),
        )
        self.mu = nn.Linear(cfg.d_n, cfg.n_primitives)
        self.log_sigma = nn.Linear(cfg.d_n, cfg.n_primitives)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length = ids.shape
        if length > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {length} exceeds max_seq_len {self.cfg.max_seq_len}")
        positions = torch.arange(length, device=ids.device).unsqueeze(0)
        x = self.token_embedding(ids) + self.pos_embedding(positions)
        key_padding = ~mask
        x = self.encoder(x, src_key_padding_mask=key_padding)

        queries = self.slot_queries.unsqueeze(0).expand(batch, -1, -1)
        slots, _ = self.slot_attn(
            query=queries,
            key=x,
            value=x,
            key_padding_mask=key_padding,
            need_weights=False,
        )
        n_space = self.boundary(slots)
        mu = self.mu(n_space)
        sigma = F.softplus(self.log_sigma(n_space)) + 1e-4
        return mu, sigma


class LatentDiffuser(nn.Module):
    def __init__(self, cfg: ModelConfig, token_embedding: nn.Embedding) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = token_embedding
        self.prev_token_to_n = nn.Linear(cfg.d_model, cfg.n_primitives)
        self.in_proj = nn.Linear(cfg.n_primitives, cfg.d_n)
        self.slot_pos = nn.Parameter(torch.randn(cfg.k_slots, cfg.d_n) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_n,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_n * 4,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=cfg.df_layers)
        self.out_proj = nn.Linear(cfg.d_n, cfg.n_primitives)
        self.norm_z = nn.LayerNorm(cfg.n_primitives)
        self.step_gate = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.k_slots),
            nn.Sigmoid(),
        )
        self.eps_scale = nn.Parameter(torch.tensor(0.15))

    def step(
        self,
        z: torch.Tensor,
        anchor: torch.Tensor,
        prev_token_ids: torch.Tensor,
        epsilon: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prev = self.token_embedding(prev_token_ids)
        prev_n = self.prev_token_to_n(prev).unsqueeze(1)
        gate = self.step_gate(prev).unsqueeze(-1)
        if epsilon is None:
            epsilon = torch.randn_like(z)

        x = self.norm_z(z + 0.35 * anchor + gate * prev_n + self.eps_scale * epsilon)
        h = self.in_proj(x) + self.slot_pos.unsqueeze(0)
        h = self.blocks(h)
        delta = self.out_proj(h)
        return self.norm_z(z + 0.1 * delta)

    def rollout(
        self,
        anchor: torch.Tensor,
        prev_ids: torch.Tensor,
        epsilon: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, steps = prev_ids.shape
        z = anchor
        states = []
        for t in range(steps):
            eps_t = None if epsilon is None else epsilon[:, t]
            z = self.step(z, anchor, prev_ids[:, t], eps_t)
            states.append(z)
        return torch.stack(states, dim=1)


class LanguageTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig, token_embedding: nn.Embedding) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = token_embedding
        self.pos_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.n_to_model = nn.Sequential(
            nn.LayerNorm(cfg.n_primitives),
            nn.Linear(cfg.n_primitives, cfg.d_model),
        )
        layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 4,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.t2_layers)
        self.out_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, prev_ids: torch.Tensor, latent_states: torch.Tensor) -> torch.Tensor:
        batch, steps = prev_ids.shape
        positions = torch.arange(steps, device=prev_ids.device).unsqueeze(0)
        token_h = self.token_embedding(prev_ids) + self.pos_embedding(positions)

        # Each time step gets its own evolved K-slot memory. Flattening keeps the
        # proof-of-concept simple: token t cross-attends only to z_t.
        memories = self.n_to_model(latent_states.reshape(batch * steps, self.cfg.k_slots, self.cfg.n_primitives))
        queries = token_h.reshape(batch * steps, 1, self.cfg.d_model)
        decoded = self.decoder(queries, memories)
        decoded = decoded.reshape(batch, steps, self.cfg.d_model)
        decoded = self.out_norm(decoded)
        return decoded @ self.token_embedding.weight.T


class TripleTowerModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.t1 = PromptTransformer(cfg, self.token_embedding)
        self.df = LatentDiffuser(cfg, self.token_embedding)
        self.t2 = LanguageTransformer(cfg, self.token_embedding)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def sample_formula(mu: torch.Tensor, sigma: torch.Tensor, epsilon: torch.Tensor | None = None) -> torch.Tensor:
        if epsilon is None:
            epsilon = torch.randn_like(mu)
        return mu + sigma * epsilon

    def encode_formula(self, ids: torch.Tensor, mask: torch.Tensor, epsilon: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, sigma = self.t1(ids, mask)
        z = self.sample_formula(mu, sigma, epsilon)
        return z, mu, sigma

    def forward(
        self,
        seed_ids: torch.Tensor,
        seed_mask: torch.Tensor,
        prev_ids: torch.Tensor,
        formula_epsilon: torch.Tensor | None = None,
        rollout_epsilon: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z0, mu, sigma = self.encode_formula(seed_ids, seed_mask, formula_epsilon)
        latent_states = self.df.rollout(z0, prev_ids, rollout_epsilon)
        logits = self.t2(prev_ids, latent_states)
        return {
            "z0": z0,
            "mu": mu,
            "sigma": sigma,
            "latent_states": latent_states,
            "logits": logits,
            "z_final": latent_states[:, -1],
        }

    @torch.no_grad()
    def generate(
        self,
        seed_ids: torch.Tensor,
        seed_mask: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        formula_epsilon: torch.Tensor | None = None,
    ) -> list[int]:
        self.eval()
        z, _, _ = self.encode_formula(seed_ids, seed_mask, formula_epsilon)
        anchor = z
        prev = torch.tensor([bos_id], dtype=torch.long, device=seed_ids.device)
        out: list[int] = []
        for _ in range(max_new_tokens):
            z = self.df.step(z, anchor, prev[-1:].expand(seed_ids.size(0)))
            logits = self.t2(prev[-1:].view(1, 1), z.unsqueeze(1))[:, -1]
            logits = logits / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).item()
            if nxt == eos_id:
                break
            out.append(nxt)
            prev = torch.cat([prev, torch.tensor([nxt], dtype=torch.long, device=seed_ids.device)])
        return out

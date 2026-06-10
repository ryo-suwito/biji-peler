from __future__ import annotations

import torch
import torch.nn.functional as F


def gaussian_kl(mu_a: torch.Tensor, sigma_a: torch.Tensor, mu_b: torch.Tensor, sigma_b: torch.Tensor) -> torch.Tensor:
    var_a = sigma_a.square()
    var_b = sigma_b.square()
    return 0.5 * (
        (var_a / var_b)
        + ((mu_b - mu_a).square() / var_b)
        - 1.0
        + torch.log(var_b + 1e-8)
        - torch.log(var_a + 1e-8)
    )


def prior_kl(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return 0.5 * (sigma.square() + mu.square() - 1.0 - torch.log(sigma.square() + 1e-8)).mean()


def symmetric_pull(mu_a: torch.Tensor, sigma_a: torch.Tensor, mu_b: torch.Tensor, sigma_b: torch.Tensor) -> torch.Tensor:
    ab = gaussian_kl(mu_a, sigma_a, mu_b, sigma_b)
    ba = gaussian_kl(mu_b, sigma_b, mu_a, sigma_a)
    return 0.5 * (ab.mean() + ba.mean())


def margin_push(mu_a: torch.Tensor, mu_b: torch.Tensor, margin: float) -> torch.Tensor:
    distance = torch.sqrt((mu_a - mu_b).square().mean(dim=(1, 2)) + 1e-8)
    return F.relu(margin - distance).mean()


def masked_ce(logits: torch.Tensor, target_ids: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_ids.reshape(-1),
        reduction="none",
    ).reshape_as(target_ids)
    weights = target_mask.float()
    return (per_token * weights).sum() / weights.sum().clamp_min(1.0)

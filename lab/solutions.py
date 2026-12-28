"""Reference answers for exercises.py. Try the exercises first."""

import torch
import torch.nn.functional as F

from model import N_CONTEXT, N_TOKENS


def split_past_future():
    ids = torch.arange(N_TOKENS)
    return ids[:N_CONTEXT], ids[N_CONTEXT:]


def compute_target(target_encoder, tubelets, future_ids):
    with torch.no_grad():
        h = target_encoder(tubelets[:, future_ids], future_ids)
        return F.layer_norm(h, h.shape[-1:])


def jepa_loss(prediction, target):
    return (prediction - target).abs().mean()


@torch.no_grad()
def ema_update(target_encoder, encoder, momentum):
    for p_target, p in zip(target_encoder.parameters(), encoder.parameters()):
        p_target.mul_(momentum).add_(p, alpha=1 - momentum)


def spread(z):
    return z.std(dim=0).mean().item()


def effective_rank(z):
    s = torch.linalg.svdvals(z - z.mean(dim=0))
    p = s / s.sum().clamp_min(1e-12)
    return torch.exp(-(p * (p + 1e-12).log()).sum()).item()

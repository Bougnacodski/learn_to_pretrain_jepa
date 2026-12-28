"""The two networks of the mini-JEPA: an encoder and a predictor.

A clip is cut into 64 "tubelets" (2 frames x 8 x 8 pixels): 4 time steps x 16 positions.
Tokens are ordered by time first, so tokens 0-31 are frames 1-4 (the past) and
tokens 32-63 are frames 5-8 (the future).
"""

import torch
from torch import nn

TUBELET = (2, 8, 8)  # frames, height, width
N_TOKENS = 64
N_CONTEXT = 32  # tokens of the past
PIXEL_MEAN, PIXEL_STD = 0.02, 0.2  # rough values for our clips


def to_tubelets(videos):
    """(B, 8, 32, 32) -> (B, 64, 128): each token is a normalised, flattened block of 2 x 8 x 8 pixels."""
    b = videos.shape[0]
    videos = (videos - PIXEL_MEAN) / PIXEL_STD
    t, h, w = TUBELET
    x = videos.reshape(b, 8 // t, t, 32 // h, h, 32 // w, w)
    return x.permute(0, 1, 3, 5, 2, 4, 6).reshape(b, N_TOKENS, t * h * w)


def transformer(dim, depth, heads):
    layer = nn.TransformerEncoderLayer(
        dim, heads, dim_feedforward=4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class Encoder(nn.Module):
    """Pixels -> representations. Used for the past, and (as the target encoder) for the future."""

    def __init__(self, dim=64, depth=3, heads=4):
        super().__init__()
        self.embed = nn.Linear(TUBELET[0] * TUBELET[1] * TUBELET[2], dim)
        self.position = nn.Parameter(0.5 * torch.randn(N_TOKENS, dim))
        self.blocks = transformer(dim, depth, heads)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tubelets, token_ids):
        x = self.embed(tubelets) + self.position[token_ids]
        return self.norm(self.blocks(x))


class Predictor(nn.Module):
    """Representations of the past + "where to look" -> representations of the future."""

    def __init__(self, dim=64, hidden=48, depth=2, heads=4):
        super().__init__()
        self.enter = nn.Linear(dim, hidden)
        self.mask_token = nn.Parameter(torch.zeros(hidden))
        self.position = nn.Parameter(0.5 * torch.randn(N_TOKENS, hidden))
        self.blocks = transformer(hidden, depth, heads)
        self.norm = nn.LayerNorm(hidden)
        self.leave = nn.Linear(hidden, dim)

    def forward(self, context, context_ids, target_ids):
        past = self.enter(context) + self.position[context_ids]
        future = (self.mask_token + self.position[target_ids]).expand(len(context), -1, -1)
        x = self.blocks(torch.cat([past, future], dim=1))
        return self.leave(self.norm(x[:, len(context_ids) :]))

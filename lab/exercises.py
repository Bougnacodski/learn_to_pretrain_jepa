"""The six functions you write. Everything else in the lab is provided.

Work through them with the lab page open, and check each one:

    python check.py 1        # exercise 1
    python check.py          # all of them

Shapes used below: B clips, T tokens, D numbers per representation.
"""

import torch
import torch.nn.functional as F  # noqa: F401  (useful in exercise 2)

from model import N_CONTEXT, N_TOKENS  # noqa: F401  (useful in exercise 1)


def split_past_future():
    """Exercise 1. Return two 1-D tensors of token ids: (past, future).

    Tokens are ordered by time: the first N_CONTEXT are frames 1-4, the others,
    up to N_TOKENS, are frames 5-8.
    """
    raise NotImplementedError("exercise 1: split_past_future")


def compute_target(target_encoder, tubelets, future_ids):
    """Exercise 2. Return what the predictor has to guess, shape (B, T_future, D).

    1. Encode the future tubelets: target_encoder(selected_tubelets, future_ids).
    2. Normalise each token over its D numbers with F.layer_norm(h, h.shape[-1:]).
    3. No gradient may flow back through this function.
    """
    raise NotImplementedError("exercise 2: compute_target")


def jepa_loss(prediction, target):
    """Exercise 3. Return the mean absolute error between the two, as a scalar tensor."""
    raise NotImplementedError("exercise 3: jepa_loss")


@torch.no_grad()
def ema_update(target_encoder, encoder, momentum):
    """Exercise 4. Move the target encoder slowly towards the encoder, in place.

    For each pair of parameters: p_target <- momentum * p_target + (1 - momentum) * p
    """
    raise NotImplementedError("exercise 4: ema_update")


def spread(z):
    """Exercise 5. How much do the representations of different clips differ?

    z has one row per clip, shape (B, D). Take the standard deviation of each column,
    then the mean over the columns. Return a Python float.
    """
    raise NotImplementedError("exercise 5: spread")


def effective_rank(z):
    """Exercise 6. How many directions do the representations use? Return a Python float.

    1. Centre z: subtract the mean clip.
    2. Take its singular values s (torch.linalg.svdvals).
    3. Turn them into proportions p = s / sum(s).
    4. Return exp(entropy of p), where entropy = -sum(p * log(p)). Avoid log(0).
    """
    raise NotImplementedError("exercise 6: effective_rank")

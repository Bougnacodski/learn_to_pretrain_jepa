"""Check the functions of exercises.py, one exercise at a time.

    python check.py             all the exercises
    python check.py 3           exercise 3 only
    python check.py --solutions the reference answers
"""

import argparse
import copy

import torch
from torch import nn

from model import Encoder


def check_1(ex):
    past, future = ex.split_past_future()
    assert past.tolist() == list(range(32)), "the past should be the ids 0 to 31"
    assert future.tolist() == list(range(32, 64)), "the future should be the ids 32 to 63"


def check_2(ex):
    torch.manual_seed(0)
    encoder, tubelets, future = Encoder(), torch.randn(4, 64, 128), torch.arange(32, 64)
    target = ex.compute_target(encoder, tubelets, future)
    assert target.shape == (4, 32, 64), f"expected shape (4, 32, 64), got {tuple(target.shape)}"
    assert not target.requires_grad, "a gradient can still flow through the target"
    assert target.mean(-1).abs().max() < 1e-4, "each token should have mean 0: is the layer norm there?"
    assert (target.std(-1, unbiased=False) - 1).abs().max() < 1e-2, "each token should have standard deviation 1"
    changed_past = tubelets.clone()
    changed_past[:, :32] += 1
    same = torch.allclose(target, ex.compute_target(encoder, changed_past, future), atol=1e-5)
    assert same, "the target should depend on the future tubelets only"
    changed_future = tubelets.clone()
    changed_future[:, 32:] = torch.randn(4, 32, 128)
    same = torch.allclose(target, ex.compute_target(encoder, changed_future, future), atol=1e-3)
    assert not same, "the target should depend on the future tubelets"


def check_3(ex):
    loss = ex.jepa_loss(torch.tensor([[1.0, -2.0]], requires_grad=True), torch.tensor([[0.0, 2.0]]))
    assert loss.dim() == 0, "the loss should be a single number"
    assert abs(loss.item() - 2.5) < 1e-6, f"expected (1 + 4) / 2 = 2.5, got {loss.item():.4f}"
    loss.backward()


def check_4(ex):
    encoder, target = nn.Linear(2, 2), nn.Linear(2, 2)
    before, reference = copy.deepcopy(target), copy.deepcopy(encoder)
    ex.ema_update(target, encoder, 0.9)
    for p, old, new in zip(target.parameters(), before.parameters(), encoder.parameters()):
        assert torch.allclose(p, 0.9 * old + 0.1 * new), "expected 0.9 * target + 0.1 * encoder"
    for p, old in zip(encoder.parameters(), reference.parameters()):
        assert torch.equal(p, old), "the encoder itself should not change"


def check_5(ex):
    same_for_all = torch.arange(5.0).repeat(10, 1)
    assert abs(ex.spread(same_for_all)) < 1e-6, "identical rows should have a spread of 0"
    value = ex.spread(torch.tensor([[0.0, 0.0], [2.0, 4.0]]))
    assert abs(value - 2.1213) < 0.01 or abs(value - 1.5) < 0.01, f"expected 2.12, got {value:.3f}"


def check_6(ex):
    torch.manual_seed(0)
    line = torch.randn(500, 1) @ torch.randn(1, 8) + 3.0
    assert abs(ex.effective_rank(line) - 1) < 0.05, "points on a line should have rank 1: is z centred?"
    cloud = ex.effective_rank(torch.randn(5000, 8))
    assert 7.9 < cloud <= 8.001, f"a round cloud in 8 dimensions should be close to 8, got {cloud:.2f}"


CHECKS = {1: check_1, 2: check_2, 3: check_3, 4: check_4, 5: check_5, 6: check_6}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exercise", type=int, nargs="?", choices=CHECKS)
    parser.add_argument("--solutions", action="store_true")
    args = parser.parse_args()
    if args.solutions:
        import solutions as ex
    else:
        import exercises as ex

    failed = False
    for number in [args.exercise] if args.exercise else CHECKS:
        try:
            CHECKS[number](ex)
            print(f"exercise {number}: ok")
        except NotImplementedError:
            failed = True
            print(f"exercise {number}: not written yet")
        except Exception as error:
            failed = True
            print(f"exercise {number}: {type(error).__name__}: {error}")
    raise SystemExit(failed)


if __name__ == "__main__":
    main()

"""Ask what the frozen encoder knows, with linear probes.

    python measure.py runs/ema runs/none

A probe is a linear map trained to read the state of the ball in the model's representations,
either of what it has "seen" (frames 3-4) or of what it "imagined" (frames 7-8). The model
does not change. The score is R2 on clips never seen before:
1 is a perfect reading, 0 is no better than always answering the average.
"""

import argparse
from pathlib import Path

import torch

from data import make_clips
from model import N_CONTEXT, N_TOKENS, Encoder, Predictor, to_tubelets

TRAIN, VALIDATION = 4000, 1000  # the rest of the clips is the test set
QUESTIONS = {"position, frame 4": (3, slice(0, 2)), "velocity, frame 4": (3, slice(2, 4)), "position, frame 8": (7, slice(0, 2))}


def ridge_r2(x, y):
    """Fit a ridge regression, choose its penalty on the validation set, return R2 on the test set."""
    x, y = x.double(), y.double()
    a, b = TRAIN, TRAIN + VALIDATION
    x = (x - x[:a].mean(0)) / (x[:a].std(0) + 1e-8)
    mean = y[:a].mean(0)
    gram, cross = x[:a].T @ x[:a], x[:a].T @ (y[:a] - mean)

    def r2(w, rows):
        error = ((x[rows] @ w + mean - y[rows]) ** 2).sum(0)
        return (1 - error / ((y[rows] - y[rows].mean(0)) ** 2).sum(0)).mean().item()

    eye = torch.eye(x.shape[1], dtype=torch.float64)
    weights = [torch.linalg.solve(gram + penalty * eye, cross) for penalty in (1, 10, 100, 1e3, 1e4, 1e5)]
    best = max(weights, key=lambda w: r2(w, slice(a, b)))
    return r2(best, slice(b, None))


def represent(encoder, predictor, tubelets):
    """Two views of each clip, 1,024 numbers each (16 tokens side by side):
    the representation of frames 3-4, and the one the predictor imagines for frames 7-8.
    """
    past, future = torch.arange(N_CONTEXT), torch.arange(N_CONTEXT, N_TOKENS)
    seen, imagined = [], []
    with torch.no_grad():
        for batch in tubelets.split(500):
            context = encoder(batch[:, past], past)
            seen.append(context[:, -16:].flatten(1))
            imagined.append(predictor(context, past, future)[:, -16:].flatten(1))
    return torch.cat(seen), torch.cat(imagined)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path)
    args = parser.parse_args()

    videos, states = make_clips(7000, seed=2_000_000)
    tubelets = to_tubelets(videos)
    torch.manual_seed(0)
    subjects = {"raw pixels, frames 1-4": tubelets[:, :N_CONTEXT].flatten(1)}
    subjects["untrained: seen"], subjects["untrained: imagined"] = represent(Encoder(), Predictor(), tubelets)
    for run in args.runs:
        saved = torch.load(run / "model.pt", map_location="cpu")
        encoder, predictor = Encoder(), Predictor()
        encoder.load_state_dict(saved["encoder"])
        predictor.load_state_dict(saved["predictor"])
        subjects[f"{run.name}: seen"], subjects[f"{run.name}: imagined"] = represent(encoder, predictor, tubelets)

    print(f"{'R2 of a linear probe':24}" + "".join(f"{q:>20}" for q in QUESTIONS))
    for name, x in subjects.items():
        scores = [ridge_r2(x, states[:, frame, columns]) for frame, columns in QUESTIONS.values()]
        print(f"{name:24}" + "".join(f"{s:20.2f}" for s in scores), flush=True)


if __name__ == "__main__":
    main()

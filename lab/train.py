"""Pre-train the mini-JEPA from random weights.

    python train.py --variant ema        the healthy recipe: stop-gradient + slow target encoder
    python train.py --variant stopgrad   stop-gradient, but the target is the encoder itself
    python train.py --variant none       no protection: gradients flow through the target too

Each run writes runs/<name>/log.csv and runs/<name>/model.pt.
"""

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import make_clips
from model import Encoder, Predictor, to_tubelets

VARIANTS = ("ema", "stopgrad", "none")


def clip_vectors(encoder, tubelets, past, device):
    """One vector per clip: the average of the encoder's tokens. Shape (n, D), on the CPU."""
    with torch.no_grad():
        batches = [encoder(b[:, past].to(device), past.to(device)).mean(dim=1).cpu() for b in tubelets.split(500)]
    return torch.cat(batches)


def prediction_skill(encoder, predictor, target_encoder, tubelets, past_ids, future_ids):
    """How much better is the prediction than always answering the average target?

    1 is a perfect prediction, 0 is no better than the average, negative is worse.
    """
    x = tubelets.to(past_ids.device)
    with torch.no_grad():
        prediction = predictor(encoder(x[:, past_ids], past_ids), past_ids, future_ids)
        target = target_encoder(x[:, future_ids], future_ids)
        target = F.layer_norm(target, target.shape[-1:])
    error = ((prediction - target) ** 2).mean()
    return (1 - error / ((target - target.mean(dim=0)) ** 2).mean()).item()


def learning_rate(step, steps, peak, warmup=200):
    """Rise during the warm-up, then follow a cosine down to 5 % of the peak."""
    cosine = 0.5 * (1 + math.cos(math.pi * step / steps))
    return peak * min(1.0, (step + 1) / warmup) * (0.05 + 0.95 * cosine)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, default="ema")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--clips", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--momentum", type=float, default=0.99, help="start value; it rises to 1 during training")
    parser.add_argument("--noise", type=float, default=0.1, help="pixel noise added to every frame")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU) or cuda")
    parser.add_argument("--name", help="folder name under runs/ (default: the variant)")
    parser.add_argument("--solutions", action="store_true", help="use solutions.py instead of exercises.py")
    args = parser.parse_args()
    if args.solutions:
        import solutions as ex
    else:
        import exercises as ex

    out = Path("runs") / (args.name or args.variant)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    train = to_tubelets(make_clips(args.clips, seed=args.seed, noise=args.noise)[0])
    held_out = to_tubelets(make_clips(1000, seed=args.seed + 1_000_000, noise=args.noise)[0])
    past, future = ex.split_past_future()
    past_ids, future_ids = past.to(device), future.to(device)

    encoder, predictor = Encoder().to(device), Predictor().to(device)
    target_encoder = copy.deepcopy(encoder)
    learned = [*encoder.parameters(), *predictor.parameters()]
    optimizer = torch.optim.AdamW(learned, lr=args.lr, weight_decay=0.05)
    print(f"{args.variant}: {sum(p.numel() for p in learned):,} parameters to learn, on {device}")

    rows, start = [], time.time()
    for step in range(args.steps + 1):
        x = train[torch.randint(len(train), (args.batch,))].to(device)
        prediction = predictor(encoder(x[:, past_ids], past_ids), past_ids, future_ids)

        if args.variant == "ema":
            target = ex.compute_target(target_encoder, x, future_ids)
        elif args.variant == "stopgrad":
            target = ex.compute_target(encoder, x, future_ids)
        else:  # the same target, but the gradient is allowed through
            target = encoder(x[:, future_ids], future_ids)
            target = F.layer_norm(target, target.shape[-1:])
        loss = ex.jepa_loss(prediction, target)

        if step % 100 == 0:
            z = clip_vectors(encoder, held_out, past, device)
            teacher = target_encoder if args.variant == "ema" else encoder
            row = {
                "step": step,
                "loss": loss.item(),
                "spread": ex.spread(z),
                "effective_rank": ex.effective_rank(z),
                "skill": prediction_skill(encoder, predictor, teacher, held_out, past_ids, future_ids),
            }
            rows.append(row)
            print(
                f"step {step:5d}  loss {row['loss']:.4f}  spread {row['spread']:.4f}"
                f"  effective rank {row['effective_rank']:4.1f}  skill {row['skill']:5.2f}  ({time.time() - start:.0f} s)",
                flush=True,
            )
        if step == args.steps:
            break

        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if args.variant == "ema":
            momentum = args.momentum + (1 - args.momentum) * step / args.steps
            ex.ema_update(target_encoder, encoder, momentum)

    with open(out / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    state = {"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "args": vars(args)}
    torch.save(state, out / "model.pt")
    print(f"saved in {out}/")


if __name__ == "__main__":
    main()

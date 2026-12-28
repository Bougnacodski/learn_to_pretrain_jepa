"""Draw the data and the training curves.

    python plot.py data                                  writes clips.png
    python plot.py curves runs/ema runs/stopgrad runs/none    writes curves.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import FRAMES, make_clips

# The colour follows the variant, whichever runs are drawn.
COLORS = {"ema": "#257de0", "stopgrad": "#f47230", "none": "#00b894"}
OTHER_COLORS = ["#6a4ce2", "#008a17", "#ec4647", "#ee7fac"]


def draw_data(path):
    videos, _ = make_clips(3, seed=4)
    fig, axes = plt.subplots(3, FRAMES, figsize=(9, 3.7))
    for n, (row, clip) in enumerate(zip(axes, videos)):
        for t, (ax, frame) in enumerate(zip(row, clip)):
            ax.imshow(frame, cmap="gray", vmin=-0.2, vmax=1.1)
            ax.set(xticks=[], yticks=[])
            if n == 0:
                part = "visible" if t < FRAMES // 2 else "to predict"
                ax.set_title(f"frame {t + 1}\n{part}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def draw_curves(runs, path):
    measures = {"loss": "Training loss", "spread": "Spread between clips", "effective_rank": "Effective rank"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    spare = iter(OTHER_COLORS)
    for run in runs:
        with open(run / "log.csv") as f:
            rows = list(csv.DictReader(f))
        color = COLORS.get(run.name) or next(spare)
        steps = [int(r["step"]) for r in rows]
        for ax, key in zip(axes, measures):
            ax.plot(steps, [float(r[key]) for r in rows], color=color, linewidth=2, label=run.name)
    for ax, (key, title) in zip(axes, measures.items()):
        ax.set_title(title + (" (log scale)" if key != "effective_rank" else ""), loc="left", fontsize=11)
        ax.set_xlabel("training step")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        if key == "effective_rank":
            ax.set_ylim(bottom=0)
        else:
            ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(runs), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["data", "curves"])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("clips.png" if args.what == "data" else "curves.png")
    if args.what == "data":
        draw_data(out)
    elif args.runs:
        draw_curves(args.runs, out)
    else:
        parser.error("give at least one run, for example: python plot.py curves runs/ema")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

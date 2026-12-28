# Learn to pre-train a JEPA

A short course on Joint-Embedding Predictive Architectures (JEPA), and a lab to train a very small
one from random weights on a laptop, then break it on purpose and learn to notice.

**Website:** https://bougnacodski.github.io/learn_to_pretrain_jepa/

![Three synthetic clips of a bouncing ball: four visible frames, four to predict](docs/images/clips.png)

## Course

1. [Why predict representations?](docs/course/why.md)
2. [Inside a JEPA](docs/course/anatomy.md)
3. [Collapse, and how to avoid it](docs/course/collapse.md)
4. [From I-JEPA to world models](docs/course/family.md)
5. [What it teaches about AI safety](docs/course/safety.md)

## Lab

```bash
cd lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python check.py                    # six functions to write in exercises.py
python train.py --variant ema      # the healthy model
python train.py --variant none     # the one that collapses
python measure.py runs/ema runs/none
```

Follow the instructions in [part 1](docs/lab/build.md), [part 2](docs/lab/experiments.md) and
[part 3](docs/lab/further.md). To run everything without doing the exercises, add `--solutions` to
`check.py` and `train.py`.

## The website

```bash
pip install -r docs/requirements.txt
mkdocs serve
```

Every push to `main` that touches `docs/` rebuilds the site on the `gh-pages` branch. GitHub Pages
must be set once to serve that branch (Settings, Pages, "Deploy from a branch", `gh-pages`, `/`).

# Lab 3. Going further

These experiments are open. Write down your prediction before each run, change **one thing at a
time**, and give each run its own name with `--name`.

## Small variations

| Question | Command to start from |
|---|---|
| Is the result the same with other random weights and other clips? | `python train.py --variant ema --seed 1 --name ema-seed1` |
| What if the target copies the encoder faster, or slower? | `python train.py --variant ema --momentum 0.9 --name ema-m0.9` |
| Does more unpredictable noise hurt the representation? | `python train.py --variant ema --noise 0.3 --name ema-noise0.3` |
| Is 1,500 steps enough? | `python train.py --variant ema --steps 3000 --name ema-long` |

Start with the seed. If two runs that differ only by their seed give different scores, any
smaller difference between two settings means nothing.

!!! note "Noise and measurements"
    `measure.py` always uses clips with the default noise. A model trained with `--noise 0.3` is
    therefore tested on cleaner videos than those it knows.

## Avoid collapse without a slow copy

Replace the EMA recipe with the variance and covariance terms of
[VICReg](../course/collapse.md#forbid-it-in-the-loss-vicreg).

1. In `train.py`, start from the `none` variant: the gradient flows through both sides.
2. Remove the layer norm on the target. It would work against the variance term.
3. Build two matrices from the target: the average token of each clip, and 1,024 target tokens
   picked at random in the batch. For each one, add to the loss the variance term, plus 0.04 times
   the covariance term.
4. Compare with `runs/ema` and `runs/none`.

??? success "What we saw (one run of 3,000 steps, one setting)"
    No collapse, and every measure without labels looks *better* than with the EMA recipe trained
    for as long: a spread of 0.81 against 0.28, and a skill of 0.75 against 0.57. But the probe
    reads velocity in frame 4 with a score of only about 0.1, against 0.79. The model predicts its
    own representations very well, and those say little about motion.

    Avoiding collapse is necessary, not sufficient. Another weight on the terms may change this
    result: it is a good thing to explore.

## Build a better alarm

The three alarms of the lab each have a weakness. Write one function that returns `True` when a
run has collapsed, using no label. Then test it:

- on the three runs of the lab;
- on `runs/ema` at step 100, when training has barely started. Is it a false alarm?
- on the case you find hardest to detect. Can you build a model that has failed and passes your
  test?

The last question is the most interesting one for safety: it asks you to attack your own monitor.

## A harder world

Edit `data.py`:

- **Two balls** that cross without touching. Does a probe find both?
- **A distractor**: a very bright square that jumps to a random place in every frame. It fills
  many pixels and predicts nothing. Does the model learn to ignore it?
- **A hidden ball**: cover part of the box with a grey rectangle. Does the model still know where
  the ball is when it is behind?

## Read larger code

Once this lab makes sense, [keon/jepa](https://github.com/keon/jepa) goes one step up: V-JEPA in a
single file of about 190 lines, on moving digits, with the real masking strategy.
[EB-JEPA](https://github.com/facebookresearch/eb_jepa) comes next, with planning included, but
expects a graphics card. More on the [resources](../resources.md) page.

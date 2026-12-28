# Lab 2. Train it, then break it

Three trainings that differ only in how the target is computed:

| Variant | Target computed by | Gradient through the target? |
|---|---|---|
| `ema` | a slow copy of the encoder | no |
| `stopgrad` | the encoder itself | no |
| `none` | the encoder itself | yes |

Each run prints four numbers every 100 steps:

- **loss**: the training loss;
- **spread** and **effective rank**: your two alarms, computed on 1,000 clips kept apart. Each
  clip is summarised by the average of its 32 visible tokens;
- **skill**: how much better the prediction is than always answering the average target. 1 is
  perfect, 0 is no better than the average. It uses no label either.

## Write down your predictions

Before running anything, answer in a file. Two minutes are enough, and it is what makes the
results instructive.

1. Which variant will have the lowest loss at the end?
2. Which one will have the highest effective rank?
3. Will the `ema` loss fall all the way through?
4. For which variants will a probe read the ball's **velocity** better than from raw pixels?

## Run

```bash
python train.py --variant ema
python train.py --variant stopgrad
python train.py --variant none
```

A run does 1,500 steps. On a 2.1 GHz server processor, without a graphics
card, ours took four to five minutes each on a single core. With four cores, count about two.

!!! tip "On a Mac"
    `--device mps` uses the Apple graphics chip. We have not tested it. Time it with
    `--steps 200 --name test` on both devices, and keep the faster one.

Then draw the curves:

```bash
python plot.py curves runs/ema runs/stopgrad runs/none      # writes curves.png
```

## Read the curves

??? success "Our curves (open after your own runs)"
    ![Three charts: training loss, spread between clips and effective rank, for the three variants](../images/curves.png)

    At step 1,500, with seed 0:

    | Variant | Loss | Spread | Effective rank | Skill |
    |---|---:|---:|---:|---:|
    | `ema` | 0.295 | 0.338 | 20.8 | 0.56 |
    | `stopgrad` | 0.297 | 0.075 | 32.2 | −0.02 |
    | `none` | 0.0004 | 0.0005 | 33.3 | −0.08 |

    Your numbers will differ a little from one machine to another. The orders of magnitude should
    not.

Questions to answer from your own curves:

1. Rank the variants by loss, then by effective rank. What would you conclude if you had only one
   of these two curves?
2. When does the spread of `none` give the alarm? What does its loss look like at that moment?
3. What does the `ema` loss do after step 300? And the skill?

??? question "Answers"
    1. `none` wins on both. Its loss is hundreds of times lower and its effective rank is higher.
       With only these two curves, you would pick the model that learned nothing.
    2. From step 100: the spread has fallen from 0.19 to 0.01, while the loss looks like a
       very successful training.
    3. The loss *rises* slightly, from 0.26 to 0.30, while the skill climbs from 0.14 to 0.56. The
       target becomes richer, so there is more to predict.

??? question "Why is the effective rank of the collapsed model so high?"
    All its representations are almost the same point, with tiny differences left in many
    directions. Effective rank looks at the *proportions* between singular values and ignores
    their size. Multiply all the representations by 0.001 and it does not move.

## Question the model

Now for the direct test. What does each model know about the ball?

```bash
python measure.py runs/ema runs/stopgrad runs/none
```

The probe reads two representations: what the model has **seen** (frames 3-4) and what it
**imagined** (its own prediction for frames 7-8, which it never saw). The score is \(R^2\): 1 is a
perfect reading, 0 is no better than answering the average.

??? success "Our results (open after your own runs)"
    | | Position, frame 4 | Velocity, frame 4 | Position, frame 8 |
    |---|---:|---:|---:|
    | raw pixels, frames 1-4 | 0.82 | 0.43 | 0.64 |
    | untrained: seen | 0.84 | 0.03 | 0.61 |
    | untrained: imagined | 0.71 | 0.24 | 0.54 |
    | **ema: seen** | 0.96 | 0.67 | 0.89 |
    | **ema: imagined** | 0.97 | 0.68 | 0.92 |
    | stopgrad: seen | 0.92 | 0.43 | 0.79 |
    | stopgrad: imagined | 0.95 | 0.60 | 0.85 |
    | none: seen | 0.48 | 0.00 | 0.30 |
    | none: imagined | 0.00 | 0.00 | 0.00 |

    Velocity and position in frame 8 are the interesting columns: they require an understanding of
    motion, which nobody ever asked for.

    We ran everything again with `--seed 1`. `ema` barely moves: 0.64 for velocity and 0.88 for
    position in frame 8 on its "seen" row. `none` collapses again. `stopgrad` changes a lot: its
    velocity score drops from 0.43 to 0.00.

1. Position in frame 4 scores 0.84 with an **untrained** encoder. What does that say about a paper
   that would report only "our model reads position with a score of 0.96"?
2. Why does the healthy model beat the raw pixels, when it has no information that the pixels
   lack?
3. The collapsed model still scores 0.48 on position from what it has seen. How can that be?

??? question "Answers"
    1. Most of that score has nothing to do with training. Without the control, the claim is
       misleading.
    2. A linear probe can only read what is laid out *linearly*. The information was in the
       pixels. Pre-training reorganised it, because predicting the future requires it.
    3. The collapse is not total: tiny differences between clips remain, and the probe rescales
       every number before reading. It works like a microscope. The information is there, but
       squeezed into variations hundreds of times smaller than in the healthy model. What the
       model *imagines*, on the other hand, contains nothing at all.

## The case in between

Look at `stopgrad` again. Its spread is about 4.5 times smaller than that of `ema`, its rank
is higher, and its skill is close to 0. Yet the probes show that it did learn something, at least
with seed 0. With seed 1, it reads velocity no better than chance, and its rank is *lower* than that
of `ema` (15 against 22).

Is it a collapse? There is no official threshold. This is the situation you would meet in
practice: not a clear failure, but measures that disagree. Decide what you would do if the model
were expensive to train again, then compare with your answers to
[chapter 5](../course/safety.md#to-think-about).

!!! note "What this lab does not show"
    That `stopgrad` always does worse than `ema`, or that `none` always collapses. We tried one
    small architecture, one kind of video, and two seeds.

## Wrap up

In a few sentences each:

- which of your four predictions were wrong, and why;
- which alarm you would keep if you could keep only one;
- one situation outside JEPAs where a good number hides the same kind of failure.

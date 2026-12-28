# 1. Why predict representations?

## Learning without labels

Labelled data is scarce, raw data is not. **Self-supervised learning** builds a task out of the
raw data itself: hide a part, and ask a network to work it out from the rest. To do it well,
the network has to pick up regularities of the world that nobody described to it.

A language model does this when it predicts the next word. For video, the equivalent question is:

> Here are the first frames. What comes next?

## The trouble with predicting pixels

The direct answer is to predict the next frames, pixel by pixel. It runs into two problems.

**Most of the detail cannot be predicted.** Take a tree in the wind. That the tree will still
be there is easy to predict; the exact position of each leaf is not. Write \(x\) for what we see
and \(y\) for what is hidden. With a squared error, the best possible answer is the average of
all the futures that could follow:

\[
\hat y^\star(x) = \arg\min_{\hat y}\ \mathbb{E}\big[\lVert \hat y - y\rVert^2 \mid x\big] = \mathbb{E}[\,y \mid x\,],
\]

and the average of many possible leaf positions is a blur. The error that remains,
\(\mathbb{E}\lVert y - \mathbb{E}[y\mid x]\rVert^2\), is there however good the network is.

**Effort goes where the pixels are, not where the meaning is.** Every pixel counts the same, so a
textured background can weigh more in the loss than the small object that matters.

## The JEPA idea

A **Joint-Embedding Predictive Architecture** (JEPA) moves the prediction to another space. It
turns both parts into *representations*, lists of numbers computed by a network, and predicts
one from the other:

\[
\underbrace{g_\phi\big(f_\theta(x)\big)}_{\text{prediction}} \;\approx\; \underbrace{f_{\bar\theta}(y)}_{\text{representation of the hidden part}}
\]

Since \(f\) is learned too, it can **drop** what cannot be predicted, such as the leaves, and
keep what can, such as the tree. Yann LeCun put this architecture at the centre of his 2022
proposal for machines that learn models of the world
([a shorter version on arXiv](https://arxiv.org/abs/2306.02572)).

This freedom has a price. A network that may drop anything may also drop *everything*. That is
the subject of [chapter 3](collapse.md).

## Three families side by side

| | Predicts | Example | Main difficulty |
|---|---|---|---|
| **Generative** | the hidden data itself | masked autoencoders, next-word prediction | spends effort on unpredictable detail |
| **Joint embedding** | that two views of the same thing have the same representation | SimCLR, VICReg, BYOL | needs well-chosen views; can collapse |
| **JEPA** | the *representation* of the hidden part, from the visible part | I-JEPA, V-JEPA | can collapse |

Next-word prediction escapes the blur because words are discrete: the model can output a
probability for each possible word. There is no such list for all possible images.

!!! note "Does it work better than pixels?"
    The V-JEPA paper compares both targets with the same network
    ([Bardes et al., 2024](https://arxiv.org/abs/2404.08471)). With a frozen encoder,
    predicting features scores 73.7 % on Kinetics-400, against 68.6 % for pixels. On
    Something-Something v2 the gap almost vanishes (66.2 against 66.0). The advantage is
    real there, but it depends on the task.

## An energy view

LeCun describes JEPAs as **energy-based models**. The energy measures how badly \(x\) and
\(y\) go together:

\[
E(x, y) = D\big(g_\phi(f_\theta(x)),\ f_{\bar\theta}(y)\big),
\]

where \(D\) is a distance. Training lowers the energy of pairs that were observed together.
For the model to be useful, the energy must also stay **high** for pairs that do not go
together. Nothing in \(E\) alone ensures that: a model that gives zero energy to every pair
is perfect on the training loss, and useless.

## Check yourself

??? question "A video shows a ball rolling in front of a TV displaying static. What should a good JEPA representation keep?"
    The ball's position and motion, which help to predict what comes next. The exact static of
    each frame helps to predict nothing. The representation may still note that *there is*
    static on the screen, since that does persist.

??? question "Why does a pixel predictor trained with a squared error produce blurry images?"
    Its best answer is the mean of all the possible futures, and a mean of sharp images that
    disagree is blurred.

??? question "A model gives an energy of 0 to every pair (x, y). What is its training loss, and what has it learned?"
    Its loss is 0, the best possible, and it has learned nothing: it cannot tell a plausible
    future from an absurd one.

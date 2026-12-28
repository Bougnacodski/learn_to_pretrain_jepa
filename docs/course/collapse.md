# 3. Collapse, and how to avoid it

## The perfect cheat

Suppose the encoder ignores its input and always returns the same vector \(c\), and the predictor
returns \(c\) as well. Then, for every video,

\[
\lVert g(f(x)) - f(y) \rVert = \lVert c - c \rVert = 0 .
\]

The loss is perfect and the representation is empty. This is **representation collapse**.
A generative model cannot cheat this way, because its target is the data, which it does not
control. A JEPA writes both the question and the answer.

Collapse also comes in a milder form. In **dimensional collapse**, the representations still
vary, but only along a few directions: 64 numbers per token, and only two or three that really
carry something.

## Why gradient descent goes there

A small model shows the pull. Take a linear encoder \(W\), a linear predictor \(P\), and let the
gradient flow through both sides:

\[
\mathcal{L}(W) = \mathbb{E}\,\lVert P W x - W y \rVert^2 .
\]

Doubling \(W\) multiplies the loss by four: \(\mathcal{L}\) is homogeneous of degree 2 in \(W\).
Euler's identity then gives \(\langle W, \nabla_W \mathcal{L}\rangle = 2\mathcal{L}\). If we
follow the gradient, \(\dot W = -\nabla_W \mathcal{L}\), then

\[
\frac{d}{dt}\,\tfrac12 \lVert W \rVert^2 = \langle W, \dot W\rangle = -2\,\mathcal{L} \;\le\; 0 .
\]

**As long as the prediction is imperfect, the encoder shrinks.** Making everything smaller is
always a way to reduce the error.

Now add a stop-gradient, so the target \(t = \bar W y\) counts as a constant. The same
computation gives

\[
\frac{d}{dt}\,\tfrac12 \lVert W \rVert^2 = -2\,\mathbb{E}\,\langle P W x,\; P W x - t \rangle ,
\]

which can have either sign. When the prediction falls short of the target, the encoder
*grows*. The systematic pull towards zero is gone.

!!! warning "What this does not prove"
    It is a linear model with an idealised optimiser. Real networks have normalisation layers
    and use Adam, so the identity no longer holds as written. In the lab, for instance, layer
    norm prevents the representations from shrinking to zero, and collapse takes the other form:
    every video gets the *same* vector. For a real analysis of these dynamics, see
    [Tian et al., 2021](https://arxiv.org/abs/2102.06810).

## Three ways out

### Make the two sides unequal: stop-gradient and EMA

This is the recipe of BYOL, I-JEPA and V-JEPA: a predictor on one side only, a stop-gradient,
and a slowly moving target. The constant solution still exists and still has zero loss. The
training simply tends not to go there. Why it works is only partly understood, and it can fail
for some settings. Recent work on the start of training describes a phase in which the loss
falls quickly while the representations are not yet useful
([Ennadir et al.](https://iclr.cc/virtual/2026/10018046)).

### Forbid it in the loss: VICReg

[VICReg](https://arxiv.org/abs/2105.04906) adds terms that make collapse expensive. For a batch of
representations \(Z\) with \(D\) columns:

- **variance**: each column must keep a standard deviation of at least 1,

    \[
    v(Z) = \frac1D\sum_j \max\big(0,\, 1 - \sqrt{\operatorname{Var}(Z_j) + \varepsilon}\big);
    \]

- **covariance**: different columns must not repeat each other,

    \[
    c(Z) = \frac1D\sum_{i\ne j} \operatorname{Cov}(Z)_{ij}^2 .
    \]

The first term prevents complete collapse, the second dimensional collapse. The EMA copy and the
stop-gradient are no longer needed.

### Impose a shape: SIGReg

[LeJEPA](https://arxiv.org/abs/2511.08544) (Balestriero and LeCun, 2025) asks for the whole
distribution of representations to look like a round Gaussian cloud. Its regulariser, SIGReg,
projects the representations onto random directions and tests whether each projection follows a
standard normal distribution. It needs no EMA and no stop-gradient.

| Family | Constant solution | What you tune | Used by |
|---|---|---|---|
| Stop-gradient + EMA | still has zero loss, usually avoided | momentum, predictor, learning rate | I-JEPA, V-JEPA, V-JEPA 2 |
| Variance / covariance | penalised | weights of the terms | VICReg, some EB-JEPA examples |
| Imposed distribution | penalised | one weight | LeJEPA, LeWorldModel |

## How to detect it

The loss will not tell you. You have to look at the representations of **different** inputs. Put
one vector per clip in a matrix \(Z\), with a row for each clip.

**Spread.** The standard deviation of each column, averaged over the columns. Near zero, all the
clips look the same to the model.

**Effective rank.** Let \(\sigma_k\) be the singular values of the centred matrix \(Z\), and
\(p_k = \sigma_k / \sum_j \sigma_j\). Then

\[
\operatorname{erank}(Z) = \exp\Big(-\sum_k p_k \log p_k\Big).
\]

It is 1 if all the points lie on a line, and \(D\) if they fill every direction equally. This is
the idea of [RankMe](https://arxiv.org/abs/2210.02885), whose authors warn that a high rank is
necessary but not sufficient, and only compares runs of the same method.

**Linear probe.** Can we read something we care about in the representation? It is the most
direct test, and it needs labels.

!!! danger "Each measure has a blind spot"
    - Effective rank ignores **scale**. If the representations differ by a hair in all
      directions, the spread is almost zero and the rank is high.
    - Spread ignores **variety**. Points far apart on a single line have a large spread and a
      rank of 1.
    - A probe only answers the question you ask it.

    The [lab](../lab/experiments.md) shows the first case for real.

## Check yourself

??? question "Two runs end with losses of 0.002 and 0.15. Which model is better?"
    You cannot tell. The first one may have collapsed. The two losses are not on the same scale,
    because each model defines its own target.

??? question "What are the spread and the effective rank if every clip gets the vector c plus a tiny random noise in every direction?"
    The spread is close to 0, and the effective rank is close to its maximum. Reading the
    rank alone, you would call this model excellent.

??? question "Why can a masked autoencoder, which predicts pixels, not collapse like this?"
    Its target is fixed by the data. A constant output would give a large error on images that
    differ from one another.

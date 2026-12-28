# 2. Inside a JEPA

## Three networks

```mermaid
flowchart LR
    X["Visible part x<br/>(frames 1-4)"] --> E["Encoder f<sub>θ</sub>"]
    E --> P["Predictor g<sub>φ</sub>"]
    Q["Where to look<br/>(positions of the hidden tokens)"] --> P
    P --> L(("Loss"))
    Y["Hidden part y<br/>(frames 5-8)"] --> T["Target encoder f<sub>θ̄</sub>"]
    T -- "stop-gradient" --> L
    E -. "slow copy (EMA)" .-> T
```

| Piece | Role | How it learns |
|---|---|---|
| **Encoder** \(f_\theta\) | turns the visible part into representations; this is what we keep at the end | gradient descent |
| **Predictor** \(g_\phi\) | guesses the representations of the hidden part; usually thrown away after training | gradient descent |
| **Target encoder** \(f_{\bar\theta}\) | produces the answer to guess | slow copy of the encoder, no gradient |

## From a video to tokens

The networks are transformers, so the video first becomes a list of tokens. V-JEPA cuts it into
**tubelets**, small blocks that span a few pixels and a few frames. In the lab, a clip of
8 frames of 32 × 32 pixels becomes

\[
\underbrace{4}_{\text{time steps}} \times \underbrace{4 \times 4}_{\text{positions}} = 64 \text{ tokens, each covering } 2 \times 8 \times 8 \text{ pixels.}
\]

Each token gets a learned **position embedding**, so the networks know where and when it
comes from.

## What is hidden: the mask

The choice of what to hide decides what the model has to learn. If the hidden patch is tiny and
its neighbours are visible, copying the surrounding texture is enough. Large hidden areas force
the model to work with objects and motion.

- **I-JEPA** (images) hides several fairly large blocks of the image, and predicts each of them
  from a single visible block.
- **V-JEPA** (video) hides the same area in *all* the frames, about 90 % of the clip on
  average. Otherwise the model could look at the same place one frame earlier.
- **Our lab** hides the future: frames 1 to 4 are visible, frames 5 to 8 are to be predicted.

The predictor receives one **mask token** for each hidden position. It means "tell me what is
*here*".

## The loss

With \(\operatorname{sg}\) for *stop-gradient* (treat this as a constant), the V-JEPA loss is

\[
\mathcal{L}(\theta, \phi) = \big\lVert\, g_\phi\big(f_\theta(x), \Delta_y\big) - \operatorname{sg}\big(f_{\bar\theta}(y)\big) \big\rVert_1 ,
\]

where \(\Delta_y\) holds the positions of the hidden tokens. V-JEPA uses the absolute error
because its authors found it more stable. The best prediction is then the median of the possible
targets, where a squared error would give the mean.

In practice, the official I-JEPA and V-JEPA 2 codes normalise each target token first (mean 0, standard deviation
1 over its numbers). This sets the scale of the target once and for all, and our lab does the
same.

## The slow copy

After each training step, the target encoder moves a little towards the encoder. This is an
**exponential moving average** (EMA):

\[
\bar\theta \leftarrow m\,\bar\theta + (1 - m)\,\theta .
\]

Its memory is about \(1/(1-m)\) steps. With \(m = 0.99\), as in the lab, that is 100 steps: the target
encoder is a blend of the encoder's recent past. The momentum often rises to 1 during training,
so the target ends up nearly still.

The full training step fits in a few lines:

```python
context    = encoder(x[:, past], past)
prediction = predictor(context, past, future)
with torch.no_grad():                         # stop-gradient
    target = target_encoder(x[:, future], future)
loss = distance(prediction, target)
loss.backward()                               # reaches encoder and predictor only
optimizer.step()
ema_update(target_encoder, encoder, m)
```

## How do we know what it learned?

The loss compares the model with *itself*, since the target comes from its own copy. It is not a
score. To find out what a representation contains, freeze the encoder and train a
**linear probe**: a single linear map that tries to read something we know, such as the ball's
position, in the representation.

Always compare a probe with two controls:

- **the raw pixels**, because the answer may already be easy to read there;
- **an untrained encoder**, because random features keep a good deal of information.

Without them, a good probe score says little about the training.

## Check yourself

??? question "Which networks receive gradients, and which one do we keep?"
    The encoder and the predictor receive gradients. We usually keep the encoder alone. When the
    goal is to plan or to imagine what comes next, a predictor is needed as well.

??? question "The training loss goes up between step 300 and step 1,000. Is something broken?"
    Not necessarily. The target encoder is changing too. If its representations become richer,
    there is more to predict, and the loss can rise while the model improves. You will see this
    in the lab.

??? question "With m = 0.996, how many steps does the target encoder remember?"
    About \(1/(1-0.996) = 250\).

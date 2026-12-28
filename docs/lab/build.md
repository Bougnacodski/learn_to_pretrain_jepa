# Lab 1. Build the mini-JEPA

You will write the six functions that make a JEPA a JEPA. The data, the transformers and the
training loop are provided, and short enough to read.

## Set up

```bash
git clone https://github.com/Bougnacodski/learn_to_pretrain_jepa.git
cd learn_to_pretrain_jepa/lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| File | Content |
|---|---|
| `data.py` | generates the clips |
| `model.py` | the encoder and the predictor |
| **`exercises.py`** | **the six functions to write** |
| `check.py` | checks your functions |
| `train.py` | the training loop |
| `measure.py` | linear probes on a trained encoder |
| `plot.py` | figures |
| `solutions.py` | reference answers, for later |

## Look at the data

```bash
python plot.py data      # writes clips.png
```

![Three clips, one per row, of a ball moving in a noisy box](../images/clips.png)

Each clip has 8 frames of 32 × 32 pixels. A ball moves in a straight line and bounces off the
walls. Its size and brightness change from clip to clip, and fresh noise is added to every
frame.

We know the true position and velocity of the ball. **The model never sees them.** They are kept
aside to question it after training.

??? question "Before going on: what can be predicted here, and what cannot?"
    The motion of the ball can be predicted from the first four frames, along with its size and
    its brightness. The noise cannot: it is drawn again for every frame. A good representation
    should keep the former and drop the latter.

Open `model.py` as well. It is about 80 lines long. A clip becomes 64 tokens ordered by time, so tokens
0 to 31 cover frames 1 to 4, and tokens 32 to 63 cover frames 5 to 8.

## The six exercises

Open `exercises.py`. Each function comes with its instructions. After each one, run
`python check.py` with its number.

### Exercise 1. Split past and future

`split_past_future()` returns the ids of the visible tokens and those of the tokens to predict.

```bash
python check.py 1
```

### Exercise 2. Compute the target

`compute_target(target_encoder, tubelets, future_ids)` encodes the future, normalises each token,
and blocks the gradient. See [The loss](../course/anatomy.md#the-loss).

??? tip "Hint"
    Everything computed inside a `with torch.no_grad():` block is treated as a constant.

### Exercise 3. The loss

`jepa_loss(prediction, target)` is the mean absolute error. One line is enough.

### Exercise 4. The slow copy

`ema_update(target_encoder, encoder, momentum)` moves the target encoder towards the encoder.
See [The slow copy](../course/anatomy.md#the-slow-copy).

??? tip "Hint"
    `zip(target_encoder.parameters(), encoder.parameters())` gives the pairs. Methods whose name
    ends with an underscore, such as `mul_` and `add_`, change a tensor in place.

### Exercise 5. The spread

`spread(z)` is the first alarm against collapse. Each row of `z` stands for one clip.

### Exercise 6. The effective rank

`effective_rank(z)` is the second alarm. The formula is in
[How to detect it](../course/collapse.md#how-to-detect-it).

??? tip "Hint"
    To avoid \(\log 0\), add a tiny number such as `1e-12` inside the logarithm.

## All green?

```bash
python check.py
```

When the six lines say `ok`, compare your code with `solutions.py`, then move on to
[training](experiments.md).

!!! tip "Stuck, or in a hurry?"
    `train.py` and `check.py` accept `--solutions`, which uses the reference answers instead of
    yours.

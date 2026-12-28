# 4. From I-JEPA to world models

## The main milestones

| Year | Model | What it adds | Against collapse |
|---|---|---|---|
| 2022 | [JEPA proposal](https://arxiv.org/abs/2306.02572) (LeCun; the link is a 2023 introduction) | the architecture, as part of a plan for autonomous agents | contrastive or regularised training, both discussed |
| 2023 | [I-JEPA](https://arxiv.org/abs/2301.08243) | images: predict blocks of an image from one visible block, without hand-made image transformations | EMA + stop-gradient |
| 2024 | [V-JEPA](https://arxiv.org/abs/2404.08471) | video: hide the same area in all the frames | EMA + stop-gradient |
| 2025 | [V-JEPA 2](https://arxiv.org/abs/2506.09985) | over 1 million hours of video, then robot planning | EMA + stop-gradient |
| 2025 | [LeJEPA](https://arxiv.org/abs/2511.08544) | a theory of the best shape for representations, no EMA | SIGReg |
| 2026 | [EB-JEPA](https://arxiv.org/abs/2602.03604) | a small teaching library: images, video, planning | VICReg or SIGReg |
| 2026 | [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) | the loss also covers the visible tokens and intermediate layers | EMA + stop-gradient |
| 2026 | [LeWorldModel](https://arxiv.org/abs/2603.19312) | a world model of about 15 million parameters, trained from pixels on a single GPU | SIGReg |

## Pre-training and post-training

V-JEPA 2 shows the two stages clearly.

```mermaid
flowchart LR
    A["Random weights"] -->|"Pre-training<br/>1 million hours of video<br/>no labels, no actions"| B["V-JEPA 2 encoder"]
    B -->|"Post-training<br/>less than 62 hours of robot video<br/>with actions, encoder frozen"| C["V-JEPA 2-AC<br/>world model for a robot arm"]
```

- **Pre-training** builds general representations from raw data, starting from random weights.
  This is what the lab does.
- **Post-training** adapts them to a use. Here a new predictor of about 300 million parameters
  learns to answer "what will the scene look like if the arm does this?".

## Planning with a world model

Once the model predicts the effect of actions, it can plan without a reward:

1. encode the current image and an image of the goal;
2. imagine several sequences of actions, and predict the representation each one leads to;
3. keep the sequence that ends closest to the goal;
4. carry out its first action, look again, and start over.

The comparison happens between representations, never between pixels. This is also why their
content matters: **the plan cannot take into account what the encoder has dropped.**

## The scale of the lab

| | V-JEPA 2 (largest encoder) | Our mini-JEPA |
|---|---|---|
| Parameters | about 1 billion | 228,448, predictor included |
| Data | over 1 million hours of video | 20,000 synthetic clips of 8 frames |
| Hidden part | large areas, in all the frames | the last 4 frames |

The mechanism is the same: tokens, encoder, predictor, slow target, loss on representations.
What a small model does or does not learn says nothing about what the large ones can do.

## Check yourself

??? question "Is training the action-conditioned predictor of V-JEPA 2-AC pre-training or post-training?"
    Post-training: it starts from an encoder that is already trained, and adapts it to a use with
    a small specific dataset.

??? question "A robot plans with a world model whose encoder has dropped everything about transparent objects. What happens with a glass on the table?"
    The planner cannot see that a sequence of actions knocks over the glass. The predicted
    representation is the same with and without it, so nothing looks wrong.

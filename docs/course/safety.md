# 5. What it teaches about AI safety

The lab is a toy, but the way it fails is worth knowing. This page is an interpretation, with
links to ideas from the [Technical AI Safety](https://bluedot.org/courses/technical-ai-safety)
course. It does not report research results on JEPAs.

## A perfect score can hide a total failure

A collapsed model has an excellent training loss. It was asked to make a number small, and it
did. What we wanted, a useful representation, was never written down.

This is **specification gaming** in a very pure form: no intention, no deception, just an
optimiser that finds the shortest way. The shortest way was there from the start, in the way the
objective was written.

## The student who writes the exam

A JEPA produces its own targets, so its loss measures agreement with itself. The same question
comes up whenever a system takes part in its own evaluation: a model that grades its own answers,
or a monitor trained on the outputs of the model it watches. Agreement is only evidence if the
two sides could have disagreed.

## Every alarm has a blind spot

In the lab, one of the two alarms gets it backwards: the collapsed model has a *higher* effective
rank than the healthy one. The measure is not wrong. It answers a slightly different question
from ours. Three habits follow:

- use several measures that fail in **different** ways;
- test the alarm on a case where you **know** the failure is there, before trusting its silence;
- write down what you expect **before** looking at the result.

## What the model leaves out

A JEPA is useful because it drops details. For a system that acts, the question becomes: who
decided that this detail did not matter? Nobody did. The training objective did, by keeping what
helps prediction.

A representation is also hard to inspect: there is no image to look at. A probe can show that a
piece of information **is** there and easy to read. If a probe fails, the information may be
absent, or merely stored in another form.

## Pre-training or post-training?

| Stage | Typical risk | Example |
|---|---|---|
| Pre-training | the model learns something other than what we think | the collapsed mini-JEPA |
| Post-training | the model learns to satisfy the evaluator instead of doing the job | reward hacking |

## To think about

1. In the lab, we know the true position of the ball, so we can check. What would you measure on
   real videos, where nobody has written down the truth?
2. You may add a single alarm to a training run that costs a million euros. Which one, and how
   would you test it beforehand?
3. Which detail would you want to be *sure* that a robot's world model keeps? How would you
   check?

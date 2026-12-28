# Resources

All of these can be read or watched for free.

## Start here

- **[Intro to JEPA, part 1: Learning without labels](https://jepa.wiki/talks/kYkIdXwW2AE/)**
  (Welch Labs, video, 37 min). From blurry predictions to JEPA, by way of collapse. The best
  companion to chapters 1 to 3.
- **[Intro to JEPA, part 2: Planning with world models](https://jepa.wiki/talks/v_jDvpEGTIg/)**
  (Welch Labs, video, 41 min). To go with chapter 4.
- **[Deep Learning and Beyond](https://jepa.wiki/talks/Z208NMP7_-0/)** (Yann LeCun, École des
  Ponts, video **in French**, 1 h 12). A general talk. The part on JEPA starts at 44:30.
- **[JEPA lecture notes](https://kodu.ut.ee/~hadachi/Lecture_Notes/JEPA.html)** (Amnir Hadachi,
  University of Tartu). A review of the main models, with formulas.

[jepa.wiki](https://jepa.wiki/talks/) lists many more talks. The site does not say who runs it.

## The papers

| Paper | Read it for |
|---|---|
| [Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence](https://arxiv.org/abs/2306.02572) | the ideas behind JEPA and the energy view |
| [I-JEPA](https://arxiv.org/abs/2301.08243) (Assran et al., 2023) | the recipe on images; a good first paper |
| [V-JEPA](https://arxiv.org/abs/2404.08471) (Bardes et al., 2024) | the closest to our lab; pixels against features |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) (Assran et al., 2025) | pre-training at scale, then robot planning |
| [LeJEPA](https://arxiv.org/abs/2511.08544) (Balestriero and LeCun, 2025) | the theory, and training without EMA |
| [EB-JEPA](https://arxiv.org/abs/2602.03604) (Terver et al., 2026) | small examples, and what happens when each term is removed |
| [LeWorldModel](https://arxiv.org/abs/2603.19312) (Maes et al., 2026) | a small world model trained from pixels |

## On collapse and how to measure it

- [VICReg](https://arxiv.org/abs/2105.04906) (Bardes, Ponce and LeCun): the variance and
  covariance terms.
- [Understanding self-supervised learning dynamics without contrastive pairs](https://arxiv.org/abs/2102.06810)
  (Tian, Chen and Ganguli): why a stop-gradient and a predictor can avoid collapse, on linear
  networks.
- [RankMe](https://arxiv.org/abs/2210.02885): effective rank as a measure of quality, and its
  limits.
- [Understanding Early Collapse in Predictive World-Model Pretraining](https://iclr.cc/virtual/2026/10018046)
  (Ennadir, Zólyomi and Smirnov): the loss falls before the representations are useful.
- [Drive vs. Decay](https://neurips.cc/virtual/2026/loc/sydney/poster/152058) (Costa et al.):
  when does a JEPA collapse early in training?
- [A Cookbook of Self-Supervised Learning](https://arxiv.org/abs/2304.12210): the wider field,
  with practical advice.

## Code to read

| Repository | What it is |
|---|---|
| [keon/jepa](https://github.com/keon/jepa) | I-JEPA, V-JEPA, V-JEPA 2 and others in one file each, 160 to 400 lines, with tutorials |
| [facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) | Meta's small library, meant for a single GPU |
| [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) | the official I-JEPA code |
| [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | the official V-JEPA 2 code |
| [rbalestr-lab/lejepa](https://github.com/rbalestr-lab/lejepa) | the official LeJEPA code |
| [A JEPA world model in Julia](https://doktormike.gitlab.io/posts/building-a-jepa-world-model-from-scratch/index.html) | an even smaller bouncing ball, with SIGReg |

We did not run these repositories while preparing the lab.

## If you need the basics

- [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks)
  (3Blue1Brown): the first lesson of an illustrated series.
- [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html): the official
  PyTorch introduction.

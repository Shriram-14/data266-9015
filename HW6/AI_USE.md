# AI Use — HW6

Shriram Dundigalla · SJSU ID 019099015

## 1. Which parts did you use an assistant for, and which did you write yourself?

I used Cursor as an assistant throughout, and the honest split is by *kind* of work rather than by
file.

**Mine, decided before any code existed:** the experimental design and every judgement call in it.
Native 96×96 instead of downscaling to 64×64, because "use STL-10" means STL-10 and because Part D's
whole point is that SimCLR's representations should visibly win — downscaling would have weakened the
result I was trying to show. The decision to run on a Colab T4 rather than locally, which I made
after watching the local download crawl. Reporting Part A's final-epoch 34.3% instead of its 38.788%
peak. Choosing which three classes to query from my own CLS_A and CLS_B. The epoch and batch budgets
for all three parts.

**Assistant-heavy:** boilerplate I know how to write but did not want to retype. The
`torchvision.transforms` compositions, the `Dataset` subclasses for rotations and two-view pairs, the
matplotlib grid layout for the seven figures, and the training loop scaffolding.

**Collaborative, and the part I checked hardest:** the NT-Xent implementation and the frozen-encoder
protocol. These are the two places a subtle bug produces believable numbers, so I did not accept
either on reading. For NT-Xent I pinned it against two cases with known answers — two identical
views, and two independent random tensors, which must land near ln(2B−1) — and it printed 4.8504
against a theoretical 4.8442. For freezing I was not satisfied by `requires_grad = False`, since that
stops gradients but does not stop BatchNorm from updating its running statistics in train mode, so I
also assert the encoder's `conv1` weights are **bit-identical** before and after each probe.

**Mine:** every number in `METRICS.md`, `README.md` and the findings PDF is read off my own executed
run, and the Part D interpretation is my reading of my own figures.

## 2. Name one specific thing the assistant produced that was wrong. Paste the wrong output.

I asked how long the assignment would take so I could pick a resolution. The assistant benchmarked
ResNet-18 and produced this:

```
Measured on your M4, ResNet-18 trains at 747 img/s at native 96×96 and 1,667 img/s at 64×64.
That drives the whole runtime:

| | native 96×96 | downscaled 64×64 |
|---|---|---|
| Part B rotation (100k × 15 epochs) | ~33 min | ~15 min |
| Part C SimCLR (20k × 2 views × 20 epochs) | ~18 min | ~8 min |
| Parts A, D, all three linear probes | ~2 min | ~1 min |
| **total, plus data loading** | **~60–75 min** | **~30 min** |
```

The table says Part B will take **1.8× as long as Part C**. In my actual run, Part C took **30%
longer than Part B** — 28.4 minutes against 21.8. The ordering is backwards, not the magnitude.

The cause is that 747 img/s was measured by feeding `torch.randn` tensors straight to the GPU. That
measures GPU work and nothing else. By GPU work alone the estimate is right to reason as it did: Part
B encodes 1,500,000 images (100k × 15 epochs) and Part C encodes 800,000 views (20k × 2 × 20), so
Part B really is 1.875× more GPU work, which is almost exactly the 33/18 it predicted. What a
synthetic-tensor benchmark structurally cannot see is that the images have to be *augmented* first,
and SimCLR's four augmentations cost far more CPU per image than one 90° rotation.

## 3. How did you find out? What did the failure look like?

It did not announce itself — the final total, ~50 minutes, fell inside the predicted 60–75 range, so
the headline looked fine. It was the breakdown that was wrong, and I caught it in two steps.

First, I stopped trusting synthetic tensors and put a throughput probe inside the notebook that
iterates the real `DataLoader` with the real augmentations. It printed:

```
rotation pipeline     627 img/s  -> Part B about 39.9 min
simclr   pipeline     490 img/s  -> Part C about 27.2 min
so the two pretraining runs should take roughly 67 minutes in total
```

627 against 490 was the tell. Those two pipelines do near-identical GPU work per image — same
ResNet-18, same 96×96, same forward and backward — so a 22% gap cannot be GPU-side. It has to be
`ColorJitter` and `RandomResizedCrop` on Colab's 2 CPU cores.

Second, the final timings made the gap much bigger than 22%. Dividing images by seconds:

| | images encoded | seconds | per-image rate |
|---|---|---|---|
| Part B rotation | 1,500,000 | 1,310.3 | 1,145 img/s |
| Part C SimCLR | 800,000 | 1,705.7 | 469 img/s |

SimCLR cost **2.44× more per image** than rotation on identical GPU work. That single number explains
the flip exactly: Part B's 1.875× advantage in image count, divided by SimCLR's 2.44× higher cost per
image, predicts Part C taking 1.30× as long as Part B — and 28.4 / 21.8 = 1.30. The run was CPU-bound
end to end, and the T4 spent a good part of 50 minutes waiting for two CPU cores to crop and
colour-jitter images.

## 4. What did you change, and why does your version work?

I replaced the synthetic benchmark with the in-notebook `throughput()` function, which is cell 10 of
the submitted notebook. It differs in the one way that matters: it pulls batches from the actual
`DataLoader` wrapping the actual augmentation pipeline, discards the first batch so worker startup is
not counted, and then times real training steps. It cannot be fooled the way the `torch.randn`
version was, because the augmentation cost is inside what it measures rather than outside it. It runs
before the two long jobs, so the wait is a number I am told up front instead of a surprise.

I also report the projection *and* the actual in `METRICS.md` instead of quietly keeping whichever
looked better, which is what surfaces the remaining problem — because my fix is better, not correct.
The probe got Part C to within 4% (27.2 projected, 28.4 actual) but overestimated Part B by 1.83×
(39.9 projected, 21.8 actual). I think the reason is sample size rather than anything conceptual:
8 batches at batch 128 is 1,024 images for rotation, which is too few to amortise DataLoader worker
startup and cuDNN's autotuning of the first convolutions, while SimCLR's 8 batches at batch 256 × 2
views cover 4,096 images and amortise them about 4× better. I did not fix this, because a probe that
needs several thousand warm-up images stops being a cheap probe, and being told "about 40 minutes"
before a job that takes 22 is a harmless direction to be wrong in.

The broader lesson I took from it: a benchmark that does not include the whole pipeline is not a
benchmark of the pipeline, and the way to catch that is to compare two workloads whose GPU cost you
know to be the same and see whether the measurement agrees.

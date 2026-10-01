# DATA 266 — Homework 6

**Shriram Dundigalla** · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. HW6 uses four of them. SEED seeds every initialisation, shuffle and augmentation draw.
SLICE = 15 is where the 50 images per class start inside each class, and where the 20,000-image
SimCLR subset starts. CLS_A and CLS_B pick two of the three Part D query classes. HP_ID is the
hyperparameter arm, which this assignment waives because Parts A, B and C are already three
different models.

Self-supervised and contrastive representation learning on STL-10. One ResNet-18 architecture with
no pretrained weights is trained three ways and compared on the same 8,000-image test set and the
same nearest-neighbour queries. **SimCLR reaches 52.475% against the supervised baseline's 34.3%
while training 5,130 parameters instead of 11,181,642.**

## Files

| File | What it is |
|---|---|
| `hw6_ssl_contrastive.ipynb` | The submission. 36 cells, executed top to bottom on a Colab T4 with outputs intact. |
| `HW6_findings.pdf` | Findings document, with all seven figures and the Part D analysis. |
| `METRICS.md` | Required measurement tables (section 0.3). |
| `RUN_LOG.txt` | Console output from the run that produced the reported numbers (section 0.3). |
| `AI_USE.md` | AI-use appendix (section 0.5). |
| `figure_1.png` | The rotation pretext task: one image at 0°, 90°, 180°, 270°. |
| `figure_2.png` | The four SimCLR augmentations, four independent draws from one image. |
| `figure_3.png` | Test accuracy for all three models, and accuracy per epoch. |
| `figure_4.png` | Loss curves: supervised, rotation pretext, and NT-Xent. |
| `figure_5.png` | Part D, query = dog. Top-5 cosine neighbours under all three encoders. |
| `figure_6.png` | Part D, query = monkey. |
| `figure_7.png` | Part D, query = car. |
| `results.json` | Config, every per-epoch log, all accuracies and all retrieved neighbours. |

STL-10 is not in the repository. It is 2.64 GB and the notebook downloads it on the first run.

## How to run it

It was run on Google Colab, which is where the committed outputs come from:

1. Upload `hw6_ssl_contrastive.ipynb` to [Colab](https://colab.research.google.com).
2. **Runtime → Change runtime type → T4 GPU**. Cell 1 prints the device; if it says `cpu`, this
   step did not take.
3. **Runtime → Run all.** About 62 minutes on a T4: 6 minutes downloading STL-10 and 52 minutes
   training.
4. Cell 10 measures the data pipeline and prints how long Parts B and C will take, so the wait is
   a number rather than a surprise.
5. The last cell bundles the figures and `results.json` into `hw6_artifacts.zip`.

Nothing in the notebook is CUDA specific. The device is picked at runtime, so it also runs on a
local GPU, on Apple MPS, or on CPU if you are patient.

## What was built

| | |
|---|---|
| dataset | STL-10 at native 96×96, not downscaled |
| splits | 5,000 labelled train, 8,000 test, 100,000 unlabeled |
| labelled subset | 500 images, 50 per class, from index SLICE inside each class |
| backbone | `resnet18(weights=None)`, `fc` replaced by `Identity`, 11,176,512 parameters, 512-d features |
| Part A | 15 epochs, batch 64, Adam lr 1e-3, trained end to end |
| Part B | rotation on all 100,000 unlabeled images, 15 epochs, batch 128, Adam lr 3e-4 |
| Part C | SimCLR on 20,000 unlabeled images, 20 epochs, batch 256, τ = 0.2, head 512-512-128 |
| augmentations | `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter(0.4,0.4,0.4,0.1)`, `RandomGrayscale(0.2)` |
| linear probes | 20 epochs, batch 64, Adam lr 1e-3, encoder frozen |
| similarity | cosine throughout, embeddings L2-normalised so a dot product is the cosine |

The same 500 labelled images are used by Part A and by both linear probes. They are built once as a
single index list, so the three accuracies are comparable by construction rather than by assertion.

## Results

| model | test accuracy | top-5 NN precision | parameters trained |
|---|---|---|---|
| chance | 10% | 10% | — |
| A supervised, 500 labels | 34.3% | 35.45% | 11,181,642 |
| B rotation SSL + linear | 37.775% | 37.71% | 5,130 |
| C SimCLR + linear | **52.475%** | **45.84%** | 5,130 |

**Both self-supervised encoders beat training the network directly, and SimCLR beats it by 18.175
points.** Rotation gains 3.475 points over supervised, which is real but modest. SimCLR gains
18.175, and it does so while the backbone is frozen — the only thing being fitted to labels is a
5,130-parameter linear layer. 100,000 unlabeled images turned out to be worth far more than 500
labelled ones.

The pretext tasks both learned something, which is worth confirming before trusting the probes.
Rotation went from 47.338% to 63.566% on its 4-way task against 25% chance. SimCLR drove NT-Xent
from 4.1853 to 2.2867, where ln(2B−1) = 6.2364 is the value an encoder that learned nothing would
sit at.

**The supervised baseline overfits, and its headline number is worse than its own peak.** Part A's
test accuracy peaked at 38.788% partway through and finished at 34.3%, while its training accuracy
climbed to 71.785%. 34.3% is reported because choosing the best epoch would be selecting a model
with the test set. Neither probe has this problem: a linear layer on frozen features has almost no
room to memorise, and Part B finished at 37.775% against a best of 38.025% while Part C finished at
its own best.

### What the nearest neighbours revealed

Part D uses three query images, the same ones for every encoder, taken from classes CLS_A = 5 (dog),
CLS_B = 7 (monkey) and (CLS_A + CLS_B) mod 10 = 2 (car).

| encoder | same-class neighbours (of 15) | mean top-5 cosine | spread |
|---|---|---|---|
| Supervised (A) | 5 | 0.9626 | 0.0299 |
| Rotation SSL (B) | 5 | 0.9922 | 0.0089 |
| SimCLR (C) | **11** | 0.8999 | **0.0682** |

The retrieval counts separate SimCLR from the other two far more sharply than the linear probe does,
and the cosine statistics explain why. **Rotation packs every image into a cone 0.0089 wide**: it
calls nearly everything 99% similar to everything else, so cosine distance cannot discriminate and
the neighbours it returns look close to arbitrary. SimCLR's spread is 7.7× wider, which is the
direct consequence of a loss whose entire job is pushing negatives apart. That is the real
difference between the two objectives, and the linear probe hides it because a linear layer can
rescale a cramped space and still separate classes reasonably well.

The dog query makes it concrete. SimCLR returns three dogs, and its top match and its fourth are
both unmistakably huskies like the query — same erect ears, same muzzle, same coat pattern — so it is
matching breed-level appearance without ever having seen a label. Rotation returns a dog, two horses
and two monkeys, all shot side-on against plain outdoor backgrounds, which is the kind of global
layout cue a network trained to spot which way is up would learn to encode.

**The failure mode they share is confusing animals with animals.** Every encoder's misses on the dog
and monkey queries are other mammals, and the car query is the easiest for all three (3, 3 and 4 of
5), because a car's shape and background are unlike any of the nine other classes. None of the three
encoders has learned fine-grained distinctions among furry four-legged things from 500 labels or
from 20,000 unlabeled images.

### What would improve each one

| model | the binding constraint | what would help |
|---|---|---|
| A supervised | 500 labels, memorised by epoch 15 | stronger augmentation and early stopping on a validation split carved out of the 500, not the test set |
| B rotation | the pretext task is too easy to need good features | predict rotation on harder crops, or use a task that cannot be solved from edge orientation alone |
| C SimCLR | 20,000 images, 20 epochs, 510 negatives | more unlabeled data, longer training, and a larger batch; SimCLR is the method most starved by this budget |

Part C is the one with the most headroom. It used a fifth of the unlabeled split for 20 epochs, which
is tiny by the standard of published SimCLR runs, and it still won by 18 points. The others are
limited by their objective rather than by their budget.

## Reproducibility

Executed once end to end on a Colab T4, 0 errors, all 28 code cells in order. SEED = 9015 seeds
Python, NumPy and Torch including the CUDA generators, so initialisation, shuffling and augmentation
are all seeded.

Being straight about the limit: the run was not repeated, because the two pretraining runs cost
about 50 minutes of T4 time, and cuDNN is left in its default non-deterministic mode with 2
DataLoader workers, so a rerun would not reproduce these numbers to the last decimal the way the
HW5 notebook did. The effects being reported are 3.5 to 18.2 accuracy points, which is far larger
than that kind of variation, and the nearest-neighbour precision reproduces the same ordering
through an entirely separate measurement that never touches the linear classifiers.

What is checked rather than assumed, all asserted inside the notebook: the labelled subset is
exactly 500 images and 50 per class; both encoders have zero trainable parameters after freezing;
both encoders' `conv1` weights are bit-identical before and after their probe, so nothing leaked
into the encoder during linear evaluation; and the three Part D queries are three different classes.

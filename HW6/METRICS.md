# Metrics — HW6

Shriram Dundigalla · SJSU ID 019099015 · SID4 = 9015, SEED = 9015, SLICE = 15, CLS_A = 5, CLS_B = 7

Every number here comes from the single Colab T4 run committed in `hw6_ssl_contrastive.ipynb`, and
is reproduced in `results.json` at full precision.

## Dataset

| | value |
|---|---|
| dataset | STL-10, native 96×96 RGB |
| labelled train split | 5,000 |
| test split | 8,000 |
| unlabeled split | 100,000 |
| labelled subset used | 500 = exactly 10%, 50 per class |
| subset selection | indices `[SLICE : SLICE+50]` inside each class's own index list |
| class balance of the subset | 50, 50, 50, 50, 50, 50, 50, 50, 50, 50 |
| channel mean, measured | 0.4340, 0.4331, 0.4003 |
| channel std, measured | 0.2562, 0.2518, 0.2646 |

The channel statistics were measured on the subset rather than copied from a CIFAR tutorial, which
matters a little: STL-10's values differ from CIFAR-10's in the third decimal and the blue channel
mean is noticeably lower (0.4003 against CIFAR's 0.4465).

## Backbone, shared by all three parts

| | value |
|---|---|
| architecture | `torchvision.models.resnet18(weights=None)` |
| pretrained weights | none |
| classifier head | `fc` replaced by `Identity` |
| backbone parameters | 11,176,512 |
| feature dimension | 512 |
| input / feature map | 96×96 → 512-d after global pooling |

## Training configuration

| | Part A supervised | Part B rotation | Part C SimCLR | linear probes |
|---|---|---|---|---|
| data | 500 labelled | 100,000 unlabeled | 20,000 unlabeled | 500 labelled |
| epochs | 15 | 15 | 20 | 20 |
| batch size | 64 | 128 | 256 | 64 |
| optimiser | Adam | Adam | Adam | Adam |
| learning rate | 1e-3 | 3e-4 | 3e-4 | 1e-3 |
| weight decay | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| loss | cross entropy, 10-way | cross entropy, 4-way | NT-Xent, τ = 0.2 | cross entropy, 10-way |
| encoder updated | yes | yes | yes | **no** |
| parameters trained | 11,181,642 | 11,178,564 | 11,504,832 | 5,130 |

## Headline results

| model | test accuracy | top-5 NN precision | parameters trained |
|---|---|---|---|
| chance | 10% | 10% | — |
| A supervised, 500 labels | 34.3% | 35.45% | 11,181,642 |
| B rotation SSL + linear | 37.775% | 37.71% | 5,130 |
| C SimCLR + linear | **52.475%** | **45.84%** | 5,130 |

| | value |
|---|---|
| SimCLR over supervised | **+18.175 points** |
| rotation over supervised | +3.475 points |
| SimCLR over rotation | +14.7 points |
| SimCLR as a multiple of chance | 5.2× |
| labels used by every row | the same 500 |

Top-5 nearest-neighbour precision is the fraction of each test image's five nearest neighbours, by
cosine similarity over all 8,000 test embeddings, that share its class. It is measured on the
embeddings alone and never touches a linear classifier, so it is an independent check on the
ordering rather than a restatement of it. It agrees.

## Did the pretext tasks actually learn anything

Worth confirming before trusting any probe built on top of them.

| | start | end | the number that means "nothing learned" |
|---|---|---|---|
| Part B rotation, 4-way accuracy | 47.338% | **63.566%** | 25% (chance) |
| Part C NT-Xent loss | 4.1853 | **2.2867** | 6.2364 = ln(2B−1), B = 256 |

Both moved decisively. Rotation got to 63.566% on a task where guessing scores 25%, and SimCLR cut
its loss to 37% of the no-learning value with 510 negatives per anchor.

The loss function itself was checked against two cases with known answers before training, at
B = 64 where ln(2B−1) = 4.8442. Two identical views scored 0.6586 and two independent random
tensors scored 4.8504, within 0.0062 of the theoretical value. Identical views do not score 0,
and should not: the 126 random negatives still contribute to the denominator, which puts the
floor near 0.6 rather than at zero.

## Overfitting, which only affects Part A

| | final train acc | final test acc | best test acc | train − test gap |
|---|---|---|---|---|
| A supervised | 71.785% | 34.3% | 38.788% | **37.485** |
| B rotation probe | 40.505% | 37.775% | 38.025% | 2.73 |
| C SimCLR probe | 64.228% | 52.475% | 52.475% | 11.753 |

Part A memorises: it more than doubles its training accuracy while its test accuracy peaks at
38.788% and then **falls** to 34.3%. 34.3% is the reported figure because selecting the best epoch
would be choosing a model using the test set, and there is no validation split — all 500 labelled
images are in training, by the assignment's design.

The rotation probe has a 2.73-point gap, which is what a 5,130-parameter linear layer on frozen
features looks like. The SimCLR probe's gap is larger at 11.753 because its features are good enough
that a linear layer can fit the 500 training images much further before running out of capacity.

## Part D — nearest neighbour retrieval

Three query images, identical across all three encoders, selected through the step 0 parameters:

| query | test index | class | from |
|---|---|---|---|
| 1 | 138 | dog | CLS_A = 5 |
| 2 | 152 | monkey | CLS_B = 7 |
| 3 | 187 | car | (CLS_A + CLS_B) mod 10 = 2 |

Same-class neighbours out of the top 5:

| encoder | dog | monkey | car | total of 15 |
|---|---|---|---|---|
| Supervised (A) | 1 | 1 | 3 | 5 |
| Rotation SSL (B) | 1 | 1 | 3 | 5 |
| SimCLR (C) | 3 | 4 | 4 | **11** |

The retrieved classes in order:

| encoder | query | top-5 classes retrieved |
|---|---|---|
| Supervised | dog | monkey, **dog**, cat, monkey, cat |
| Supervised | monkey | deer, cat, **monkey**, cat, bird |
| Supervised | car | **car**, truck, **car**, **car**, monkey |
| Rotation | dog | **dog**, horse, monkey, horse, monkey |
| Rotation | monkey | **monkey**, dog, cat, dog, horse |
| Rotation | car | truck, truck, **car**, **car**, **car** |
| SimCLR | dog | **dog**, **dog**, monkey, **dog**, monkey |
| SimCLR | monkey | bird, **monkey**, **monkey**, **monkey**, **monkey** |
| SimCLR | car | **car**, **car**, **car**, airplane, **car** |

### The cosine geometry, which is the real finding

| encoder | mean top-5 cosine | min | spread across the 15 |
|---|---|---|---|
| Supervised (A) | 0.9626 | 0.9458 | 0.0299 |
| Rotation SSL (B) | 0.9922 | 0.9871 | **0.0089** |
| SimCLR (C) | 0.8999 | 0.8662 | **0.0682** |

The notebook prints each retrieved similarity but not this summary; the three rows are computed from
the 15 stored cosine values per encoder in `results.json`, which are the same numbers printed above
each neighbour in Figures 5 to 7.

**Rotation's embeddings occupy a cone 0.0089 wide.** It assigns nearly every pair of images a cosine
above 0.987, so cosine distance has almost nothing to work with and the neighbours it returns are
close to arbitrary — which is exactly what the 5-of-15 retrieval score shows, despite a healthy
63.566% pretext accuracy. SimCLR's spread is 7.7× wider, which is not incidental: NT-Xent's entire
job is pushing negatives apart, so a well-spread embedding space is the thing it directly optimises.

This is the clearest result in the assignment and it is invisible in the accuracy table. The linear
probe partly hides it, because a linear layer can rescale a cramped space and still separate classes;
retrieval cannot, because it has no trained parameters to do the rescaling.

## Timings

| stage | seconds | minutes |
|---|---|---|
| Part A supervised | 80.4 | 1.3 |
| Part B rotation pretraining | 1,310.3 | 21.8 |
| Part B linear probe | 13.3 | 0.2 |
| Part C SimCLR pretraining | 1,705.7 | 28.4 |
| Part C linear probe | 13.4 | 0.2 |
| **total training** | **3,123.1** | **52.1** |
| STL-10 download | 361 | 6.0 |

### Projected against actual

Cell 10 measures the real data pipeline and projects the two long runs before they start. Both
numbers are kept here rather than only the one that looks better:

| | projected | actual | error |
|---|---|---|---|
| Part B rotation | 39.9 min | 21.8 min | **1.83× over** |
| Part C SimCLR | 27.2 min | 28.4 min | 4% under |
| both pretraining runs | 67.1 min | 50.3 min | 1.33× over |

The probe reads Part C almost exactly and Part B badly. The likely reason is warm-up amortisation
rather than anything conceptual: 8 batches at batch 128 is 1,024 images for rotation, too few to
absorb DataLoader worker startup and cuDNN autotuning, while SimCLR's 8 batches at batch 256 × 2
views cover 4,096 images.

### The run was CPU-bound, not GPU-bound

| | images encoded | seconds | per-image rate |
|---|---|---|---|
| Part B rotation | 1,500,000 | 1,310.3 | 1,145 img/s |
| Part C SimCLR | 800,000 | 1,705.7 | 469 img/s |

Both do near-identical GPU work per image — same ResNet-18, same 96×96, same forward and backward —
yet SimCLR costs **2.44× more per image**. That difference is entirely `ColorJitter` and
`RandomResizedCrop` on Colab's 2 CPU cores, and it is what makes Part C the longer job despite Part B
encoding 1.875× more images. 1.875 / 2.44 predicts Part C taking 1.30× as long as Part B; measured,
28.4 / 21.8 = 1.30.

The two linear probes take 13 seconds each because the frozen encoder's test features are computed
once and reused across all 20 epochs. They are identical by construction: the encoder does not
change and the evaluation transform contains no randomness.

## Correctness checks

| check | result |
|---|---|
| labelled subset is exactly 500 images | pass, asserted |
| labelled subset is 50 per class | pass, asserted |
| the same 500 images used by Part A and both probes | pass, one index list built once |
| rotation encoder trainable parameters after freezing | 0, asserted |
| SimCLR encoder trainable parameters after freezing | 0, asserted |
| rotation encoder `conv1` unchanged by probing | pass, bit-identical |
| SimCLR encoder `conv1` unchanged by probing | pass, bit-identical |
| embeddings are unit norm | pass, mean row norm 1.0000 |
| three Part D queries are three distinct classes | pass, asserted |
| same query indices used for all three encoders | pass, one list reused |
| NT-Xent on random views matches ln(2B−1) | pass, 4.8504 against 4.8442 for B = 64 |
| NT-Xent on identical views is near its floor | pass, 0.6586 |

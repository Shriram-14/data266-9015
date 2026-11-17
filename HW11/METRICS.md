# HW11 - measured results

Every number below is read out of `results.json`, which the notebook wrote during the run.
Nothing here is typed by hand.

Run on one Tesla T4, 2026-11-17T02:07:08+00:00, torch 2.14.1+cu130, transformers 5.22.1, python 3.13.16.
Model `openai/clip-vit-base-patch32`, 151.3M parameters, 512-dimensional shared space, learned logit scale 100.0.

## 1. Data and preprocessing

| quantity | value |
|---|---|
| corpus | CIFAR-10 test split |
| images | 10,000 across 10 classes |
| images per class | 1000 (the brief requires at least 100) |
| native resolution | 32x32 |
| resolution CLIP expects | 224x224 (7x upsampling) |
| CLIP's channel means | [0.4815, 0.4578, 0.4082] |
| CLIP's channel stds | [0.2686, 0.2613, 0.2758] |

Those normalisation constants are CLIP's own, not ImageNet's, which is the easy thing to
assume. They come from the processor rather than from anything I wrote down.

## 2. Embedding, and the check that the cosine is the right quantity

| quantity | value |
|---|---|
| embedding dimension | 512 |
| embedding time | 46s for 10,000 images (218 img/s) |
| raw embedding norms | mean 11.401, sd 0.439, range 9.525 to 13.490 |
| my normalised cosine x 100 vs CLIP's `logits_per_image` | max difference 3.8e-06 |
| same winning class | True |

The raw norms are neither 1 nor constant, which is the entire reason the normalisation step
exists. The equivalence check matters because it means the similarity reported throughout
this notebook is the same quantity CLIP uses internally, not an approximation of it.

### What skipping normalisation costs

| quantity | value |
|---|---|
| accuracy with cosine (normalised) | 88.80% |
| accuracy with the raw dot product | 79.98% |
| difference | +8.82 points |
| predictions that change | 12.6% |
| longest text embedding | `dog` |

| class | text embedding norm |
|---|---|
| airplane | 9.764 |
| automobile | 10.455 |
| bird | 10.309 |
| cat | 10.476 |
| deer | 9.524 |
| dog | 10.702 |
| frog | 9.682 |
| horse | 10.325 |
| ship | 10.479 |
| truck | 10.010 |

The norms span 9.52 to 10.70, a 12% range. An
unnormalised dot product is therefore partly ranking by which class name happens to have the
longest embedding, and `dog` wins that contest. This is not noise:
it is a specific, directional bias, and normalising removes it by construction.

## 3. Part 1 - one caption against every image

Caption: `a photo of a dog`, whose own class is `dog`.

| quantity | value |
|---|---|
| similarity range over all 10,000 images | 0.1366 to 0.2981 |
| mean, sd | 0.2200, 0.0243 |
| mean for dog images | 0.2602 |
| mean for everything else | 0.2156 |
| separation | 0.0446 |

| class | mean similarity | sd | max |
|---|---|---|---|
| dog  **<- the caption's class** | 0.2602 | 0.0121 | 0.2981 |
| cat | 0.2395 | 0.0138 | 0.2787 |
| deer | 0.2334 | 0.0138 | 0.2940 |
| frog | 0.2291 | 0.0130 | 0.2716 |
| bird | 0.2258 | 0.0131 | 0.2751 |
| horse | 0.2197 | 0.0140 | 0.2780 |
| airplane | 0.2033 | 0.0138 | 0.2552 |
| automobile | 0.2000 | 0.0115 | 0.2493 |
| truck | 0.1955 | 0.0108 | 0.2349 |
| ship | 0.1941 | 0.0130 | 0.2439 |

The top 6 classes by mean similarity are all animals. The caption names
one specific animal, but the ordering below it tracks semantic distance rather than collapsing
into a yes-or-no answer, and the least similar images are vehicles rather than other animals.

### Ranking works; thresholding barely does

| caption | separation | P@10 | P@50 | P@100 | rank of first wrong | best single threshold | always-say-no |
|---|---|---|---|---|---|---|---|
| `a photo of a dog` | 0.0446 | 0.90 | 0.90 | 0.91 | 2 | 95.2% | 90.0% |
| `a photo of a ship` | 0.0516 | 1.00 | 1.00 | 1.00 | 182 | 97.4% | 90.0% |
| `a photo of a frog` | 0.0583 | 1.00 | 1.00 | 1.00 | 226 | 95.5% | 90.0% |
| `a photo of an automobile` | 0.0453 | 1.00 | 1.00 | 0.98 | 66 | 96.7% | 90.0% |
| `a photo of a deer` | 0.0646 | 1.00 | 0.96 | 0.96 | 19 | 96.2% | 90.0% |

For the defined caption, precision@100 is 0.91: of the 100 images CLIP ranks most similar,
91 really are dogs. The best possible single similarity threshold reaches 95.2%, against
90.0% for a rule that answers 'no' to every image. The same numbers support a strong claim
about ordering and a weak one about measurement.

That threshold figure is also optimistic: it is the best cut-off chosen after seeing the
labels, so it is an upper bound on what thresholding could do rather than an honest estimate.

### Why 0.26 is a high score: the modality gap

| pair | mean cosine |
|---|---|
| image vs image, random pairs | +0.7581 |
| image vs image, same class | +0.8323 |
| caption vs caption | +0.8522 |
| image vs caption, all pairs | +0.2112 |
| image vs caption, correct pair | +0.2601 |
| the two modality centroids | +0.2607 |

Two unrelated images agree more with each other (0.76) than an image
agrees with its own correct caption (0.26). Images and captions sit in
separate cones of the shared space, and the contrastive objective never required otherwise - it
only required the correct pair to outscore the wrong ones. So the absolute similarity carries
almost no information and the ranking carries all of it.

## 4. Part 2 - zero-shot classification

| quantity | value |
|---|---|
| prompt | `a photo of a {}` |
| **overall accuracy** | **88.80%** (8,880/10,000) |
| chance | 10% |
| classification time | 4 ms for 10,000 images |

Nothing was trained. The cost after embedding is ten text encodings and one matrix product.

### Per-class accuracy

| class | accuracy | precision | n | most often mistaken for |
|---|---|---|---|---|
| airplane | 90.1% | 95.0% | 1000 | bird (51) |
| automobile | 97.6% | 87.8% | 1000 | truck (18) |
| bird | 88.8% | 81.2% | 1000 | horse (36) |
| cat | 86.0% | 81.9% | 1000 | dog (79) |
| deer | 76.5% | 93.4% | 1000 | horse (154) |
| dog | 88.4% | 85.0% | 1000 | cat (69) |
| frog | 77.4% | 97.1% | 1000 | cat (79) |
| horse | 97.6% | 81.3% | 1000 | dog (8) |
| ship | 95.5% | 94.5% | 1000 | airplane (25) |
| truck | 90.1% | 96.9% | 1000 | automobile (89) |

Best `automobile` at 97.6%, worst `deer` at 76.5%, a spread of
21.1 points. The single headline number of 88.80% hides most of that.

### Confusion matrix

Rows are true classes, columns predicted.

| true \ predicted | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| **airplane** | **901** | 12 | 51 |  |  | 2 | 1 | 1 | 25 | 7 |
| **automobile** | 3 | **976** |  |  |  | 1 |  |  | 2 | 18 |
| **bird** | 9 | 4 | **888** | 21 | 23 | 12 | 6 | 36 | 1 |  |
| **cat** | 3 | 7 | 20 | **860** | 8 | 79 | 8 | 11 | 4 |  |
| **deer** | 3 | 1 | 31 | 17 | **765** | 20 | 6 | 154 | 3 |  |
| **dog** |  | 1 | 21 | 69 | 7 | **884** | 2 | 13 | 3 |  |
| **frog** | 1 | 8 | 75 | 79 | 13 | 32 | **774** | 9 | 9 |  |
| **horse** | 3 | 1 | 5 | 4 | 3 | 8 |  | **976** |  |  |
| **ship** | 25 | 12 | 2 |  |  | 2 |  |  | **955** | 4 |
| **truck** |  | 89 |  |  |  |  |  | 1 | 9 | **901** |

| true | predicted | images |
|---|---|---|
| deer | horse | 154 |
| truck | automobile | 89 |
| frog | cat | 79 |
| cat | dog | 79 |
| frog | bird | 75 |
| dog | cat | 69 |
| airplane | bird | 51 |
| bird | horse | 36 |
| frog | dog | 32 |
| deer | bird | 31 |

The errors are not scattered. They concentrate in a few semantically adjacent pairs, and the
largest is asymmetric: deer are taken for horses far more often than horses are taken for
anything. Both are brown quadrupeds in grass at 32 pixels, and `horse` is the label that wins.

## 5. Prompt sensitivity

Nothing changes but the sentence the class name is dropped into.

| template | accuracy |
|---|---|
| `itap of a {}` | 89.73% |
| `a pixelated photo of a {}` | 89.61% |
| `a low-resolution photo of a {}` | 89.07% |
| `an image of a {}` | 89.06% |
| `a photo of the {}` | 88.86% |
| `a photo of a {}` | 88.80% |
| `a blurry photo of a {}` | 87.85% |
| `{}` | 87.39% |
| `a close-up photo of a {}` | 86.92% |
| *ensemble of all 9* | 89.71% |

Spread from worst to best wording: 2.81 points, for work that costs
nothing. Bare class names score 87.39% and the best sentence `itap of a {}` reaches 89.73%.

Two results here are the opposite of what I predicted, and both are recorded in `AI_USE.md`
as predictions that failed:

- Describing the images as blurry scores 87.85%, *below* the plain 88.80%, even though 32x32 CIFAR images genuinely are blurry.
- Averaging all 9 templates gives 89.71%, which does not beat the single best template at 89.73%.

The reading I take from both: a prompt has to resemble the captions CLIP was trained on, which
are web alt-text, rather than accurately describe the data in front of you. And ensembling
helps when the templates contribute independent information, which nine near-synonyms do not.

## 6. Where it fails

| quantity | value |
|---|---|
| errors | 1,120 of 10,000 |
| mean confidence when right | 86.6% |
| mean confidence when wrong | 53.4% |
| errors it was over 90% sure about | 66 |

Confidence separates right from wrong on average, so the softmax carries signal, but the gap
is much smaller than the accuracy difference would suggest and it is not calibrated.

### Resolution

| effective input | accuracy |
|---|---|
| 32x32 | 88.85% |
| 16x16 | 66.20% |
| 8x8 | 31.45% |

Halving the side length from 32 to 16 costs 22.6 points, so fine
detail is plainly what the model is relying on, and CIFAR-10 already sits on the steep part of
that curve. This is the honest explanation for stopping in the high eighties rather than
anything about the classes.

The ladder only degrades, never improves, so it establishes that detail matters without
proving that more pixels would help - CIFAR-10 has no higher-resolution version to test against.


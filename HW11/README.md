# DATA 266 — Homework 11

CLIP. Part 1 scores a single caption against ten thousand images and ranks them. Part 2 turns the
ten CIFAR-10 class names into captions and classifies every image without training anything,
then reports per-class accuracy and a confusion matrix. The committed run reaches 88.80% on all
10,000 test images with no training at all, and the measurements that explain that number are in
`METRICS.md`.

Shriram Dundigalla · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. SEED drives every random source, which here means only the sampling used for the
modality-gap measurement — nothing else in the notebook is stochastic, since CLIP is frozen and
no training happens. CLS_A = 5 is `dog`, which is the class the part 1 caption names. SLICE and
HP_ID have nothing to attach to: the brief fixes the corpus as at least 100 images per class and
there is no hyperparameter to select without training.

## Files

| file | what it is |
|---|---|
| `hw11_clip.ipynb` | the submission, committed with every output intact |
| `METRICS.md` | every measured number, generated from `results.json` rather than typed |
| `RUN_LOG.txt` | the console output of the committed run, cell by cell |
| `AI_USE.md` | the assistant-use appendix required by section 0.5 |
| `results.json` | machine-readable results the second-to-last notebook cell wrote |
| `METRICS_fragment.md` | the summary table the notebook emitted, kept as written |
| `figure_1.png` … `figure_8.png` | the figures, also embedded inline in the notebook |
| `README.md` | this file |

## How to run it on Colab

`Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. Nothing else. There is no API
key, no Drive mount, no manual upload, and no cell that waits on input. The whole notebook is a
few minutes, and the only slow parts are downloading CIFAR-10 and the single embedding pass over
ten thousand images. On the T4 the committed run embedded all 10,000 in 46 seconds.

It runs on CPU too, correctly, but the embedding pass goes from under a minute to roughly fifteen,
so the notebook detects the absence of a GPU and says so rather than letting you find out.

The last cell writes `hw11_submission_9015.zip` into `/content/hw11_out` and asks the browser to
download it. The one thing it cannot fetch is the executed notebook itself: use
`File > Download > Download .ipynb` so the outputs come with it.

To check the plumbing without spending the time, set `SMOKE = True` in the config cell. That drops
to 100 images per class, which still satisfies the brief's floor, and finishes in about fifteen
seconds.

## What the brief asks for, and where it needed a decision

The eight required steps map onto the notebook directly: load CLIP (section 1), define the caption
(section 4), preprocess multiple images (sections 2 and 3), extract and normalise embeddings
(section 3), compute similarity scores (section 4), visualise the images alongside their scores
(figure 3), document the findings (section 6), and zero-shot classification on CIFAR-10 with
per-class accuracy and a confusion matrix (section 5, figures 5 and 6).

Three places needed a decision.

**Which images, and how many.** The brief says at least 100 of each class. The CIFAR-10 test split
has exactly 1000 of each, so I use all 10,000 and assert the floor rather than assuming it. Using
the whole split also means part 1 and part 2 share one embedding pass, which is the only expensive
step in the notebook — the classification itself is a single matrix product and takes milliseconds.

**One caption or several.** The brief says "the caption", singular, so `a photo of a dog` is the
one the notebook defines and builds figures around. But a single caption cannot distinguish a real
result from a lucky one, so section 4 repeats the whole ranking measurement for four more captions
naming different classes. The headline figures are all for the defined caption; the table is there
so the claim is not resting on one draw.

**What "similarity score" should mean.** CLIP does not expose cosine similarity directly. Its
`logits_per_image` is the cosine multiplied by a learned temperature of 100, which is what the
course demo uses and what makes the softmax look confident. I report raw cosine, because that is
what "similarity between a caption and an image" means and because the temperature is a display
choice rather than part of the comparison. To show the two are the same quantity, section 3 builds
the cosine by hand from normalised embeddings, multiplies by 100, and asserts it matches CLIP's own
`logits_per_image`. It does, to 3.8e-06, which is float32 noise.

## The three results I did not expect

**A correct caption-image match scores about 0.26, not 0.9.** This is the one that changed how I
read everything else. Treated as a percentage, 0.26 looks like failure. It is not: two *unrelated*
images score about 0.76 against each other, and two images of the same class about 0.83, so
nothing an image is compared against in text ever reaches the range that images reach among
themselves. Images and captions sit in separate cones of the shared space — the two modality
centroids are themselves only 0.26 apart — because the contrastive objective never required them
to coincide, only required the correct pair to outscore the incorrect ones. The practical
consequence runs through all of part 1: the ranking is excellent, with precision@100 above 0.9,
while the best possible single similarity threshold is barely better than answering "no" to
everything. Same numbers, opposite conclusions, depending on whether you use them as an ordering
or as a measurement.

**Skipping normalisation costs 8.8 accuracy points, in a traceable way.** I expected normalising to
be a formality that scaled everything equally. It is not, because the text embeddings do not all
have the same length — they span roughly 9.5 to 10.7 — so an unnormalised dot product partly ranks
by "whose class name happens to have the longest embedding". The notebook prints the norms next to
the prediction counts and the mechanism is visible: `dog` has the longest text embedding and the
unnormalised version over-predicts it badly. One prediction in eight changes.

**Describing the images accurately made things worse.** CIFAR-10 images really are blurry and
low-resolution, so I predicted that saying so in the prompt would help. `a blurry photo of a {}`
scored *below* the plain `a photo of a {}`. Averaging all nine prompt templates also failed to beat
the best single one, which is the opposite of what prompt ensembling is supposed to do. My reading
is that a prompt has to resemble the captions CLIP was trained on — web alt-text — rather than
accurately describe the data in front of you, and that ensembling helps when templates contribute
independent information, which nine near-synonyms do not.

## Verification before the first Colab run

Every code cell was executed locally in one namespace, in order, at `SMOKE = True`: 26 cells, 0
failures, about 15 seconds. The harness finds cells by their leading comment and asserts the match
is unique, rather than by index, because an index-based harness silently tests the wrong cell the
moment the notebook is reordered. It then checks that all eight figures, `results.json` with all
nineteen named sections, and the archive were actually written.

The notebook also carries its own checks, so a bad run is loud rather than plausible:

- the hand-built normalised cosine must reproduce CLIP's `logits_per_image`, asserted to 1e-02
- every image embedding must have unit norm after normalising
- the smallest class must have at least the 100 images the brief requires
- the confusion matrix must account for every image, with row sums equal to the class counts
- the final cell asserts no expected file is missing before it zips anything

Three bugs this caught that reading the code would not have. `get_image_features` returns a
`BaseModelOutputWithPooling` on transformers 5 rather than a tensor, so the embedding has to be
taken from `.pooler_output` — this is the same class of version drift that broke HW10 on Colab, and
this time it was caught locally. `boxplot(labels=...)` was removed in matplotlib 3.11, and because
the replacement keyword has itself been renamed twice, the figure now avoids the argument entirely
rather than betting on whichever version Colab ships. And reading `model.logit_scale` as a float
warned about converting a tensor that still requires grad, which needed a `detach()`.

# DATA 266 — Homework 7

**Shriram Dundigalla** · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5, CLS_B
= 7. SEED seeds Python, NumPy, Torch and the shuffle generator. SLICE = 15 is the offset into each
class's own index list that selects the displayed samples. CLS_A = 5 is Sandal and CLS_B = 7 is
Sneaker, used as the interpolation endpoints and the per-class error pair. Both are footwear, so
they share a rough silhouette, which makes the interpolation between them a real test rather than a
trivial one. HP_ID is waived, as the assignment allows, because two different models are already
being built.

Two parts. Part 1 answers the three written questions on GANs: the architecture and the minimax
objective, mode collapse with three mitigations, and three variants. Part 2 trains a fully
connected autoencoder and a variational autoencoder on FashionMNIST under an identical budget.
**The FC-AE reconstructs better and cannot generate at all; the VAE does the reverse, using 7 of
its 32 latent dimensions.**

## Files

| File | What it is |
|---|---|
| `hw7_autoencoders.ipynb` | The submission. 29 cells, 24 code, executed top to bottom on an M4 with outputs intact. Part 1's answers are the markdown cells at the top. |
| `HW7_findings.pdf` | Findings document, with all seven figures and the full analysis. |
| `METRICS.md` | Required measurement tables (section 0.3). |
| `RUN_LOG.txt` | Console output from the run that produced the reported numbers (section 0.3). |
| `AI_USE.md` | AI-use appendix (section 0.5). |
| `figure_1.png` | Two test images per class from index SLICE, with CLS_A and CLS_B outlined. |
| `figure_2.png` | Test reconstruction per epoch, training losses, and the VAE's KL term. |
| `figure_3.png` | Reconstructions of the same eight test images by both models. |
| `figure_4.png` | The same 32 draws of `z ~ N(0, I)` decoded by each model. |
| `figure_5.png` | Latent interpolation, Sandal → Sneaker, both models. |
| `figure_6.png` | t-SNE of 3,000 test codes from each model, coloured by class. |
| `figure_7.png` | The latent-2 pair: each decoder's whole output manifold, and where the test codes sit. |
| `results.json` | Config, every per-epoch log, and every number quoted anywhere, at full precision. |

FashionMNIST is not in the repository. The notebook downloads it to `./data` on first run, about
30 MB.

## How to run it

```
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision scikit-learn scipy matplotlib
jupyter notebook hw7_autoencoders.ipynb        # then Run All
```

Under 6 minutes end to end on an M4: 322 seconds training the four models, the rest the reference
classifier, t-SNE and the figures. Nothing is MPS specific: cell 1 picks MPS, CUDA or CPU at
runtime.

## What was built

| | |
|---|---|
| dataset | FashionMNIST, 60,000 train / 10,000 test, 28×28 greyscale |
| preprocessing | pixels scaled to [0, 1], not normalised, so pixel-wise BCE is valid |
| encoder | 784 → 512 → 256 → L, ReLU |
| decoder | L → 256 → 512 → 784, ReLU, sigmoid output |
| latents | L = 32 for the headline pair, L = 2 for the manifold figure |
| FC-AE loss | BCE summed over pixels |
| VAE loss | the same BCE, plus the analytic KL to `N(0, I)` |
| VAE sampling | reparameterisation, `μ + σ ⊙ ε`; reported reconstructions use μ |
| budget | 30 epochs, batch 256, Adam lr 1e-3, identical for all four models |
| evaluation extras | a reference classifier at 87.01% test accuracy, used only to score samples |

The two models share their encoder and decoder widths, optimiser, batch size, epoch budget and data
order. The VAE differs in exactly three ways, a second output head, the sampling step and the KL
term, so every measured difference is attributable. The entire capacity gap is the log-variance
head, 8,224 parameters or 0.76%, asserted in the notebook rather than claimed.

## Results

| | FC-AE | VAE | winner |
|---|---|---|---|
| test BCE per image | **211.133** | 223.339 | FC-AE by 12.206 |
| test MSE per pixel | **0.008644** | 0.014145 | FC-AE, the VAE is 64% higher |
| prior-sample confidence | 0.443 | **0.728** | VAE by 0.284 |
| prior-sample coverage, bits of 3.322 | 2.788 | **3.256** | VAE |
| latent probe accuracy | **82.39%** | 79.72% | FC-AE by 2.67 points |
| mean code L2 norm | 13.396 | 2.524 | prior would give 5.657 |

**Neither model wins, and the tradeoff is the result.** The KL term causes both halves of it: it is
what costs 12.206 BCE per image, and it is what makes the latent space resemble the distribution
you want to sample from. You cannot have both from one objective.

### The generation gap is measured, not asserted

1,000 draws of the same `z ~ N(0, I)` go through both decoders and are scored by a reference
classifier that never saw either autoencoder's output.

| | confidence | coverage, bits | sharpness |
|---|---|---|---|
| real test images | 0.867 | 3.314 | 0.0788 |
| VAE reconstructions | 0.854 | 3.302 | 0.0527 |
| VAE prior samples | 0.728 | 3.256 | 0.0476 |
| FC-AE prior samples | 0.443 | 2.788 | 0.0452 |

The real-data and reconstruction rows are there as reference, and they order correctly, which is
what makes the bottom row believable. Two separate FC-AE failures show up: confidence 0.443 says
its samples do not look like any particular garment, and coverage 2.788 bits against the VAE's
3.256 says they are not varied either. **That second number is the autoencoder analogue of the mode
collapse described in Part 1, reached with no adversarial training at all.**

`figure_4.png` is the same finding by eye. The FC-AE panel is dark, murky, near-identical smears of
overlapping outlines, the VAE panel has recognisable sneakers, boots, pullovers and trousers.

### Why the FC-AE cannot be sampled from

Its codes are simply not where the prior looks. Mean code norm 13.396 against the 5.657 a
32-dimensional prior draw gives, a factor of 2.4, with per-dimension standard deviations from 1.351
to 2.915 instead of 1. Nothing in its objective ever asked the codes to be centred or unit-scaled,
so they are not, and sampling `N(0, I)` queries a shell the decoder was never trained on. The VAE's
KL term is exactly the term that asks.

### The VAE is using 7 of its 32 dimensions

Per-dimension KL falls off a cliff: 2.610, 2.551, 2.049, 1.932, 1.429, 1.049, 0.959, then 0.001 and
below. Seven dimensions carry information and 25 have collapsed onto the prior.

This is checked rather than inferred from the KL alone. If those dimensions are genuinely dead the
decoder should have learned to ignore them, and it has: the first decoder layer's weight columns are
**30× larger** for the live dimensions than the dead ones. That also explains what would otherwise
look like a second failure. The VAE's mean code norm of 2.524 is nowhere near 5.657, but √7 = 2.646,
which is what codes confined to a 7-dimensional subspace should give. Prior sampling still works
because the 25 extra noise dimensions get multiplied by near-zero weights and discarded.

It is also the honest explanation for the reconstruction gap. The FC-AE reconstructs better partly
because it uses all 32 dimensions while the VAE confines itself to 7.

### The result that contradicted what I expected

I expected the VAE to interpolate visibly better. It does not.

| | max/mean step | minimum path confidence |
|---|---|---|
| FC-AE | 1.26 | 0.658 |
| VAE | 1.30 | 0.640 |

Two nearly identical walks. Both dip in the middle, and `figure_5.png` shows the dip is not a
failure, since every frame in both strips is a plausible shoe. The uncertainty is the classifier's,
not the decoder's: halfway between a sandal and a sneaker is genuinely ambiguous, and confidence
there would be the suspicious outcome.

So the conclusion is narrower than the one I set out to show. **At latent 32 the VAE's advantage is
specifically in sampling the prior, not in interpolating between codes it already holds.**
Interpolation only requires the straight line between two real codes to be sensible, which is a far
weaker requirement than the whole prior being sensible, and the FC-AE satisfies it here.

### Per-class, and the step-0 pair

| hardest | | easiest | |
|---|---|---|---|
| Pullover | 275.19 / 287.63 | Trouser | 143.33 / 150.58 |
| Shirt | 271.11 / 282.45 | Sneaker ← CLS_B | 141.67 / 151.74 |

The spread across classes is 137 BCE, far larger than the 12.2 separating the two models, which is
worth knowing before reading much into the headline gap. Sneaker (141.67 / 151.74) is easier than
Sandal (148.12 / 166.46) because a sneaker is a solid silhouette while a sandal is thin straps over
a lot of background. Sandal also carries the largest VAE penalty of any class, 18.34 BCE: thin
high-frequency structure is the first thing a 7-dimensional code gives up.

`figure_3.png` makes the same point concretely. The dress in column four has a checkered texture in
the original that both models replace with a smooth grey panel.

### What the 2-dimensional pair shows

| | latent 32 | latent 2 | cost |
|---|---|---|---|
| FC-AE | 211.133 | 248.137 | +37.004 |
| VAE | 223.339 | 248.878 | +25.540 |

At latent 2 the two are 0.742 BCE apart, against 12.206 at latent 32. **The KL term is nearly free
once the bottleneck is tight enough**, which follows directly from the collapse result: a model
that chooses 7 dimensions when offered 32 loses little when offered 2. The FC-AE, which was using
all 32, loses 37.

`figure_7.png` is the clearest picture in the assignment. The VAE's codes fill a disc that the
prior's 1σ and 2σ circles sit comfortably on, and nearly every cell of its decoded grid is a
plausible garment. The FC-AE's codes spread over a range five times wider with large gaps between
class islands, and its decoded grid has correspondingly dead regions, since the empty space between
the clusters decodes to nothing.

## Reproducibility

Executed twice end to end on an M4 under MPS, 0 errors, all 24 code cells in order, and the two
runs produced identical numbers to every printed decimal. SEED = 9015 seeds Python, NumPy and
Torch; `torch.use_deterministic_algorithms(True)` is on; the shuffle generator is re-seeded before
every model so all four see the same batch order; and the DataLoader runs with 0 workers so
ordering is a pure function of the seed.

Stated plainly: this reproduces on the same device, not across backends. The same notebook on CUDA
or CPU will differ in the low-order digits because floating-point reduction orders differ. The
effects reported above are far larger than that, and the one result that could plausibly be fragile,
7 active units out of 32, is backed by a 30× separation in decoder weight norms rather than by a
threshold on a single statistic.

What is checked rather than assumed, all asserted or printed inside the notebook: the KL is exactly
0 at μ = 0, log σ² = 0 and exactly 16.0 at μ = 1 for 32 dimensions; the BCE of an exact
reconstruction is ≈ 0; the capacity gap equals one 256 × L head plus bias, for both latent sizes;
both decoders are shape-identical; the probe sees standardised codes so scale cannot decide it; and
both models decode the identical prior draw from one seeded tensor.

# Metrics — HW7

Shriram Dundigalla · SJSU ID 019099015 · SID4 = 9015, SEED = 9015, SLICE = 15, CLS_A = 5, CLS_B = 7

Every number here comes from the single run committed in `hw7_autoencoders.ipynb` and is reproduced at full precision in `results.json`. HP_ID = 3 is waived: the assignment allows skipping the second hyperparameter arm because two different models are already being built.

## Dataset and budget

| | value |
|---|---|
| dataset | FashionMNIST, 28×28 greyscale, flattened to 784 |
| train split | 60,000 |
| test split | 10,000 |
| preprocessing | pixels scaled to [0, 1], no normalisation, so pixel-wise BCE is valid |
| test pixel mean | 0.286849 |
| batch size | 256 |
| epochs | 30 per model |
| optimiser | Adam, lr 1e-3, default betas, no weight decay |
| device | mps (Apple M4) |
| torch | 2.14.0 |

`CLS_A = 5` is Sandal and `CLS_B = 7` is Sneaker. They are the interpolation endpoints and the per-class pair below. `SLICE = 15` is the offset into each class's own index list that picks the displayed samples, which makes test image 171 the Sandal and test image 157 the Sneaker.

## Architecture, shared by both models

| | FC-AE | VAE |
|---|---|---|
| encoder | 784 → 512 → 256 → L | 784 → 512 → 256, then two heads to L |
| decoder | L → 256 → 512 → 784 | identical |
| hidden activation | ReLU | ReLU |
| output activation | sigmoid | sigmoid |
| latent | deterministic | sampled, μ + σ⊙ε |
| loss | BCE summed over pixels | the same BCE, plus KL |

| | FC-AE | VAE | difference |
|---|---|---|---|
| parameters, latent 32 | 1,083,696 | 1,091,920 | +8,224 = 0.76% |
| parameters, latent 2 | 1,068,306 | 1,068,820 | +514 = 0.05% |

The entire capacity difference is the VAE's log-variance head, 256 × L + L parameters, asserted in the notebook. The decoders are shape-identical, so the comparison is controlled rather than merely similar.

## Headline — the tradeoff

| | FC-AE | VAE | winner |
|---|---|---|---|
| test BCE per image | **211.133** | 223.339 | FC-AE by 12.206 |
| test MSE per pixel | **0.008644** | 0.014145 | FC-AE, VAE is 64% higher |
| prior-sample confidence | 0.443 | **0.728** | VAE by 0.284 |
| prior-sample coverage, bits | 2.788 | **3.256** | VAE |
| latent probe accuracy | **82.39%** | 79.72% | FC-AE by 2.67 points |

**Neither model wins outright, and that is the result.** The FC-AE reconstructs better and its codes are marginally more linearly separable. The VAE is the only one of the two that can generate. The KL term is the cause of both halves: it is what costs 12.206 BCE per image, and it is what makes the latent space match the prior you want to sample from.

## Generation, measured rather than eyeballed

1,000 draws of `z ~ N(0, I)` are decoded by each model and scored by a reference classifier — a separate 784-256-128-10 MLP trained for 5 epochs to 87.01% test accuracy. It is never trained on either autoencoder's output. Confidence is its mean maximum softmax; coverage is the entropy in bits of the predicted-label histogram, where 3.322 bits means all ten classes equally often; sharpness is the mean absolute difference between neighbouring pixels.

| | confidence | coverage, bits | classes hit | sharpness |
|---|---|---|---|---|
| real test images | 0.867 | 3.314 | 10 | 0.0788 |
| VAE reconstructions | 0.854 | 3.302 | 10 | 0.0527 |
| VAE prior samples | 0.728 | 3.256 | 10 | 0.0476 |
| FC-AE prior samples | 0.443 | 2.788 | 10 | 0.0452 |

The ordering is the one it should be, which is the point of including the real images and the VAE's reconstructions as reference rows: real data scores highest, reconstructions sit just below it, prior samples below that, and the FC-AE last.

Two separate failures show up in the FC-AE's row. Its confidence of 0.443 says its samples do not look like any particular garment. Its coverage of 2.788 bits against the VAE's 3.256 says they are also not varied — the predicted labels pile into a few classes. That second number is the autoencoder analogue of the mode collapse discussed in Part 1, arrived at here without any adversarial training at all.

Sharpness is the one place the VAE is not penalised as the textbook story predicts. Both models sit far below real data (0.0788), and the VAE's samples are in fact marginally sharper than the FC-AE's (0.0476 against 0.0452). The blurring the VAE is famous for is visible in its *reconstructions* (0.0527 against real data's 0.0788), not in the comparison against the FC-AE's noise.

## Why the FC-AE cannot be sampled from

The failure is not subtle once the codes are measured. Both models were handed the same `z ~ N(0, I)`; only one of them keeps its codes anywhere near where that draw lands.

| | FC-AE | VAE | N(0, I) |
|---|---|---|---|
| mean of per-dimension means | -0.089 | -0.002 | 0.000 |
| mean of per-dimension stds | 1.937 | 0.229 | 1.000 |
| smallest per-dimension std | 1.351 | 0.015 | 1.000 |
| largest per-dimension std | 2.915 | 1.068 | 1.000 |
| mean code L2 norm | 13.396 | 2.524 | 5.657 |

The FC-AE's codes sit at radius 13.396 when a prior draw lands at 5.657 — a factor of 2.4. Nothing in its objective ever asked the codes to be small, centred or unit-scaled, so they are not. Sampling the prior queries a shell of the latent space the decoder has never been trained on, and the decoder returns what an untrained input deserves.

## Posterior collapse in the VAE

| | value |
|---|---|
| latent dimensions | 32 |
| active, mean KL > 0.01 nats | **7** |
| total KL | 12.587 nats per image |
| decoder input weight norm, live dimensions | 4.2060 |
| decoder input weight norm, dead dimensions | 0.1404 |
| ratio | 30.0× |

Per-dimension KL falls off a cliff rather than tapering:

| rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| nats | 2.610 | 2.551 | 2.049 | 1.932 | 1.429 | 1.049 | 0.959 | 0.001 | 0.001 | 0.001 |

**The VAE is using 7 of its 32 latent dimensions and has switched the other 25 off.** This is not inferred from the KL alone. If those dimensions were genuinely dead the decoder should have learned to ignore them, and it has: the first decoder layer's weight columns are 30.0× larger for the live dimensions than the dead ones.

That also resolves what would otherwise look like a second failure. The VAE's mean code norm is 2.524, nowhere near the 5.657 a 32-dimensional prior draw would give — but √7 = 2.646, which is what you would expect if the codes occupy a 7-dimensional subspace. They do. Prior sampling still works because the 25 extra noise dimensions are multiplied by near-zero decoder weights and are simply discarded.

This is also the honest explanation for the reconstruction gap. The FC-AE reconstructs better partly because it uses all 32 dimensions while the VAE confines itself to 7.

## Per-class reconstruction

| class | FC-AE | VAE | gap |
|---|---|---|---|
| Pullover | 275.19 | 287.63 | 12.44 |
| Shirt | 271.11 | 282.45 | 11.34 |
| Bag | 262.58 | 278.04 | 15.46 |
| T-shirt/top | 247.61 | 259.64 | 12.03 |
| Coat | 246.57 | 258.27 | 11.71 |
| Ankle boot | 196.99 | 208.71 | 11.71 |
| Dress | 178.16 | 189.85 | 11.69 |
| Sandal ← CLS_A | 148.12 | 166.46 | 18.34 |
| Sneaker ← CLS_B | 141.67 | 151.74 | 10.08 |
| Trouser | 143.33 | 150.58 | 7.25 |

The ordering is about how much of the 28×28 frame a garment fills and how much fine texture it carries. Pullover is hardest for both models and Trouser easiest, a spread of 137 BCE — larger than the 12.2 separating the two models, which is worth keeping in mind before reading much into the headline gap.

The step-0 pair behaves as expected from their shapes. Sneaker (141.67 / 151.74) is easier than Sandal (148.12 / 166.46) because a sneaker is a solid silhouette while a sandal is thin straps over a lot of background. Sandal also carries the largest VAE penalty of any class at 18.34 BCE: the detail it loses first is exactly the thin high-frequency structure a 7-dimensional code has no room for.

## Interpolation, CLS_A → CLS_B

Linear interpolation in latent space between test image 171 (Sandal) and test image 157 (Sneaker), 11 steps, using the posterior mean for the VAE.

| | mean step | max step | max/mean |
|---|---|---|---|
| FC-AE | 0.609 | 0.767 | 1.26 |
| VAE | 0.553 | 0.720 | 1.30 |

Reference-classifier confidence at each step:

| α | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FC-AE | 1.00 | 0.99 | 0.99 | 0.98 | 0.97 | 0.92 | 0.74 | 0.66 | 0.90 | 0.97 | 0.99 |
| VAE | 0.99 | 0.99 | 0.99 | 0.97 | 0.93 | 0.77 | 0.64 | 0.90 | 0.97 | 0.99 | 0.99 |

**This is the measurement that did not go the way the textbook says it should.** The expected result was a VAE path that stays on the data manifold and an FC-AE path that wanders off it. What the numbers show is two nearly identical walks: max/mean step 1.26 against 1.30, and minimum path confidence 0.658 against 0.640.

Both dip in the middle, and `figure_5.png` shows why that dip is not a failure: every frame in both strips is a plausible shoe. The uncertainty is the classifier's, not the decoder's — halfway between a sandal and a sneaker is genuinely ambiguous, and a confident answer there would be the suspicious outcome. The conclusion I draw is narrower than the one I expected: at latent 32 the VAE's advantage is specifically in **sampling the prior**, not in interpolating between codes it already has. Interpolation only needs the straight line between two real codes to be sensible, which is a far weaker requirement than the whole prior being sensible, and the FC-AE happens to satisfy it here.

## The 2-dimensional pair

Trained purely so the decoder's entire output manifold can be drawn directly, in `figure_7.png`.

| | latent 32 | latent 2 | cost of the bottleneck |
|---|---|---|---|
| FC-AE | 211.133 | 248.137 | +37.004 |
| VAE | 223.339 | 248.878 | +25.540 |

At latent 2 the two models are 0.742 BCE apart, against 12.206 at latent 32. **The VAE's KL term is nearly free once the bottleneck is tight enough**, which follows from the collapse result above: a model that chooses to use 7 dimensions when given 32 loses little when it is given 2. The FC-AE, which was using all 32, loses 37.0.

The VAE's KL also barely moves between the two: 12.936 nats at latent 32 and 6.661 at latent 2.

## Training

| model | first-epoch test BCE | final test BCE | seconds |
|---|---|---|---|
| FC-AE latent 32 | 246.082 | 211.133 | 78.42 |
| VAE latent 32 | 275.301 | 223.339 | 86.39 |
| FC-AE latent 2 | 262.937 | 248.137 | 76.51 |
| VAE latent 2 | 268.689 | 248.878 | 81.16 |
| **total** | | | **322.48** |

Every curve in `figure_2.png` is still descending at epoch 30, so none of these numbers is a converged one; they are a fixed, equal budget. The VAE's KL term *rises* over training, from 10.128 to 12.936 nats, which is the expected direction — the model is buying reconstruction by moving its posteriors away from the prior, and the KL is the price it pays.

## Correctness checks

| check | result |
|---|---|
| KL is exactly 0 at μ = 0, log σ² = 0 | pass, asserted |
| KL is 16.0 at μ = 1, log σ² = 0 for 32 dimensions | pass, asserted |
| BCE of an exact reconstruction is ≈ 0 | pass, printed |
| the capacity gap equals one 256 × L head plus bias | pass, asserted for both latents |
| both decoders are shape-identical | pass, asserted |
| the VAE's reported reconstruction uses μ, not a sample | pass, by construction |
| the probe sees standardised codes, so scale cannot decide it | pass, `StandardScaler` fitted on train |
| the reference classifier never sees autoencoder output in training | pass, by construction |
| dead latent dimensions are ignored by the decoder | pass, measured at 30.0× |
| both models decode the identical prior draw | pass, one seeded tensor reused |
| two runs of the notebook give identical numbers | pass, verified by rerunning |

## Reproducibility

`SEED = 9015` seeds Python, NumPy and Torch; `torch.use_deterministic_algorithms(True)` is on; the shuffle generator is re-seeded before every model so all four see the same batch order; and the DataLoader runs with 0 workers so ordering is a pure function of the seed. The notebook was executed twice end to end and produced identical numbers to every printed decimal.

One limit stated plainly: this reproduces on the same device. The seeding makes the run deterministic on this M4 under MPS, not portable across backends — the same notebook on CUDA or CPU will differ in the low-order digits, because the floating-point reduction orders differ. The effects reported above are large enough that this does not matter, and the one result that could plausibly be fragile — 7 active units out of 32 — is backed by a 30× separation in decoder weight norms rather than by a threshold on a single statistic.

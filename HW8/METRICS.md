# Metrics — HW8

Shriram Dundigalla · SJSU ID 019099015

Every number below is read off the committed run of `hw8_diffusion.ipynb` via `results.json`.
Personal parameters: SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3.

## Configuration and budget

| | |
|---|---|
| diffusion steps T | 100 |
| noise schedule | beta linear, 0.0001 to 0.02 |
| batch size | 128 |
| epochs | 50 |
| steps per epoch | 469 |
| learning rate, main arm | 0.001 (recommended) |
| learning rate, HP_ID 3 arm | 0.0003 |
| optimiser | Adam |
| dataset | MNIST, 60000 train / 10000 test, 28x28 grayscale |
| pixel range | normalised to [-1, 1] |
| device | Apple M4, MPS backend, torch 2.14.0 |

All of this is the prescribed configuration. Nothing was tuned to make the results look better.

## The schedule, and the one number that explains the samples

| quantity | value |
|---|---|
| sum of betas over T = 100 | 1.0050 |
| alpha_bar at t = 100 | 0.3636 |
| sqrt(alpha_bar) at t = 100 | 0.6030 |
| sqrt(1 - alpha_bar) at t = 100 | 0.7978 |

`x_T` therefore still carries 60.3% of the original image amplitude. For comparison, the same beta
range stretched over T = 1000 leaves 0.00635, and a cosine schedule at this same T = 100 leaves
0.00049. The forward process as prescribed does not reach noise, and section (c) below measures what
that costs.

## The network

| | |
|---|---|
| convolutional layers | 5 (assignment requires at least 4) |
| nonlinearity | ReLU, applied after c1 to c4 in the image path |
| timestep conditioning | sinusoidal embedding, 2-layer MLP, added as a per-channel bias at both resolutions |
| parameters | 86,241 |
| input / output shape | (B, 1, 28, 28) to (B, 1, 28, 28) |

The structural requirements are asserted in the notebook rather than claimed in prose: at least four
conv layers, output shape equal to input shape, a ReLU present, and the output actually changing
when only `t` changes. Moving `t` from 50 to 5 on a fixed input shifts the prediction by 0.0998 per
pixel, so the conditioning is wired to the output and not ignored.

The stack is not flat. A plain stack of k 3x3 convolutions sees only 1 + 2k pixels, so four layers
would have a 9x9 receptive field on a 28x28 digit and could never relate opposite ends of a stroke.
One stride-2 downsample and a nearest-neighbour upsample, with a skip connection from the 28x28
level, fixes that at the same depth.

## Forward process checks

| check | value |
|---|---|
| max abs difference between x_0 and x_t at t = 1 | 0.0490 (coefficient 0.9999) |
| residual against the closed form at t = 100 | 2.38e-07 |
| pixel std of x_100 | 0.8721 |
| pixel std of the clean images | 0.5893 |

On indexing: t counts how many noising steps have been applied, so t = 0 is the clean image and
t = 100 is the end of the forward process. The schedule tensors are python-indexed from 0, so step t
reads `betas[t-1]`. This is the convention the assignment and the course demo use, and the notebook
labels every figure and printed timestep the same way.

The residual confirms `q_sample` computes the closed form exactly and not an approximation of it.

## Training

| arm | final train MSE | wall clock |
|---|---|---|
| lr 0.001 (recommended) | 0.07200 | 911.8 s |
| lr 0.0003 (HP_ID 3) | 0.07827 | 951.4 s |
| lr 0.001, cosine schedule (diagnostic) | 0.05203 | 989.8 s |

Per-epoch, recommended arm: 0.23133 at epoch 1, 0.08421 at 10, 0.07703 at 20, 0.07438 at 30,
0.07296 at 40, 0.07200 at 50.

Per-epoch, HP_ID arm: 0.33903 at epoch 1, 0.10320 at 10, 0.08873 at 20, 0.08330 at 30, 0.08055 at
40, 0.07827 at 50.

Both curves are still descending at epoch 50, so the lower learning rate is slower rather than
worse. 50 epochs is not enough to separate where the two would converge, and the notebook says so
instead of declaring the recommended rate better in general. The rest of the notebook uses the
recommended arm.

The cosine arm's lower loss is not evidence of a better model. A schedule that spends more of its
range at high noise is predicting an easier target on average, so the two loss values are not
comparable across schedules. That is why the schedule comparison is made on sample statistics
rather than on loss.

## Where the error sits

Test noise MSE against timestep, on 2000 held-out images per timestep:

| t | test noise MSE |
|---|---|
| 1 | 0.2592 |
| 10 | 0.1241 |
| 50 | 0.0537 |
| 100 | 0.0446 |
| hardest, t = 1 | 0.2592 |
| easiest, t = 88 | 0.0426 |

The curve runs the opposite way to intuition: the earliest timestep is the hardest. At t = 1 the
noise enters the input scaled by only 0.0100, so there is almost nothing in `x_t` from which to read
the noise, and the network can do little better than predict the mean. This is a consequence of
weighting the loss uniformly over t, not a bug.

At t = 60, where signal and noise are balanced, the predicted noise correlates with the true noise
at 0.9793, so the network works in the range where the task is possible.

## DDPM sampling

| | |
|---|---|
| network evaluations | 100 |
| output range | -1.12 to 1.71 |
| output mean | -0.308 |
| real images, range | -1.00 to 1.00 |
| real images, mean | -0.735 |

The samples leave the valid pixel range, which is why the quality metrics below clamp to [-1, 1]
before scoring. Scoring unclamped samples would compare real images against values no real image
can take.

## DDIM sampling, and the cost of each sampler

Measured on 64 images, after a warm-up call, with `torch.mps.synchronize()` around the timed region
and averaged over 3 repeats. Without that discipline the numbers are not just noisy but ordered
wrongly, which is covered in `AI_USE.md`.

| sampler | network evaluations | seconds | speed against DDPM 100 |
|---|---|---|---|
| DDPM, 100 steps | 100 | 0.671 | 1.00x |
| DDIM, 100 steps | 100 | 0.705 | 0.95x |
| DDIM, 50 steps | 50 | 0.340 | 1.97x |
| DDIM, 20 steps | 20 | 0.131 | 5.14x |

Cost tracks the evaluation count almost exactly: 1.97x at half the evaluations and 5.14x at a fifth
of them.

DDIM at 100 steps is included to test one specific question, and the answer came back negative.
Because it has the same evaluation count as DDPM, any difference between the two is the cost of
drawing and adding the per-step noise. It measures 0.95x here, and on a repeat of the whole notebook
the same quantity measured 1.33x. Those bracket 1.0, so the noise draw is below the noise floor of
this measurement and no speedup can be claimed for skipping it. The reliable gain comes entirely
from taking fewer steps. Even with warm-up and synchronisation, run-to-run spread on these timings
is roughly 10 to 20 percent, so only the large ratios are worth reading.

## DDPM against DDIM

All pairs started from the identical `x_T`.

| pair | mean abs difference | correlation |
|---|---|---|
| DDPM 100 vs DDIM 100 | 0.3672 | 0.7156 |
| DDPM 100 vs DDIM 50 | 0.3662 | 0.7166 |
| DDPM 100 vs DDIM 20 | 0.3635 | 0.7199 |
| DDIM 100 vs DDIM 50 | 0.0027 | 1.0000 |
| DDIM 100 vs DDIM 20 | 0.0114 | 0.9997 |
| DDIM 50 vs DDIM 20 | 0.0089 | 0.9998 |

The table splits the two effects. Changing only the stochasticity, at a matched 100 steps, drops the
correlation to 0.7156. Changing only the step count, within DDIM, leaves it above 0.9997. So almost
all of the difference between the two methods is the injected noise, not the coarser timestep grid.

Determinism, from a single fixed `x_T`:

| | max abs difference |
|---|---|
| DDIM 50 run twice | 0.00e+00 |
| DDPM run twice, same noise seed | 0.00e+00 |
| DDPM run twice, different noise seed | 2.641 (mean 0.437) |

DDIM maps one `x_T` to exactly one image, so `x_T` is the whole latent code. DDPM treats `x_T` as
one input among many and the noise draws decide the rest. The same-seed row is there to show the
zero in the first row is real determinism and not a generator that was accidentally reset, which is
a mistake I actually made and describe in `AI_USE.md`.

## Sample quality, and one metric that is not trustworthy

Reference classifier: a separate CNN trained on MNIST to 98.45% test accuracy, never trained on any
generated output. Samples clamped to [-1, 1] before scoring. Coverage is the entropy in bits of the
predicted-label histogram, where 3.322 means all ten digits equally often.

| batch | confidence | coverage | classes | sharpness | ink fraction | pixel std |
|---|---|---|---|---|---|---|
| real test images | 0.984 | 3.310 | 10 | 0.1299 | 0.124 | 0.5968 |
| DDPM 100 steps | 0.827 | 2.612 | 10 | 0.3436 | 0.349 | 0.8308 |
| DDIM 50 steps | 0.820 | 2.472 | 10 | 0.4268 | 0.388 | 0.8030 |
| DDIM 20 steps | 0.820 | 2.478 | 10 | 0.4240 | 0.387 | 0.8002 |
| DDPM from a real x_T | 0.925 | 3.185 | 10 | 0.1257 | 0.116 | 0.5799 |
| cosine, DDPM 100 | 0.810 | 2.922 | 10 | 0.1618 | 0.171 | 0.6836 |
| cosine, DDIM 50 | 0.708 | 2.569 | 10 | 0.3573 | 0.671 | 0.8369 |
| cosine, DDIM 20 | 0.572 | 1.466 | 6 | 0.2748 | 0.927 | 0.4485 |

The confidence column has to be reported as unreliable. `figure_7.png` shows the generated batches
are connected stroke texture rather than digits, and the classifier still assigns them 0.827 mean
maximum softmax against real data's 0.984, a gap of only 16%. Softmax confidence off the data
distribution carries no information, because a classifier trained on ten digits has no way to answer
"none of these". Ink fraction and sharpness separate the same two batches by factors of 2.8 and 2.6,
so those are the columns the conclusions rest on.

## What went wrong, and the two controls that locate it

The prescribed configuration cannot generate digits, and the cause is the schedule rather than the
implementation or the training budget. Two controls establish that, each changing exactly one thing
while holding the network, the step budget and the seed fixed.

**Control 1, change the starting point.** Running the identical DDPM loop from a real test image's
`x_T` instead of from `N(0, I)` produces clean digits: sharpness 0.1257 and ink fraction 0.116
against real data's 0.1299 and 0.124. The reverse process and the trained network are therefore
correct. What breaks is the starting distribution.

| | pixel std | pixel mean |
|---|---|---|
| pure N(0, I) start | 1.000 | -0.003 |
| a real image's x_T | 0.871 | -0.463 |

Every training example looked like the second row. Sampling starts from the first. The mean is off
by 0.46 because MNIST is mostly black, and the first network call is made on an input unlike
anything in training.

**Control 2, change the schedule.** Retraining on a cosine schedule at the same T = 100, same
epochs, same learning rate, moves DDPM sampling from pure noise to sharpness 0.1618, ink fraction
0.171 and coverage 2.922 bits, against the prescribed schedule's 0.3436, 0.349 and 2.612. The
cosine schedule reaches sqrt(alpha_bar_T) = 0.00049, so its `x_T` really is noise.

**A limit this exposed in DDIM.** On the cosine schedule, DDIM at 20 steps collapses: ink fraction
0.927 and only 6 distinct predicted classes, while DDPM at 100 steps on the same model is fine. DDIM
forms its x_0 estimate by dividing by sqrt(alpha_bar_t), so noise-prediction error is amplified by
1/sqrt(alpha_bar_t). On the prescribed schedule the first step divides by 0.603, an amplification of
1.66. On the cosine schedule it divides by 0.00049, an amplification of about 2000, and a 20-step
grid places its largest jumps exactly there. Step skipping is cheap only when sqrt(alpha_bar) has
not collapsed at the first timestep the subsequence uses; the standard remedy is to clip the x_0
estimate to the valid pixel range.

## Correctness checks in the notebook

| check | result |
|---|---|
| x_t matches the closed form at t = 100 | residual 2.38e-07 |
| x_t is almost x_0 at t = 1 | max abs difference 0.0490 |
| conv layers at least 4 | 5 |
| output shape equals input shape | True |
| output depends on t | 0.0998 mean abs change, t = 50 against t = 5 |
| a nonlinearity is present | asserted |
| DDIM is deterministic | 0.00e+00 across two runs |
| DDPM is stochastic | 2.641 across two seeds |
| DDPM is reproducible at a fixed seed | 0.00e+00 |

The first six are `assert` statements, so the notebook fails rather than prints a wrong claim.

## Reproducibility

`SEED = 9015` seeds python, numpy and torch before the model is constructed, and the shuffle
generator is reset at the start of every training arm so all three arms see the same data order.
`torch.use_deterministic_algorithms(True)` is on and `num_workers = 0`. Sampling noise comes from
explicit generators rather than the global stream, so the DDPM seed is a visible argument.

Re-running the notebook on the same machine reproduces every measured value. Timings will differ
between machines, and results on a different GPU backend may differ in the last digits.

# DATA 266 — Homework 8

Mini diffusion model on MNIST: forward diffusion, a noise-prediction CNN, DDPM reverse sampling and
DDIM sampling.

Shriram Dundigalla · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. HP_ID 3 is the low learning rate arm, so the second training run keeps the prescribed
architecture and 50 epochs and trains at 0.0003 instead of 0.001. CLS_A and CLS_B have nothing to
attach to in this assignment, because a diffusion model trained this way is unconditional and there
are no class endpoints to choose; CLS_A is used only to pick which digit the forward-diffusion
figure shows.

## Files

| file | what it is |
|---|---|
| `hw8_diffusion.ipynb` | the submission, committed with all outputs intact |
| `README.md` | this file |
| `METRICS.md` | every measured number, with the checks behind it |
| `AI_USE.md` | the AI-use appendix, including the measurement I got wrong |
| `RUN_LOG.txt` | the console output of the committed run |
| `results.json` | every number the notebook measured, written by the last cell |
| `HW8_findings.pdf` | the findings write-up |
| `figure_1.png` to `figure_9.png` | the figures, also inline in the notebook |

MNIST downloads to `HW8/data/` on first run and is gitignored.

## How to run it

```
pip install torch torchvision matplotlib numpy nbformat jupyter
cd HW8
jupyter nbconvert --to notebook --execute --inplace hw8_diffusion.ipynb
```

About 55 minutes on an Apple M4 using the MPS backend, which is three 50-epoch training runs at
roughly 16 minutes each plus sampling and evaluation. It needs no GPU rental and runs entirely
locally. `DEVICE` picks MPS, then CUDA, then CPU.

## What was built

The four graded tasks, all at the prescribed configuration of T = 100, beta linear from 0.0001 to
0.02, batch size 128 and 50 epochs:

- **(a) Forward diffusion.** The closed form `x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps`,
  checked against an explicit residual, and one MNIST digit shown at t = 0, 10, 30, 60 and 100.
- **(b) The noise-prediction network.** Five convolutional layers, ReLU, conditioned on the
  timestep through a sinusoidal embedding added as a per-channel bias, output the same shape as the
  input. Trained on `MSE(eps, eps_theta(x_t, t))` for 50 epochs, with the training loss plotted for
  both the recommended learning rate and the HP_ID 3 arm.
- **(c) DDPM sampling.** The full reverse chain from Gaussian noise, one timestep at a time, with
  the posterior variance and no noise added on the final step.
- **(d) DDIM sampling.** The same trained network, a deterministic update and an arbitrary
  subsequence of timesteps. Generated with DDPM at 100 steps and DDIM at 100, 50 and 20 steps.

Two things were added beyond the four tasks, both to locate a failure rather than to decorate the
submission: a reverse run started from a real image's `x_T`, and one retraining on a cosine
schedule. Both are explained under Results.

## Results

### The headline: the prescribed schedule cannot reach noise

Summing the prescribed betas gives 1.005 over only 100 steps, which leaves alpha_bar at t = 100
equal to 0.3636 and sqrt(alpha_bar) equal to 0.6030. `x_T` still carries 60.3% of the original image
amplitude, so the end of the forward process is a noisy digit rather than noise. The same beta range
over T = 1000 would leave 0.00635.

This is visible in `figure_2.png`, where the t = 100 panel is still a recognisable 5 under heavy
noise, and it decides everything in sections (c) and (d). Reverse sampling starts from `N(0, I)`,
which has pixel standard deviation 1.000 and mean -0.003, while every training example at t = 100
had standard deviation 0.871 and mean -0.463. The first network call is made on an input unlike
anything it was trained on.

The result is that all four samplers produce connected white strokes on black that look like
handwriting without being digits. `figure_7.png` shows it.

### It is the schedule, not the implementation

That claim needs evidence, so there are two controls, each changing exactly one thing while holding
the network, the step budget and the seed fixed.

Starting the identical DDPM loop from a real test image's `x_T` produces clean digits, scoring 0.1257
sharpness and 0.116 ink fraction against real data's 0.1299 and 0.124. Row 2 of `figure_8.png` is
legible digits. So the reverse process and the trained network are correct, and the starting
distribution is what breaks.

Retraining on a cosine schedule at the same T = 100, which reaches sqrt(alpha_bar_T) = 0.00049,
moves DDPM sampling from pure noise to 0.1618 sharpness, 0.171 ink fraction and 2.922 bits of
coverage, against the prescribed schedule's 0.3436, 0.349 and 2.612.

The prescribed configuration is used for all four graded tasks. The cosine run is a diagnostic and
is labelled as one.

### DDPM against DDIM

The two samplers differ in two independent ways, and the comparison separates them by including
DDIM at the full 100 steps, which no part of the assignment required but which is what makes the
numbers interpretable.

Changing only the stochasticity, at a matched 100 network evaluations, drops the correlation between
DDPM and DDIM outputs from the same `x_T` to 0.7156. Changing only the step count, within DDIM,
leaves it at 0.9997 or above: DDIM at 20 steps agrees with DDIM at 100 steps to a mean absolute
difference of 0.0114. So almost all of the gap between the two methods is the injected noise rather
than the coarser timestep grid.

On cost, DDIM at 20 steps is 5.14x faster than DDPM at 100 and uses five times fewer network
evaluations, so cost tracks the evaluation count almost exactly. The matched-count comparison was
meant to isolate the cost of drawing the per-step noise, and it came back negative: DDIM at 100
steps measures 0.95x here and measured 1.33x on a repeat of the whole notebook, which brackets 1.0.
The noise draw is below this measurement's noise floor, so the reliable speedup comes entirely from
taking fewer steps.

On determinism, DDIM run twice from one `x_T` is bit-identical, max absolute difference 0.00e+00.
DDPM with the same noise seed is also bit-identical, which shows the zero is real determinism rather
than a generator that was accidentally reset, and with a different seed it diverges to 2.641.

The practical reading is that DDIM is the better default here: cheaper, reproducible, and it reaches
the same samples DDPM reaches on average. DDPM's noise buys sample diversity from a fixed latent,
and it is what you need if you care about the likelihood bound the training loss comes from.

### Where DDIM breaks down

The cosine rows expose a limit on step skipping that the prescribed schedule hides. On the cosine
schedule DDIM at 20 steps collapses, ink fraction 0.927 and only 6 distinct predicted classes, while
DDPM at 100 steps on the same model is fine.

DDIM forms its x_0 estimate by dividing by sqrt(alpha_bar_t), so noise-prediction error is amplified
by 1/sqrt(alpha_bar_t). On the prescribed schedule the first step divides by 0.603, an amplification
of 1.66. On the cosine schedule it divides by 0.00049, an amplification of about 2000, and a 20-step
grid puts its largest jumps exactly there. Step skipping is cheap only when sqrt(alpha_bar) has not
collapsed at the first timestep used, and the standard remedy is to clip the x_0 estimate.

### The result that ran against intuition

The hardest timestep for the network is the first one. Test noise MSE is 0.2592 at t = 1 and 0.0426
at its easiest, t = 88. At t = 1 the noise enters the input scaled by only 0.0100, so there is almost
nothing in `x_t` from which to recover it and the network can do little better than predict the mean.
This follows from weighting the loss uniformly over t. At t = 60, where signal and noise are
balanced, predicted and true noise correlate at 0.9793.

### The HP_ID arm

The recommended learning rate of 0.001 reaches 0.07200 and the HP_ID 3 arm at 0.0003 reaches
0.07827. Both curves in `figure_4.png` are still descending at epoch 50, so the lower rate is slower
rather than worse and 50 epochs is not enough to say where either would converge. The rest of the
notebook uses the recommended arm.

### One metric is reported as unreliable

A reference CNN trained on MNIST to 98.45% test accuracy assigns 0.827 mean maximum softmax to the
texture samples in `figure_7.png`, against 0.984 for real images. A 16% gap for output that is not
digits at all. Softmax confidence off the data distribution says nothing, because a ten-digit
classifier cannot answer "none of these". Ink fraction and sharpness separate the same batches by
factors of 2.8 and 2.6, and the conclusions rest on those. The confidence column is kept in the
table with that caveat attached rather than quietly dropped.

## Reproducibility

`SEED = 9015` seeds python, numpy and torch before the model is constructed, and the shuffle
generator is reset at the start of every training arm so all three arms see the same data order.
`torch.use_deterministic_algorithms(True)` is on, `num_workers = 0`, and sampling noise comes from
explicit generators rather than the global stream so the DDPM seed is a visible argument.

Re-running on the same machine reproduces every measured value; only wall-clock timings move.

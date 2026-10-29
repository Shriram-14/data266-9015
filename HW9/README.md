# DATA 266 — Homework 9

Latent diffusion on FashionMNIST. A pretrained Stable Diffusion VAE compresses the images, a
U-Net learns to predict the noise in that latent space, and classifier-free guidance steers
sampling toward a requested garment class.

Shriram Dundigalla · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. SEED drives every random source. The brief says the second hyperparameter
configuration may be skipped because the VAE and the diffusion model already count as two
trained models, so HP_ID has nothing to select. SLICE has nothing to attach to either, since
the task asks for the FashionMNIST training set rather than a window of it. CLS_A and CLS_B are
sandal and sneaker, the two classes most easily confused with each other, so they pick which
classes the reconstruction and forward-diffusion figures show.

## Files

| file | what it is |
|---|---|
| `hw9_latent_diffusion.ipynb` | the submission, committed with every output intact |
| `METRICS.md` | every measured number, generated from `results.json` rather than typed |
| `RUN_LOG.txt` | the console output of the committed run, cell by cell |
| `AI_USE.md` | the assistant-use appendix required by section 0.5 |
| `results.json` | machine-readable results the final notebook cell wrote |
| `METRICS_fragment.md` | the summary table the notebook emitted, kept as written |
| `figure_1.png` … `figure_8.png` | the figures, also embedded inline in the notebook |
| `README.md` | this file |

## What the run produced

One Tesla T4, 2.218 measured GPU-hours. The headline is that the prescribed configuration works,
which is not what I predicted.

| | |
|---|---|
| final training loss | 0.09522, against the 1.0 a model predicting zero noise scores |
| growth the denoiser cancels | 100.0% — final latent std 1.2781 against 1.2718 for the training latents |
| finite generated pixels | 1.0000, first non-finite step `None` |
| samples | 64 conditional images, labels respected across all ten classes |
| diagnostic arm at 10x the learning rate | loss 0.08169, cancels the same 100.0% |

The measurement that carries the assignment is the cancellation figure, not the loss. A
noise-prediction MSE of 0.095 means little on its own, so the notebook simulates the full
1000-step reverse chain with the model replaced by eps = 0, which ends at std 220.01, and reports
the real run's final latent scale as the fraction of that amplification the denoiser cancels. The
same metric read 2.5% on the two-epoch smoke run, so it discriminates across the whole range.

`METRICS.md` has the rest. Two things in it are corrections to my own earlier claims, kept rather
than quietly fixed: the chain's endpoint for an untrained model is 220 and not the 157 I first
wrote, because 157 applies only to the initial latent while the posterior noise injected at each
step is also amplified by the remainder of the chain; and figure 6's caption calls w=0
unconditional when under this parameterisation w=0 is the conditional model unguided and only
w=-1 drops the label.

## What the brief specifies, and where it has to be interpreted

Everything numeric comes straight from the assignment: scaling factor 0.18215, T = 1000, linear
beta on [1e-4, 0.02], noisy latents visualised at t in {0, 200, 500, 800, 1000}, base channels 64
with multipliers (1, 2, 4), sinusoidal time embedding plus MLP, residual blocks with GroupNorm
and SiLU, self-attention at 16x16 and at the bottleneck, 10 class embeddings plus a null label,
label dropout 0.1, 50 epochs at LR 2e-5, guidance w = 3, and a 64-image conditional grid with
labels 0-9 repeated.

Three places needed a decision rather than a transcription.

**The image resolution is forced, not chosen.** `sd-vae-ft-mse` compresses 8x in each spatial
direction, so the latent resolution follows from the input resolution. The brief asks for
self-attention at 16x16, and 16 x 8 = 128, so FashionMNIST is upscaled from 28x28 to 128x128 and
its single grey channel replicated to three. That the specified multipliers (1, 2, 4) then land
on levels of 16, 8 and 4 — putting attention at the top level and the bottleneck at 4x4 — is the
second sign that 128x128 is the intended configuration. No other resolution reaches the
architecture the brief describes.

**"Input: 1-channel image" cannot be literal.** A denoiser operating on these latents has to
accept the 4 latent channels. A 1-channel 28x28 input would be pixel diffusion, not latent
diffusion, which is the entire subject of the assignment. That bullet is read as naming the
dataset, and the U-Net's input channel count is set to the latent channel count.

**The headline and the bullets ask for different conditioning.** The headline says
"cross-attention conditioning"; the detailed bullets say label embeddings combined with the time
embedding, which is additive conditioning. Both are implemented: the label and time embeddings
are summed and injected into every residual block, as the bullets specify, and the bottleneck
additionally carries a cross-attention block whose keys and values come from the label
embedding. That block projects the embedding into four tokens rather than one, because with a
single context token the softmax is over one key, the attention weight is identically 1, and the
block degenerates into a learned bias.

## How to run it on a Colab T4

Runtime → Change runtime type → T4 GPU, then Run all. That is the whole procedure; nothing needs
editing. The notebook installs `diffusers` if the runtime lacks it and downloads FashionMNIST and
the VAE on first use.

The committed configuration is the graded one: `SMOKE = False`, the full 60,000 images, 50 epochs
at 2e-5, batch 128, 64 conditional samples, and `RUN_CONTROL = True` so the diagnostic arm runs
in the same session. Setting `SMOKE = True` instead gives a few-minute proof-of-run on 2,048
images for 2 epochs, which is useful after changing anything but is not needed to produce the
submission.

Cost of the graded pass, as projected from the smoke run against what it actually took, on a
Tesla T4 (15,360 MiB, compute capability 7.5, driver 580.82.07, torch 2.11.0+cu130,
diffusers 0.42.0):

| stage | projected | measured |
|---|---|---|
| VAE encoding | about 7 min, once | 429 s at 140 img/s, peak 1.35 GB |
| U-Net training | 117 s/epoch, so 1.6 h for 50 | 61.9 min at 806 latents/s, peak 2.58 GB |
| sampling 1000 reverse steps | 1-2 min for 64 images | 67 s, peak 2.14 GB |
| diagnostic arm | another 1.6 h | 62.9 min, peak 2.92 GB |
| total | about 3.5 h | 2.218 GPU-hours |

Encoding came in exactly on projection. Training came in well under it: the smoke run suggested
4 optimiser steps/s and the full run sustained 6.3, because a 2,048-image slice is too small to
amortise the per-epoch overheads the projection assumed scaled linearly. Peak memory never
exceeded 2.92 GB of the 15.4 GB available, so the T4 was never the binding constraint;
wall-clock was.

**Why a faster card would not have helped much.** Counting the U-Net's operations gives 386.6
GFLOP per forward-and-backward pass at batch 128, which is 3.02 GFLOP per sample. At the measured
6.3 optimiser steps per second that is 2.43 TFLOP/s, or **under 4% of the T4's roughly 65 TFLOP/s
float16 peak**. The run is therefore nowhere near compute-bound: it is limited by kernel launch
overhead and memory latency, because a 14M-parameter U-Net on 16x16 latents is a long sequence of
very small kernels. An A100 has about 4.8 times the T4's float16 throughput, but that headroom is
irrelevant to a workload using 4% of what it already has, so the realistic gain is nearer 1.5-2.5x
and comes from memory speed rather than arithmetic. Since the A100 bills at roughly three times
the T4 rate, it would have cost more in total while saving under an hour. The encoding stage is
partly CPU-bound on the bicubic resize as well, so it would not have sped up proportionally
either.

That measurement is what kept this on a T4, and the outcome vindicates it: the whole assignment
cost 2.218 GPU-hours on the cheapest available accelerator, and the prescribed configuration
converged on it.

One correction to something I wrote before running it. `torch.cuda.is_bf16_supported()` answers
`True` on this T4, which contradicts the flat claim that an sm75 card has no bfloat16. The
function counts emulated support. Native bfloat16 arrives with sm80, so float16 with a gradient
scaler is still the right choice on this card, but the notebook now reports native and emulated
support separately rather than printing a single flag that reads as a contradiction.

The reason that is affordable at all is that the VAE is the expensive component and it only runs
once. Encoding writes posterior means and standard deviations to disk — about 250 MB in float16
for the full training set — and the 50 training epochs read from that cache and never touch the
VAE again. Running the VAE inside the training loop instead would multiply the encoding cost by
fifty.

Four things protect a long run. The latent cache is keyed by resolution, VAE precision and smoke
flag, so re-running after a disconnect reuses it instead of re-encoding. Training checkpoints
every 5 epochs and resumes automatically, so a dropped session costs at most 5 epochs. The VAE
encoder halves its working chunk and retries on an out-of-memory error rather than dying partway
through a ten-minute pass. And checkpoints are keyed by run — see below.

**A defect the smoke run set up and the audit caught.** The latent cache was keyed by the smoke
flag but the training checkpoint was not: it was written to `ckpt/prescribed.pt` regardless.
`/content` survives a kernel restart, so the smoke run's checkpoint, holding weights fitted to
2,048 images at epoch 2, was still on disk. Setting `SMOKE = False` and running would have
rebuilt the latent cache correctly, then resumed that checkpoint — training 48 epochs instead of
50, starting from the smoke weights, and prepending two meaningless points to the loss curve.
Nothing would have raised an error. Checkpoints now carry the same key as the cache
(`prescribed_full_e50_b128.pt`), and four cases are covered by a test: a fresh run, a re-run of a
completed run, a graded run with a stale smoke checkpoint present, and a part-way resume.

That test also caught a smaller defect of mine. Wall-clock, step count, skipped AMP steps and
peak memory were measured per invocation, so re-running the training cell after it had finished
reported a few milliseconds of wall-clock and a peak memory near zero. Those four totals are now
carried in the checkpoint and accumulated across resumes, and the checkpoint is rewritten with
the final totals so the stored and reported values agree.

If encoding turns out slower than expected, `N_TRAIN` in the config cell caps the number of
images; everything downstream adapts.

## The float16 sampling hazard, found on the first Colab pass

The first smoke run on Colab died in the sample-statistics cell with
`autodetected range of [nan, nan] is not finite`: every generated pixel was NaN. Figures 1 and 2
had rendered correctly, and those decode real encoded latents through the same VAE, so the
decoder was not broken — something about the *sampled* latents was.

The reverse chain multiplies the latent by the product of 1/sqrt(alpha_t) over all 1000 steps,
which is 1/sqrt(alpha_bar_T) = 157. Nothing in the update opposes that growth except the epsilon
subtraction, so an accurate denoiser holds the latent near unit scale while an inaccurate one
lets it inflate toward 157 times its starting size. A U-Net's attention logits scale with the
square of its input, so a latent at 157 puts the internals well past the float16 ceiling of
65,504; the first overflow becomes an inf, and one inf propagates to every pixel. Training never
hits this because its inputs are real encoded latents at unit scale. Separately,
`sd-vae-ft-mse` ships `force_upcast: true` in its own config, which is its authors flagging
float16 as unsafe for this VAE.

So float16 sampling is a measurement hazard rather than an optimisation. It converts "the model
is undertrained" into "all the images are NaN", which reads as a crash instead of a result —
and since the prescribed learning rate was always likely to underfit, it would have hit the
graded run too, not just the smoke pass. Three changes:

- The VAE weights stay float32. Encoding still runs under float16 autocast, because that pass is
  well conditioned and it is the only one that happens 60,000 times; decoding runs in pure
  float32, because decoding is where the overflow occurs and it only happens a few hundred times.
- Sampling runs in float32 (`SAMPLE_FP32`), which costs a couple of minutes over 1000 steps.
- The sampler traces the latent scale down the chain and records the first non-finite step, so
  divergence is a reported number rather than something inferred from a blank figure. The
  statistics cell and the figures now report the finite fraction instead of failing on it, and
  diverged tiles render as flat grey.

The latent cache filename carries the VAE precision, so this change invalidates the old cache
automatically rather than silently mixing latents from two different encoders.

The fix held: the next smoke run completed with 100% finite pixels and no non-finite step
anywhere in the chain. It also confirmed the diagnosis quantitatively. The traced latent scale
climbed 1.02 → 3.47 → 8.41 → ... → 215.55 while the predicted noise sat flat at a magnitude of
0.107 for the entire chain, which is what a network that has learned almost nothing looks like:
a near-constant output regardless of input.

That 215.55 initially looked wrong, because it is larger than the 157x I had quoted as the
ceiling. The 157x figure was incomplete. It is the amplification applied to the *initial* latent,
but the posterior noise injected at every step is also amplified by whatever remains of the
chain, which raises the endpoint. Simulating the identical chain with the model replaced by
epsilon = 0 gives std 221.07, so the measured 215.55 is 97.5% of it and the denoiser was
cancelling only 2.5% of the growth after 32 optimiser steps.

That reference chain is now computed in the notebook, because it turns the final latent scale
from a raw number into a calibrated one: 0% is a model that predicts nothing, 100% is a model
that holds the latent at the training scale. It is the single most informative number about
sample quality in the whole notebook, and it costs no model forward passes to produce.

## What the data itself establishes, independent of the model

Two measurements are properties of the dataset and the pretrained VAE rather than of anything
trained here. The smoke run established both, and the full run moved them by under 3%, which is
itself a small confirmation that the smoke slice was representative.

The VAE round trip is very accurate on this dataset: MSE 0.000675 in the VAE's own space and
0.002235 against the original 28x28 images. The posterior standard deviation averages 0.0006,
meaning the encoder is very nearly deterministic here — unsurprising, since upscaled 28x28
greyscale garments carry far less information than the natural images the VAE was fitted to.
Decoding without undoing the scaling factor costs 515 times the error, which is what makes the
1/s step worth demonstrating rather than just asserting.

More interesting: the scaling factor does not actually standardise this dataset. The raw latents
have standard deviation 6.982, and multiplying by 0.18215 gives 1.2718 rather than 1.0. The
constant is not arbitrary — it is the `scaling_factor` in the checkpoint's own config, agreeing
with the brief to all five digits — but it was calibrated on natural images, not on upscaled
FashionMNIST, so the latents fed to the diffusion process are 27% wider than the unit variance
the schedule assumes. The consequence is that the signal term in the forward process is louder
than the schedule's design point and the effective SNR at every timestep sits slightly above
nominal. The measured per-timestep latent standard deviations (1.41 at t=0 falling to 0.99 at
t=1000) show it being washed out as the unit-variance noise term comes to dominate. The run
converged regardless, and changing the constant would disagree with both the brief and the
checkpoint, so it stands — but it is a real mismatch inherited from reusing a pretrained
component outside its original domain, and worth naming rather than absorbing silently.

## A note on the prescribed learning rate, and why I was wrong about it

This section was written before the run and is kept as written, with the outcome appended, because
being wrong in a recorded way is more useful than being right in a revised one.

> This is worth stating before the run rather than explaining after it. The reference DDPM trains
> for roughly 800,000 steps at 2e-4. Fifty epochs at batch 128 on 60,000 images is about 23,000
> steps at 2e-5 — roughly a fiftieth of the steps at a tenth of the rate. I expect the samples to
> underfit, and the measurements are arranged to show whether that happens and by how much: the
> final loss is reported against the 1.0 that a model predicting zero noise would score, and the
> last five epochs are compared against the five before them to show whether the curve was still
> moving when the run ended.

It did not underfit. The loss fell 0.67570 to 0.09522 against that 1.0 baseline, 98% of the drop
arrived inside the first 16 epochs, the last five epochs improved by 1.22% over the five before
them, and the denoiser cancels 100.0% of the chain's amplification. The run is converged, not
truncated.

The flaw in my reasoning was the comparison, not the arithmetic. DDPM's 800,000 steps buy 256x256
natural images; this run learns 4x16x16 latents of greyscale clothing on black backgrounds, a far
smaller and more repetitive distribution. The step count that matters is the one relative to task
difficulty, and I had an analogy in place of a measurement of it. Scaling a step budget across
datasets by ratio alone is the specific mistake, and it is the one worth remembering.

What saves the section is that the measurements were arranged to settle the question either way,
so the wrong prediction cost nothing. The diagnostic arm is the reason the conclusion is positive
rather than merely permissive: at ten times the learning rate the loss is 14% lower and the
cancellation is identical, so the prescribed configuration was adequate rather than just survivable.

The brief permits skipping a second hyperparameter configuration, so the diagnostic arm is not a
required model. It runs anyway, because "the learning rate was too low for this step budget" is a
claim, and the only way to turn it into evidence is to change exactly that one number and nothing
else: same seed, same cached latents, same architecture, same 50 epochs, same batch, learning
rate 2e-4 instead of 2e-5. Running it in the same session as the prescribed configuration means
the comparison exists whichever way the prescribed run goes, and no second booking is needed.

The comparison is reported as a table at the end, and the number to read is not the loss but the
share of the chain's amplification each arm cancels. Zero means the model predicts nothing and
the decoder is handed a latent two hundred times too large; one hundred percent means it holds
the latent at the training scale. The smoke run managed 2.5% after 32 optimiser steps.

## Verification before the first Colab run

Every code cell was syntax-checked, and the parts I wrote rather than downloaded — the schedule,
the U-Net, the training step, the guidance sampler and the reporting — were executed end to end
on this Mac against synthetic latents with a stubbed VAE, since `diffusers` is not installed
locally. That pass caught four things worth fixing:

- `numpy` and `matplotlib` were imported inside a figure cell, so later cells silently depended
  on a plotting cell having run. Both now live in the imports cell.
- The cached latents were being fed through a `DataLoader` with two worker processes, which for
  tensors already resident in memory only adds inter-process copies. The latents now live on the
  GPU and are indexed there, which removes the host transfer from all 23,000 steps.
- The check that the null label changes the network's output compared two zero tensors and proved
  nothing, because `conv_out` is zero-initialised by design. It now taps the last hidden state
  through a forward hook, where swapping the label moves the activations by 0.37 mean absolute
  and nudging the timestep by one moves them by 0.016.
- The VAE decoder expands back to 128x128, so decoding a batch of 64 at once is a plausible
  out-of-memory on a 16 GB card. Decoding is now chunked.

Two sanity checks came out of that pass and are worth recording because they confirm the
schedule and the initialisation independently. The signal-to-noise ratio crosses 1 at t = 259,
which is exactly where alpha-bar crosses 0.5, as it must since SNR = alpha-bar / (1 - alpha-bar).
And the untrained network's loss sits at 0.992, within one percent of the 1.0 that a
zero-initialised output layer must produce when the target is unit-variance noise.

The U-Net comes to 14.28M parameters with levels at 16, 8 and 4, self-attention at 16 and at the
4x4 bottleneck, and 11 label embedding rows.

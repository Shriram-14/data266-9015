# AI Use — HW9

Shriram Dundigalla · SJSU ID 019099015

## 1. Which parts did you use an assistant for, and which did you write yourself?

I used Cursor as an assistant throughout. The split is by kind of work rather than by file.

**Mine, and decided before any code existed: the three interpretation calls the brief forces.** The
assignment specifies values but not the choices that make those values consistent, and getting
those wrong would have produced a notebook that ran and measured the wrong thing.

- The brief asks for self-attention at 16x16. `sd-vae-ft-mse` downsamples by 8, so the input has to
  be 128x128, so FashionMNIST's 28x28 has to be upscaled and its single channel replicated to
  three. The resolution is not a free parameter, it is forced by the two requirements together, and
  with multipliers (1, 2, 4) the levels land at 16, 8, 4, which puts attention at the top level and
  the bottleneck at 4x4. No other input size reaches the architecture described.
- The brief says "input: 1-channel image (FashionMNIST)" for the denoiser. Taken literally that is
  pixel diffusion, not latent diffusion, and it contradicts the rest of the assignment. A denoiser
  on SD-VAE latents takes 4 channels. I read the bullet as describing the dataset and built the
  4-channel denoiser the assignment actually requires.
- The conditioning is described two ways: the opening paragraph says cross-attention, the bullet
  list says label embeddings combined with time embeddings. I implemented both, because they are not
  alternatives. The summed embedding is injected into every residual block, and one cross-attention
  block at the bottleneck takes the label as keys and values. The detail I had to decide is that the
  label is projected to 4 tokens rather than 1: with a single context token the softmax is over one
  key, the attention weight is identically 1, and the block degenerates into a learned bias.

**Mine: the experimental design, which is where the value is.** The graded tasks are specified
tightly enough that there is little judgement in implementing them. What is not specified is how to
tell whether the thing works, and that is the whole assignment. A noise-prediction MSE of 0.095
means nothing on its own. So I asked what the number would be if the model had learned nothing, and
built a reference: simulate the full 1000-step reverse chain with the model replaced by eps = 0,
which gives 220.01, and express the real run's final latent scale as the fraction of that
amplification the denoiser cancels. 0% is a model predicting nothing, 100% holds the latent at the
training scale. That metric is the reason this write-up can say something definite rather than
hedging about a loss curve. The diagnostic arm is the same instinct: hold the data, seed,
architecture, schedule, step budget and the single `train()` function fixed and change only the
learning rate, so the comparison is attributable to one variable.

**Mine: the decision to encode once and cache.** The VAE is the expensive component, and running it
inside the training loop would have multiplied a 429-second encoding pass by 50 epochs. Caching
60,000 latents costs 235 MB and lets the 23,400 optimiser steps index a GPU-resident tensor.

**Assistant-heavy: boilerplate.** The sinusoidal time embedding, the residual and attention block
plumbing, the matplotlib layout for eight figures, the `nbformat` script that assembles the
notebook, and the table formatting in `METRICS.md`. `METRICS.md` is generated from `results.json`
rather than typed, specifically so no number in it can be a transcription error.

**Collaborative, and the part I checked hardest: the measurements.** Model code is easy to verify
because shapes and assertions catch mistakes immediately. Measurements are where something can look
entirely reasonable and be wrong, and that is where everything went wrong in this assignment. Four
separate problems, all of the same class:

- The float16 sampling default, which is question 2 below.
- The assistant's own analysis of the reverse chain gave 157x as the ceiling for an untrained
  model. The trace then ended at 215.55, above the stated ceiling, which cannot happen if the
  ceiling is right. Simulating the chain with eps = 0 showed why: 157 is `1/sqrt(alpha_bar_T)` and
  applies only to the *initial* latent, while the posterior noise injected at every step is also
  amplified by the remainder of the chain. The true endpoint is 220. So 215.55 was not a mild
  divergence, it was 97.5% of the way to a model that had learned nothing. The correct number
  changed the conclusion, which is why it mattered.
- The check that the label reaches the network printed `0.0000`. It compared network outputs with
  the label swapped, and `conv_out` is zero-initialised by design, so it compared two zero tensors
  and would have printed `0.0000` for a network with the conditioning entirely disconnected. It is
  now a forward hook on the last hidden state and asserts both effects are non-zero; the committed
  run reports 0.3601 for the label and 0.0162 for a one-step change in t.
- The training checkpoint was written to a fixed filename while only the latent cache was keyed by
  the smoke flag. `/content` survives a kernel restart, so my 2-epoch smoke checkpoint, fitted to a
  2,048-image slice, would have been loaded by the graded 50-epoch run: 48 epochs from smoke
  weights instead of 50 from scratch, two meaningless points prepended to the loss curve, and no
  error raised anywhere. This one never cost me anything, because I went looking for re-run hazards
  before booking the GPU rather than after. Checkpoints are now keyed by `RUN_KEY`, and I wrote a
  four-case test for it. That test immediately caught a second bug of my own: wall clock, step
  count, skipped AMP steps and peak memory were measured per invocation, so a resumed run reported
  *less* elapsed time than the session before it. All four now accumulate in the checkpoint. The
  committed run depends on that fix, because an earlier Colab session died and both arms resumed
  from epoch 50; without it the headline timings would have read as near-zero.

**Mine: a prediction that was wrong, recorded rather than quietly dropped.** I argued repeatedly
that 50 epochs at lr 2e-5 would badly underfit, reasoning that the reference DDPM trains for
800,000 steps at 2e-4 and this run is 23,400 steps at 2e-5, around 340x less optimisation. The run
reached 0.09522 against the 1.0 a model predicting zero noise scores, and cancels 100.0% of the
chain's amplification. What my comparison ignored is the target: DDPM learns 256x256 natural
images, this learns 4x16x16 latents of greyscale clothing on black backgrounds. The step count that
matters is relative to task difficulty, and I had an analogy rather than a measurement of it. The
diagnostic arm is what settles it: at 10x the learning rate the loss is 14% lower and the
cancellation is identical, so the prescribed configuration was adequate and not merely survivable.

**Mine: every number in `METRICS.md`, `RUN_LOG.txt` and the notebook's write-up cell** is read off
my own executed run through `results.json`, and the interpretation is my reading of my own figures.
That includes one error I found in my own figure after the run and chose to record instead of
hide: figure 6's caption says w=0 is unconditional, and it is not. Under
`eps = (1+w) eps_cond - w eps_uncond`, w=0 leaves `eps = eps_cond`, the conditional model with no
guidance applied, and only w=-1 drops the label. It is corrected in section 7 of `METRICS.md` and
in the notebook's write-up, with the arithmetic that relates the brief's w to the guidance scale
most code uses, `s = 1 + w`. I left the figure as executed rather than re-running it, so the
committed notebook is the run that actually happened.

## 2. Name one specific thing the assistant produced that was wrong. Paste the wrong output.

The assistant had the sampler running under float16 autocast, the same precision as training. That
is the obvious choice and it is wrong, for a reason specific to diffusion sampling. It did not fail
quietly: on the first Colab pass every generated pixel came back NaN, and the sample-statistics
cell died trying to histogram them. This is the output, pasted from that run:

```
/usr/local/lib/python3.13/dist-packages/matplotlib/axes/_axes.py:7065: RuntimeWarning: All-NaN slice encountered
  xmin = min(xmin, np.nanmin(xi))
/usr/local/lib/python3.13/dist-packages/matplotlib/axes/_axes.py:7066: RuntimeWarning: All-NaN slice encountered
  xmax = max(xmax, np.nanmax(xi))
---------------------------------------------------------------------------
ValueError                                Traceback (most recent call last)
/tmp/ipykernel_5161/2577696699.py in <cell line: 0>()
     14 fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
     15 ax[0].hist(real.flatten().numpy(), bins=60, alpha=0.6, density=True, label="real")
---> 16 ax[0].hist(fake28.flatten().numpy(), bins=60, alpha=0.6, density=True, label="generated")
     17 ax[0].set_xlabel("pixel intensity"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
     18 ax[0].set_title("intensity distribution")

5 frames
/usr/local/lib/python3.13/dist-packages/numpy/lib/_histograms_impl.py in _get_outer_edges(a, range)
    321         first_edge, last_edge = a.min(), a.max()
    322         if not (np.isfinite(first_edge) and np.isfinite(last_edge)):
--> 323             raise ValueError(
    324                 "autodetected range of [{}, {}] is not finite".format(first_edge, last_edge))
    325

ValueError: autodetected range of [nan, nan] is not finite
```

## 3. How did you find out? What did the failure look like?

The crash above is where it surfaced, but the crash is the least informative part of it. What made
it diagnosable was which figures had already rendered. Figures 1 and 2 came out correctly in the
same run, and both of them decode real encoded latents through the same VAE in the same precision.
So the decoder was not broken and the VAE weights were not corrupt. Only the *sampled* latents
produced NaN, which narrowed it to the reverse chain.

From there it is arithmetic. Each reverse step divides the latent by `sqrt(alpha_t)`, so over 1000
steps the chain multiplies it by `1/sqrt(alpha_bar_T)` = 157. Nothing in the update opposes that
growth except the eps subtraction, so an accurate denoiser holds the latent near unit scale and an
inaccurate one lets it inflate. A U-Net's attention logits scale with the square of its input, so a
latent at 157 puts the internals past float16's maximum of 65,504. The first overflow becomes an
inf, inf minus inf becomes NaN, and one NaN in a latent reaches every pixel through the decoder's
convolutions. Training never encounters this because its inputs are real encoded latents at unit
scale; only sampling walks the latent out to a scale float16 cannot hold.

Two things confirmed the mechanism rather than just the story. `sd-vae-ft-mse` ships
`force_upcast: true` in its own config, which is its authors stating that float16 is unsafe for
this VAE — the notebook now prints that flag so the claim is visible rather than asserted. And the
smoke run's trace ended at 215.55 with `max|eps|` of 0.107, which is a model emitting almost
nothing while the chain ran away unopposed, exactly the predicted shape.

The part that bothered me most is what this failure looks like if you are not watching for it. A
notebook full of NaN reads as a crash, a bug, something to retry. It is actually a correct
measurement of an undertrained model, reported in a form that destroys the measurement. Had the
graded run underfitted the way I expected, I would have had a blank notebook and no way to say
whether the cause was the model or the arithmetic.

## 4. What did you change, and why does your version work?

Three changes, because the precision question has three different answers depending on which pass
is being run.

- **The VAE weights stay float32.** Encoding still runs under float16 autocast, because that pass
  is well conditioned and it is the one that happens 60,000 times. Decoding runs in pure float32,
  because decoding is where the overflow occurs and it only happens a few hundred times. The
  precision is in the latent cache filename, so this change invalidated the old cache
  automatically instead of silently mixing latents from two different encoders.
- **Sampling runs in float32.** Over 1000 reverse steps that cost 67 seconds for 64 images, which
  is 0.019 GPU-hours out of the run's 2.218, under 1% of the budget. Trading that for a
  measurement that cannot be destroyed by its own arithmetic is not a close call.
- **The sampler reports its own divergence instead of crashing on it.** It traces the latent scale
  every 100 steps, records the first non-finite timestep, and the statistics and figures report the
  finite fraction rather than failing on it. A diverged run now produces a number and a readable
  figure instead of a traceback.

Why this version works is a claim I can point at evidence for rather than argue. The committed run
reports `first non-finite step: None` and a finite pixel fraction of 1.0000, so nothing overflowed.
The trace never rises above 1.278 at any of the eleven logged steps, against 220.01 for a chain
driven by eps = 0, which is the 100.0% cancellation figure. And `max|eps|` stays between 2.6 and
4.9 throughout instead of the smoke run's 0.107, so the model is making large input-dependent
predictions rather than the constant that would also hold the latent steady.

The wider lesson, and the one I would take to the next assignment, is that the fix was not really
about float16. It was about the fact that I had no way to tell a broken pipeline from a working
pipeline measuring a bad model. Adding the eps = 0 reference chain cost a few seconds of compute
and is what turned "the images look wrong" into "the denoiser cancels 2.5% of the amplification, so
it has learned almost nothing yet". That reference is also placed before training in the notebook,
not next to the sampler, because it depends only on the noise schedule — so it is checked in
seconds rather than after an hour of training.

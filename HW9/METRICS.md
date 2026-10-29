# Metrics — HW9

Shriram Dundigalla · SJSU ID 019099015

Every number below is read off the committed run of `hw9_latent_diffusion.ipynb` through
`results.json`, which the notebook's final cell wrote from that same run. Personal parameters:
SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3,
CLS_A = 5 (sandal), CLS_B = 7 (sneaker).

## Configuration and budget

| | |
|---|---|
| VAE | `stabilityai/sd-vae-ft-mse`, 83,653,863 parameters, frozen |
| input resolution | 128x128, 3 channels |
| latent shape | 4x16x16 |
| latent scaling factor s | 0.18215 |
| diffusion steps T | 1000 |
| noise schedule | beta linear, 0.0001 to 0.02 |
| base channels / multipliers | 64 / (1, 2, 4) |
| self-attention resolutions | [16] plus the 4x4 bottleneck |
| label embedding rows | 11 (10 classes + null at index 10) |
| label dropout probability | 0.1 |
| epochs | 50 |
| learning rate, prescribed arm | 2e-05 |
| learning rate, diagnostic arm | 0.0002 |
| batch size | 128 |
| steps per epoch | 468 |
| optimiser | AdamW |
| guidance scale w | 3.0 |
| samples generated | 64 |
| dataset | FashionMNIST, 60,000 train / 10,000 test |
| device | Tesla T4, 15360 MiB, compute capability 7.5 |
| software | torch 2.11.0+cu130, diffusers 0.42.0, python 3.13.16 |

Everything in that table is the configuration the brief prescribes. The only addition is the
diagnostic arm at lr 0.0002, which exists to make the prescribed learning rate a
measured choice rather than an assumed one. Nothing was tuned to improve the results.

A note on resolution, because it is forced rather than chosen. `sd-vae-ft-mse` downsamples by 8,
and the brief asks for self-attention at 16x16, so the input has to be 128x128. FashionMNIST is
28x28, so it is upscaled bicubically and its single channel replicated to three. The multipliers
(1, 2, 4) then place the levels at [16, 8, 4], which puts attention at the top
level and the bottleneck at 4x4. No other input size
reaches the architecture the brief specifies.

## 1. VAE compression and the reconstruction floor

| quantity | value |
|---|---|
| images measured | 256 |
| MSE in the VAE's own space, 3x128x128 in [-1,1] | 0.000675 |
| MSE against the original 1x28x28 in [0,1] | 0.002235 |
| MSE if the scaling is never undone before decoding | 0.3473 |
| cost of forgetting to unscale | 515x |
| pixels per image | 49,152 |
| latent values per image | 1,024 |
| compression factor | 48x |

`stabilityai/sd-vae-ft-mse` reports `scaling_factor` = 0.18215 in its own config,
which agrees with the brief to all five digits, so s is the checkpoint's constant and not an
arbitrary choice.

0.002235 is a floor on everything downstream. Every image in this assignment
comes out of this decoder, so no sample can be closer to a real garment than the decoder's own copy
of a real garment is. Figure 1 shows the round trip, including the fine mesh weave on the shirt,
which survives.

## 2. Latent statistics, and what the scaling factor actually does

| quantity | value |
|---|---|
| mean posterior sigma | 0.0006 |
| std of the raw latents | 6.9820 |
| std after multiplying by 0.18215 | 1.2718 |
| mean after scaling | -0.0432 |
| non-finite values in the cached latents | 0 |

The scaling factor does not standardise this dataset. 6.982 times
0.18215 is 1.2718, which is
27% wider than the unit variance
`q(z_t|z_0) = N(sqrt(alpha_bar) z_0, (1 - alpha_bar) I)` assumes. The constant was calibrated on
natural images, and this is greyscale clothing upscaled from 28x28, so the mismatch is inherited
from reusing a pretrained component outside its original domain rather than from an error. It means
the signal term in the forward process is louder than the schedule's design point and the effective
SNR at every t sits slightly above nominal. The run converged regardless, and changing the constant
would disagree with both the brief and the checkpoint, so it stands.

Mean posterior sigma of 0.0006 says the encoder is effectively
deterministic on this data. It is a distribution in principle, but sampling from it during training
adds almost nothing; all the variance that matters comes from the diffusion noise.

## 3. Forward diffusion

| quantity | value |
|---|---|
| alpha_bar at t = 0 | 1.000000 |
| alpha_bar at t = 200 | 0.659039 |
| alpha_bar at t = 500 | 0.078587 |
| alpha_bar at t = 800 | 0.001532 |
| alpha_bar at t = 1000 | 0.000040 |
| SNR crosses 1 at | t = 259 |
| alpha_bar crosses 0.5 at | t = 259 |

The last two rows are computed independently and have to agree, since
SNR = alpha_bar / (1 - alpha_bar). That they both land on
t = 259 is a correctness check on the schedule, not a separate finding.

The visualised timesteps are poorly spaced for the purpose. In figure 2 the garment is clear at
t = 0, degraded but identifiable at t = 200, and gone at t = 500. Since alpha_bar is already
0.0786 at t = 500, the frames at 500, 800 and 1000 are all
saturated noise and differ only by the random draw. Three of the five prescribed timesteps sample
the same regime, while the transition that carries the information, roughly t = 100 to t = 400,
gets one frame.

## 4. The network

| quantity | value |
|---|---|
| parameters | 14,283,524 |
| level resolutions | [16, 8, 4] |
| self-attention at | [16] and the 4x4 bottleneck |
| cross-attention | bottleneck only, over 4 label tokens |
| label embedding rows | 11 |
| swapping the label moves the last hidden state | 0.3601 mean abs |
| nudging t by one moves it | 0.0162 mean abs |

Both conditioning numbers are asserted non-zero in the notebook. They are measured on the last
hidden state and not on the output, because `conv_out` is zero-initialised by design, so comparing
network outputs at initialisation compares two zero tensors and proves nothing. An earlier version
of that check did exactly that and reported `0.0000` as if it were a result.

The label reaches the network two ways. Its embedding is summed with the time embedding and
injected into every residual block, which is what the brief's bullet list specifies, and it is also
projected to 4 tokens that serve as keys and values for one cross-attention block
at the bottleneck, which is what the brief's opening paragraph describes. 4 tokens
rather than 1 because with a single context token the softmax is over one key, the attention weight
is identically 1, and the block collapses into a learned bias.

## 5. Training

| quantity | value |
|---|---|
| steps | 23,400 |
| wall clock | 61.9 min |
| throughput | 806 latents/s |
| peak GPU memory | 2.58 GB |
| loss, epoch 1 | 0.67570 |
| loss, epoch 50 | 0.09522 |
| loss of a model predicting zero noise | 1.0 |
| AMP steps skipped by the grad scaler | 5 |
| latent cache | 235 MB, resident on the GPU: True |
| encoding time, one pass over 60,000 images | 429s (140 img/s) |
| encoding peak memory | 1.35 GB |

The targets are unit normal, so a denoiser that predicts zero noise scores exactly 1.0. The final
loss of 0.09522 is therefore roughly a
10.5x improvement on predicting nothing.

Loss at the checkpointed epochs:

| epoch | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| loss | 0.67570 | 0.28150 | 0.16375 | 0.12536 | 0.11179 | 0.10308 | 0.09919 | 0.09835 | 0.09522 |

98% of
the total drop happens in the first 16 epochs. The last five epochs average
0.09542 against 0.09660 for the five
before, a 1.22%
improvement. That is flat. The run is converged, not truncated.

The latents are encoded once, cached, and held on the GPU, so the 23,400 optimiser steps
index a resident tensor with `torch.randperm` and never touch the VAE or a host transfer. Running
the VAE inside the training loop would have multiplied the 429s encoding
cost by 50.

## 6. Sampling, and the number that reads out denoiser quality

| quantity | value |
|---|---|
| samples | 64 |
| reverse steps | 1000 |
| guidance scale | 3.0 |
| precision | float32 |
| wall clock | 67s (67 ms per reverse step) |
| peak GPU memory | 2.14 GB |
| std of the final latent | 1.2781 |
| std of the training latents | 1.2718 |
| where a chain driven by eps = 0 ends | 220.01 |
| fraction of the chain's growth the denoiser cancels | 100.0% |
| first non-finite step | None |
| fraction of finite generated pixels | 1.0000 |

A loss of 0.09522 is hard to interpret on its own, so this is the measurement the
assignment actually turns on. The reverse chain multiplies the latent by
`prod 1/sqrt(alpha_t)` = `1/sqrt(alpha_bar_T)` = 157x,
and the posterior noise injected at each step is amplified by the remainder of the chain on top of
that. Simulating the chain with the model replaced by eps = 0 ends at
220.01, so that, not 157, is the endpoint for a model that has learned
nothing. Nothing opposes the growth except the eps subtraction, which makes the final latent scale
a direct readout of denoiser quality:

> cancelled = (zero_eps_std - final_std) / (zero_eps_std - training_latent_std)

0% is a model predicting nothing and 100% holds the latent at the scale the training latents sat
at. This run reports 100.0%. For contrast, the two-epoch
smoke run on a 2,048-image slice reached 2.5%.

The trajectory, logged every 100 steps:

| t | 999 | 900 | 800 | 700 | 600 | 500 | 400 | 300 | 200 | 100 | 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| std of z | 1.000 | 0.994 | 1.003 | 1.003 | 1.006 | 1.027 | 1.064 | 1.115 | 1.187 | 1.247 | 1.278 |
| max abs eps | 4.33 | 4.54 | 4.86 | 4.63 | 4.65 | 4.40 | 4.51 | 4.52 | 4.54 | 3.84 | 2.58 |

`max abs eps` stays between 2.6 and
4.9 throughout, which rules out the degenerate solution
of predicting a constant. The same smoke run reported 0.107.

Sampling runs in float32 deliberately. The U-Net's attention logits scale with the square of its
input, so a latent that inflates toward 220 puts the internals past
the float16 ceiling of 65,504, and the first overflow becomes an inf and then a NaN in every pixel.
This happened on the first smoke run. In float16 that failure reads as a crash rather than as a
measurement of an undertrained model, which is why the precision choice is a measurement decision
and not an optimisation. `sd-vae-ft-mse` also ships `force_upcast: true`, so its own authors flag
float16 as unsafe for it.

## 7. Classifier-free guidance

| quantity | value |
|---|---|
| w = 0.0 | latent std 1.2859, image std 0.5680, 100% finite |
| w = 3.0 | latent std 1.2601, image std 0.7207, 100% finite |
| w = 7.5 | latent std 1.2522, image std 0.7569, 100% finite |

Guidance trades latent scale for image contrast, monotonically over the range tested. Visually w=0
is flatter and murkier, w=3.0 has the cleanest silhouettes, and w=7.5 begins to
overshoot: dark blotches on the t-shirt and the trouser losing the gap between its legs. The
prescribed w=3.0 looks like a sensible operating point.

**Correction to figure 6.** Its caption says w=0 is unconditional, and that is wrong. Under
`eps = (1+w) eps_cond - w eps_uncond`, w=0 leaves `eps = eps_cond`, the conditional model with no
guidance applied; only w=-1 discards the label. Comparing with the more common form
`eps = eps_uncond + s(eps_cond - eps_uncond)` gives s = 1 + w, so the three rows are guidance
scales 1, 4 and 8.5 in the usual convention and none of them is unconditional. The brief's
w = 3.0 is the same strength as a guidance scale of 4 elsewhere. The sampler is correct
and does compute a conditional and an unconditional prediction at every one of the
1000 steps; the error is in the row label.

## 8. Sample quality

| quantity | real | generated |
|---|---|---|
| mean | 0.2887 | 0.3178 |
| std | 0.3520 | 0.3601 |
| frac_near_zero | 0.5304 | 0.4817 |
| mean_per_image_std | 0.3228 | 0.3187 |
| frac_flat_images | 0.0000 | 0.0000 |

Close but consistently offset. The generated samples are brighter, with a smaller fraction of
near-zero pixels, which is what guidance at w=3.0 would be expected to do. Figure 7
localises it: real FashionMNIST has a spike at exactly 1.0 that the samples do not reproduce, they
peak around 0.85 instead, so the decoder never quite reaches saturated white. The per-image
contrast panel shows generated mass between 0.10 and 0.20 where no real image sits. `frac_flat_images`
is 0.0000 for both, so this is a calibration offset and not mode
collapse.

Per-class, the failures are the ones this dataset always produces: shirt, t-shirt, pullover and
coat overlap, and several samples labelled shirt would pass for a pullover. The two classes the
personal parameters single out are cleanly separated; all eight sandals are low open shapes with
visible straps and all eight sneakers are closed shoes with a defined sole. One of the
64 samples is an outright failure, the dress in the fifth row, and two or three bags
lost their handle.

That single bad dress is also the only sample in the grid with visible colour, which turns out to
be useful. The inputs are greyscale replicated across three channels, so every real decode is
achromatic, and the decoder's three output channels only disagree on latents off the training
manifold, exactly as in the noise panels of figure 2. Chromaticity is therefore a free detector for
failed samples here, requiring no threshold to be chosen, and mean channel disagreement per sample
would be the cheapest automatic screen if this were scaled up.

## 9. One variable changed: the learning rate

| | prescribed | diagnostic |
|---|---|---|
| learning rate | 2e-05 | 0.0002 |
| epochs | 50 | 50 |
| steps | 23,400 | 23,400 |
| loss, epoch 1 | 0.67570 | 0.21061 |
| final loss | 0.09522 | 0.08169 |
| wall clock | 61.9 min | 62.9 min |
| peak GPU memory | 2.58 GB | 2.92 GB |
| growth cancelled | 100.0% | 100.0% |

Everything except the learning rate was held identical: same data, same seed, same architecture,
same schedule, same step budget, same single `train()` function. So the gap is attributable to the
learning rate and to nothing else.

The diagnostic arm reaches 0.08169, which is
14% lower, and figure 8 shows its curve below
the prescribed one for the entire run. But it is also flat by epoch 20 and it cancels the same
100.0%. The higher learning rate buys faster convergence
to a slightly better optimum, not a different outcome. The conclusion is that the prescribed
hyperparameters were adequate, and the control is what makes that a measurement rather than an
assumption.

I had predicted the opposite. My reasoning was that the reference DDPM trains for 800,000 steps at
2e-4 while this is 23,400 steps at 2e-05, roughly 340x less optimisation, so the
prescribed arm would badly underfit. What that comparison ignores is the target: DDPM learns
256x256 natural images, this learns 4x16x16 latents of
greyscale clothing on black backgrounds, a far smaller and more repetitive distribution. The step
count that matters is the one relative to task difficulty, and I had an analogy rather than a
measurement of it.

## 10. Cost

| quantity | value |
|---|---|
| VAE encoding | 0.119 GPU-hours |
| U-Net training, prescribed arm | 1.032 GPU-hours |
| sampling | 0.019 GPU-hours |
| diagnostic arm | 1.048 GPU-hours |
| total measured | 2.218 GPU-hours |

All of it on one Tesla T4. The run is launch-bound rather than compute-bound: a forward and
backward pass at batch 128 is 386.6 GFLOP measured with
`torch.utils.flop_counter.FlopCounterMode`, and at the observed
6.3 steps/s that is
2.43 TFLOP/s against the T4's roughly 65
TFLOP/s float16 peak, so about
4% of the card. A
14M-parameter U-Net on 16x16 latents is a long
chain of small kernels, and kernel launch overhead dominates. That is why a faster card buys much
less than its peak ratio suggests, and it is the reason this stayed on a T4.

## 11. Reproducibility

Seeds are set from SEED = 9015 for the dataset slice, the training shuffle, the latent
cache and the sampler. `RUN_KEY` = `full_e50_b128` keys every checkpoint by smoke flag, epoch
count and batch size, so a checkpoint from one configuration cannot be silently resumed by another.
That matters on Colab specifically, because `/content` survives a kernel restart: an earlier version
wrote to a fixed filename and would have let a 2-epoch smoke checkpoint be picked up by the graded
50-epoch run, without raising anything.

Wall-clock totals, step counts, skipped AMP steps and peak memory are accumulated in the checkpoint
rather than measured per invocation, so re-running a training cell reports the whole run instead of
the few milliseconds it spent finding nothing to do. The committed run exercises this: it resumed
both arms from their epoch-50 checkpoints after an earlier session ended, and the times in the table
above are the accumulated totals.

# HW9 measured summary

card: Tesla T4, uuid GPU-26d2eef8-a640-1155-a72e-dcfd4da679f3, driver 580.82.07
torch 2.11.0+cu130, diffusers 0.42.0, run 2026-10-29T03:40:28+00:00
smoke mode: False

| quantity | value |
|---|---|
| images encoded | 60,000 at 128x128 |
| latent shape | 4x16x16, compression 48x |
| VAE reconstruction MSE (VAE space) | 0.000675 |
| VAE reconstruction MSE (28x28 original) | 0.002235 |
| MSE if scaling is not undone | 0.3473 |
| latent std, unscaled then scaled | 6.982 -> 1.272 |
| encoding time | 429s (140 img/s) |
| latent cache on disk | 235 MB |
| U-Net parameters | 14,283,524 |
| self-attention resolutions | [16] plus the 4x4 bottleneck |
| training | 50 epochs, lr 2e-05, batch 128, 23,400 steps |
| final training loss | 0.09522 |
| training wall clock | 61.9 min (806 latents/s) |
| training peak memory | 2.58 GB |
| sampling | 64 images, w=3.0, 1000 steps, 67s in float32 |
| sampling peak memory | 2.14 GB |
| final latent std | 1.28, against 1.27 for training latents |
| a zero-prediction chain ends at | 220.01 |
| growth the denoiser cancels | 100.0% |
| finite generated pixels | 1.0000 |
| total measured GPU-hours | 2.218 |
| diagnostic arm, lr 0.0002 | final loss 0.08169, cancels 100.0%, 62.9 min |

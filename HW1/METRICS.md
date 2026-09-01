# HW1 metrics — Shriram Dundigalla

SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5, CLS_B = 7.

## Configurations

| Model | Hidden layers | Learning rate | Epochs |
|---|---|---:|---:|
| Baseline | [64, 32] | 0.001 | 30 |
| Modified (HP_ID 3) | [64, 32] | 0.0003 | 30 |

Adam, batch size 32, and one stratified 70/15/15 split built with `random_state = 9015`
giving 531 / 114 / 114 rows. The scaler is fitted on the training rows only. Each model is
trained at seeds 9015, 9016 and 9017.

## Test accuracy over three seeds

| Framework | Model | Mean | Std |
|---|---|---:|---:|
| PyTorch | baseline | 68.42% | 0.88% |
| PyTorch | modified (HP_ID 3) | 71.93% | 1.52% |
| TensorFlow | baseline | 69.59% | 1.01% |
| TensorFlow | modified (HP_ID 3) | 71.93% | 1.75% |

65.3% of the rows carry label 1, so predicting that class alone would score 65.3%.

## Loss curves, seed 9015

| Framework | Model | Best validation loss | At epoch | Final validation − training |
|---|---|---:|---:|---:|
| PyTorch | baseline | 0.4863 | 10 | +0.1260 |
| PyTorch | modified | 0.4868 | 28 | +0.0585 |
| TensorFlow | baseline | 0.4879 | 6 | +0.1656 |
| TensorFlow | modified | 0.4864 | 21 | +0.0677 |

Both baselines bottom out early and then drift upward while training loss keeps falling,
ending with the larger gap. The modified models descend more slowly, reach their minimum
near the end of the run, and finish with a much smaller gap. The modified model is the
better of the two, and the baseline is mildly overfitting after its early minimum.

## CUDA timings

Tesla T4 on Colab, compiled for `sm_75` with CUDA 12.8. Kernel and transfer times are CUDA
event measurements averaged over three repetitions after one untimed warmup.

| Matrix size | CPU (ms) | GPU kernel (ms) | H2D+D2H (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 256 | 6.64 | 0.11 | 0.25 | 18.2x |
| 1024 | 326.40 | 5.79 | 2.71 | 38.4x |
| 4096 | 22099.78 | 190.14 | 47.19 | 93.1x |

Every size matched the CPU result, with the largest absolute difference 4.3e-6 at 4096.

The GPU was already faster at 256, the smallest size measured, so the crossover lies below it
and I did not observe it. At 256 the transfers cost more than the kernel, 0.25 ms against
0.11 ms, while at 4096 the kernel dominates at 190 ms against 47 ms of transfers, which is why
the speedup grows from 18x to 93x.

`nvprof` at size 1024 separates the kernel from the transfers as follows, over the warmup pass
plus three timed repetitions:

| GPU activity | Share | Total time | Calls |
|---|---:|---:|---:|
| `matmul_tiled` | 69.90% | 19.224 ms | 4 |
| `[CUDA memcpy HtoD]` | 22.25% | 6.118 ms | 8 |
| `[CUDA memcpy DtoH]` | 7.85% | 2.159 ms | 3 |

## Error / failure analysis

Training behaviour: the baseline overfits. Its validation loss bottoms out at epoch 10 in
PyTorch and epoch 6 in TensorFlow and then rises while training loss keeps falling. The
modified model at lr 0.0003 avoids that, reaching its minimum late in the run at epochs 28
and 21 and finishing with a much smaller validation − training gap, 0.0585 and 0.0677
against 0.1260 and 0.1656.

CUDA numerical correctness: every size matched the CPU result to within 4.3e-6. The error
grows with N because more floating-point additions accumulate per output element. A kernel
that was fast but wrong would be caught by this check rather than reported as a speedup.

Non-determinism and limitations: the two frameworks are not expected to agree even at equal
seed values, because their initialisers and optimizer implementations differ. With 114 test
rows a single row is about 0.9% of accuracy, so differences of a point or two should not be
over-interpreted. The CUDA numbers are one measurement on one Colab T4.

A failure I actually hit: `FileNotFoundError: 'matmul'` when running the compiled binary as a
bare command name, fixed by invoking `./matmul` so it resolves as a relative path instead of
a `PATH` lookup. Written up in AI_USE.md.

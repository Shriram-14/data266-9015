# HW2.5 Metrics

GPU: NVIDIA GeForce RTX 3060 Laptop GPU

GPU UUID: GPU-4d94d278-1927-ba26-f15c-ec2a15682a2c

VRAM: 6144 MiB

## Table HW2.5.1 — Summary table

| Measurement | Your GPU | Notes |
|---|---:|---|
| Peak achieved TFLOPS (BF16) | 14.566 | N=4096 |
| % of theoretical peak (BF16) | 13.92% | Theoretical peak: 104.632 TFLOPS |
| Effective bandwidth (GB/s) | 269.54 | 80.22% of nominal 336 GB/s |
| Naive attention OOM length | Between 57,344 and 61,440 | 57,344 succeeded; 61,440 failed |
| Fused attention OOM length | Greater than 2,097,152 | No OOM observed at the largest tested length |
| Steady-state / peak throughput | 72.99% | Final 5 minutes compared with first 30 seconds |
| Throttle onset | 51.0 seconds | Possible clock reduction near 87 C |

## Part B

The FP8 datatype was exposed by PyTorch, but FP8 matrix multiplication failed
with `addmm_cuda not implemented for 'Float8_e4m3fn'`.

The measured precision results are stored in `precision_results.csv`.

## Part C

The elementwise FP32 addition reached 269.54 GB/s,
which is 80.22% of the nominal 336 GB/s bandwidth.

The elementwise addition had an arithmetic intensity of 0.0833 FLOPs/byte.
The FP16 matrix multiplication had an arithmetic intensity of 2730.67
FLOPs/byte. The roofline boundary was approximately 311.41 FLOPs/byte, so
the addition was memory-bound and the matrix multiplication was compute-bound.

## Part D

The naive attention implementation succeeded at sequence length 57,344 and
failed at 61,440. The fused implementation succeeded through 2,097,152,
which was the largest tested length.

The fitted naive memory curve was:

`peak memory = 3.8233e-6 * sequence_length^2 + 12.8955 MB`

The fused implementation avoided materializing the complete sequence-by-
sequence attention matrix, so its memory usage grew much more slowly.

## Part E

The 20-minute sustained-load run reached a temperature range of
74.0 C to
89.0 C.

Peak throughput during the first 30 seconds was
26.377 TFLOPS. Average throughput during the final five
minutes was 19.252 TFLOPS, or
72.99% of the initial peak.

The power limit was reported as unavailable by `nvidia-smi`.

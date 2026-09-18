# HW2.5 Metrics

GPU: NVIDIA GeForce RTX 3060 Laptop GPU  
UUID: GPU-4d94d278-1927-ba26-f15c-ec2a15682a2c  
Step 0: SID4=9015, SEED=9015  
Driver: 596.36; CUDA runtime: 12.6; VRAM: 6144 MiB

## Part A — Provenance
Architecture: NVIDIA Ampere (GA106)  
Memory: GDDR6, 192-bit, 14.0 GT/s, 336.0 GB/s nominal  
Tensor cores: 3rd generation  
Reduced precisions: TF32, FP16, BF16; FP8 attempted in software  
Power-limit lines: Current Power Limit                            : 115.00 W; Requested Power Limit                          : N/A; Default Power Limit                            : 115.00 W; Min Power Limit                                : 1.00 W; Max Power Limit                                : 125.00 W; Current Power Limit                            : N/A; Requested Power Limit                          : N/A; Default Power Limit                            : N/A; Min Power Limit                                : N/A; Max Power Limit                                : N/A  
Sources: [NVIDIA RTX 30-series laptop comparison](https://www.nvidia.com/en-us/geforce/laptops/compare/30-series/); [NVIDIA Ampere TF32 documentation](https://developer.nvidia.com/blog/accelerating-ai-training-with-tf32-tensor-cores/).

## Part B — Precision
Dense theoretical peaks used: FP32=13.079, TF32=13.079, FP16=26.158, BF16=26.158 TFLOPS. Highest BF16: **26.849 TFLOPS (102.64%)**.

| precision   |   plateau_size_estimate |
|:------------|------------------------:|
| FP32        |                   16384 |
| TF32        |                   16384 |
| FP16        |                   16384 |
| BF16        |                   16384 |

Small matrices do not plateau because launch overhead is a larger fraction of the run and there is not enough parallel work to keep the SMs and tensor cores busy. FP8 was attempted, but `addmm_cuda` was not implemented for `Float8_e4m3fn` in this stack.

## Part C — Roofline
- Effective bandwidth: **269.54 GB/s (80.22% of 336 GB/s)**.
- Add intensity: **0.0833 FLOPs/byte**, memory-bound.
- Matmul intensity: **2730.67 FLOPs/byte**, above the **77.85 FLOPs/byte** ridge point, compute-bound.

## Part D — Attention
- Configuration: batch 1, one head, head dimension 64, FP16.
- Naive tested boundary: **success 57344; failure 61440**.
- Fused tested boundary: **success 2097152; failure None**.
- Quadratic fit: **3.8212165e-06 MB per sequence_length²**, intercept **12.159 MB**.

The fused kernel tiles the attention computation and avoids materializing the complete S×S score and probability matrices. This reduces the memory traffic and storage that dominate naive attention. Raw allocator values above 6144 MiB are retained because Windows/WDDM can use system-memory fallback; the first actual CUDA failure is the reported OOM boundary.

## Part E — Sustained load
- Peak first 30 seconds: **26.047 TFLOPS**.
- Final five-minute steady state: **20.832 TFLOPS**.
- Steady-state / peak: **79.98%**.
- Clock-reduction onset: **30.593999999924563 s**.
- Temperature range: **83.0–89.0 C**.
- Maximum observed draw 114.90 W versus reported limit 115.00 W; clock reduction is not labelled as a confirmed power-ceiling event.

## Table HW2.5.1
| Measurement | Your GPU | Notes |
|---|---:|---|
| Peak achieved TFLOPS (BF16) | 26.849 | UUID-labelled precision run |
| % of theoretical peak (BF16) | 102.64% | Dense BF16 peak 26.158 TFLOPS |
| Effective bandwidth (GB/s) | 269.54 | 80.22% of nominal |
| Naive attention OOM length | success 57344; failure 61440 | UUID-labelled attention run |
| Fused attention OOM length | success 2097152; failure None | UUID-labelled attention run |
| Steady-state / peak throughput | 79.98% | thermal_log.csv |
| Throttle onset (s, or none) | 30.593999999924563 | clock/temperature log |

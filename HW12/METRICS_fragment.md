# HW12 metrics (printed by the notebook)

device                     cuda
torch                      2.14.1+cu130
transformers               5.22.1
gptqmodel                  7.10.0
python                     3.13.16
platform                   Linux-6.6.159+-x86_64-with-glibc2.39
timestamp_utc              2026-11-24T19:29:00+00:00
name                       Tesla T4
memory_total_gb            15.64
capability                 7.5

## Part 1 - GPTQ
model                      Qwen/Qwen3-0.6B
revision                   c1899de289a04d12100db370d81485cdf75e47ca
base_ppl                   21.058
gptq_ppl                   22.494
ppl_increase_pct           6.82
base_p50_ms                2828.14
gptq_p50_ms                7438.44
latency_ratio              0.38
disk_ratio                 2.18

## Part 2 - distillation
teacher_acc                94.46
student_acc                94.3
accuracy_retained_pct      99.83
best_T                     1.0
best_alpha                 0.75
temp_spread                0.23
alpha_spread               0.39
seed_gap                   0.19
param_ratio                0.612
latency_ratio              2.66
worst_class                Sci/Tech
ce_only_acc                94.28
distillation_gain_points   0.02

## Table HW11.1
{'Configuration': 'Base LLM (fp16)', 'Quality metric': 'ppl 21.058 / loss 3.0473', 'p50 / p95 latency (ms)': '2828.14 / 3965.19', 'Peak memory (GB)': 1.21, 'Size on disk (MB)': 1203.6}
{'Configuration': 'GPTQ-quantized (4-bit, g128)', 'Quality metric': 'ppl 22.494 / loss 3.1133', 'p50 / p95 latency (ms)': '7438.44 / 7882.47', 'Peak memory (GB)': 0.565, 'Size on disk (MB)': 552.9}

## Table HW11.2
{'Configuration': 'Teacher (BERT-base, 109M)', 'Accuracy': '94.46%', 'p50 / p95 latency (ms)': '11.96 / 14.02', 'Peak memory (GB)': 1.205, 'Size on disk (MB)': 438.7}
{'Configuration': 'Best distilled student (T=1, alpha=0.75, 67M)', 'Accuracy': '94.30%', 'p50 / p95 latency (ms)': '4.5 / 5.4', 'Peak memory (GB)': 0.865, 'Size on disk (MB)': 268.6}

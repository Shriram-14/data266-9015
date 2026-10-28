# DATA 266 — HW4.5 / GPU Assignment II

BERT sentiment fine-tuning and vLLM serving (HW4.a), then the same fine-tune re-run under batch
scaling, memory techniques, DDP and serving measurements (HW4.5 parts A to E).

Shriram Dundigalla · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. The Twitter rows are the 5,000 consecutive rows starting at SLICE = 15, split 70/15/15
with SEED = 9015, which also seeds training initialisation.

## Files

| file | what it is |
|---|---|
| `gpu_assignment_2.ipynb` | the whole assignment in one notebook |
| `README.md` | this file |
| `figures/` | the figures the notebook writes |
| `measurements/<gpu-slug>/` | one folder of CSVs and `results.json` per card the notebook ran on |
| `artifacts/` | the GPU identity capture, the saved fine-tuned model, the tokenized split |
| `ddp_train.py`, `serve_bench.py` | written by the notebook at run time, not hand-edited |

`METRICS.md`, `RUN_LOG.txt`, `AI_USE.md` and the reservation and GPU-hour records are added after
the real runs, because they have to quote measured numbers.

## How to run it

### 1. Colab T4, smoke pass

Upload the notebook, pick a T4 runtime, and run top to bottom with the config cell left alone:

```python
PROFILE = "colab_t4"
SMOKE = True
RUN_VLLM = False
```

That is 800 rows and one epoch, which is only there to prove every cell works. It takes a few
minutes. Nothing in the smoke pass is reportable.

### 2. Colab T4, real pass

Set `SMOKE = False` and run top to bottom again. That is the full 5,000 rows and three epochs, and
it fills `measurements/tesla-t4/`.

### 3. vLLM

`RUN_VLLM` is off by default on purpose. Installing vLLM usually upgrades torch and forces a runtime
restart, which would throw away the training results. So finish step 2 first, let everything land on
disk, then set `RUN_VLLM = True` and re-run from the config cell down through the serving section.
The Hugging Face pipeline baseline runs either way, so Table HW4.1 is never empty — it just has one
engine in it instead of two.

### 4. The lab card

Switch to `PROFILE = "lab_gpu"` and run the same notebook unchanged. The longer batch ladder and the
larger vLLM model are the only differences.

Results are written under `measurements/<gpu-slug>/`, keyed off the GPU name reported by the driver.
The Part A plot, the max-batch ratio cell and Table HW4.1 all glob across `measurements/*/`, so once
two cards have run, the two-card comparisons assemble themselves from the files on disk. No code
changes are needed to compare cards.

### Install

The first cell installs only what the runtime is missing, so Colab needs nothing done to it
beforehand. Locally:

```
pip install torch transformers datasets scikit-learn pandas matplotlib accelerate
pip install bitsandbytes          # optional, only for the 8-bit optimiser arm
pip install vllm                  # optional, only for the serving section
```

If the Hugging Face dataset is unreachable, point `TWITTER_CSV` in the data cell at a local CSV with
`text` and `label` columns instead.

## How the notebook is laid out

Everything that trains a model goes through one function, `train_once(cfg)`, driven by a `TrainCfg`
dataclass. Each arm in Part A and Part B is that same function with exactly one field changed from
the HW4.a baseline, so a difference in throughput or peak memory is attributable to the one flag
that moved. That is what the assignment means by measuring the techniques one at a time.

| section | what it produces |
|---|---|
| HW4.a | the fine-tune, per-epoch losses, save/reload inference, confusion matrix, per-class precision and recall, five misclassified examples from the worst class |
| Part A | the batch ladder to OOM, throughput and peak memory at each rung, `fig3`, the max-batch ratio against the VRAM ratio |
| Part B | AMP, gradient checkpointing, gradient accumulation and an 8-bit optimiser measured separately, then the best combination, ranked in Table HW4.5.1 by memory saved per unit of throughput lost |
| Part C | `ddp_train.py` launched through `torch.distributed.run`, with gradient-sync cost measured as the difference between a synced step and a `no_sync` step that still runs the optimiser |
| Part D | `serve_bench.py` in a subprocess, HF pipeline baseline against vLLM at batch 1, 8 and 32, p50 and p95 latency, and KV cache memory against context length |
| Part E | GPU-hours for one full fine-tune, the configuration I would actually use, and the METRICS fragment for that card |

Three markdown cells are deliberately left as prompts to fill in after the real runs: the diagnoses
for the five misclassified examples, the Part C write-up, and the batch-size answer HW4.a asks for.
They need the measured numbers in front of them.

## Measurement notes

Peak memory is `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`, taken per arm.
Throughput probes synchronise before and after the timed region and discard a warm-up step, because
CUDA launches are asynchronous and the first step pays for kernel compilation. Evaluation runs in
fp32 for every arm, so precision is never an uncontrolled variable in the Part B accuracy column.
AMP uses bf16 where the card supports it and fp16 with a `GradScaler` where it does not, which on a
T4 (sm75) means fp16.

On CPU the memory sections report zero and the ranking metric is degenerate. That is expected; those
numbers only mean something on a GPU.

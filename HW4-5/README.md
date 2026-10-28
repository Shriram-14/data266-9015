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
| `ddp_train.py`, `serve_bench.py` | written by the notebook at run time, not hand-edited |
| `METRICS.md` | every measured number, with the single-card caveats and one open measurement issue |
| `RUN_LOG.txt` | the committed run's console output, plus the reservation and GPU-hour records |
| `AI_USE.md` | the four required questions, built around the memory table that came back wrong |

`artifacts/` is not committed. It holds the GPU identity capture, the 439 MB fine-tuned checkpoint
and the tokenized split, all of which the notebook regenerates; only the identity capture's contents
are reproduced, in `METRICS.md` and `RUN_LOG.txt`.

## How to run it

### The reported run

Upload the notebook, attach an A100 runtime, and run top to bottom. The committed config is the one
the reported numbers come from:

```python
PROFILE = "colab_a100"
SMOKE = False
RUN_VLLM = True
```

That is the full 5,000 rows and three epochs, and it fills
`measurements/nvidia-a100-sxm4-40gb/`. Roughly 50 to 60 minutes on a 40 GB A100.

### Smoke pass

Setting `SMOKE = True` cuts it to 800 rows and one epoch, which proves every cell works in a few
minutes. Nothing in a smoke pass is reportable — the per-epoch validation curve needs more than one
epoch, and 560 training rows is not enough for the minority class to be predicted at all.

### If the serving section fails

vLLM installs itself and the benchmark runs in a subprocess, so an install that upgrades torch
cannot take the kernel down with it. Every section writes to disk as it finishes, so the serving
cells can be re-run on their own without repeating the training. The Hugging Face pipeline baseline
runs either way, so Table HW4.1 is never empty — at worst it has one engine in it instead of two.

Two things that have bitten this already, both now handled: the subprocess needs the card, so the
cells hand back the allocator's cache first and print what the kernel is still holding; and vLLM
refuses a `max_model_len` above the model's own `max_position_embeddings`, which is 2048 for
`opt-1.3b`.

### Cost

On Colab the 40 GB A100 burns roughly 5.4 compute units per hour at $0.10 a unit, and one full pass
is well under an hour. The whole assignment came to 4 to 5 hours of connected time, roughly 21 to 27
units or about $2.15 to $2.70, across a smoke pass, three discarded passes and the final run. Units
are charged on connected wall-clock time rather than GPU utilisation, so idle time while reading
output is billed too; disconnect as soon as a pass finishes. `RUN_LOG.txt` has the full record.

## One card, and what that costs

Only the 40 GB A100 is available for this assignment, so every per-card table reports that one
card. Three things in the brief assume two, and this is what the notebook does instead.

The **max-batch to VRAM ratio** in Part A is answered from the memory model rather than left blank.
Peak memory against batch size is a straight line, and its intercept is exactly what the question
is about: the weights, gradients, optimiser state and CUDA context paid before the first sample
exists, which do not grow with the card. Since batch size divides into VRAM *minus* that intercept,
the max-batch ratio between two cards is `(V2 - F) / (V1 - F)` rather than `V2 / V1` — always
further from 1 than the VRAM ratio, in whichever direction, and more so as `F` takes a bigger share
of the smaller card. The notebook fits `F`, the per-sample cost and the R squared from the measured
ladder, checks the fit against the rung that actually OOMed, and predicts the max batch for 15, 24
and 80 GB cards. Those are labelled as predictions, not measurements.

The **two-card throughput plot** and the **two-card serving comparison** are one line and one card's
rows. Both are built by globbing `measurements/*/`, so a second card would fill them in with no code
change.

**Both UUID captures** becomes one, in `artifacts/experiment_info_<slug>.json`, with the UUID,
driver version and compute capability.

Part C is a separate matter: no Colab tier gives two GPUs in one session, so the notebook validates
the DDP script at world size 1 and states plainly that scaling efficiency and interconnect bandwidth
are not applicable until it runs on a real pairing.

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
| Part A | the batch ladder to OOM, throughput and peak memory at each rung, `fig3`, and the fitted memory model behind the max-batch-to-VRAM ratio |
| Part B | AMP, gradient checkpointing, gradient accumulation and an 8-bit optimiser measured separately, then the best combination, ranked in Table HW4.5.1 by memory saved per unit of throughput lost |
| Part C | `ddp_train.py` launched through `torch.distributed.run`, with gradient-sync cost measured as the difference between a synced step and a `no_sync` step that still runs the optimiser |
| Part D | `serve_bench.py` in a subprocess, HF pipeline baseline against vLLM at batch 1, 8 and 32, p50 and p95 latency, and KV cache memory against context length |
| Part E | GPU-hours for one full fine-tune, the configuration I would actually use, and the METRICS fragment for that card |

The written sections — the diagnoses for the five misclassified examples, which to apply first and
which to skip on a 32 GB card, the Part C write-up and the batch-size answer HW4.a asks for — are
written against the committed run's numbers and are in the notebook alongside the cells that
produced them.

## Measurement notes

Peak memory is `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`, taken per arm.
Throughput probes synchronise before and after the timed region and discard a warm-up step, because
CUDA launches are asynchronous and the first step pays for kernel compilation. Each probe is bounded
by a sample budget rather than a fixed step count, so a batch of 4096 does not cost a hundred times
what a batch of 8 costs. Evaluation runs in fp32 for every arm, so precision is never an
uncontrolled variable in the Part B accuracy column. AMP uses bf16 where the card supports it and
fp16 with a `GradScaler` where it does not, which on an A100 means bf16 and on a T4 (sm75) fp16 —
that difference has to be disclosed when comparing the two cards' mixed-precision rows.

**Peak memory is the training peak, not the run peak.** Evaluation runs in fp32, uncheckpointed,
and at its own batch size for every arm. If it were allowed into the maximum it would set the same
floor for all of them and hide the differences Table HW4.5.1 exists to show — on the first run it
did exactly that, reporting gradient checkpointing as saving 0.000 GB while the ladder showed it
reaching an 8x larger batch. Training and evaluation peaks are now measured separately.

**Table HW4.5.1 reports memory and throughput at a shared batch size.** The arms all train at the
HW4.a batch of 16 for the accuracy column, which is where that comparison has to happen. But at
batch 16 the activations are a small part of the peak, so that is not where the techniques differ.
The technique ladder already visits every arm at every rung, so the memory and throughput columns
are taken at the largest batch every technique reached, and the batch-16 figures are printed
underneath as the accuracy run.

**Two memory offsets, one understood and one not.** HW4.a keeps its model resident so the next cell
can save and reload it, which leaves one fp32 copy of BERT (0.438 GB) on the card for everything
after it; that accounts exactly for HW4.a reporting 2.661 GB at batch 16 where the ladder reports
3.104 GB, and it is constant across arms so no difference is affected. Separately, the fixed-batch
run and the ladder disagree at batch 16 by exactly one such copy for three arms and two for the
8-bit optimiser, with zero disagreement for the baseline. That one is quantified but unexplained, so
every memory claim is quoted from the ladder. Both are written up in `METRICS.md`.

Two more choices worth flagging because they affect how the numbers read:

**TF32 is pinned off.** An Ampere card will quietly run fp32 matmuls on tensor cores in TF32, which
would make the baseline already half mixed-precision and hide most of what the AMP arm is meant to
show. Both `matmul.allow_tf32` and `cudnn.allow_tf32` are set to `False` and recorded in the
experiment info, so the baseline is a true fp32 baseline and the AMP speedup is attributable.

**The batch ladder reads a tiled copy of the train split.** The 70% train split is only about 3,500
rows, so on a 40 GB card the ladder would run out of rows before it ran out of memory and the
"largest batch that runs" would be a property of the dataset rather than the hardware. The probes
therefore read the train split tiled enough times to feed the largest rung. It is used for timing
and peak memory only, never for accuracy, and no example appears that was not already in the train
split.

On CPU the memory sections report zero and the ranking metric is degenerate. That is expected; those
numbers only mean something on a GPU.

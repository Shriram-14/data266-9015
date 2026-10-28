# Metrics — HW4.5 and HW4.a

Shriram Dundigalla · SJSU ID 019099015

Every number below is read off the committed run of `gpu_assignment_2.ipynb` via
`measurements/<card>/results.json`.
Personal parameters: SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5, CLS_B = 7.

This is the HW4.5 summary. It is not an HW5 baseline.

## The card this ran on

| | |
|---|---|
| GPU | [FINAL] |
| GPU UUID | [FINAL] |
| driver / compute capability | [FINAL] |
| VRAM reported by the driver | [FINAL] |
| VRAM visible to torch | [FINAL] |
| bf16 supported | [FINAL] |
| torch | [FINAL] |
| tf32 matmul / cudnn | off, so the fp32 baseline is a true fp32 baseline |

The assignment asks for two UUID captures, one per card. One A100 40 GB was available for the whole
run, so there is one capture. Every requirement that assumes two cards is listed in
"What one card cannot answer" below, with what was done instead.

TF32 is pinned off deliberately. An Ampere card will run fp32 matmuls on tensor cores in tf32 by
default, which would put the baseline most of the way to mixed precision and leave the AMP arm with
nothing to show.

## Data

| | |
|---|---|
| source | [FINAL] |
| exact row range used | [FINAL] |
| rows | 5000, consecutive, beginning at SLICE = 15 |
| split | 70/15/15 on SEED = 9015 → [FINAL] |
| label distribution | [FINAL] |
| tokenizer / max length | BertTokenizer, 128 |

Probes for Part A and Part B read the train split tiled to [FINAL] rows, for timing and memory only.
Without tiling the ladder would run out of data before it ran out of memory. No accuracy number
anywhere in this file comes from the tiled set.

## HW4.a — BERT fine-tuning

| epoch | train loss | val loss | val accuracy |
|---|---|---|---|
| 1 | [FINAL] | [FINAL] | [FINAL] |
| 2 | [FINAL] | [FINAL] | [FINAL] |
| 3 | [FINAL] | [FINAL] | [FINAL] |

Validation stopped improving at epoch [FINAL]. Training continued for [FINAL] more epochs, and the
cost of that was [FINAL] on validation loss and [FINAL] on validation accuracy. The run is reported
as-is rather than early-stopped, because the assignment asks what training past the plateau cost.

| | |
|---|---|
| test loss / accuracy | [FINAL] |
| peak GPU memory, training | [FINAL] |
| wall-clock training time | [FINAL] |
| throughput | [FINAL] |

These three are the HW4.5 baseline the later sections are measured against.

### Per-class precision and recall

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| negative | [FINAL] | [FINAL] | [FINAL] | [FINAL] |
| neutral | [FINAL] | [FINAL] | [FINAL] | [FINAL] |
| positive | [FINAL] | [FINAL] | [FINAL] | [FINAL] |

Confusion matrix and the worst class: [FINAL]. Five misclassified examples from the worst class,
each with a one-line diagnosis, are in the notebook under the confusion matrix.

### Save, reload, custom inference

The fine-tuned model is written to disk, reloaded from disk in a separate cell, and run on three
sentences I wrote. Predictions: [FINAL].

## Table HW4.1 — vLLM against a plain HF pipeline

Model: [FINAL], a different model from the fine-tuned BERT, with my own prompt.

| configuration | tokens/s | p50 latency | p95 latency |
|---|---|---|---|
| HF pipeline, batch 1 (baseline) | [FINAL] | [FINAL] | [FINAL] |
| vLLM, batch 1 | [FINAL] | [FINAL] | [FINAL] |
| vLLM, batch 8 | [FINAL] | [FINAL] | [FINAL] |
| vLLM, batch 32 | [FINAL] | [FINAL] | [FINAL] |

Per-request latency first becomes worse than the batch-1 baseline at batch [FINAL], while total
throughput is still rising. The written answer is in the notebook.

## Part A — batch scaling to the memory wall

| batch | throughput (samples/s) | peak memory | time per epoch |
|---|---|---|---|
| 8 | [FINAL] | [FINAL] | [FINAL] |
| 16 | [FINAL] | [FINAL] | [FINAL] |
| 32 | [FINAL] | [FINAL] | [FINAL] |
| 64 | [FINAL] | [FINAL] | [FINAL] |
| 128 | [FINAL] | [FINAL] | [FINAL] |
| 256 | [FINAL] | [FINAL] | [FINAL] |
| 512 | out of memory |  |  |

Time per epoch is quoted for the real 3,500-row train split, not for the tiled probe set.

Largest batch that runs: [FINAL]. Throughput was still improving at that batch, so on this card the
memory wall arrives before the throughput plateau. The plateau is therefore not observable here, and
saying where it would be would be a guess rather than a measurement.

### Why the max-batch ratio is not the VRAM ratio

Fitted to the ladder above:

| | |
|---|---|
| peak memory model | [FINAL] GB fixed + [FINAL] MB per sample, R² [FINAL] |
| what the fixed term is | weights, gradients, Adam state and the CUDA context |
| usable fraction of the card | [FINAL] |

Batch size divides into VRAM *minus* that fixed term, not into VRAM, so the max-batch ratio between
two cards is (V₂ − F) / (V₁ − F) rather than V₂ / V₁. With F positive that pushes the batch ratio
further from 1 than the VRAM ratio in either direction: the larger card gains more batch than its
extra VRAM suggests and the smaller card loses more, and the gap widens as F takes a larger share of
the smaller card. A doubling ladder then rounds the achievable maximum down to a power of two, so any
ratio actually measured on a ladder is itself a power of two.

Predicted, not measured, from this card's fit: [FINAL].

## Part B — memory techniques, one at a time

Every arm is the same `train_once(cfg)` call with exactly one field changed, so a difference between
an arm and the baseline is attributable to that field.

### Table HW4.5.1

Reported once for this card. Memory and throughput at batch [FINAL], the largest batch every
technique reached; accuracy from the HW4.a batch of 16.

| technique | max batch | samples/s | peak memory | eval accuracy | memory saved | throughput delta |
|---|---|---|---|---|---|---|
| baseline | [FINAL] | [FINAL] | [FINAL] | [FINAL] | 0.000 GB | 0.0% |
| mixed precision | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] |
| gradient checkpointing | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] |
| gradient accumulation | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] |
| 8-bit optimiser | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] |
| best combination | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] | [FINAL] |

Peak memory is the training peak. The evaluation pass runs in fp32, uncheckpointed, at its own batch
size for every arm, so a single peak taken across the whole epoch reports the evaluation pass rather
than the technique. `AI_USE.md` has the wrong table this produced.

The same arms at the HW4.a batch of 16, which is where the accuracy column comes from: [FINAL].
The two tables disagree, and the disagreement is the finding rather than an error — see below.

### Ranked by memory saved per unit of throughput lost

[FINAL]

**Gradient checkpointing** trades compute for memory, and by how much: [FINAL]% throughput for
[FINAL] GB saved, [FINAL]% of the baseline peak.

**Gradient accumulation** reached effective batch [FINAL] from a physical batch of [FINAL].
Two comparisons, because the single-rung number understates it:

| | |
|---|---|
| equal optimiser steps ([FINAL] steps) | baseline [FINAL] s, accumulation [FINAL] s ([FINAL]x) |
| equal effective batch | baseline [FINAL] GB at physical [FINAL], accumulation [FINAL] GB at physical [FINAL] |
| accuracy | [FINAL] against the baseline's [FINAL] |

### Which to apply first, and which not to bother with on a 32 GB card

[FINAL — but the shape of the answer is already fixed by the two tables.] Apply mixed precision
first: it is the only technique that improves throughput and memory at once. Gradient checkpointing
is the one to reach for only when activation-bound, because its saving is large at batch [FINAL] and
exactly zero at batch 16. Of the peak at batch 16, [FINAL] GB is the fixed cost, leaving around
[FINAL] GB of activations in the whole measurement, which is less than these techniques' own
overhead. So the answer is conditional on where you sit on the memory curve, not a property of the
techniques: on a 32 GB card running this model at a batch that already fits, none of the
memory-only techniques earn their throughput cost.

## Part C — DDP

| | |
|---|---|
| world size run | [FINAL] |
| pairing | the instructor-designated one; no second pairing was added |
| homogeneous or heterogeneous | [FINAL] |
| single-node or multi-node | [FINAL] |
| global throughput | [FINAL] |
| single-GPU baseline | [FINAL] |
| scaling efficiency | [FINAL] |
| communication overhead per step | [FINAL] |
| as a fraction of step time | [FINAL] |
| interconnect path from `nvidia-smi topo -m` | [FINAL] |
| effective communication bandwidth | [FINAL] |
| communication or computation dominant | [FINAL] |
| batch size at which multi-GPU pays for its overhead | [FINAL] |

Communication cost is measured as the difference between a synchronising step and a `no_sync()`
step, with the optimiser stepped in both branches, so the all-reduce is the only thing that differs.
Bus bandwidth uses the ring all-reduce figure 2(n−1)/n × bytes / time.

The DDP launch has to release the notebook kernel's allocator cache first. The kernel holds tens of
GB after the Part A sweep, and the child process it launches gets whatever is left, which was
nothing. The cell prints how much the kernel still holds for exactly that reason.

## Part D — serving, re-measured

| | |
|---|---|
| batch 1 / 8 / 32 | in Table HW4.1 above |
| KV cache reserved | [FINAL] blocks × [FINAL] tokens = [FINAL] tokens, [FINAL] GB |
| bytes per token | [FINAL] |
| longest context servable at batch 8 | [FINAL] |
| what binds that limit | [FINAL] |
| concurrent full-length requests | [FINAL] |

KV cache footprint against context length at a fixed batch of 8:

| context | KV cache |
|---|---|
| 128 | [FINAL] |
| 256 | [FINAL] |
| 512 | [FINAL] |
| 1024 | [FINAL] |
| 2048 | [FINAL] |

The empirical probe builds its prompt from token ids rather than words. A word is not a token — the
OPT tokenizer spends two on the one this probe uses — so a word-padded prompt overshoots the context
window and the resulting rejection looks like a memory wall at half the true context length.

### Against the HW4 numbers

[FINAL]. The three acceptable explanations are different hardware, different precision, or a flaw in
the earlier measurement, and the third is the one to check first: a serving benchmark without
warm-up and without synchronisation reports queue latency rather than compute time.

## Part E — cost and the configuration I would use

| | |
|---|---|
| rows in the working subset | 5000 |
| train split per epoch | 3500 |
| epochs for a full fine-tune | [FINAL] |
| total samples processed | [FINAL] |
| fastest arm measured | [FINAL] |
| GPU-hours for one full fine-tune | [FINAL] samples ÷ [FINAL] samples/s = [FINAL] s = [FINAL] GPU-hours |

Evaluation passes and model load are not in that figure; they add a few percent.

Recommended configuration: [FINAL], argued from the tables above rather than asserted. The filter is
accuracy first — anything costing more than one point of accuracy is excluded regardless of speed —
then the fastest survivor.

### HW4.5 summary

| quantity | value |
|---|---|
| best peak memory configuration | [FINAL] |
| best throughput configuration | [FINAL] |
| best wall-clock configuration | [FINAL] |
| GPU-hours, one full fine-tune | [FINAL] |

This is the HW4.5 summary. It is not an HW5 baseline.

## What one card cannot answer

One A100 40 GB was available for the entire run. Three requirements assume two cards, and each is
handled explicitly rather than quietly:

- **Throughput vs batch size for both cards, and whether the plateau batch is the same on both.**
  Measured on one card. The plateau is not observable even on that one, because the memory wall
  arrives first.
- **The ratio of maximum batch sizes against the ratio of VRAM.** Answered from the fitted memory
  model, with every cross-card figure labelled as a prediction. The question it is really asking —
  why the two ratios cannot be equal — is answerable from one card, because the effect lives
  entirely in the fixed term.
- **Part D on both cards.** Measured on one.

Part C ran at world size [FINAL] on the single card available, which validates the distributed path
and gives a real communication measurement but is not a scaling result.

## Reproducibility

`SEED = 9015` seeds python, numpy and torch before the model is constructed, and the split is taken
with that seed, so the row range and the three splits are identical across runs. Memory figures are
deterministic and reproduced exactly across [FINAL] full runs on this card. Throughput and wall
clock move by a few percent between runs, and only the large ratios are worth reading. Results on a
different card will differ throughout, which is what Part A is about.

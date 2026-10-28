# Metrics — HW4.5 and HW4.a

Shriram Dundigalla · SJSU ID 019099015

Every number below is read off the committed run of `gpu_assignment_2.ipynb` via
`measurements/nvidia-a100-sxm4-40gb/results.json`.
Personal parameters: SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5, CLS_B = 7.

This is the HW4.5 summary. It is not an HW5 baseline.

## The card this ran on

| | |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB |
| GPU UUID | `GPU-47106310-29d6-a17f-9da2-7bef2e0d06c6` |
| driver | 580.82.07 |
| compute capability | 8.0 |
| power limit | 400.00 W |
| VRAM reported by the driver | 40960 MiB |
| VRAM visible to torch | 42.41 GB |
| bf16 supported | yes, so AMP uses bfloat16 and needs no loss scaler |
| torch / python | 2.11.0+cu130 / 3.13.16 |
| tf32 matmul and cudnn | both off, so the fp32 baseline is a true fp32 baseline |
| run timestamp | 2026-10-28T21:11:12Z |

The assignment asks for two UUID captures, one per card. One A100 40 GB was available for the whole
assignment, so there is one capture. Every requirement that assumes two cards is listed under
"What one card cannot answer" below, with what was done instead.

TF32 is pinned off deliberately. An Ampere card will run fp32 matmuls on tensor cores in tf32 by
default, which would put the baseline most of the way to mixed precision and leave the AMP arm with
almost nothing to show. The 6.3x in Part B exists because the baseline is genuinely fp32.

## Data

| | |
|---|---|
| source | `cardiffnlp/tweet_eval`, sentiment subset, train split |
| rows available | 45,615 |
| exact row range used | **15 to 5014 inclusive, 5000 rows** |
| split on SEED = 9015 | train 3500, val 750, test 750 (0.70 / 0.15 / 0.15) |
| label distribution | neutral 2292, positive 1937, negative 771 |
| tokenizer | `BertTokenizer`, bert-base-uncased, max length 128, vocab 30,522 |

Probes in Parts A and B read the train split tiled 8x to 28,000 rows. Without that the ladder would
run out of data before it ran out of memory: 3,500 rows cannot fill a batch of 4,096, so the large
rungs would have been timing a partial batch rather than the batch requested. The tiled set is used
for timing and peak memory only. No accuracy number in this file comes from it.

## HW4.a — BERT fine-tuning

| epoch | train loss | val loss | val accuracy |
|---|---|---|---|
| 1 | 0.8243 | 0.6861 | 0.6813 |
| 2 | 0.5283 | 0.7896 | 0.6680 |
| 3 | 0.2668 | 1.0469 | 0.6587 |

**Validation stopped improving after epoch 1**, on both loss and accuracy. Training continued for
two more epochs, and the brief asks what that cost: **+0.3608 on validation loss and -0.0227 on
validation accuracy**. Train loss fell from 0.8243 to 0.2668 over the same span, so the model was
still learning the training set while getting worse on held-out data, which is the textbook shape of
overfitting on 3,500 rows. The run is reported as-is rather than early-stopped, because the question
asked is what the extra epochs cost, not what the best checkpoint would have been.

| | |
|---|---|
| test loss / accuracy | 1.0449 / **0.6640** |
| peak GPU memory, training | **2.661 GB** |
| peak GPU memory, evaluation | 1.612 GB |
| peak reserved | 3.276 GB |
| wall-clock training time | **55.5 s** (3 epochs, 657 optimiser steps) |
| throughput | 189.1 samples/s |

Those are the HW4.5 baseline the later sections are measured against.

### Per-class precision and recall

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| negative | 0.476 | 0.783 | 0.592 | 115 |
| neutral | 0.685 | 0.645 | 0.665 | 344 |
| positive | 0.785 | 0.639 | 0.705 | 291 |

Confusion matrix, rows true and columns predicted:

| | negative | neutral | positive |
|---|---|---|---|
| **negative** | 90 | 19 | 6 |
| **neutral** | 77 | 222 | 45 |
| **positive** | 22 | 83 | 186 |

**Worst class by f1: negative** (0.592). The interesting detail is that it is weak on *precision*,
not recall. The model predicts negative 189 times for 115 true negatives, so it misses 25 true
negatives but drags in 99 tweets from the other two classes. Negative is also the smallest class,
771 rows of 5,000. So the failure is over-application of the minority label rather than failure to
recognise it. Five misclassified examples with a diagnosis each are in the notebook under the
confusion matrix; three of the five share one cause, which is negativity carried by pragmatics
(insinuation, sarcasm, framing) over literally neutral content.

One of the five also exposed a data fault: the source text carries the literal escape sequence
`\u2019` instead of an apostrophe, and WordPiece turns `there\u2019s` into
`there`, `\`, `u2`, `##01`, `##9`, `##s` — five tokens of noise where two should be.

### Save, reload, custom inference

The fine-tuned model is written to disk (439 MB), reloaded from disk in a separate cell, and run on
three sentences of my own. It returned neutral for all three, at 0.612, 0.953 and 0.975 confidence,
including for "spent four hours on an OOM error that was a typo in the batch size", which is the
same pragmatics failure the test-set analysis found.

## Table HW4.1 — vLLM against a plain HF pipeline

Model `facebook/opt-1.3b`, a different model from the fine-tuned BERT, with my own prompt. 32
requests, 64 new tokens each, greedy. A request's latency is the wall time of its chunk, because
every request in a chunk completes together.

| configuration | tokens/s | p50 latency | p95 latency |
|---|---|---|---|
| HF pipeline, batch 1 (baseline) | 63.8 | 972.4 ms | 1449.8 ms |
| vLLM, batch 1 | 55.7 | 1141.3 ms | 1231.8 ms |
| vLLM, batch 8 | 414.1 | 1238.8 ms | 1250.1 ms |
| vLLM, batch 32 | 1615.3 | 1267.8 ms | 1267.8 ms |

**Batch 8 is the first configuration whose per-request latency is worse than the baseline while
total throughput is still improving** (1238.8 ms against 972.4 ms, 414.1 tok/s against 63.8). The
full written answer is in the notebook. Two further observations from this table:

- vLLM at batch 1 is slower than the plain pipeline on both measures, and that direction held in all
  three runs I made. At batch 1 its paged-attention bookkeeping and scheduler loop are pure overhead
  with no concurrency to amortise them over.
- The tails run the other way from the medians. The baseline's p95 sits 477 ms above its p50, while
  vLLM at batch 32 has p95 equal to p50. vLLM at batch 32 has a *better* p95 than the batch-1
  baseline despite a worse median, which is the number that matters for interactive serving.

## Part A — batch scaling to the memory wall

| batch | throughput (samples/s) | peak memory | time per epoch (est.) |
|---|---|---|---|
| 8 | 163.4 | 2.68 GB | 21.4 s |
| 16 | 194.2 | 3.10 GB | 18.0 s |
| 32 | 215.0 | 4.45 GB | 16.3 s |
| 64 | 230.4 | 7.03 GB | 15.2 s |
| 128 | 242.3 | 12.28 GB | 14.4 s |
| 256 | 248.3 | 22.66 GB | 14.1 s |
| 512 | out of memory — this is the wall | | |

Time per epoch is quoted for the real 3,500-row train split, not for the tiled probe set.

**Largest batch that runs: 256.** Throughput was still improving at that batch (248.3 against 242.3
at 128), so on this card the memory wall arrives before the throughput plateau. The batch beyond
which throughput stops improving is therefore **not observable here**, and naming one would be a
guess rather than a measurement. The trend does show diminishing returns: doubling 8 to 16 buys
19%, and doubling 128 to 256 buys 2.5%.

### Why the max-batch ratio is not the VRAM ratio

| | |
|---|---|
| fitted memory model | **1.89 GB + 81.1 MB per sample**, R² 0.9999 |
| what the fixed term is | weights, gradients, Adam state and the CUDA context |
| usable fraction of the card | bracketed 22.7 to 42.4 GB, midpoint ≈ 32.5 GB (77%) |
| batch the model predicts there | 377, against a measured maximum of 256 with 512 failing |

Batch size divides into VRAM *minus* that fixed term, not into VRAM, so the max-batch ratio between
two cards is (V₂ − F) / (V₁ − F) rather than V₂ / V₁. With F positive that pushes the batch ratio
further from 1 than the VRAM ratio **in either direction**: the larger card gains more batch than
its extra VRAM suggests and the smaller card loses more, and the gap widens as F takes a larger
share of the smaller card. A doubling ladder then rounds the achievable maximum down to a power of
two, so any ratio measured on a ladder is itself a power of two.

Predicted from this card's fit, not measured:

| VRAM | modelled max batch | batch ratio | VRAM ratio |
|---|---|---|---|
| 15 GB | 118 | 0.31x | 0.35x |
| 24 GB | 203 | 0.54x | 0.57x |
| 80 GB | 733 | 1.94x | 1.89x |

## Part B — memory techniques, one at a time

Every arm is the same `train_once(cfg)` call with exactly one field changed, so a difference between
an arm and the baseline is attributable to that field. Arms: `amp=True`; `grad_ckpt=True`;
`batch_size=4, accum_steps=64`; `optim_8bit=True` (bitsandbytes `AdamW8bit`); then the combination
of mixed precision, 8-bit optimiser and checkpointing.

### Table HW4.5.1

Reported once for this card. Memory and throughput at batch 256, the largest batch every technique
reached; accuracy from the HW4.a batch of 16.

| technique | max batch | samples/s | peak memory | eval accuracy | memory saved | throughput delta | GB per % lost |
|---|---|---|---|---|---|---|---|
| baseline | 256 | 248.29 | 22.662 GB | 0.6640 | 0.000 GB | 0.0% | — |
| mixed precision | 512 | 1565.17 | 15.381 GB | 0.6893 | 7.281 GB | +530.4% | free |
| gradient checkpointing | 2048 | 187.84 | 5.184 GB | 0.6640 | 17.478 GB | −24.3% | 0.7193 |
| gradient accumulation | 256 | 249.61 | 22.228 GB | 0.6440 | 0.434 GB | +0.5% | free |
| 8-bit optimiser | 256 | 244.86 | 22.013 GB | 0.6800 | 0.649 GB | −1.4% | 0.4636 |
| best combination | 2048 | 1121.37 | 3.904 GB | 0.6840 | 18.758 GB | +351.6% | free |

Ranked by memory saved per unit of throughput lost: the combination and mixed precision cost nothing
at all, then gradient accumulation, then checkpointing at 0.72 GB per percent lost, then the 8-bit
optimiser at 0.46 GB per percent.

Peak memory is the **training** peak. Evaluation runs in fp32, uncheckpointed, at its own batch size
for every arm, so a single peak taken across the whole epoch reports the evaluation pass rather than
the technique. `AI_USE.md` contains the wrong table that produced, where checkpointing reported
saving 0.000 GB while also reporting that it raised the maximum batch from 256 to 2048.

### The same arms at the HW4.a batch of 16

| technique | samples/s | wall clock | optimiser steps | eval accuracy | accuracy delta |
|---|---|---|---|---|---|
| baseline | 194.25 | 54.1 s | 657 | 0.6640 | — |
| mixed precision | 320.84 | 32.7 s | 657 | 0.6893 | +0.0253 |
| gradient checkpointing | 147.69 | 71.1 s | 657 | 0.6640 | 0.0000 |
| gradient accumulation | 125.69 | 83.5 s | 39 | 0.6440 | −0.0200 |
| 8-bit optimiser | 166.42 | 63.1 s | 657 | 0.6800 | +0.0160 |
| best combination | 163.48 | 64.2 s | 657 | 0.6840 | +0.0200 |

Checkpointing reproduces the baseline's final train loss to four decimals (0.2668) and its accuracy
exactly, which is the expected result — recomputing activations is numerically identical to storing
them. The peak-memory column from this run is deliberately omitted here; see the open issue below.

### Gradient checkpointing: how much compute it trades

−24.3% throughput at batch 256 for 17.478 GB saved, 77.1% of the baseline peak. At batch 16 the same
technique at the same −24.4% saves only 0.440 GB, 14.2%. That is 0.72 GB per percent of throughput
lost at the top of the ladder against 0.02 GB per percent at the bottom: same technique, same price,
forty times the value, decided entirely by batch size. Checkpointing sits on a flat 2.68 GB floor
from batch 8 to 64 and only then begins to rise, at 13.3 MB per sample against the baseline's
81.5 MB.

### Gradient accumulation: effective batch, wall clock, accuracy

| | |
|---|---|
| effective batch achieved | 256, from a physical batch of 4 (64 accumulation steps) |
| equal optimiser steps (657) | baseline 54.1 s, accumulation 1338.1 s — **24.7x** |
| equal effective batch | baseline needs physical 256 at 22.662 GB; this arm 3.099 GB at physical 4, so **19.563 GB saved**, paid for in wall clock |
| accuracy | 0.6440 against the baseline's 0.6640, **−0.0200** |

The single-rung figure of 0.434 GB understates it badly, because the ladder gives accumulation the
rung as its physical batch. The equal-effective-batch comparison is the one that answers the brief.

### Which to apply first, and which to skip on a 32 GB card

Mixed precision first, with nothing to trade: 6.3x throughput at batch 256, 7.281 GB saved, and the
only arm whose accuracy improved. After that the two memory techniques swap places depending on
batch, because the 8-bit optimiser compresses Adam state (a fixed cost) and checkpointing compresses
activations (a cost proportional to batch):

| batch | 8-bit optimiser saves | checkpointing saves |
|---|---|---|
| 8 | 1.33 GB | 0.45 GB |
| 16 | 0.65 GB | 0.44 GB |
| 32 | 0.69 GB | 1.77 GB |
| 256 | 0.65 GB | 17.48 GB |

Below batch 32 the 8-bit optimiser is both the better memory technique and the cheaper one (−14.6%
against −24.4%). Above it, checkpointing wins by a widening margin.

**On a 32 GB card, skip gradient checkpointing.** The baseline already fits batch 256 in 22.662 GB,
so the batch you are likely to want fits without help and checkpointing would charge a quarter of
the throughput for headroom that goes unused. Apply mixed precision, leave the 8-bit optimiser on
because it is nearly free, and stop. This is a property of where you sit on the memory curve, not of
the techniques.

### Open measurement issue: the fixed-batch peak-memory column

The technique ladder and the fixed-batch run measure the same configurations at batch 16 and
disagree on peak memory, and the disagreement is quantised:

| technique | ladder @ 16 | fixed-batch @ 16 | gap | gap ÷ 0.438 GB |
|---|---|---|---|---|
| baseline | 3.104 GB | 3.102 GB | −0.002 GB | 0.00 |
| mixed precision | 2.861 GB | 3.300 GB | +0.439 GB | 1.00 |
| gradient checkpointing | 2.664 GB | 3.102 GB | +0.438 GB | 1.00 |
| 8-bit optimiser | 2.457 GB | 3.335 GB | +0.878 GB | 2.00 |
| best combination | 1.606 GB | 2.043 GB | +0.437 GB | 1.00 |

0.438 GB is one fp32 copy of this model's 109.5M parameters. Landing on exactly 1.00, 1.00, 2.00 and
1.00 of them, with zero for the baseline, is not noise, and I could not establish the mechanism from
the run I have. Every memory claim in this file and in the notebook is therefore quoted from the
ladder, on two grounds: it agrees with the fixed-batch run exactly where nothing is being reduced,
and its rungs are internally consistent, with checkpointing flat at 2.68 GB to batch 64 and then
linear at 13.3 MB per sample. The fixed-batch run remains the authority on accuracy and wall clock,
where the two never disagreed.

A second and separate offset of the same size is understood and accounted for: HW4.a keeps its
trained model resident so the next cell can save and reload it, which leaves one fp32 copy of BERT
on the card for everything after it. That is why HW4.a reports 2.661 GB at batch 16 and the ladder
reports 3.104 GB. It is constant across all arms, so no difference or ratio is affected, and it does
not create the memory wall either: batch 512 needs about 43 GB on the fitted slope with the offset
removed, against 42.4 GB visible.

## Part C — DDP

| | |
|---|---|
| world size run | 1 (only one GPU was available) |
| pairing | the instructor-designated one; no second pairing was added |
| homogeneous / heterogeneous | homogeneous by definition at world size 1 |
| single-node / multi-node | single node, `torchrun --standalone` |
| backend | nccl |
| batch per rank / global | 16 / 16, 40 steps |
| global throughput | 197.2 samples/s |
| scaling efficiency | 1.00 by construction, not by measurement |
| communication per step | 2.35 ms, **2.9% of an 81.1 ms step** |
| gradient volume per all-reduce | 437,938,188 bytes (0.438 GB) |
| interconnect path | `nvidia-smi topo -m` shows only `X` (self); no inter-GPU link exists to report |
| effective communication bandwidth | not measurable at world size 1 |
| communication or computation dominant | computation, decisively |
| peak memory | 3.489 GB |

Communication cost is measured as the difference between a synchronising step and a `no_sync()`
step, with the optimiser stepped in **both** branches, so the all-reduce is the only thing that
differs. At world size 1 NCCL still issues the collective but has no peer to exchange with, so
2.35 ms is the floor — the launch and bookkeeping cost of the call, not bandwidth.

Predicted for world size 2 from the measured gradient size and step time, and labelled as
prediction: a ring all-reduce moves 2(n−1)/n = 1.0 × 0.438 GB, which is about 1.8 ms over NVLink at
~250 GB/s effective or about 17.5 ms over PCIe Gen4 x16 at ~25 GB/s, against 81.1 ms of measured
compute. That is a communication share near 2% or 18% and scaling efficiency near 98% or 82%.
Taking 80% efficiency as the bar, two cards need compute per step of at least four times the
communication cost: 70 ms on PCIe, which this model reaches at a per-GPU batch of about 14, so
**batch 16 is already past the crossover**; on NVLink the requirement is 7 ms, met at batch 2, so
the question is immaterial there. For a 110M-parameter model the gradient is simply small relative
to the per-step compute.

The DDP launch has to release the notebook kernel's allocator cache first. The kernel holds tens of
GB after the Part A and B sweeps, and the child process it launches gets whatever is left, which on
the first attempt was nothing — `AI_USE.md` records that failure. The cell now prints how much the
kernel still holds (0.50 GB in this run) before launching.

Scaling efficiency, measured interconnect bandwidth and the communication share at world size 2 all
need the assigned pairing. The script takes `--nproc_per_node` and writes
`measurements/ddp_world<N>.json`, so the launch line is the only thing that changes.

## Part D — serving, re-measured

Throughput and latency at batch 1, 8 and 32 are in Table HW4.1 above.

| | |
|---|---|
| KV cache reserved | 10,424 blocks × 16 tokens = **166,784 tokens** |
| as memory | 32.79 GB, matching the engine's own reported 30.54 GiB |
| bytes per token | 196,608 (192.0 KB) = 2 tensors × 24 layers × 32 kv heads × 64 head dim × 2 bytes |
| **longest context servable at batch 8** | **2,048 tokens** |
| what binds that limit | the model's context window, not memory |
| what the cache alone would allow at batch 8 | 20,848 tokens |
| concurrent full-length requests | 81, matching the engine's reported 81.44x concurrency |
| source of the token count | `llm_engine.vllm_config.cache_config` |

KV cache footprint against context length at a fixed batch of 8:

| context | KV cache | empirical probe at batch 8 |
|---|---|---|
| 128 | 0.20 GB | served, 0.180 s |
| 256 | 0.40 GB | served, 0.177 s |
| 512 | 0.81 GB | served, 0.180 s |
| 1024 | 1.61 GB | served, 0.186 s |
| 2048 | 3.22 GB | rejected: longer than the model's context window |

**The finding is that KV cache capacity is nowhere near the constraint on this card.** It reserves
30.5 GiB of cache and could hold 81 simultaneous full-length requests; what stops you is that
opt-1.3b was trained with a 2,048-token window. The probe supports that rather than assuming it:
1024 tokens at batch 8 took 0.186 s against 0.180 s for 128 tokens, because 1.6 GB of cache is
nothing to a 40 GB card.

The probe builds its prompt from token ids rather than words. A word is not a token — the OPT
tokenizer spends two on the one this probe uses — so a word-padded prompt overshoots the context
window and the resulting rejection looks like a memory wall at half the true context length. An
earlier run reported exactly that, and `AI_USE.md` records it.

### Against the HW4.a numbers

With one card, HW4.a's vLLM section and Part D are the same measurement on the same card in the same
session, so Table HW4.1 serves both and there is no delta to explain. The comparison the brief has
in mind needs the second card.

There is a measurement-quality point to make instead, and it is the third of the brief's three
candidate explanations rather than hardware or precision. Across four runs of this notebook the
Hugging Face baseline reported 55.6, 59.4, 64.2 and 63.8 tok/s — a 15% spread — and its p95 moved
from 2566.1 ms to 1449.8 ms, a 77% spread. vLLM's batch-32 throughput over the same runs was
1554.6, 1653.9 and 1615.3, a 6% spread. The baseline is the noisy instrument: a single un-batched
generate loop whose per-call overhead has nothing to average over, which is exactly the condition
under which a serving benchmark reports scheduling noise instead of compute time. Only differences
much larger than 15% should be read as real from that row, which is why the finding that vLLM is
slower at batch 1 rests on the direction repeating in three runs rather than on its size.

## Part E — cost and the configuration I would use

| | |
|---|---|
| rows in the working subset | 5000 |
| train split per epoch | 3500 |
| epochs for a full fine-tune | 3 |
| total samples processed | 10,500 |
| fastest arm measured | mixed precision, 320.8 samples/s |
| **GPU-hours for one full fine-tune** | 10,500 ÷ 320.8 = 32.7 s = **0.009 GPU-hours** |

By arm: baseline 0.015, mixed precision 0.009, gradient checkpointing 0.020, gradient accumulation
0.023, 8-bit optimiser 0.018, best combination 0.018 GPU-hours. Evaluation passes and model load are
not in those figures; they add a few percent. This is model time, not booked time — see the
GPU-hour record in `RUN_LOG.txt`, which is far larger because Colab bills connected wall clock.

**Recommended configuration: mixed precision**, argued from the tables rather than asserted. The
filter is accuracy first — anything costing more than one point of accuracy is excluded regardless
of speed, which removes gradient accumulation at −0.0200 — then the fastest survivor wins.

| | |
|---|---|
| at the HW4.a batch of 16 | 320.8 samples/s (+65.2%), peak 3.300 GB |
| at the shared batch of 256 | 1565.2 samples/s (+530.4%), peak 15.381 GB (7.281 GB saved) |
| eval accuracy | 0.6893 (+0.0253) |
| max batch | 512 |
| one full fine-tune | 0.009 GPU-hours |

The memory headroom is worth little on this card by itself, because the batch I want already fits.
It becomes worth something only in combination: if a batch above 512 were needed, the combination
arm reaches 2048 at 1121.4 samples/s, still 4.5x the baseline.

### HW4.5 summary

| quantity | value |
|---|---|
| best peak-memory configuration | best combination, 3.904 GB at batch 256 (1.606 GB at batch 16) |
| best throughput configuration | mixed precision, 1565.2 samples/s at batch 256 |
| best wall-clock configuration | mixed precision, 32.7 s for a 3-epoch fine-tune |
| largest batch that runs (baseline) | 256 |
| largest batch that runs at all | 2048, with checkpointing or the combination |
| GPU-hours, one full fine-tune | 0.009 |

This is the HW4.5 summary. It is not an HW5 baseline.

## What one card cannot answer

One A100 40 GB was available for the entire assignment. Three requirements assume two cards, and
each is handled explicitly rather than quietly:

- **Throughput vs batch size for both cards, and whether the plateau batch is the same on both.**
  Measured on one card. The plateau is not observable even on that one, because the memory wall
  arrives first.
- **The ratio of maximum batch sizes against the ratio of VRAM.** Answered from the fitted memory
  model, with every cross-card figure labelled as a prediction. The question it is really asking —
  why the two ratios cannot be equal — is answerable from one card, because the whole effect lives
  in the fixed term.
- **Part D on both cards.** Measured on one.

Part C ran at world size 1, which validates the distributed code path and yields a real floor for
the collective's own cost, but is not a scaling result.

The figures and tables are built by globbing `measurements/*/`, so a second card's results would
fill in with no code change.

## Reproducibility

`SEED = 9015` seeds python, numpy and torch before the model is constructed, and the DataLoader
generator is reset for every arm so all arms see the same data order. The row range and the three
splits are therefore identical across runs, and they were: rows 15–5014 and 3500/750/750 in all
four runs. Peak memory figures are deterministic and reproduced exactly. Throughput and wall clock
move by a few percent between runs; only the large ratios are worth reading. Results on a different
card will differ throughout, which is what Part A is about.

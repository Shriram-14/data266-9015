# HW12 — measured results

Every number below is read out of `results.json`, which the notebook wrote during the run.
Nothing here is typed by hand.

Run on one Tesla T4 (15.64 GB, compute 7.5), 2026-11-24T19:29:00+00:00.
torch 2.14.1+cu130, transformers 5.22.1, gptqmodel 7.10.0, python 3.13.16.

The two parts are reported separately throughout. Perplexity on language modelling and
four-class topic accuracy are not comparable quantities, and there is no table holding all
four models.

## Part 1 — GPTQ

### What was quantized

| quantity | value |
|---|---|
| model | `Qwen/Qwen3-0.6B` |
| revision | `c1899de289a04d12100db370d81485cdf75e47ca` |
| architecture | Qwen3ForCausalLM |
| parameters | 596,049,920 |
| layers / hidden / vocab | 28 / 1024 / 151,936 |
| quantization | 4-bit, group size 128, sym=True, desc_act=False |
| calibration | 128 rows from the wikitext2 train split |
| quantization time | 270.7s (4.5 min) |
| linear layers after quantization | {'TritonV2Linear': 196, 'Linear': 1} |
| a packed tensor | `('model.layers.0.self_attn.k_proj.qweight', ((128, 1024), 'torch.int32'))` |

The module count is the thing to notice: 196 linear layers were replaced with packed 4-bit
versions and 1 was left in fp16. The embedding table was not quantized at all, and that is
what caps the compression: 151,936 x 1024 is 155,582,464 parameters, 26% of the
model, and 311 MB on its own in fp16.

### Table HW11.1 — GPTQ comparison on the same LLM and task

| Configuration | Quality metric | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Base LLM (fp16) | ppl 21.058 / loss 3.0473 | 2828.14 / 3965.19 | 1.21 | 1203.6 |
| GPTQ-quantized (4-bit, g128) | ppl 22.494 / loss 3.1133 | 7438.44 / 7882.47 | 0.565 | 552.9 |

Quality is measured on 298,938 Wikitext2 test tokens in 145 non-overlapping windows of 2048.
Latency is 30 repetitions of generating 64 tokens from one prompt, greedy, batch 1, after warmup.

| effect | measurement |
|---|---|
| perplexity | 21.058 to 22.494 (+1.436, +6.82%) |
| evaluation loss | 3.0473 to 3.1133 |
| p50 latency | 2828.14 ms to 7438.44 ms (2.63x, i.e. slower) |
| p95 latency | 3965.19 ms to 7882.47 ms |
| per token | 44.19 ms to 116.23 ms |
| peak GPU memory | 1.21 GB to 0.565 GB (2.14x smaller) |
| size on disk | 1203.6 MB to 552.9 MB (2.18x smaller) |

Two of these deserve a sentence each.

**The compression is 2.18x, not 4x.** Four bits instead of sixteen is a four-fold reduction of the
weights that get quantized, and the arithmetic reconstructs the measured file size: about
440M quantized parameters at 4 bits is roughly 220 MB, group scales and zero points at
group size 128 add around 20 MB, and the untouched fp16 embedding table adds 311 MB, which
totals about 551 MB against the 552.9 MB actually written. The ceiling is set by the part of
the model GPTQ does not touch, and on a small model with a 151k vocabulary that part is large.

**The quantized model is 2.6x slower.** 4-bit weights are unpacked back to fp16 before each matrix
multiply, and at this size single-stream generation on a T4 is not starved for memory
bandwidth, so the extra arithmetic has nothing to hide behind. Quantization repays its
dequantization cost in time only when fetching weights, rather than multiplying them, is the
bottleneck.

## Part 2 — Knowledge distillation

### Data and the teacher

| quantity | value |
|---|---|
| dataset | `fancyzhx/ag_news`, 120,000 train / 7,600 test |
| classes | World, Sports, Business, Sci/Tech (1900 of each in test) |
| token lengths | median 51, p95 81, max 217 |
| truncated at 128 tokens | 0.75% |
| teacher | fine-tuned bert-base-uncased in this notebook |
| teacher training | 1 epoch, lr 2e-05, batch 32, 11.1 min |
| teacher parameters | 109,485,316 |
| label order check | best permutation [0, 1, 2, 3] at 94.46%, runner-up 51.76% |
| teacher logits | [120000, 4] in 14.9 min (134.4/s) |
| logits agree with train labels | 96.12% |
| teacher mean confidence | 0.957 |

Truncating at 128 tokens costs almost nothing: only 0.75% of articles are longer. The label
order check matters more than it looks — the identity mapping scores
94.46% and the next-best permutation 51.76%, so a permuted teacher would have been caught
rather than quietly producing plausible numbers. The cached logits agreeing with the training labels
96.12% of the time is the same kind of check: a cache misaligned with the dataset order would
sit near 25%.

### Table HW11.2 — the separate distillation comparison on AG News

| Configuration | Accuracy | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Teacher (BERT-base, 109M) | 94.46% | 11.96 / 14.02 | 1.205 | 438.7 |
| Best distilled student (T=1, alpha=0.75, 67M) | 94.30% | 4.5 / 5.4 | 0.865 | 268.6 |

| effect | measurement |
|---|---|
| accuracy | 94.46% to 94.3% (-0.16 points, 99.83% retained) |
| distinguishable from the teacher? | McNemar p = 0.427355, disagreements 102/90 — no |
| parameters | 109,485,316 to 66,956,548 (61.2%) |
| p50 latency | 11.96 ms to 4.5 ms (2.66x faster) |
| peak memory | 1.205 GB to 0.865 GB |
| size on disk | 438.7 MB to 268.6 MB (1.63x smaller) |

The student is statistically indistinguishable from its teacher (p = 0.427355) while being 61% of
its size and 2.66x quicker per example. That is the result the brief asks for, and it is a good one.

### Temperature sweep

Four temperatures, every student reinitialised from the same pretrained checkpoint under SEED = 9015,
alpha fixed at 0.5, nothing else changed.

| T | accuracy |
|---|---|
| 1 | 94.24%  **← nominal best** |
| 2 | 94.18% |
| 5 | 94.01% |
| 10 | 94.14% |

| comparison | difference | disagreements (b/c) | McNemar p | verdict |
|---|---|---|---|---|
| T1 vs T2 | -0.06 | 67/63 | 0.7926 | not distinguishable |
| T1 vs T5 | -0.23 | 80/63 | 0.1807 | not distinguishable |
| T1 vs T10 | -0.10 | 86/79 | 0.6406 | not distinguishable |
| T2 vs T5 | -0.17 | 67/54 | 0.2753 | not distinguishable |
| T2 vs T10 | -0.04 | 77/74 | 0.8708 | not distinguishable |
| T5 vs T10 | +0.13 | 51/61 | 0.3952 | not distinguishable |

**The sweep is flat.** The spread across all four temperatures is 0.23 points and not one pair
is distinguishable — the smallest p-value among the six comparisons is 0.18. The
replicate settles it:

| run | accuracy |
|---|---|
| T = 1, seed 9015 | 94.24% |
| T = 1, seed 1234 | 94.05% |
| gap from changing only the seed | 0.19 points (McNemar p = 0.356) |

Changing the random seed alone moves accuracy 0.19 points, against a 0.23-point spread
across the entire temperature sweep. So "the best temperature is 1" is not a finding; it is the top of a
list whose order would likely reshuffle under another seed. The defensible statement is that
temperature did not matter on this task.

### Loss-weighting sweep

T fixed at 1, three fresh students, everything else unchanged.

| alpha (weight on cross-entropy) | accuracy |
|---|---|
| 0.25 | 93.91% |
| 0.5 | 94.24% |
| 0.75 | 94.3%  **← best** |

| comparison | difference | disagreements (b/c) | McNemar p | verdict |
|---|---|---|---|---|
| a0.25 vs a0.5 | +0.33 | 56/81 | 0.0399 | distinguishable |
| a0.25 vs a0.75 | +0.39 | 76/106 | 0.0313 | distinguishable |
| a0.5 vs a0.75 | +0.06 | 70/75 | 0.7399 | not distinguishable |

**This sweep did find something, and it argues against distillation.** At alpha = 0.25, where three
quarters of the loss comes from the teacher, accuracy falls to 93.91% and that is distinguishable
from both alpha = 0.5 (p = 0.040) and alpha = 0.75 (p = 0.031). Leaning harder on the
teacher's soft targets made the student worse. The top two, 0.5 and 0.75, cannot be told apart (p = 0.74).

A free check fell out of this design: alpha = 0.5 here repeats the temperature sweep's winning run
exactly, and the two agreed to 0.0000 points. A fixed seed reproduces a training run, so every
difference the sweeps report is caused by the hyperparameter rather than the shuffle.

### What distillation was actually worth

| configuration | accuracy |
|---|---|
| teacher (BERT-base) | 94.46% |
| best distilled student | 94.3% |
| student trained on labels alone, no teacher | 94.28% |
| difference distillation makes | +0.02 points (McNemar p = 0.933) |

**Distillation bought essentially nothing here.** A cross-entropy-only student — same
architecture, same data, same schedule, no teacher — came within
0.02 points of the best distilled
student, with a McNemar p-value of 0.93 and a gap well inside the 0.19-point seed noise.

The brief does not ask for this baseline, and without it the obvious conclusion from Part 2
would have been that distillation produced a student matching its teacher at 61% of the size.
That conclusion would have been wrong about the cause. What DistilBERT delivered was its own
architecture — 61% of the parameters, 2.66x the speed, 99.83% of the accuracy — and the
labels alone were enough to train it there.

### Where the compression hurts

| class | n | teacher | student | change |
|---|---|---|---|---|
| Sci/Tech | 1900 | 92.68% | 91.11% | -1.57 |
| World | 1900 | 96.05% | 95.53% | -0.52 |
| Sports | 1900 | 98.89% | 99.16% | +0.27 |
| Business | 1900 | 90.21% | 91.42% | +1.21 |

**Sci/Tech degrades most**, from 92.68% to 91.11%, -1.57 points. Business moved the
other way and the two changes are one event seen from either side: the student shifted the
Business/Sci-Tech boundary rather than losing competence in general.

Of the 55 Sci/Tech articles the teacher gets right and the student gets wrong, the student's
predictions were {'World': 5, 'Sports': 1, 'Business': 49, 'Sci/Tech': 0} — 49 of 55 in a single direction.

The five it was most confident about:

1. **true Sci/Tech, student said Business** (39 words)
   > Unisys to lay off 1,400 workers Unisys Corp. plans to cut 1,400 jobs, primarily in general and administrative areas, and consolidate its office space worldwide, it announced Wednesday. The cuts represent 3.8 percent of the company's staff of 37,000.

2. **true Sci/Tech, student said Business** (35 words)
   > Microsoft finalises three-year government deal Hot on the heels of its 10-year strategic partnership with the London Borough of Newham, Microsoft is close to signing a new broad three-year public sector agreement with the government. 

3. **true Sci/Tech, student said Business** (33 words)
   > Report: IBM software executive to become CA CEO Computer Associates is set to name a recently departed IBM executive as its new chief executive officer, The Wall Street Journal reported online on Monday.

4. **true Sci/Tech, student said Business** (40 words)
   > Dell cuts prices on many corporate products Dell on Monday said it had cut prices by as much as fifth for a range of products aimed at US corporate customers, as the computer maker passed along savings from cheaper components.

5. **true Sci/Tech, student said Business** (20 words)
   > Flower power turns up the volume A Japanese company has come up with a way of turning flowers into loudspeakers.

What the first four share is that they are *corporate* stories about technology companies —
layoffs, a government contract, an executive appointment, a price cut — where every surface
cue is the vocabulary of business and the only thing making them Sci/Tech is that the company
happens to sell technology. The teacher still resolves them; the student has collapsed to the
simpler rule that company news is business news. The fifth is the opposite case and more
interesting: a genuine technology story whose vocabulary is flowers and loudspeakers, carrying
none of the usual Sci/Tech markers at all.

### Confusion matrices

Teacher (rows true, columns predicted):

| true \ predicted | World | Sports | Business | Sci/Tech |
|---|---|---|---|---|
| **World** | **1825** | 12 | 32 | 31 |
| **Sports** | 9 | **1879** | 8 | 4 |
| **Business** | 45 | 8 | **1714** | 133 |
| **Sci/Tech** | 32 | 10 | 97 | **1761** |

Student (rows true, columns predicted):

| true \ predicted | World | Sports | Business | Sci/Tech |
|---|---|---|---|---|
| **World** | **1815** | 17 | 38 | 30 |
| **Sports** | 5 | **1884** | 7 | 4 |
| **Business** | 48 | 6 | **1737** | 109 |
| **Sci/Tech** | 29 | 8 | 132 | **1731** |

## The loss, and the check on it

| quantity | value |
|---|---|
| KL term when student logits equal the teacher's | 0.0 |
| KL x T^2 at T = 1.0 | 0.5307 |
| KL x T^2 at T = 2.0 | 0.6256 |
| KL x T^2 at T = 5.0 | 0.6573 |
| KL x T^2 at T = 10.0 | 0.6596 |
| spread across temperatures | 1.24x |

The `T**2` factor is the part of this loss that is easy to get wrong and invisible when
wrong. Dividing the logits by T shrinks the gradients by roughly 1/T^2, so without the factor
the effective learning rate on the distillation term would fall as T rose and the temperature
sweep would have been measuring a learning-rate sweep instead. Holding the term within 1.24x
across T = 1 to 10 is what makes the sweep a temperature sweep.


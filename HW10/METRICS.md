# HW10 — measured results

Every number below is read out of `results.json`, which the notebook's last-but-one cell
wrote during the run. Nothing here is typed by hand.

Run on one Tesla T4, 2026-11-05T20:52:04+00:00, torch 2.11.0+cu130, python 3.13.16.
Embedding model `mixedbread-ai/mxbai-embed-large-v1`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, generator `Qwen/Qwen2.5-0.5B-Instruct`.

## 1. Corpus and preprocessing

| quantity | value |
|---|---|
| dataset | `ccdv/arxiv-summarization`, `document` configuration, train split |
| documents | 100, streamed in 9.8s |
| article characters | 3,637,064 total, 26,576 median, 193,700 longest |
| newline characters in all articles | 0 |
| `@xmath` occurrences | 38,378 |
| `@xcite` occurrences | 2,809 |
| distinct numbered `@xmath` tokens | 1,287 |
| share of all characters that were placeholders | 9.4% |
| corpus size before / after normalisation | 3,637,064 / 3,341,631 |

The newline count is the one that decided the chunking design: there are none, so this corpus
has no paragraph structure and sentences are the only boundary available.

## 2. The two chunking strategies

Both use the same target size and overlap, so sentence awareness is the only variable.

| quantity | strategy 1, fixed-size | strategy 2, structure-aware |
|---|---|---|
| chunk size / overlap | 1200 / 200 | 1200 / 200 |
| chunks | 3,377 | 3,431 |
| chunks per document | 33.8 | 34.3 |
| length mean / median | 1183 / 1200 | 1082 / 1125 |
| length min / max | 215 / 1200 | 53 / 1199 |
| chunks over the target size | 0 | 0 |
| **ends on a sentence boundary** | **0.044** | **0.979** |
| split time | 16.51s | 0.10s |
| embedding time | 66s (51 chunks/s) | 67s (51 chunks/s) |

Index sizes differ by 1.6%, so the comparison is not confounded by one index simply
holding more text. The boundary figures differ by 93 points, which is the intended
difference and the only one.

## 3. Vector store and index fidelity

`chromadb`, two persisted collections, 115 MB on disk. HNSW configured at `{'space': 'cosine', 'ef_construction': 400, 'ef_search': 400}`.

| setting | overlap@10 with exact cosine | overlap@50 | rank 1 identical | ms/query |
|---|---|---|---|---|
| tuned (ef_search 400) | 0.995 | 0.998 | 1.00 | 2.7 |
| chroma defaults | 0.995 | 0.992 | 1.00 | 2.2 |

This is a check that came back negative, and it is worth saying so plainly. I tuned `ef_search` up from
ChromaDB's default because a synthetic sweep at this dimensionality lost half the true top ten at the
default setting. On the real embeddings at this corpus size the default is already essentially exact: the
two settings differ by +0.0 points of overlap@10 and agree on rank 1 for every probe query. So the
precaution cost +0.5 ms per query and bought nothing measurable here. What it did buy is the
knowledge that the metrics below are measuring retrieval and not index approximation, which could not
have been assumed.

## 4. Queries and relevance

| quantity | value |
|---|---|
| queries | 100, one per document, from the second abstract sentence |
| full query mean length | 181 characters |
| short query mean length | 64 characters |
| relevant chunks per query, document level | 33.8 (fixed) / 34.3 (structure) |
| relevant chunks per query, passage level | 3 for both, by construction |
| candidate pool depth for reranking | 50 |

The embedding model is asymmetric and wants a prefix on queries only. Measured on short queries at
passage-level relevance: without the prefix P@5 0.304 and MRR 0.625, with it P@5 0.304 and
MRR 0.659. Precision is unchanged and MRR gains +3.4 points, so the prefix reorders the top of the list
without changing which chunks are in it. Smaller than I expected, and applied everywhere regardless.

## 5. The full grid

Two chunking strategies x two query hardness levels x two relevance definitions x with and
without reranking x two values of K. `nR@K` is recall divided by its own ceiling `min(K, |relevant|)`.

| strategy | query | relevance | stage | K | P@K | R@K | nR@K | MRR | Success@K |
|---|---|---|---|---|---|---|---|---|---|
| fixed | full | doc | base | 5 | 0.872 | 0.200 | 0.876 | 0.959 | 0.980 |
| fixed | full | doc | base | 10 | 0.812 | 0.346 | 0.832 | 0.959 | 1.000 |
| fixed | full | doc | rerank | 5 | 0.882 | 0.201 | 0.886 | 0.978 | 1.000 |
| fixed | full | doc | rerank | 10 | 0.813 | 0.343 | 0.834 | 0.978 | 1.000 |
| fixed | full | passage | base | 5 | 0.344 | 0.573 | 0.573 | 0.712 | 0.840 |
| fixed | full | passage | base | 10 | 0.227 | 0.757 | 0.757 | 0.712 | 0.930 |
| fixed | full | passage | rerank | 5 | 0.416 | 0.693 | 0.693 | 0.845 | 0.970 |
| fixed | full | passage | rerank | 10 | 0.256 | 0.853 | 0.853 | 0.845 | 1.000 |
| fixed | short | doc | base | 5 | 0.736 | 0.157 | 0.740 | 0.861 | 0.880 |
| fixed | short | doc | base | 10 | 0.666 | 0.265 | 0.679 | 0.861 | 0.910 |
| fixed | short | doc | rerank | 5 | 0.786 | 0.171 | 0.790 | 0.923 | 0.940 |
| fixed | short | doc | rerank | 10 | 0.704 | 0.279 | 0.720 | 0.923 | 0.950 |
| fixed | short | passage | base | 5 | 0.284 | 0.473 | 0.473 | 0.611 | 0.750 |
| fixed | short | passage | base | 10 | 0.185 | 0.617 | 0.617 | 0.611 | 0.810 |
| fixed | short | passage | rerank | 5 | 0.396 | 0.660 | 0.660 | 0.820 | 0.900 |
| fixed | short | passage | rerank | 10 | 0.229 | 0.763 | 0.763 | 0.820 | 0.910 |
| structure | full | doc | base | 5 | 0.864 | 0.201 | 0.868 | 0.961 | 0.990 |
| structure | full | doc | base | 10 | 0.818 | 0.355 | 0.839 | 0.961 | 1.000 |
| structure | full | doc | rerank | 5 | 0.880 | 0.199 | 0.884 | 0.973 | 1.000 |
| structure | full | doc | rerank | 10 | 0.810 | 0.339 | 0.830 | 0.973 | 1.000 |
| structure | full | passage | base | 5 | 0.358 | 0.597 | 0.597 | 0.737 | 0.900 |
| structure | full | passage | base | 10 | 0.233 | 0.777 | 0.777 | 0.737 | 0.960 |
| structure | full | passage | rerank | 5 | 0.420 | 0.700 | 0.700 | 0.849 | 0.960 |
| structure | full | passage | rerank | 10 | 0.258 | 0.860 | 0.860 | 0.849 | 0.990 |
| structure | short | doc | base | 5 | 0.726 | 0.158 | 0.730 | 0.859 | 0.880 |
| structure | short | doc | base | 10 | 0.667 | 0.270 | 0.681 | 0.859 | 0.930 |
| structure | short | doc | rerank | 5 | 0.776 | 0.168 | 0.780 | 0.918 | 0.950 |
| structure | short | doc | rerank | 10 | 0.686 | 0.270 | 0.701 | 0.918 | 0.950 |
| structure | short | passage | base | 5 | 0.304 | 0.507 | 0.507 | 0.659 | 0.800 |
| structure | short | passage | base | 10 | 0.195 | 0.650 | 0.650 | 0.659 | 0.870 |
| structure | short | passage | rerank | 5 | 0.400 | 0.667 | 0.667 | 0.841 | 0.910 |
| structure | short | passage | rerank | 10 | 0.234 | 0.780 | 0.780 | 0.841 | 0.920 |

Under document-level relevance `R@K` cannot exceed about 0.15 at K=5, because the relevant set is
every chunk of the source document. That ceiling moves with the chunk count, which is why the
passage-level definition with a fixed gold set exists and why `nR@K` is reported next to `R@K`.

### The reranker's ceiling

Reranking reorders 50 candidates and cannot introduce a 51st, so Success@50 bounds everything it can do.

| strategy | query | relevance | Success@50 | Success@10 base | Success@10 reranked | headroom |
|---|---|---|---|---|---|---|
| fixed | full | doc | 1.000 | 1.000 | 1.000 | 0.000 |
| fixed | full | passage | 1.000 | 0.930 | 1.000 | 0.070 |
| fixed | short | doc | 0.970 | 0.910 | 0.950 | 0.060 |
| fixed | short | passage | 0.940 | 0.810 | 0.910 | 0.130 |
| structure | full | doc | 1.000 | 1.000 | 1.000 | 0.000 |
| structure | full | passage | 1.000 | 0.960 | 0.990 | 0.040 |
| structure | short | doc | 0.970 | 0.930 | 0.950 | 0.040 |
| structure | short | passage | 0.940 | 0.870 | 0.920 | 0.070 |

## 6. Comparison 1 — without against with reranking

Differences are reranked minus base, in points. The interval is a 95% paired bootstrap over the
100 queries, resampled 5,000 times; both arms answer the identical query set, so the per-query
difference is the quantity with a distribution.

| strategy | query | relevance | K | P@K base | P@K rerank | dP | 95% CI | MRR base | MRR rerank | dMRR | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | full | doc | 5 | 0.872 | 0.882 | +1.0 | [-2.8, +4.6] | 0.959 | 0.978 | +2.0 | [-1.7, +5.9] |
| fixed | full | doc | 10 | 0.812 | 0.813 | +0.1 | [-3.1, +3.1] | 0.959 | 0.978 | +2.0 | [-1.7, +5.9] |
| fixed | full | passage | 5 | 0.344 | 0.416 | +7.2 | [+3.6, +10.6] | 0.712 | 0.845 | +13.2 | [+7.0, +19.5] |
| fixed | full | passage | 10 | 0.227 | 0.256 | +2.9 | [+1.3, +4.5] | 0.712 | 0.845 | +13.2 | [+7.0, +19.5] |
| fixed | short | doc | 5 | 0.736 | 0.786 | +5.0 | [+1.0, +9.0] | 0.861 | 0.923 | +6.2 | [+0.8, +12.0] |
| fixed | short | doc | 10 | 0.666 | 0.704 | +3.8 | [+0.6, +7.0] | 0.861 | 0.923 | +6.2 | [+0.8, +12.0] |
| fixed | short | passage | 5 | 0.284 | 0.396 | +11.2 | [+8.4, +14.2] | 0.611 | 0.820 | +20.9 | [+13.7, +28.6] |
| fixed | short | passage | 10 | 0.185 | 0.229 | +4.4 | [+3.0, +5.8] | 0.611 | 0.820 | +20.9 | [+13.7, +28.6] |
| structure | full | doc | 5 | 0.864 | 0.880 | +1.6 | [-2.0, +5.2] | 0.961 | 0.973 | +1.2 | [-2.0, +4.4] |
| structure | full | doc | 10 | 0.818 | 0.810 | -0.8 | [-4.0, +2.4] | 0.961 | 0.973 | +1.2 | [-2.0, +4.4] |
| structure | full | passage | 5 | 0.358 | 0.420 | +6.2 | [+2.4, +10.0] | 0.737 | 0.849 | +11.2 | [+4.5, +17.8] |
| structure | full | passage | 10 | 0.233 | 0.258 | +2.5 | [+1.2, +3.8] | 0.737 | 0.849 | +11.2 | [+4.5, +17.8] |
| structure | short | doc | 5 | 0.726 | 0.776 | +5.0 | [+0.8, +9.4] | 0.859 | 0.918 | +5.9 | [+1.3, +11.0] |
| structure | short | doc | 10 | 0.667 | 0.686 | +1.9 | [-1.5, +5.3] | 0.859 | 0.918 | +5.9 | [+1.3, +11.0] |
| structure | short | passage | 5 | 0.304 | 0.400 | +9.6 | [+6.6, +12.8] | 0.659 | 0.841 | +18.2 | [+11.3, +25.4] |
| structure | short | passage | 10 | 0.195 | 0.234 | +3.9 | [+2.6, +5.2] | 0.659 | 0.841 | +18.2 | [+11.3, +25.4] |

11 of 16 precision differences have intervals excluding zero. The gain is +1.6 points on the
easiest setting and +9.6 points with +18.2 MRR points on the hardest — the same reranker over the same
index, differing only in how hard a question the evaluation asks.

Cost: retrieval 3.5 ms per query, reranking 307 ms per query for 50 candidates, roughly
89x the retrieval cost.

## 7. Comparison 2 — fixed-size against structure-aware chunking

Differences are structure minus fixed, in points, same bootstrap.

| query | relevance | stage | K | fixed P@K | structure P@K | dP | 95% CI | fixed MRR | structure MRR | dMRR | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | doc | base | 5 | 0.872 | 0.864 | -0.8 | [-3.4, +1.8] | 0.959 | 0.961 | +0.3 | [-1.8, +2.6] |
| full | doc | base | 10 | 0.812 | 0.818 | +0.6 | [-0.9, +2.2] | 0.959 | 0.961 | +0.3 | [-1.8, +2.6] |
| full | doc | rerank | 5 | 0.882 | 0.880 | -0.2 | [-2.0, +1.6] | 0.978 | 0.973 | -0.5 | [-2.3, +1.2] |
| full | doc | rerank | 10 | 0.813 | 0.810 | -0.3 | [-1.7, +1.1] | 0.978 | 0.973 | -0.5 | [-2.3, +1.2] |
| full | passage | base | 5 | 0.344 | 0.358 | +1.4 | [-2.2, +5.0] | 0.712 | 0.737 | +2.5 | [-3.9, +9.0] |
| full | passage | base | 10 | 0.227 | 0.233 | +0.6 | [-0.8, +2.1] | 0.712 | 0.737 | +2.5 | [-3.9, +9.0] |
| full | passage | rerank | 5 | 0.416 | 0.420 | +0.4 | [-2.6, +3.4] | 0.845 | 0.849 | +0.5 | [-4.5, +5.3] |
| full | passage | rerank | 10 | 0.256 | 0.258 | +0.2 | [-0.8, +1.2] | 0.845 | 0.849 | +0.5 | [-4.5, +5.3] |
| short | doc | base | 5 | 0.736 | 0.726 | -1.0 | [-3.4, +1.6] | 0.861 | 0.859 | -0.2 | [-3.9, +3.5] |
| short | doc | base | 10 | 0.666 | 0.667 | +0.1 | [-1.8, +2.2] | 0.861 | 0.859 | -0.2 | [-3.9, +3.5] |
| short | doc | rerank | 5 | 0.786 | 0.776 | -1.0 | [-3.4, +1.2] | 0.923 | 0.918 | -0.5 | [-3.2, +2.3] |
| short | doc | rerank | 10 | 0.704 | 0.686 | -1.8 | [-3.6, +0.0] | 0.923 | 0.918 | -0.5 | [-3.2, +2.3] |
| short | passage | base | 5 | 0.284 | 0.304 | +2.0 | [-0.8, +4.8] | 0.611 | 0.659 | +4.8 | [-1.6, +11.2] |
| short | passage | base | 10 | 0.185 | 0.195 | +1.0 | [-0.3, +2.2] | 0.611 | 0.659 | +4.8 | [-1.6, +11.2] |
| short | passage | rerank | 5 | 0.396 | 0.400 | +0.4 | [-2.4, +3.2] | 0.820 | 0.841 | +2.2 | [-2.2, +6.7] |
| short | passage | rerank | 10 | 0.229 | 0.234 | +0.5 | [-0.6, +1.7] | 0.820 | 0.841 | +2.2 | [-2.2, +6.7] |

**This comparison is a null result.** 0 of 16 precision differences and 0 of 16 MRR differences have
intervals excluding zero. The largest difference in either direction is 2.0 points, and the signs are not
consistent across settings. Sentence-aware chunking made no difference this experiment can detect on this
corpus at this chunk size.

That is a weaker claim than I expected to be making, and the intervals are the reason I am making it. On a
20-document subset during development the same comparison showed +5.0 precision points on full-sentence
queries and -3.0 on short ones; at 100 queries with intervals attached, both readings turn out to be noise.
A point estimate that changes sign with the query sample is not evidence, and without the bootstrap I would
have had no principled way to say so.

## 8. Comparison 3 — without against with conversational memory

One variable: whether the first user turn is prepended to the second before retrieval. 100 conversations
of each kind, structure-aware index, passage-level relevance.

| follow-up | memory | K | P@K | R@K | MRR | Success@K | n |
|---|---|---|---|---|---|---|---|
| elliptical | none | 5 | 0.000 | 0.000 | 0.002 | 0.000 | 100 |
| elliptical | none | 10 | 0.001 | 0.003 | 0.002 | 0.010 | 100 |
| elliptical | memory | 5 | 0.208 | 0.347 | 0.451 | 0.680 | 100 |
| elliptical | memory | 10 | 0.167 | 0.557 | 0.451 | 0.850 | 100 |
| partial | none | 5 | 0.068 | 0.113 | 0.160 | 0.250 | 100 |
| partial | none | 10 | 0.059 | 0.197 | 0.160 | 0.410 | 100 |
| partial | memory | 5 | 0.238 | 0.397 | 0.513 | 0.750 | 100 |
| partial | memory | 10 | 0.176 | 0.587 | 0.513 | 0.890 | 100 |
| shift | none | 5 | 0.358 | 0.597 | 0.737 | 0.900 | 100 |
| shift | none | 10 | 0.233 | 0.777 | 0.737 | 0.960 | 100 |
| shift | memory | 5 | 0.116 | 0.193 | 0.246 | 0.310 | 100 |
| shift | memory | 10 | 0.090 | 0.300 | 0.246 | 0.440 | 100 |

| follow-up | dP@5 | 95% CI | dMRR | 95% CI | dSuccess@5 |
|---|---|---|---|---|---|
| elliptical | +20.8 | [+17.2, +24.6] | +44.9 | [+37.8, +52.4] | +68.0 |
| partial | +17.0 | [+12.8, +21.2] | +35.2 | [+27.3, +43.1] | +50.0 |
| shift | -24.2 | [-28.4, -20.2] | -49.1 | [-57.5, -40.8] | -59.0 |

The elliptical case is the one the brief asks for and memory is worth +20.8 precision points on it,
with Success@5 going from 0.000 to 0.680. A query like "what are its main limitations?" has no content
words at all, so without history there is nothing for a retriever to match and it scores essentially zero.

The topic-shift case is the one the brief does not ask for, and it is where the mechanism costs 24.2 points.
Both intervals are far from zero and in opposite directions. The mechanism is byte-identical in all three
conditions; the only thing that changes is whether the stored turn is still on topic. A rewriter with no
relevance decision over its own history must either always use it or never use it, and each choice is
wrong for one of these conditions.

## 9. Corrections to my own earlier claims

Two things in this directory contradict what I wrote before the run, kept as corrections rather than
quietly edited away.

**The HNSW defaults were fine.** I tuned `ef_search` to 400 on the strength of a synthetic sweep in which
ChromaDB's default returned only half the exact top ten. On the real corpus the default measured
0.995 overlap@10 against the tuned 0.995, and both got rank 1 right every time. The defect I was
guarding against does not appear at this scale. The check was still worth running, because it is what
established that these metrics measure retrieval rather than index error, but the framing was wrong.

**I expected structure-aware chunking to win on MRR.** The mechanism argument is sound — a chunk that ends
mid-sentence is a worse standalone statement — but at 1200 characters with 200 of overlap the effect is
not detectable here. A plausible reason is that 1200 characters is long enough that a cut sentence is a
small fraction of the chunk's content, so the embedding is dominated by the intact remainder. Testing that
would mean varying chunk size, which would break the one-variable design this comparison depends on.


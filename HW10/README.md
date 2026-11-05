# DATA 266 — Homework 10

Retrieval-augmented generation over arXiv papers, with two chunking strategies, a cross-encoder
reranker, and a conversational memory mechanism, all measured against each other with
Precision@K, Recall@K and MRR.

Shriram Dundigalla · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. SEED drives every random source, including the bootstrap resampling. SLICE, HP_ID,
CLS_A and CLS_B have nothing to attach to in this assignment — the brief fixes the corpus as the
first 100 training documents, there is no classifier and no second hyperparameter configuration
to select — so they are recorded in the config cell and in `results.json` and otherwise unused.

## Files

| file | what it is |
|---|---|
| `hw10_rag_reranking.ipynb` | the submission, committed with every output intact |
| `METRICS.md` | every measured number, generated from `results.json` rather than typed |
| `RUN_LOG.txt` | the console output of the committed run, cell by cell |
| `AI_USE.md` | the assistant-use appendix required by section 0.5 |
| `results.json` | machine-readable results the final notebook cell wrote |
| `METRICS_fragment.md` | the summary table the notebook emitted, kept as written |
| `figure_1.png` … `figure_5.png` | the figures, also embedded inline in the notebook |
| `README.md` | this file |

## What the run produced

One Tesla T4, about seven minutes of compute. 100 documents, 3.64 M characters, 3,377 and 3,431
chunks under the two strategies, 100 evaluation queries, and 40 measured grid cells.

| comparison | result |
|---|---|
| reranking | significant on 11 of 16 settings; +1.6 P@5 points on the easiest, +9.6 P@5 and +18.2 MRR on the hardest |
| chunking | **a null result** — 0 of 16 precision and 0 of 16 MRR differences have intervals excluding zero |
| memory, elliptical follow-up | +20.8 P@5 points, 95% CI [+17.2, +24.6] |
| memory, topic shift | **-24.2 P@5 points**, 95% CI [-28.4, -20.2] |

The chunking null is the result I least expected and the one I am most confident about, because
the confidence intervals are what establish it. The memory pair is the finding worth arguing
about: the same mechanism, unchanged, is worth +20.8 points in one condition and -24.2 in
another, and that is a property of concatenation rather than a bug in it.

`METRICS.md` has every number. Two entries in it are corrections to claims I made in this file
before the run, kept rather than quietly edited: the HNSW defaults turned out to be adequate at
this corpus size, and structure-aware chunking did not win on MRR as I predicted.

## How to run it on Colab

`Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. Nothing else. There is no API
key, no Drive mount, no manual upload, and no cell that waits on input. On a T4 the whole
notebook is roughly fifteen to twenty-five minutes, almost all of it in one cell: embedding both
chunked corpora with a 335M-parameter model.

It also runs on CPU, correctly and much more slowly — about twenty minutes per chunking strategy
for the embedding step instead of a couple of minutes. The notebook detects this and says so in
the environment cell at the top rather than letting you discover it after half an
hour.

The last cell writes `hw10_submission_9015.zip` into `/content/hw10_out`, prints its sha256, and
asks the browser to download it. The one thing it cannot fetch for you is the executed notebook
itself: use `File > Download > Download .ipynb` so the outputs come with it.

If you want to check the plumbing before spending the GPU time, set `SMOKE = True` in the config
cell. That drops to 20 documents and takes about two minutes end to end. Every number in the
write-up assumes `SMOKE = False`.

## What the brief specifies, and where it has to be interpreted

The dataset, the document count and the three comparisons come straight from the assignment:
`ccdv/arxiv-summarization`, the `document` configuration, the first 100 documents of the train
split, two chunking strategies, a vector database from the named set, at least two sample
queries with and without reranking, a conversational memory mechanism demonstrated on a
dependent follow-up, and Precision@K, Recall@K and MRR throughout.

Three things the brief leaves open, and what I did with them.

**"Use the document subset."** `document` is not this dataset's default configuration — `section`
is — so it has to be named explicitly or you silently get the wrong corpus. The config cell names
it and says why in a comment. The dataset is also pure parquet now, with no loading script, so
`datasets` 4.x and 5.x work without `trust_remote_code`. The notebook streams the split and takes
the first 100 rows with `itertools.islice`, which reads only the leading row groups: seven seconds
instead of downloading 3.6 GB across fifteen shards, and still exactly "the first 100 of train"
in file order.

**"Two different chunking strategies."** The comparison is only interpretable if the two
strategies differ in one thing, so both use `chunk_size = 1200` and `chunk_overlap = 200` and
differ only in whether they respect sentence boundaries. Strategy 1 is
`CharacterTextSplitter(separator="")`, which cuts at a character count wherever that lands.
Strategy 2 is `RecursiveCharacterTextSplitter` with sentence-ending separators. They produce
chunk counts within about 1.6% of each other, so index size is not a confound, and they end on a
sentence boundary about 4% and about 98% of the time respectively. Section 2 measures exactly that
and asserts it, because the whole comparison is void if the two strategies are not actually
different in the intended way.

Worth recording: this corpus has no paragraph structure at all. There are zero newline characters
across all 100 articles. Sentences are the only boundary available, which is why the second
strategy is sentence-aware rather than paragraph-aware.

**"You may define relevance manually."** I did not do this, and the reason is the most important
design decision in the notebook. A hand-labelled set over 100 documents would either be too small
to say anything or would really be a heuristic that I had described as human judgement, which is
worse than a heuristic honestly labelled. Instead the notebook uses two automatic definitions and
states the bias of each:

- *document-level*: a retrieved chunk is relevant if it came from the document whose abstract the
  query was built from.
- *passage-level*: relevant means one of the `N_GOLD = 3` chunks inside that document with the
  highest lexical overlap with the query.

The second one exists because of something the first one hides, below. Both are printed in full
for the sample queries in section 5, so a reader can judge usefulness for themselves rather than
taking a label on trust.

## The finding that reorganised the notebook

My first evaluation protocol was the obvious one: document-level relevance, full abstract
sentences as queries. Prototyping it on all 100 documents, MRR sat around 0.95, `Success@50` was
1.000 exactly, and the two chunking strategies scored 0.862 and 0.856 at Precision@5. All three of
the required comparisons were vacuous. Not because reranking and chunking do nothing, but because
retrieving
the right document out of 100 topically unrelated arXiv papers is nearly trivial, and a saturated
measurement cannot distinguish anything.

So the notebook crosses two axes instead of picking one:

- query hardness: the full abstract sentence, or eight content words from it
- relevance: document-level, or passage-level with a fixed gold set

That is four difficulty settings, and every comparison is reported in all four. In the committed
run the reranking gain goes from +1.6 Precision@5 points on the easiest setting to +9.6 points
and +18.2 MRR points on the hardest, a factor of six, with MRR consistently moving further than
Precision@K. Nothing about the retriever or the reranker differs between those two rows. The
honest reading is therefore not "reranking helps by X" but "how much reranking appears to help is
mostly a statement about how hard you made the evaluation", which is what section 10 says.

The fixed-size passage-level gold set also removes a confound that makes raw Recall@K
uncomparable. Under document-level relevance the size of the relevant set is the number of chunks
that document produced, which differs between the two strategies, so their Recall@5 ceilings
differ and a difference in Recall@5 could be entirely an artefact of chunk count. Fixing the gold
set at three passages makes the relevant-set size identical across strategies. The notebook also
reports a `K`-capped recall and asserts that it coincides with plain recall under this gold set,
so the ceiling is visible rather than assumed.

## Why the comparisons carry confidence intervals

Section 7, 8 and 9 print a 95% paired bootstrap interval beside every difference, not just the
difference. This is not decoration. While developing the notebook I ran the chunking comparison
on a 20-document subset and the sign of the effect flipped between the two query sets: positive
on full-sentence queries, negative on short ones. A point estimate that can change sign with the
query sample is not evidence, and chunking is the smallest of the three effects here, so it is
the one most likely to be misread.

The bootstrap is paired because both arms answer the identical query set. The per-query
difference is the quantity with a distribution and the queries are the sampling unit, so
resampling queries and taking the mean difference is the right null to compare against.
`paired_ci` carries two self-tests: an interval over identical arms must contain zero, and one
over arms separated by a constant must not.

The reranking and memory effects turn out to be large enough that the intervals only confirm what
the means already said. Chunking is the one where they change the conclusion outright: at 100
queries, none of the sixteen precision differences and none of the sixteen MRR differences have
an interval excluding zero, and the largest difference in either direction is 2.0 points. Without
the bootstrap I would have reported the +5.0 points I saw on the 20-document subset as an effect.
With it, the honest finding is that sentence-aware chunking makes no difference this experiment
can detect on this corpus at this chunk size.

## One defect found before the first full run, and one precaution that was not needed

**A chunker that hung instead of failing.** My first chunking strategy 2 was a hand-written
greedy sentence packer that retained one sentence of overlap. If the retained sentence by itself
exceeded `chunk_size`, every iteration flushed the buffer and re-added that same sentence without
advancing, so it looped forever. This is reachable on this corpus: 24 sentences exceed 1200
characters, the longest is 8,368, and they occur in 10 of the 100 documents. It would not have
raised an error in Colab — it would have sat at a running cell indefinitely. The fix was to use
`RecursiveCharacterTextSplitter`, whose trailing `""` separator hard-splits an oversized unit,
which has the side benefit of matching the splitter the course demos use.

**An approximate index that I could not assume was accurate.** HNSW is an approximate structure
and its accuracy is governed by `ef_search`, whose ChromaDB default is small. On a clustered
1024-dimensional sweep at this scale the default returned only half the exact top-10 and got rank
1 wrong 53% of the time, so the notebook configures `ef_construction = 400, ef_search = 400` and
then re-measures tuned against default against brute-force cosine on the real embeddings.

That re-measurement is the reason this entry is phrased as a precaution rather than a fix: on the
real corpus the default is already essentially exact, 0.995 overlap@10 against 0.995 tuned, with
rank 1 identical for every probe query. My synthetic sweep did not transfer. The tuned settings
are kept because they cost half a millisecond per query, but they bought nothing measurable here.

The check was still worth running, and this is the part I would defend. The two chunking
strategies produce different embedding distributions, so there is no reason index error would be
equal across them, and an index that lost neighbours unevenly would have confounded the chunking
comparison specifically. Measuring it is what established that the numbers below describe
retrieval rather than approximation — which is a different thing from assuming it.

## What the memory mechanism is, and what it is not

`ConversationMemory` keeps the user turns of a conversation and rewrites a follow-up into a
standalone query by prepending the most recent ones. That is the entire mechanism: concatenation,
no relevance decision, no LLM rewriting.

It is demonstrated on three kinds of follow-up over the same 100 conversations:

- *elliptical*: "what about its limitations?" — unusable alone
- *partial*: names the topic but not the subject
- *shift*: a well-formed question about a different paper

The first two improve by a large margin with memory on. The third gets much worse. That is not a
bug in the implementation, it is the implementation: a mechanism that cannot decide whether the
stored turn is still relevant must either always use it or never use it, and each choice is wrong
for one of these conditions. Reporting only the elliptical case — which is the case the brief
asks for — would have made the mechanism look unambiguously good. The topic-shift condition is
the measurement that says what it costs, and it is the reason section 10 describes the fix as a
relevance decision over history rather than more history.

Section 9 ends with one conversation shown end to end, both turns, retrieved with and without
memory, and then the same two turns passed through a small local generator (`Qwen2.5-0.5B-
Instruct`, no API key) so the multi-turn demonstration produces real answers rather than
retrieved text alone.

## Verification before the first Colab run

Every code cell was executed locally in one namespace, in order, at `SMOKE = True` with a smaller
embedding model: 34 cells, 0 failures, about 100 seconds, all five figures written, `results.json`
complete with every named section, and the submission archive produced. The harness finds cells by
their leading comment and asserts the match is unique, rather than by index, because an index-based
harness silently tests the wrong cell the moment the notebook is reordered.

The notebook also carries its own checks, so a bad run is loud rather than plausible:

- the metric function is tested on a hand-worked case, an all-miss case, and a case where `K` caps
  recall
- the two chunking strategies are asserted to differ in sentence-boundary behaviour and to agree
  in chunk count
- the index is compared against exact cosine, with a warning below 0.95 overlap and a tripwire
  assert below 0.80
- the bootstrap is tested on identical and on separated arms
- the final cell asserts that no expected artefact is missing before it zips anything

Three bugs the dry run caught that reading would not have: `matplotlib.use("Agg")` left in the
imports, which would have produced a committed notebook with zero visible figures; a hardcoded
"100 articles" in a print that was wrong whenever `N_DOCS` changed; and an index-fidelity assert
strict enough to halt a fifteen-minute run on a marginal miss.

And one it missed, which is the more useful lesson. The harness sets `RUN_GENERATION = False` to
stay fast, so the generation cell was the one cell never executed locally — and it was the one
cell that failed on Colab, because transformers 5 returns a `BatchEncoding` from
`apply_chat_template` rather than a bare tensor. A cell excluded from the test for speed is a
cell with no test. `AI_USE.md` has the traceback and the fix.

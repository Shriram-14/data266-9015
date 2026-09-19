# DATA 266 — Homework 4

**Shriram Dundigalla** · SJSU ID 019099015 · SID4 9015 · SEED 9015

A mini GPT built from scratch — hand-written multi-head masked self-attention, transformer
decoder blocks, token and positional embeddings — trained on the balcony scene from *Romeo and
Juliet* and sampled with greedy, temperature and top-k decoding.

No `nn.Transformer`, no `nn.MultiheadAttention`, no HuggingFace. Attention is built from
`nn.Linear`, `nn.LayerNorm`, `nn.GELU`, `nn.Embedding`, matrix multiplication and softmax.

## Files

| File | What it is |
|---|---|
| `hw4_mini_gpt.ipynb` | The submission. 41 cells, run top to bottom with every output present. |
| `HW4_findings.pdf` | The findings document, 7 pages, both figures embedded plus all six samples. |
| `shakespeare.txt` | The corpus, as given. Read with a bare relative path. |
| `figure_1.png` | Training loss and perplexity against epoch. |
| `figure_2.png` | Novelty against invented-word rate, per decoding strategy. |
| `results.json` | Config, losses and metrics written by the notebook; the PDF is generated from it. |
| `METRICS.md` | Every measured number in one place. |
| `AI_USE.md` | Disclosure of AI assistance, and one thing it got wrong. |
| `RUN_LOG.txt` | Environment and the actual run. |

## How to run it

```bash
cd HW4
pip install torch matplotlib
jupyter notebook hw4_mini_gpt.ipynb   # then Run All
```

`shakespeare.txt` has to sit beside the notebook, which it does. Nothing else is needed — no
API keys, no downloads, no command-line arguments. Device selection is automatic (CUDA, then
Apple MPS, then CPU), and the whole notebook runs in **about 37 seconds** on an M4, of which 24
is training. On CPU expect a few minutes.

## What was built

| | value | requirement |
|---|---|---|
| sequence length | 128 | = 128 ✓ |
| attention heads | 4 (`d_head` 64) | ≥ 4 ✓ |
| decoder blocks | 4 | ≥ 2 ✓ |
| hidden dim | 256 | — |
| parameters | 3,217,457 | — |
| epochs | 8, Adam lr 3e-4 | 5–8 ✓ |

Decoder blocks are **post-norm** — `LayerNorm(x + Attention(x))` — which is the ordering the
assignment specifies. Worth noting the course demo's own code does the pre-norm variant
(`x + Attention(LayerNorm(x))`) even though its markdown describes post-norm; I followed the
spec.

## Results

Training loss fell from **2.4920 to 0.1406** over 8 epochs, a perplexity of 12.1 down to 1.15.

| strategy | copied verbatim | novel | invented words |
|---|---|---|---|
| greedy | **98%** | 2% | **2%** |
| T = 0.5 | 36% | 64% | 36% |
| T = 1.0 | 26% | 74% | 43% |
| T = 1.5 | 3% | **97%** | **66%** |
| k = 5 | 32% | 68% | 42% |
| k = 40 | 26% | 74% | 43% |

**Most coherent: greedy.** 98% of its character spans appear verbatim in the corpus, and it
contains one unbroken 304-character stretch copied exactly out of 406 generated.

**Most diverse: T = 1.5**, at 97% novel — but 66% of its words are not words.

The finding that matters more than the ranking is *why* the ranking comes out this way. The
corpus is 1,738 characters against 3.2M parameters — 1,851 parameters per character — so the
model memorises the scene, and greedy decoding wins because recall is effectively all that is
being measured. On the full works of Shakespeare this ordering would likely invert, with greedy
collapsing into repetition loops.

Three things the small corpus exposed that a large one would have hidden:

- **`k = 40` produced text byte-identical to plain `T = 1.0` sampling** across all 406
  characters. With a 49-character vocabulary the top 40 already hold 100.0% of the probability
  mass, so the filter discards nothing. The common default of `k = 50` would be a literal no-op
  here.
- **`k = 5` and `T = 1.0` share their first 53 characters exactly**, then split at `at this.`
  versus `at this?`. Top-k is a guard on the tail — it does nothing until the model is about to
  pick something improbable.
- **A lower loss made the assignment harder.** At lr `1e-3` the model reaches 0.056, but its
  distribution becomes so peaked that temperatures 0.5, 0.8 and 1.0 produced byte-identical
  text, as did k = 5, 10, 20 and 40. Keeping the demo's `3e-4` was the deliberate choice; see
  `AI_USE.md`.

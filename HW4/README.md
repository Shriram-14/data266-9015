# DATA 266 — Homework 4

**Shriram Dundigalla** · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. HW4 references none of them beyond SEED, which seeds the initialisation, the shuffle
and every sampling call.

A mini GPT built from scratch: hand-written multi-head masked self-attention, transformer
decoder blocks, token and positional embeddings, trained on the balcony scene from *Romeo and
Juliet* and sampled with greedy, temperature and top-k decoding.

No `nn.Transformer`, no `nn.MultiheadAttention`, no HuggingFace. Attention is built from
`nn.Linear`, `nn.LayerNorm`, `nn.GELU`, `nn.Embedding`, matrix multiplication and softmax.

## Files

| File | What it is |
|---|---|
| `hw4_mini_gpt.ipynb` | The submission. 41 cells, executed top to bottom with outputs intact. |
| `HW4_findings.pdf` | Findings document, 7 pages, both figures and all six samples. |
| `shakespeare.txt` | The corpus as given, read with a bare relative path. |
| `METRICS.md` | Required measurement tables (section 0.3). |
| `RUN_LOG.txt` | Console output from the run that produced the reported numbers (section 0.3). |
| `AI_USE.md` | AI-use appendix (section 0.5). |
| `figure_1.png` | Training loss and perplexity against epoch. |
| `figure_2.png` | Novelty against invented-word rate, per decoding method. |
| `results.json` | Config, losses, metrics and samples written by the notebook. |

## How to run it

The notebook needs `torch` and `matplotlib`. Both are in `.hw3venv` at the repo root, which also
has `ipykernel`, so run it from there.

**In Cursor or VS Code**, which is the simplest route:

1. Open `HW4/hw4_mini_gpt.ipynb`.
2. Click the kernel picker at the top right.
3. Choose **Python Environments → `.hw3venv`** (`/Users/x-sdundigalla/Desktop/GenAI/.hw3venv/bin/python`).
4. Run All.

**In a browser**, if you prefer Jupyter, install it first since the venv only has the `jupyter`
CLI that nbconvert pulls in:

```bash
cd /Users/x-sdundigalla/Desktop/GenAI
source .hw3venv/bin/activate
pip install jupyterlab
cd HW4
jupyter lab hw4_mini_gpt.ipynb
```

**Headless**, to reproduce the committed outputs exactly:

```bash
cd /Users/x-sdundigalla/Desktop/GenAI/HW4
source ../.hw3venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace hw4_mini_gpt.ipynb
```

`shakespeare.txt` has to sit beside the notebook, which it does, so start the kernel with `HW4`
as the working directory. Nothing else is needed: no keys, no downloads, no arguments. Device
selection is automatic (CUDA, then Apple MPS, then CPU). The whole notebook takes about 37
seconds on an M4, 24 of it training, and a few minutes on CPU.

## What was built

| | value | requirement |
|---|---|---|
| sequence length | 128 | = 128 ✓ |
| attention heads | 4 (`d_head` 64) | ≥ 4 ✓ |
| decoder blocks | 4 | ≥ 2 ✓ |
| hidden dim | 256 | — |
| parameters | 3,217,457 | — |
| training | 8 epochs, Adam lr 3e-4 | 5–8 ✓ |

Decoder blocks are post-norm, `LayerNorm(x + Attention(x))`, which is the order Part 2 specifies.
The demo's code does the pre-norm variant even though its markdown describes post-norm; I
followed the assignment.

## Results

Training loss fell from **2.4920 to 0.1406** over 8 epochs, a perplexity of 12.1 down to 1.15.
Two consecutive runs gave identical losses, metrics and samples.

| method | copied verbatim | novel | invented words |
|---|---|---|---|
| greedy | **98%** | 2% | **2%** |
| T = 0.5 | 36% | 64% | 36% |
| T = 1.0 | 26% | 74% | 43% |
| T = 1.5 | 3% | **97%** | **66%** |
| k = 5 | 32% | 68% | 42% |
| k = 40 | 26% | 74% | 43% |

**Most coherent: greedy**, with 98% of its character spans appearing verbatim in the corpus and
one unbroken 304-character stretch copied exactly out of 406 generated.

**Most diverse: T = 1.5**, at 97% novel, but 66% of its words are not words.

Why the ranking comes out this way matters more than the ranking. The corpus is 1,738 characters
against 3.2M parameters, 1,851 per character, so the model memorises the scene and greedy wins
because recall is nearly all that is being measured. On the full works this would likely invert,
with greedy collapsing into repetition loops.

Three things the small corpus exposed that a large one would have hidden:

- **`k = 40` produced text byte-identical to plain `T = 1.0` sampling** across all 406
  characters. With a 49-character vocabulary the top 40 already hold 100.0% of the probability
  mass, so the filter discards nothing. The common default of `k = 50` would be a no-op here.
- **`k = 5` and `T = 1.0` share their first 53 characters exactly**, then split at `at this.`
  against `at this?`. Top-k is a guard on the tail and does nothing until the model is about to
  pick something improbable.
- **A lower loss made the assignment harder.** At lr `1e-3` the model reaches 0.056, but its
  distribution is then so peaked that T = 0.5, 0.8 and 1.0 gave byte-identical text, as did
  k = 5, 10, 20 and 40. Keeping `3e-4` was deliberate; see `AI_USE.md`.

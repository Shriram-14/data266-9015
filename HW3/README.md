# DATA 266 — Homework 3

**Shriram Dundigalla** · SJSU ID 019099015 · SID4 9015 · SEED 9015

Prompt engineering with LangChain, and single-head scaled dot-product self-attention built
from scratch, with and without a causal mask.

## Files

| File | What it is |
|---|---|
| `hw3_prompting_and_attention.ipynb` | The submission. 55 cells, run top to bottom with all outputs and figures saved. |
| `HW3_findings.pdf` | The findings document, with both heatmaps embedded. |
| `WALKTHROUGH.md` | Cell-by-cell explanation and anticipated questions, for presenting. |
| `AI_USE.md` | Disclosure of AI assistance, and one thing it got wrong. |

## Results

**Part A — prompt engineering.** Six techniques, two worked examples each, all called through
LangChain's `ChatGoogleGenerativeAI` against `gemma-4-31b-it` at temperature 0. No chat
screenshots anywhere. All 11 checkable answers were correct under every technique, so the
comparison is about cost rather than accuracy:

| Technique | Calls | Hidden reasoning tokens | Visible tokens | Seconds |
|---|---|---|---|---|
| Zero-Shot | 2 | 404 | 100 | 191 |
| Few-Shot | 2 | 412 | 28 | 88 |
| Zero-Shot CoT | 2 | 640 | 514 | 129 |
| Chain-of-Thought | 2 | 672 | 99 | 111 |
| Meta-Prompting | 2 | 941 | 627 | 88 |
| Tree of Thoughts | 6 | 4338 | 1652 | 614 |

The model reasons whether or not it is asked to — zero-shot produced a numbered step-by-step
breakdown unprompted — and the single most consequential setting turned out to be the output
token budget, not the technique.

**Part B — attention.** Two models, identical architecture, identical initial weights,
identical hyperparameters. The only difference is the causal mask.

| | Final loss | Next-token accuracy |
|---|---|---|
| Part 1, unmasked | 0.2582 | 0.8444 |
| Part 2, causal masked | 0.0005 | **1.0000** |

Masking removes information and yet improves accuracy. With no positional embeddings, repeated
words are identical inputs and the unmasked model gives them identical attention rows —
measured at exactly 0.0000 difference — so they must share one prediction. That forces 7 errors
across 45 positions, a ceiling of 0.8444, which is precisely what the model scores, with every
mistake on a repeated word. The causal mask gives each position a different prefix, which
breaks the tie.

Verified rather than eyeballed: masked attention mass above the diagonal is exactly `0.000e+00`
(scores are filled with `-inf`, not `-1e9`), all rows sum to 1.000000, and within-row spread is
0.0989 after training against 0.0074 before it, where uniform would be 0.0217 — so the
heatmaps show learned structure.

## Running it

No GPU needed. Part B trains in seconds on CPU; Part A makes 16 sequential API calls and takes
about 20 minutes.

In Colab, add `GOOGLE_API_KEY` to the secrets panel (the key icon in the left sidebar) and run
top to bottom. Outside Colab, set it as an environment variable, or let the notebook prompt for
it. The key is never stored in the notebook.

## Constraints

Built entirely from scratch: `nn.Embedding`, `nn.Linear`, matrix multiplication, softmax and
cross-entropy only. No `nn.MultiheadAttention`, no `nn.Transformer`, no HuggingFace transformer
classes.

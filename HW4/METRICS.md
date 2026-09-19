# Measured numbers — HW4

Shriram Dundigalla · SID4 9015 · SEED 9015. Everything here comes from the executed
`hw4_mini_gpt.ipynb`; the machine-readable copy is `results.json`.

## Corpus

| | value |
|---|---|
| file | `shakespeare.txt` (Romeo and Juliet, balcony scene) |
| sha256 | `271fe5e5c1fc7b5642a916a7810b26a20dc903add6ba527b94f0304f3638022d` |
| bytes on disk | 1,754 |
| characters after reading | 1,738 |
| line endings | CRLF, normalised to LF by Python text mode |
| vocabulary | 49 |
| vocabulary contents | `\n !,.:;?ABCDEHIJLMNORSTUWabcdefghiklmnoprstuvwyz’` |
| sliding windows (seq_len 128, stride 1) | 1,609 |

The 16-byte gap between bytes and characters is the multi-byte `’` (U+2019) plus CRLF
normalisation. The vocabulary contains no digits and no `|` — see `AI_USE.md`.

## Model

| | value |
|---|---|
| sequence length | 128 |
| hidden dim `d_model` | 256 |
| attention heads | 4 |
| dim per head `d_head` | 64 |
| decoder blocks | 4 |
| feed-forward inner dim | 1,024 |
| total parameters | 3,217,457 |
| parameters per training character | 1,851 |

Where the parameters sit:

| component | parameters | share |
|---|---|---|
| token embedding | 12,544 | 0.4% |
| positional embedding | 32,768 | 1.0% |
| decoder blocks (× 4) | 3,159,040 | 98.2% |
| final LayerNorm | 512 | 0.0% |
| output head | 12,593 | 0.4% |
| **total** | **3,217,457** | |

Inside one block: attention 263,168 and feed-forward 525,568, a ratio of 2.0×.

## Training

Adam, lr 3e-4, batch size 32, 51 batches per epoch, 8 epochs, 23.8 s on MPS.

| epoch | loss | perplexity |
|---|---|---|
| 1 | 2.4920 | 12.09 |
| 2 | 2.0674 | 7.91 |
| 3 | 1.7825 | 5.95 |
| 4 | 1.2814 | 3.60 |
| 5 | 0.7520 | 2.12 |
| 6 | 0.3972 | 1.49 |
| 7 | 0.2222 | 1.25 |
| 8 | **0.1406** | **1.15** |

A uniform guess over 49 symbols would score 3.892. Monotonic decrease throughout, no plateau.

Section 0.2 asks that the notebook reproduce its reported outputs. I executed it three times,
twice headless through nbconvert and once interactively on the `.hw3venv` kernel, and compared
`results.json` each time. The per-epoch losses, all six decoding metrics and all six generated
samples were byte-identical on every run. The only thing that moved was wall-clock training
time, 23.6 s to 23.8 s, which 0.2 exempts from exact equality.

## Correctness checks

All assert-backed in the notebook and all passing:

| check | result |
|---|---|
| tokenizer round-trips the whole corpus | pass |
| attention rows sum to 1 | pass |
| all future attention weights exactly 0 | pass |
| editing token 5 leaves outputs 0–4 unchanged | pass |
| editing token 5 does change output 5 | pass |
| target is input shifted by one (`x[1:] == y[:-1]`) | pass |
| greedy identical under two different seeds | pass |
| temperature sampling differs under two seeds | pass |

## Next-character distribution after the first 128 characters

| | value |
|---|---|
| top-1 (`'e'`) | 0.9786 |
| mass in top-5 | 0.9955 |
| mass in top-40 | 1.0000 |
| entropy | 0.148 nats (uniform: 3.892) |

This single measurement explains the compressed decoding results below: the distribution is
almost a spike, so rescaling or truncating it has little room to act.

## Decoding strategies

400 new characters from the prompt `"ROMEO:"`, seed 9015, one trained model. Top-k rows use
T = 1.0 so k is the only variable.

| strategy | copied verbatim (8-gram) | novel | invented words |
|---|---|---|---|
| greedy | 98% | 2% | 2% |
| T = 0.5 | 36% | 64% | 36% |
| T = 1.0 | 26% | 74% | 43% |
| T = 1.5 | 3% | 97% | 66% |
| k = 5 | 32% | 68% | 42% |
| k = 40 | 26% | 74% | 43% |

Supporting measurements:

| | value |
|---|---|
| greedy: longest unbroken verbatim span | **304 of 406 characters** |
| greedy: only spelling error | `rosee` (corpus: `rose`) |
| `k=40` vs plain `T=1.0` | **identical across all 406 characters** |
| `k=5` vs `T=1.0` common prefix | **53 characters**, then `at this.` vs `at this?` |

**Most coherent: greedy** (98% copied, 2% invented).
**Most diverse: T = 1.5** (97% novel, 66% invented).

## Configuration sweep behind the choices

Seven configurations trained on the real corpus before settling. "T distinct" counts how many of
the three temperatures (0.5, 1.0, 1.5) produced different text; "k distinct" the same for
k ∈ {5, 40}. `p₁` is the mean probability of the top character.

| d_model | blocks | lr | epochs | final loss | entropy | p₁ | T distinct | k distinct | sec |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 2 | 3e-4 | 5 | 2.051 | 2.198 | 0.34 | 3/3 | 2/2 | 3.9 |
| 128 | 2 | 3e-4 | 8 | 1.770 | 1.893 | 0.43 | 3/3 | 2/2 | 5.9 |
| 128 | 2 | 1e-3 | 5 | 1.079 | 1.111 | 0.66 | 3/3 | 2/2 | 3.7 |
| 128 | 4 | 3e-4 | 8 | 1.229 | 1.439 | 0.57 | 3/3 | 2/2 | 10.9 |
| 64 | 2 | 1e-3 | 8 | 1.451 | 1.539 | 0.52 | 3/3 | 2/2 | 4.3 |
| **256** | **4** | **3e-4** | **8** | **0.140** | 0.242 | 0.94 | **3/3** | **2/2** | 23.9 |
| 256 | 4 | 1e-3 | 8 | 0.056 | 0.072 | 0.98 | 2/3 ✗ | 1/2 ✗ | 24.0 |

The last row is why the reported run uses 3e-4. It reaches the lowest loss and is the only
configuration that breaks Part 4: at that setting T = 0.5, 0.8 and 1.0 produced byte-identical
text, as did k = 5, 10, 20 and 40. A separate attempt at lr 3e-3 diverged, ending at loss 2.276
and emitting `the the the`.

Rows 1–2 fail for the opposite reason: at loss ≈ 2, generation is `that that that` rather than
anything Shakespearean. The chosen row is the only one that both converges and preserves
distinguishable decoding behaviour.

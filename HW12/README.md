# DATA 266 — Homework 12

Two kinds of model compression, measured separately. Part 1 quantizes a language model to
4 bits with GPTQ and scores it on Wikitext2. Part 2 distills a BERT teacher fine-tuned on
AG News into a DistilBERT student, sweeps the temperature and the loss weighting, and asks
where the compression hurts.

The committed run was made on a Tesla T4 in about an hour and forty minutes. Three of its
results are worth knowing before reading anything else, and all three are in `METRICS.md` with
the tests behind them. Quantization shrank the model 2.18 times rather than the four times the
bit widths suggest, because the fp16 embedding table is 26% of this model's parameters and GPTQ
does not touch it, and it made generation 2.6 times *slower* rather than faster. The temperature
sweep is flat: no two of the four temperatures are distinguishable, and changing only the random
seed moves accuracy further than the whole sweep spans. And distillation itself bought nothing
measurable — a student trained on labels alone, with no teacher, matched the best distilled
student to within 0.02 points.

Shriram Dundigalla · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. SEED initializes every student identically and drives all shuffling. The brief
states that HP_ID adds no extra temperature here, so the sweep is exactly the four temperatures
asked for. CLS_A and CLS_B index a ten-class set and AG News has four classes, so they have
nothing to attach to; they are reported rather than forced onto something.

## Files

| file | what it is |
|---|---|
| `hw12_compression.ipynb` | the submission, committed with every output intact |
| `METRICS.md` | every measured number, generated from `results.json` rather than typed |
| `RUN_LOG.txt` | the console output of the committed run, cell by cell |
| `AI_USE.md` | the assistant-use appendix required by section 0.5 |
| `results.json` | machine-readable results the second-to-last notebook cell wrote |
| `METRICS_fragment.md` | the summary the notebook printed, kept as written |
| `figure_1.png` … `figure_3.png` | the figures, also embedded inline in the notebook |
| `README.md` | this file |

## How to run it on Colab

`Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. There is no API key, no
Drive mount, no manual upload and no cell that waits on input.

Expect roughly two hours. Most of that is the nine DistilBERT training runs the two sweeps and
the baselines require, plus the teacher's own fine-tuning pass and the GPTQ quantization. To
check the plumbing first, set `SMOKE = True` in the config cell and the whole notebook finishes
in a few minutes on a much smaller slice.

Part 1 runs before Part 2 deliberately. It installs `gptqmodel`, which compiles extensions on
first use, so if that is going to fail it fails in the first few minutes rather than after an
hour of training.

The last cell writes `hw12_submission_9015.zip` into `/content/hw12_out` and asks the browser to
download it. The one thing it cannot fetch is the executed notebook itself — use
`File > Download > Download .ipynb` so the outputs come with it. If the browser silently drops
the download, the archive is still in the Files pane under `hw12_out`.

## What the brief asks for, and where it needed a decision

**The base LLM, and the version collision behind it.** The brief says to use the
instructor-approved base model and to record the exact ID and revision, so the notebook pins
`Qwen/Qwen3-0.6B` at commit `c1899de289a04d12100db370d81485cdf75e47ca`. Qwen3-8B was considered
and ruled out by arithmetic rather than preference: at 8.19B parameters it needs 16.4 GB just to
hold fp16 weights, which exceeds both a T4's 15 GB of VRAM and Colab's 12.7 GB of system RAM, so
it cannot be loaded at all, let alone quantized.

Getting GPTQ to run at all took one real decision. `auto-gptq` has been unmaintained since March
2024 and Hugging Face no longer supports it, so the only live implementation is `gptqmodel` — but
its current release pins `torch>=2.15.0` on Python 3.11+, and Colab ships torch 2.14.1. Installing
the latest would force a 2.5 GB torch upgrade and a runtime restart, which breaks running the
notebook top to bottom. Version 7.10.0 requires exactly `torch>=2.14.1`, so the notebook pins that
and the upgrade never happens.

**What "quality metric" means.** The brief allows perplexity or evaluation loss; the notebook
reports both, computed over non-overlapping 2048-token windows of the Wikitext2 test split.
Non-overlapping is slightly pessimistic, because tokens at a window boundary are predicted from
almost no context, but it is applied identically to both models and that is what the comparison
needs. Calibration rows come from the Wikitext2 *train* split, keeping calibration and evaluation
in the same domain and disjoint by split.

**The teacher, when the folder is missing.** The brief points at an instructor-provided
`teacher_model` folder that was not available. Rather than substitute a different architecture,
the notebook fine-tunes `bert-base-uncased` on AG News itself and writes it to that same folder,
so the teacher is a BERT-base classifier trained on AG News and loaded locally exactly as
described. The advantage over grabbing a third-party checkpoint is that the teacher's provenance
and training log are visible in the notebook instead of taken on trust. If the instructor's
folder appears, it drops into the same path and nothing else changes.

**A bar for what counts as a difference.** The brief asks me to identify the best temperature.
An early prototype of this pipeline produced four temperatures within 0.30 accuracy points of
each other on a 2,000-example test set, where the sampling noise alone is about 0.67 points —
so the "best" temperature it reported was a coin flip with a decimal point. The notebook
therefore reads the sweeps three ways: the accuracies, McNemar on the paired predictions, and a
retrain of the winning configuration under a second seed to show how far accuracy moves when
nothing changes but the random draw. A gap smaller than that is reported as not a result.

**A cross-entropy-only student.** The brief does not ask for one. Without it, though, there is
no way to say whether distillation helped: a student trained on labels alone, with no teacher at
all, is the thing the distilled student has to beat, and the notebook trains one and compares
them with McNemar.

## Verification, before and after the Colab run

Every code cell was executed locally in one namespace, in order, at `SMOKE = True`: 34 cells,
0 failures. The harness finds cells by their leading comment and asserts the match is unique,
rather than by index, because an index-based harness silently tests the wrong cell the moment
the notebook is reordered. Four cells need CUDA — the quantization and the three measurements
taken on the quantized model — and are stubbed locally with obviously fake values so that every
cell downstream of them, including both tables, all three figures, `results.json` and the zip,
still gets exercised.

The notebook also carries its own checks, so a bad run is loud rather than plausible:

- the KL term must vanish when the student's logits equal the teacher's
- the `T**2` factor must hold the distillation term on one scale across all four temperatures
- the quantized model must actually contain packed 4-bit tensors, not still-fp16 weights
- the teacher's output heads must map to AG News' class order under the identity permutation
- the cached teacher logits must agree with the training labels at the teacher's own accuracy, not
  at chance, which is what a cache misaligned with the dataset order would show
- both confusion matrices must account for every test example
- the final cell refuses to build the archive if any expected file is missing

Three things this caught that reading the code would not have. The bare dataset identifiers
`ag_news` and `wikitext` no longer resolve on current `datasets` and both need their namespaces
(`fancyzhx/ag_news`, `Salesforce/wikitext`) — the same class of version drift that broke HW10 on
Colab, caught locally this time. The temperature sweep at prototype scale produced a spread
inside its own noise, which is what added the seed replicate and the McNemar tests. And the
`alpha = 0.5` run in the loss-weighting sweep repeats the temperature sweep's winning
configuration exactly, which turned out to be a free determinism check: in the dry run the two
agreed to 0.0000 points, confirming that a fixed seed reproduces a training run bit for bit and
that any difference the sweeps report is caused by the hyperparameter rather than the shuffle.

## What changed after the run

Two claims in the written interpretation were drafted before the run and contradicted by it, and
both are corrected in the notebook with the mechanism stated rather than just the number
replaced. The first predicted that 4-bit quantization would shrink the model on disk by close to
four times and blamed the shortfall on group scales and zero points; it is 2.18 times, and the
cause is the unquantized embedding table, which is 311 MB on its own. The second was the implicit
reading of Part 2 — that distillation produced a student matching its teacher at 61% of the size.
The student does match its teacher, to a McNemar p-value of 0.43, but the cross-entropy-only
control shows the teacher's soft labels contributed 0.02 points of that, so the credit belongs to
DistilBERT's architecture rather than to distillation. Both corrections are recorded in
`AI_USE.md` as well, since the second one is the more instructive failure: nothing crashed, no
number was wrong, and only a control run distinguishes a correct measurement from the causal
claim it does not license.

One cosmetic repair: the loss-weighting sweep cell lost its leading comment when the notebook was
pasted into Colab. It was restored from the committed scaffold, asserting first that every output
and execution count stayed byte-identical.

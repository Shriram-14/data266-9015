# DATA 266 — Homework 5

**Shriram Dundigalla** · SJSU ID 019099015

Personal parameters (section 0.1): SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5,
CLS_B = 7. HW5 uses three of them. SEED seeds the adapter initialisation, the shuffle and the
LoRA dropout. SLICE = 15 is the start index of the training subset, `train[15:515]`, and of the
40-conversation slice the scores are computed on. HP_ID is the hyperparameter arm; the second arm
is covered by the experiments: Part 7 trains a second adapter at a different rank and Part 8
trains three more at different alpha scalings, five trained models in all.

Parameter-efficient fine-tuning of `google/flan-t5-small` on DialogSum with LoRA through PEFT:
688,128 trainable parameters out of 77,649,280, a 2.77 MB adapter, and ROUGE-1 on held-out data
going from 14.58 to 41.13 in 103 seconds on a laptop GPU.

## Files

| File | What it is |
|---|---|
| `hw5_lora_finetuning.ipynb` | The submission. 49 cells, executed top to bottom with outputs intact. |
| `HW5_findings.pdf` | Findings document, with all three figures and every model's outputs. |
| `METRICS.md` | Required measurement tables (section 0.3). |
| `RUN_LOG.txt` | Console output from the run that produced the reported numbers (section 0.3). |
| `AI_USE.md` | AI-use appendix (section 0.5). |
| `figure_1.png` | Training loss against optimiser step, r = 16. |
| `figure_2.png` | Loss curves for both ranks, and ROUGE for baseline against both. |
| `figure_3.png` | Training loss and held-out ROUGE-1 against the `alpha / r` scaling. |
| `results.json` | Config, loss logs, ROUGE tables and all generated summaries, written by the notebook. |
| `lora_adapter_r16/` | The r = 16 adapter, 2.77 MB. Part 4 asks for the fine-tuned weights to be saved. |
| `lora_adapter_r4/` | The r = 4 adapter from the Part 7 experiment, 0.70 MB. |

Only the adapters are saved, not the base model. The frozen weights are unchanged, so both
directories load onto a stock `google/flan-t5-small` pulled from HuggingFace.

## How to run it

Needs `torch`, `transformers`, `peft`, `datasets`, `evaluate`, `rouge_score` and `matplotlib`.
All of them are in `.hw3venv` at the repo root, which also has `ipykernel`, so run it from there.

**In Cursor or VS Code**, which is the simplest route:

1. Open `HW5/hw5_lora_finetuning.ipynb`.
2. Click the kernel picker at the top right.
3. Choose **Python Environments → `.hw3venv`** (`/Users/x-sdundigalla/Desktop/GenAI/.hw3venv/bin/python`).
4. Run All.

**Headless**, to reproduce the committed outputs:

```bash
cd /Users/x-sdundigalla/Desktop/GenAI/HW5
source ../.hw3venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 hw5_lora_finetuning.ipynb
```

The notebook writes `figure_1.png`, `figure_2.png`, `figure_3.png`, `results.json` and the two adapter
directories into the working directory, so start the kernel with `HW5` as the working directory.
The dataset and the base model download from HuggingFace on first run, about 300 MB; after that
it needs no network. No keys, no arguments. Device selection is automatic (CUDA, then Apple MPS,
then CPU). The whole notebook takes about eleven minutes on an M4, 628 s of it the five
training runs, and considerably longer on CPU.

## Two deviations from the week 5 demo

Both are forced by the hardware and neither changes the method.

The demo fine-tunes **Mistral-7B loaded in 8-bit through `bitsandbytes`**. `bitsandbytes`
quantization requires CUDA and cannot run on Apple silicon, so that path does not execute on
this machine at all. I used `google/flan-t5-small` in fp32 instead, which the assignment offers
as the suggested model.

That makes the task **sequence-to-sequence rather than causal**, so the notebook uses
`AutoModelForSeq2SeqLM` with `TaskType.SEQ_2_SEQ_LM`, and the adapters target T5's `q` and `v`.
The demo's `q_proj` / `v_proj` are Mistral's names and match no module in T5.

Two smaller settings are also Apple-silicon specifics: `fp16=False`, because there is no usable
fp16 autocast path here, and `dataloader_pin_memory=False`, because MPS has no pinned memory.

## What was built

| | value |
|---|---|
| base model | `google/flan-t5-small`, 76,961,152 parameters, fp32 |
| adapted projections | 48, being `q` and `v` across encoder self-, decoder self- and cross-attention |
| LoRA rank / alpha | 16 / 32, with r = 4 / 8 as the Part 7 comparison |
| `alpha / r` scaling | 2.0, held equal at both ranks so Part 7 isolates rank |
| dropout, bias | 0.05, `"none"` |
| training data | `train[15:515]`, 500 distinct dialogues |
| training | 3 epochs, batch 8, 189 steps, Adam lr 1e-3 |
| experiments | rank 4 against 16 at fixed `alpha / r` (Part 7); `alpha / r` at 0.5, 1, 2, 4 at fixed rank (Part 8) |
| **trainable** | **688,128 of 77,649,280 = 0.8862%** |
| evaluation | 40 held-out test conversations, ROUGE against all 3 human references |

## Results

| model | trainable | train loss | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|---|
| baseline, no adapter | — | — | 14.58 | 4.41 | 12.97 |
| LoRA r = 4 | 172,032 | 1.7113 | **41.34** | **16.61** | **35.08** |
| LoRA r = 16 | 688,128 | **1.6365** | 41.13 | 15.78 | 34.83 |

**Fine-tuning is worth +26.55 ROUGE-1, a 2.8x improvement, for 0.886% of the weights.** The
baseline cannot do the task at all: it answers with one short sentence in the first person, a
reply to the conversation rather than a summary of it. Before and after on the first probe
dialogue:

```
BEFORE : I'd like to go to the party tonight.
AFTER  : Ruojia's party is going to Ruojia's. Ruojia has got married. Ruojia will bring
         a pair of wineglasses and a card to wish her happy marriage.
HUMAN  : #Person1# tells #Person2# that Ruojia is married and will have a party tonight.
         #Person2#'s surprised to know that. They will bring their gifts to bless her.
```

Most of that gain is format rather than comprehension. Output grows from 8 words to 25 against a
26-word reference, the person switches from first to third, and recall is what the one-line
answers were losing. What does not improve is factual reliability: "Ruojia's party is going to
Ruojia's" is not a sentence, and the wineglasses are #Person1#'s, not Ruojia's.

**Rank made no measurable difference, which is the result worth reporting.** r = 16 has four
times the trainable parameters, is below r = 4 at every logged training step and ends 0.0748
lower on mean training loss. On held-out data it is 0.21 ROUGE-1 *behind*. Four times the
capacity bought a better fit to 500 examples and nothing that generalised, which points at the
size of the training subset as the bottleneck rather than the rank of the update. The two are
genuinely different models scoring alike, not one model measured twice: 34 of the 40 held-out
summaries differ between them.

So the cheaper adapter is the one to ship. r = 4 trains in the same time, stores in 0.70 MB
against 2.77 MB, and gives up nothing measurable.

**Changing the alpha scaling gave the same answer through a different knob.** Part 8 holds the
rank at 16, so all four runs train the identical 688,128 parameters, and moves `lora_alpha` so
the `alpha / r` gain on the adapter branch takes the values 0.5, 1, 2 and 4.

| alpha | alpha / r | mean grad norm | train loss | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|---|---|
| 8 | 0.5 | 0.223 | 1.7084 | 40.53 | **16.39** | 34.22 |
| 16 | 1.0 | 0.331 | 1.6722 | **41.48** | 15.95 | **34.91** |
| 32 | 2.0 | 0.483 | 1.6365 | 41.13 | 15.78 | 34.83 |
| 64 | 4.0 | 0.763 | **1.6004** | 40.43 | 15.22 | 33.42 |

Training loss falls monotonically with alpha, and not just on the mean: at all nine logged
steps the four runs sit in the same order. The mean gradient norm rises with it, which is the
mechanism, though only about 1.5x per doubling rather than 2x, because a larger gain means a
smaller `B` suffices. Held-out ROUGE-1 is an inverted U instead, peaking at `alpha / r` = 1,
**and alpha = 64, the best-fitting run of the four, is the worst on all three ROUGE variants.**

The two ends fail differently. alpha = 8 is under-trained and makes the same kind of error the
r = 4 adapter made. alpha = 64 gets *shorter* and drops the wineglasses and card the reference
singles out, and on dialogue 2 ends "thinks it's cruel and it's fun", contradicting the
conversation. Too much gain produces confident, clipped, wrong summaries rather than noise.

Since alpha scales the adapter branch instead of sizing it, raising alpha and raising the
adapter's learning rate do much the same thing, so it is not a dial to tune separately. At this
learning rate the common default `alpha = 2r` scored 41.13 against the sweep's best 41.48,
comfortably inside the noise, which is why Parts 4 to 7 keep it.

**Training loss was a misleading target on both knobs.** It is the only quantity that moved
predictably, monotonic in rank and monotonic in alpha at every logged step, and it picked the
wrong model both times. On a 500-example subset the gap between fitting and summarising is wide
enough that reporting the loss alone would have inverted both conclusions.

## Two measurement decisions that changed the numbers

Neither is about the model, and both would have produced a confidently wrong writeup.

**DialogSum's test split repeats every conversation three times.** Its 499 rows are 167
conversations under ids like `test_5_1`, `test_5_2`, `test_5_3`, one row per annotator. Rows 15
and 16 are the same dialogue, so the two required "different" dialogues were the same
conversation twice and produced byte-identical summaries. `AI_USE.md` has the failure in full.
Everything here selects from the split grouped by dialogue text instead.

**ROUGE takes the best of the available references.** Scoring against one arbitrary annotator
when three exist costs r = 16 7.92 ROUGE-1 points, 33.21 against 41.13, and costs the baseline
too, so it is invisible in a before/after comparison and only shows up as a suspiciously low
absolute score.

## Reproducibility

Executed five times end to end: three times before Part 8 was added, twice headless through
nbconvert and once interactively, then twice more after it, once headless and once
interactively on the `.hw3venv` kernel. The last of those is the committed run. Every
scientific number is identical across all five. The loss logs at both ranks, all five training
losses, every ROUGE table and every generated summary reproduce exactly; only wall clock moved,
100.9 s to 106.9 s at r = 16, which section 0.2 exempts. Every generation is greedy, and SEED
covers the adapter initialisation, the shuffle and the dropout mask, so nothing else is random.

One honest exception, measured in `METRICS.md`: a standalone script I used while developing
Part 8 produced the same four training losses to four decimals but ROUGE up to 0.14 of a point
different. The notebook itself does not do this, including across separate processes, and I did
not isolate what in that script was responsible. It is well below the effects reported here,
but it is why I would not defend a ROUGE gap of a tenth of a point.

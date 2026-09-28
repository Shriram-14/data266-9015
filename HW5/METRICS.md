# Measured numbers — HW5

Shriram Dundigalla · SID4 9015 · SEED 9015 · SLICE 15. Everything here comes from the executed
`hw5_lora_finetuning.ipynb`; the machine-readable copy is `results.json`.

## Dataset

| | value |
|---|---|
| source | `neil-code/dialogsum-test` |
| rows | 1,999 train / 499 validation / 499 test |
| unique dialogues | 1,999 train / 499 validation / **167 test** |
| references per test dialogue | 2.99 mean (3 for all but one) |
| training subset | `train[15:515]`, 500 rows, 500 distinct dialogues |
| held-out eval slice | 40 conversations from index 15 of the grouped test split |

The test split is the one number worth stating twice. Its 499 rows are 167 conversations, each
appearing about three times under ids like `test_5_1`, `test_5_2`, `test_5_3` with a different
annotator's summary. Rows 15 and 16 are the same conversation. Everything in this homework that
selects test dialogues selects them from the grouped split, not from the raw rows, and ROUGE
scores against all three references rather than one. See `AI_USE.md`.

## Token budget

Measured over 300 training examples, with the instruction prompt included in the input.

| | mean | p95 | max | limit | truncated |
|---|---|---|---|---|---|
| input | 231 | 430 | 748 | 512 | 2.7% |
| target | 39 | 70 | 133 | 96 | 1.0% |

## Model and adapters

| | value |
|---|---|
| base model | `google/flan-t5-small`, fp32 |
| base parameters | 76,961,152 |
| architecture | `T5ForConditionalGeneration`, 8 encoder + 8 decoder blocks, `d_model` 512 |
| adapted projections | 48 (`q` and `v`, encoder self-, decoder self- and cross-attention) |
| `target_modules` | `["q", "v"]` |
| `lora_dropout` | 0.05 |
| `bias` | `"none"` |
| `task_type` | `SEQ_2_SEQ_LM` |

Per adapted projection, and why the counts come out as they do. `q` is 384x512 = 196,608 frozen
numbers, the 384 being 6 heads x 64. Its rank-16 adapter is `lora_A` 16x512 plus `lora_B` 384x16
= 14,336, and 48 x 14,336 = 688,128.

| | r = 4 | r = 16 |
|---|---|---|
| `lora_alpha` | 8 | 32 |
| `alpha / r` scaling | 2.0 | 2.0 |
| total parameters | 77,133,184 | 77,649,280 |
| **trainable parameters** | **172,032** | **688,128** |
| trainable share | 0.2230% | 0.8862% |
| adapter on disk (safetensors) | 701,256 B (0.70 MB) | 2,765,880 B (2.77 MB) |
| against the full model | 308 MB | 308 MB |

`alpha / r` is held at 2.0 at both ranks on purpose, so the rank experiment in Part 7 changes
the rank of the update and not the factor it is scaled by.

## Training

Identical recipe at both ranks: 500 examples, 3 epochs, batch 8, 63 steps per epoch, 189 steps
total, Adam at lr 1e-3 with linear decay, `fp16=False`, `dataloader_pin_memory=False`, seed 9015.

| logged step | r = 4 loss | r = 16 loss |
|---|---|---|
| 20 | 2.1792 | 1.9814 |
| 40 | 1.7748 | 1.7016 |
| 60 | 1.7340 | 1.6912 |
| 80 | 1.6415 | 1.5729 |
| 100 | 1.6912 | 1.6397 |
| 120 | 1.6268 | 1.5808 |
| 140 | 1.5761 | 1.5120 |
| 160 | 1.5469 | 1.4799 |
| 180 | 1.6857 | 1.6165 |
| **mean over training** | **1.7113** | **1.6365** |
| wall clock | 129.2 s | 102.8 s |

r=16 is below r=4 at every logged step, which is what four times the trainable parameters should
buy. Both curves rise at step 180; that window is the same batches in both runs, since both are
seeded from SEED and see the same shuffle.

## Summary quality

Greedy decoding, `max_new_tokens=96`. 40 held-out test conversations, ROUGE taking the best of
each conversation's three references.

| model | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---|---|---|---|
| baseline, no adapter | 14.58 | 4.41 | 12.97 | 13.02 |
| LoRA r = 4 | **41.34** | **16.61** | **35.08** | 34.95 |
| LoRA r = 16 | 41.13 | 15.78 | 34.83 | 34.88 |

Fine-tuning is worth **+26.55 ROUGE-1**, a 2.8x improvement, for 0.886% of the weights and 102
seconds. Rank is worth nothing measurable:

| r = 16 minus r = 4 | value |
|---|---|
| mean training loss | **−0.0748** (r=16 better) |
| ROUGE-1 | −0.21 (r=4 better) |
| ROUGE-2 | −0.83 (r=4 better) |
| ROUGE-L | −0.25 (r=4 better) |
| identical outputs on the 40 | 6 of 40 |

The two ranks are two genuinely different models, 34 of 40 held-out summaries differ, that score
the same. r=16 fits the training subset better and does not generalise better.

### Multi-reference against single-reference

Scoring against one arbitrary annotator when three exist costs every model about the same, which
is why it is easy to do without noticing.

| model | ROUGE-1, 3 refs | ROUGE-1, 1 ref | difference |
|---|---|---|---|
| baseline | 14.58 | 10.19 | −4.39 |
| LoRA r = 16 | 41.13 | 33.21 | −7.92 |

## The alpha scaling at fixed rank

Part 8. Rank held at 16 so **every row below trains the identical 688,128 parameters**; only
`lora_alpha` moves, which changes the `alpha / r` factor the low-rank update is multiplied by
before it is added to the frozen output. The `alpha = 32` row is the model from Part 4.

| alpha | alpha / r | mean grad norm | train loss | final loss | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|---|---|---|
| 8 | 0.5 | 0.223 | 1.7084 | 1.6796 | 40.53 | **16.39** | 34.22 |
| 16 | 1.0 | 0.331 | 1.6722 | 1.6507 | **41.48** | 15.95 | **34.91** |
| 32 | 2.0 | 0.483 | 1.6365 | 1.6165 | 41.13 | 15.78 | 34.83 |
| 64 | 4.0 | 0.763 | **1.6004** | **1.5712** | 40.43 | 15.22 | 33.42 |

| | value |
|---|---|
| training loss monotonic in alpha | yes, and at **all nine logged steps**, assert-backed |
| training loss spread | 0.1080 (compare 0.0748 for 4x the rank) |
| ROUGE-1 spread | 1.05 points |
| best ROUGE-1 and ROUGE-L | alpha = 16, `alpha / r` = 1.0 |
| best ROUGE-2 | alpha = 8 |
| worst on all three ROUGE variants | **alpha = 64, which fits the training data best** |
| mean grad norm growth per doubling of alpha | x1.48, x1.46, x1.58 |

Two things this measures that the rank experiment could not. First, the effect is not capacity:
the parameter count is fixed, so the whole movement in training loss comes from the gain on the
adapter branch. Second, the gradient norm rises with alpha but **sublinearly**, about 1.5x per
doubling rather than 2x. The gradient reaching `B` scales with alpha, so the norm would double if
nothing else changed; it does not, because a larger gain means a smaller `B` suffices and
training settles on a smaller one.

The headline is the same as Part 7's, reached through a different knob: the lowest training loss
belongs to `alpha = 64`, and that run writes the worst summaries of the four.

Qualitative failure modes at the two ends, on probe dialogue 1:

| alpha | output | failure |
|---|---|---|
| 8 | "Ruojia's party is going to be a party tonight. Ruojia has got married. Ruojia's sends an email about it." | under-trained, same shape of error as r = 4 |
| 32 | "Ruojia's party is going to Ruojia's. Ruojia has got married. Ruojia will bring a pair of wineglasses and a card to wish her happy marriage." | — |
| 64 | "Ruojia's party is going to Ruojia's. #Person1# tells #Person2# that Ruojia has got married." | shorter, drops the wineglasses and card the reference singles out |

On dialogue 2, alpha 64 ends "thinks it's cruel and it's fun", contradicting the conversation,
while alpha 8, 16 and 32 all produce byte-identical text. Too much gain produces confident and
clipped summaries rather than noise.

**What not to over-read.** ROUGE-1 moves 1.05 points across the whole sweep on 40 conversations,
so the ordering of the middle two values is not defensible, and ROUGE-2 disagrees with the story
outright by preferring alpha = 8. What survives: the training-loss ordering is monotonic at every
step, and alpha = 64 is worst on every variant while fitting best.

## The two probe dialogues

The same two conversations before and after, from the grouped test split at SLICE.

| | dialogue 1 (Ruojia is married) | dialogue 2 (cruel behaviour) |
|---|---|---|
| baseline | "I'd like to go to the party tonight." | "Get a shot." |
| r = 4 | "Ruojia's party is going to be a party tonight. Ruojia has got married. Ruojia's sends an email about the party." | "#Person1# pulls on a strip and peels off the back. #Person2# thinks it's cruel." |
| r = 16 | "Ruojia's party is going to Ruojia's. Ruojia has got married. Ruojia will bring a pair of wineglasses and a card to wish her happy marriage." | "#Person1# pulls on a strip and peels off the back. #Person2# thinks it's cruel and tries to make some enemies." |
| human | "#Person1# tells #Person2# that Ruojia is married and will have a party tonight. #Person2#'s surprised to know that. They will bring their gifts to bless her." | "#Person2# at first thinks #Person1#'s behaviour cruel but finally joins #Person1#." |

| | dialogue 1 | dialogue 2 |
|---|---|---|
| words, baseline / r=16 / human | 8 / 25 / 26 | 3 / 20 / 11 |
| uses `#Person#`, baseline / r=16 | False / False | False / True |

Dialogue 1 is the useful case. r=16 is the better summary of the two adapters, ending on the
wineglasses and the card, which is the detail the human reference also picks out, and it still
scores fractionally lower on ROUGE. It is also the case where the fine-tuned model does not
emit `#Person1#` at all: that conversation names Ruojia out loud and the model uses the name. So
what it learned is third-person description, not the literal `#Person#` token.

## Correctness checks

| check | result |
|---|---|
| test rows 15 and 16 are the same dialogue | True, confirmed before selecting probes |
| grouped test split has 167 conversations | pass |
| training range holds 500 distinct dialogues | pass |
| 48 projections received adapters | pass |
| base weights frozen (`requires_grad = False`) | pass |
| `lora_A` and `lora_B` trainable | pass |
| adapter round-trips through disk unchanged | pass, assert-backed |
| the two probe outputs are different strings | pass |

## Reproducibility (0.2)

The notebook has been executed five times: three times before Part 8 was added, twice headless
through nbconvert and once interactively, then twice more after it, once headless and once
interactively on the `.hw3venv` kernel. The last is the committed run. Comparing `results.json`
across all five, every scientific number is identical.

| | run 1 | run 2 | run 3 | run 4 | run 5 (committed) |
|---|---|---|---|---|---|
| Part 8 present | no | no | no | yes | yes |
| r=4 loss log, train loss, ROUGE | identical | identical | identical | identical | identical |
| r=16 loss log, train loss, ROUGE | identical | identical | identical | identical | identical |
| baseline ROUGE | identical | identical | identical | identical | identical |
| alpha sweep losses and ROUGE | n/a | n/a | n/a | identical | identical |
| all generated summaries | identical | identical | identical | identical | identical |
| r=16 wall clock | 102.5 s | 102.2 s | 106.9 s | 100.9 s | 102.8 s |
| r=4 wall clock | 104.6 s | 109.5 s | 107.8 s | 155.5 s | 129.2 s |

Only wall clock moved, which 0.2 exempts. It holds because SEED seeds the adapter
initialisation, the shuffle and the dropout mask, and because every generation is greedy
(`do_sample=False`, `num_beams=1`). Nothing else in the notebook is random.

### The one thing that did not reproduce, and what it turned out not to be

The Part 8 sweep has been run three times: once in a standalone tuning script while I was building
it, and twice in the notebook. The four training losses were identical to four decimal places all
three times, 1.7084, 1.6722, 1.6365 and 1.6004, so training is exact. ROUGE from the standalone
script was slightly different:

| alpha | ROUGE-1, tuning script | ROUGE-1, notebook | difference |
|---|---|---|---|
| 8 | 40.56 | 40.53 | 0.03 |
| 16 | 41.50 | 41.48 | 0.02 |
| 32 | 41.19 | 41.13 | 0.06 |
| 64 | 40.57 | 40.43 | 0.14 |

My first explanation was that batched generation on MPS is just nondeterministic between
processes. Runs 4 and 5 rule that out: they are separate processes, one headless and one
interactive, and their ROUGE agrees exactly, so the notebook is reproducible across processes and
the standalone script was doing something different. The likeliest candidate is that it generated
in different batch groupings, which changes how much padding each sequence sees and therefore the
fp32 arithmetic, but I deleted that script and never confirmed it, so the honest statement is that
I have not isolated the cause.

It does not touch training, and 0.14 of a point is an order of magnitude below the effects being
reported. What I take from it is why I refuse to read anything into the gap between alpha = 16 and
alpha = 32, or between the two ranks: a difference that small sits inside the range an
implementation detail I cannot fully account for was able to move.

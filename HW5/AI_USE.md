# AI use — Shriram Dundigalla (SJSU ID 019099015), HW5

**Which parts did I use an assistant for, and which did I write myself?**

I used an assistant for the notebook scaffolding and most of the mechanical code: the
`LoraConfig` and `get_peft_model` call, the `Seq2SeqTrainer` setup, the tokenisation function,
the batched greedy generation helper and the plotting. Adapting the week 5 demo was not
mechanical, though, and three of those changes are mine. The demo fine-tunes Mistral-7B loaded
in 8-bit through `bitsandbytes`, which needs CUDA and does nothing on Apple silicon, so I moved
to `flan-t5-small`, which meant switching from `CAUSAL_LM` to `SEQ_2_SEQ_LM` and from the demo's
`target_modules=["q_proj", "v_proj"]` to `["q", "v"]`, because those are Mistral's names for the
query and value projections and T5 calls them something else. That last one is the easy kind of
mistake to fix: PEFT refuses with `NoMatchingPeftModuleError: Target modules {'q_proj',
'v_proj'} not found in the base model` rather than quietly attaching no adapters. The mistake
below is the other kind.

What I decided was how the thing would be measured, and that is where the work was. Two
decisions did most of the lifting. Holding `alpha / r` at 2.0 across both ranks, so Part 7
changes the rank and not the factor the update is scaled by, otherwise "rank 16 is better" could
just mean "a larger scaling factor is better". And scoring 40 held-out conversations rather than
reading the two required outputs, which is the only reason I can say that rank made no
difference instead of guessing from two samples. The reading of the Part 7 result is mine.

Part 8 came out of that same concern. Rank changes the parameter count, so a rank result cannot
separate capacity from optimisation; alpha adds no parameters at all, so holding the rank at 16
and moving alpha isolates the gain on the adapter branch. I also asked the cell to print whether
the loss ordering holds at every logged step rather than only on the mean, because with four runs
a monotonic mean is easy to get by accident. I wrote the interpretation myself after the numbers
were in, and two things in the assistant's draft of it were contradicted by the run: it said the
gradient norm roughly doubles with each doubling of alpha, where the measured growth is about
1.5x, and it described the ROUGE-1 spread as under a point when it is 1.05. Both were plausible
and neither survived checking them against the table in the notebook.

**One specific thing it produced that was wrong**

Asked for two test dialogues to use as the fixed before/after probe, the assistant indexed the
test split directly:

```python
# two fixed test dialogues for the before/after comparison
probe = [ds["test"][SLICE], ds["test"][SLICE + 1]]
```

This looks obviously right. SLICE is my assigned start index, the split has 499 rows, so rows 15
and 16 are two dialogues. It is wrong, and the way it is wrong is silent: those are the same
conversation twice.

**How did I find out, and what did the failure look like?**

The output told me, but only because I had printed both probes instead of one. This is verbatim
from the tuning script:

```
=== BASELINE (no fine-tuning) ===
  [1] Talk to your boss.
  [2] Talk to your boss.

=== AFTER LoRA r=16 ===
  [1] #Person1# is going to create a business plan and get some investors and start working for himself. #Person2# wants to write a business plan and introduce and describe the business.
  [2] #Person1# is going to create a business plan and get some investors and start working for himself. #Person2# wants to write a business plan and introduce and describe the business.
```

Byte-identical summaries for two supposedly different conversations, both before and after
training. Greedy decoding is deterministic, so identical output means identical input. What made
it confusing rather than obvious is that the references printed underneath were *not* identical:

```
=== REFERENCE ===
  [1] #Person1# wants to create a company and is going to write a business plan. #Person2# gives #Person1# suggestions on how to summarise business ideas, describe the service, differ from competitors and attract investment in a good business plan.
  [2] #Person1# abandons the idea of creating a company after #Person2# explains what a business plan includes.
```

Two different summaries, both about a business plan. So the dataset was handing me one
conversation with several human summaries attached, and I checked the ids:

```
test ids 12..20: ['test_4_1', 'test_4_2', 'test_4_3', 'test_5_1', 'test_5_2', 'test_5_3', 'test_6_1', 'test_6_2', 'test_6_3']
are rows 15 and 16 the same dialogue? True
row15 id: test_5_1 | row16 id: test_5_2
unique dialogues in test: 167 of 499 rows
```

The trailing `_1`, `_2`, `_3` is the annotator. DialogSum's test split has three reference
summaries per conversation stored as three rows, so 499 rows are 167 conversations. Consecutive
indices are almost always the same dialogue.

Worth being clear that I got lucky in how loudly this failed. Had the notebook printed one probe
dialogue instead of two, or had I compared against the reference by eye rather than side by side,
nothing would have looked wrong at all.

**What did I change, and why does my version work?**

I stopped indexing rows and grouped the split by dialogue text, keeping every reference written
for each conversation:

```python
by_dialogue = {}
for row in dataset["test"]:
    by_dialogue.setdefault(row["dialogue"], []).append(row["summary"])

test_dialogues = list(by_dialogue)
probe_dialogues = test_dialogues[SLICE:SLICE + 2]
```

This works because the key is the conversation itself, so one conversation cannot appear twice
whatever the row layout is. It cannot silently degrade the way an index can: if the split were
to change shape, the printed count of 167 changes with it.

Fixing it properly turned out to be worth more than fixing it. Two further things came out of
the same grouping:

- **The eval slice was wrong for the same reason, and quietly.** Scoring `test[15:55]` would have
  been about 13 conversations each counted three times, not 40 conversations, so a claim of "40
  held-out conversations" would have been false and the score would have been weighted towards
  whichever conversations happened to fall in the window. The notebook now slices the grouped
  list, and prints `167 conversations, 2.99 references each` so the reader can see it.
- **Having all three references made the scores meaningfully higher.** ROUGE takes the best
  matching reference, so scoring against one arbitrary annotator understates everything.
  Measured: r=16 scores 33.21 ROUGE-1 against one reference and 41.13 against all three. That is
  a 7.92-point difference that has nothing to do with the model, and since it moves the baseline
  too it would have been invisible in a before/after comparison.

The lesson I take is not that the assistant made a bad guess about indexing. It is that "499
rows" and "499 examples" are different claims, and I assumed they were the same one because the
dataset card says the split has 499 rows. The check that settles it, counting unique values of
the field I actually care about, is one line, and it is now in the notebook as a printed output
rather than something I did once and deleted.

# AI Use — HW4.5

Shriram Dundigalla · SJSU ID 019099015

## 1. Which parts did you use an assistant for, and which did you write yourself?

I used Cursor as an assistant throughout. The split is by kind of work rather than by file.

**Mine, and it is the decision the whole assignment rests on:** every arm in Part A and Part B runs
through a single `train_once(cfg)` function driven by one `TrainCfg` dataclass, so an arm differs
from the HW4.a baseline by exactly one field. Part B asks for techniques "measured one at a time",
and the only way to honour that is structurally. If mixed precision had its own training loop and
gradient checkpointing had another, any difference between them would also contain whatever the two
loops did differently, and no amount of careful prose would recover the attribution. This is also
what made the bug in question 2 findable: because the arms share a code path, a memory column that
reported the same number for two arms had to be the instrument rather than the technique.

**Mine, each for a stated reason:**

- Pinning `torch.backends.cuda.matmul.allow_tf32 = False` and the cudnn equivalent. An A100 will
  silently run fp32 matmuls on tensor cores in tf32, so without this the fp32 baseline is already
  most of the way to mixed precision and the AMP arm would have measured almost nothing. The
  measured 6.3x at the reference batch exists because the baseline is a true fp32 baseline.
- Separating the training peak from the evaluation peak. This is question 2.
- Tiling the probe dataset. The 70% train split is 3,500 rows, which is fewer rows than the top of
  the batch ladder, so the large rungs would have been timing whatever fraction of a batch the
  split could fill rather than the batch I asked for, and the ladder would have run out of data
  before it ran out of memory. The assignment wants the memory wall. The probes read the same
  tensors tiled 8x to 28,000 rows, for timing and memory only, never for accuracy.
- Measuring DDP communication as the difference between a synchronising step and a `no_sync()` step
  with the optimiser stepped in **both** branches, so the only thing that differs between them is
  the all-reduce.
- Answering the cross-card ratio question from a fitted memory model and labelling its outputs as
  predictions. I had one card. The alternative was to describe a second card I never ran, and
  Part A's real question — why the max-batch ratio is not the VRAM ratio — turns out to be
  answerable from one card's ladder, because the whole effect lives in the fixed intercept.

**Assistant-heavy:** boilerplate. The matplotlib layouts, the argparse plumbing in the two embedded
scripts, the `subprocess` harnesses that isolate vLLM and torchrun from the notebook kernel, the
`nbformat` scaffolding, and the markdown table formatting.

**Collaborative, and the part I checked hardest:** the measurements. The training code is easy to
verify because losses and shapes catch mistakes immediately. Measurements are where a number can
look entirely reasonable and be wrong, and four separate things went wrong there. The memory table
is written up below. The other three are worth naming:

- The DDP launch died with `GPU 0 has a total capacity of 39.49 GiB of which 32.62 MiB is free.
  Process 654 has 37.80 GiB memory in use`. Nothing was wrong with the distributed code; the
  notebook kernel was still holding 37.8 GB of allocator cache from the Part A sweep, so the child
  process it launched had no card to run on. The fix is to release the cache and print how much the
  kernel still holds before launching, which also tells the next reader why the cell is there.
- The vLLM benchmark script ran at module level. vLLM switches to the `spawn` start method once
  CUDA is initialised, and a spawned worker re-imports the file it was launched from, so the script
  built a second engine inside the first one and died. It now sits behind an `if __name__ ==
  "__main__":` guard, and the vLLM path no longer touches CUDA before the engine exists.
- The KV cache probe padded its prompt with the word `"gpu"` and counted words as tokens. The OPT
  tokenizer spends two tokens on that word, so the rung labelled 1024 actually asked for 2048
  tokens and was refused by the model's context window. Reported as-is it would have looked like a
  memory wall at half the true context length. The probe now builds its prompt from token ids, and
  it names a context-window rejection separately from an out-of-memory one.

**Mine:** every number in `METRICS.md` and in the written answers is read off my own executed run
through `results.json`, and the interpretation is my reading of my own tables.

## 2. Name one specific thing the assistant produced that was wrong. Paste the wrong output.

Table HW4.5.1, the central deliverable of Part B. The assistant's version measured peak memory for
each arm as the maximum over the whole epoch loop, which includes the evaluation pass, and reported
the table at the baseline batch size of 16. Both choices are wrong and they compound. This is the
real output, from the first pass I ran on the A100. That pass was a short one run to prove the
notebook executed end to end, which is why the accuracy column sits near chance; the memory and
throughput columns are the ones at issue and they are not affected by the shorter schedule:

```
Table HW4.5.1 for NVIDIA A100-SXM4-40GB
         technique  max_batch  samples_per_s  peak_mem_gb  eval_accuracy  mem_saved_gb  throughput_delta_pct  gb_per_pct_throughput_lost
          baseline        256         185.91        3.102         0.5333         0.000                   0.0                         NaN
   mixed_precision        512         266.11        3.300         0.5250        -0.198                  43.1                         inf
grad_checkpointing       2048         142.12        3.102         0.5333         0.000                 -23.6                      0.0000
 grad_accumulation        256         112.44        3.099         0.4083         0.003                 -39.5                      0.0001
    optimiser_8bit        256         159.62        3.335         0.5333        -0.233                 -14.1                     -0.0165
  best_combination       2048         154.48        2.043         0.5333         1.059                 -16.9                      0.0627

ranked by memory saved per unit of throughput lost, best first
  mixed_precision      saves -0.198 GB, throughput +43.1%, free (no throughput cost)
  best_combination     saves  1.059 GB, throughput -16.9%, 0.0627 GB per 1% lost
  grad_accumulation    saves  0.003 GB, throughput -39.5%, 0.0001 GB per 1% lost
  grad_checkpointing   saves  0.000 GB, throughput -23.6%, 0.0000 GB per 1% lost
  optimiser_8bit       saves -0.233 GB, throughput -14.1%, -0.0165 GB per 1% lost

Gradient checkpointing trades compute for memory as expected: -23.6% throughput for 0.000 GB saved (0.0% of baseline peak).
```

Read the `mem_saved_gb` column. Gradient checkpointing, the one technique in the list whose entire
purpose is to save activation memory, saves **0.000 GB**. Mixed precision and the 8-bit optimiser
both report *negative* savings, meaning the table claims they cost memory. The whole column is
wrong, and it is the column the ranking and the Part B recommendation are computed from.

The last line is worth keeping as a warning. The sentence says "trades compute for memory as
expected" and then reports zero memory traded. That text was generated from a template that
assumed the measurement was sound, so a broken number came out wearing a confident interpretation.

## 3. How did you find out? What did the failure look like?

Nothing failed. No exception, no warning, every number a plausible magnitude, printed in a tidy
table with the correct column headers.

What gave it away was an internal contradiction in the same row, not a number that looked odd. Read
the gradient checkpointing row left to right: `max_batch 2048` and `mem_saved_gb 0.000`. The
baseline's maximum batch is 256. A technique cannot possibly fit an eight times larger batch on the
same card while saving no memory. Those two cells cannot both be true, and since the batch ladder
is a separate measurement that OOMs or does not, the ladder is the one I believed. The `-23.6%`
throughput was the third witness: checkpointing recomputes activations in the backward pass, so a
24% throughput cost is proof it was switched on and doing its work. The arm was active, it was
paying the compute price, and the memory column was reporting nothing in return.

Two causes, and the contradiction only appears once they are stacked:

The evaluation pass. `train_once` tracked one peak across the whole epoch, and evaluation runs in
fp32, uncheckpointed, at its own batch size, identically for every arm. So evaluation sets a floor
under the reported peak that is the same for all six rows. For the baseline the training peak is
above that floor and the number is honest. The moment checkpointing pushed the training peak *below*
the evaluation floor, the evaluation pass became the maximum and the arm reported the baseline's
number. The instrument was measuring the one part of the run that no technique touches.

The reference batch. At batch 16 the peak is 3.10 GB, and the memory fit in Part A says 1.89 GB of
that is weights, gradients, Adam state and the CUDA context, paid before the first sample arrives.
That leaves about 1.2 GB of activations in the entire measurement. Techniques that compress
activations have almost nothing to compress, and their own overhead — AMP keeping an fp32 master
copy, bitsandbytes allocating its quantisation state — is larger than what they save. Hence the
negative numbers, which were not a bug at all: at batch 16 those two techniques really do cost
memory. The table was asking the question at the one batch size where the answer is uninformative.

## 4. What did you change, and why does your version work?

Two changes, one per cause.

Peak memory is now tracked as two numbers. `peak_train` is read after the training portion of each
epoch, then `torch.cuda.reset_peak_memory_stats()` is called, then evaluation runs and sets
`peak_eval`. The table reports the training peak. The evaluation peak is still recorded, because it
is a real constraint on anyone serving the model, but it can no longer leak into a number that is
supposed to describe training.

Table HW4.5.1 is now reported at a shared reference batch: the largest batch size that *every*
technique reached in the ladder, which on this card is 256. Each technique is measured where it has
something to do. The batch-16 figures are still printed underneath, labelled as the accuracy run,
because that is where the accuracy column comes from and dropping them would hide the fact that the
two tables disagree.

The fixed table:

```
Table HW4.5.1 for NVIDIA A100-SXM4-40GB
memory and throughput at batch 256, the largest every technique reached; accuracy from the HW4.a batch of 16
         technique  max_batch  samples_per_s_at_ref  peak_mem_gb_at_ref  eval_accuracy  mem_saved_gb  throughput_delta_pct  gb_per_pct_throughput_lost
          baseline        256                248.58              22.662         0.6640         0.000                   0.0                         NaN
   mixed_precision        512               1567.67              15.381         0.6893         7.281                 530.7                         inf
grad_checkpointing       2048                188.07               5.184         0.6640        17.478                 -24.3                      0.7193
 grad_accumulation        256                249.90              22.228         0.6440         0.434                   0.5                         inf
    optimiser_8bit        256                245.26              22.013         0.6800         0.649                  -1.3                      0.4992
  best_combination       2048               1122.37               3.902         0.6840        18.760                 351.5                         inf
```

Gradient checkpointing now reads 5.184 GB against the baseline's 22.662 GB: 17.478 GB saved, 77.1%
of the peak, for 24.3% of the throughput.

**Why I trust this version, rather than just preferring its numbers.** It agrees with a measurement
it does not share any code with. Subtract the 1.89 GB fixed cost from the checkpointing row and
divide by 256, and the arm is spending 12.9 MB of activations per sample against the baseline's
81.1 MB. The batch ladder, which is a separate sweep that only knows whether a step OOMs, puts
checkpointing's maximum at batch 2048 and 28.95 GB, which works out to 13.2 MB per sample. Two
instruments that share nothing but the model arrive at 12.9 and 13.2. The broken table implied
81 MB per sample, which the ladder flatly contradicts, because at 81 MB per sample batch 2048 would
need 168 GB.

**What this cost me, and the honest limit.** The finding is narrower than the headline. Checkpointing
saves 77% of the peak at batch 256 and nothing at all at batch 16 — the batch-16 row is still
3.102 GB, identical to the baseline, and that number is now correct rather than an artifact. So the
answer to Part B's question about what not to bother with on a 32 GB card is not a property of the
technique, it is a property of where you are sitting on the memory curve. Below roughly 1.89 GB of
activations the fixed cost dominates and every one of these techniques is noise or worse. I had to
write the recommendation around that conditional instead of ranking the four techniques outright,
which is a weaker claim than the table seemed to offer and the only one the data supports.

The second lesson is about the generated prose, not the generated code. "Trades compute for memory
as expected: -23.6% throughput for 0.000 GB saved" is a sentence that contradicts itself inside
sixty characters, and it was printed because the text was templated off an assumption rather than
read off the result. A measurement needs something it can disagree with before it is allowed to
settle an argument. The ladder was that something here, and it was only available because it is a
separate measurement rather than a derived one.

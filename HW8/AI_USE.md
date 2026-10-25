# AI Use — HW8

Shriram Dundigalla · SJSU ID 019099015

## 1. Which parts did you use an assistant for, and which did you write yourself?

I used Cursor as an assistant throughout. The split is by kind of work rather than by file.

**Mine, decided before any code existed:** the experimental design, and in this assignment that is
most of the value. The four graded tasks are specified tightly enough that there is little room for
judgement in them. What is not specified is how to tell whether the thing works, and the prescribed
configuration turns out not to generate digits, so the whole assignment rests on being able to say
why. The control structure is mine: hold the network, the step budget and the seed fixed, then
change exactly one thing at a time. Starting the same reverse process from a real image's `x_T`
isolates the starting distribution. Retraining on a cosine schedule isolates the schedule. Adding
DDIM at 100 steps, which no part of the assignment asks for, is what separates the stochasticity
from the step count in the DDPM against DDIM comparison. Without that third arm the comparison
confounds two variables and the discussion would have been guesswork.

**Mine:** the diagnosis itself. Summing the betas to 1.005 and reading off sqrt(alpha_bar_T) = 0.603
is the observation the whole write-up hangs on, and I went looking for it because the samples looked
wrong and the loss looked fine, which is a combination that has to mean the training objective and
the sampling objective disagree.

**Mine:** the decision to report the per-timestep error curve even though it runs against intuition,
and the decision to keep the classifier-confidence column in the quality table with a caveat rather
than delete the metric that embarrassed me.

**Assistant-heavy:** boilerplate. The matplotlib layout for nine figures, the sinusoidal timestep
embedding, the `nbformat` scaffolding that assembles the notebook, the `reportlab` code behind the
findings PDF, and the table formatting in `METRICS.md`.

**Collaborative, and the part I checked hardest:** the measurements. The model code is easy to
verify, because shapes and assertions catch mistakes immediately. Measurements are where something
can look entirely reasonable and be wrong, and three separate things went wrong there. The timing
is written up below. The other two are worth naming because they are the same class of error:

- The DDPM sampler re-seeded its generator on every call, so "DDPM run twice" reported a maximum
  difference of `0.00e+00`, identical to DDIM. That silently erased the single most important
  behavioural difference between the two samplers, which is the thing section (d) exists to discuss.
  The fix was to make the seed an explicit argument and then show all three cases: same seed
  identical, different seed divergent, DDIM needing no seed at all.
- The quality metrics scored samples that ranged from -1.12 to 1.71 against real images that live in
  [-1, 1], so generated batches were being judged partly on values no real image can take. The fix
  was to clamp inside the scoring function.

**Mine:** every number in `METRICS.md`, `README.md` and the findings PDF is read off my own executed
run through `results.json`, and the interpretation is my reading of my own figures.

## 2. Name one specific thing the assistant produced that was wrong. Paste the wrong output.

The sampler timing. Section (d) asks for a comparison of DDPM at 100 steps against DDIM at 50 and
20, and the obvious thing to report alongside the images is how much cheaper the shorter runs are.
The assistant's timing code wrapped each sampler in `time.time()` and printed the result, which is
how you would time CPU code and is wrong on a GPU backend.

The exact console output of that first run is no longer available, because I rebuilt and re-executed
the notebook over it. The bug is in the measurement method rather than in the trained weights, and
sampler timing does not depend on the weights at all, so it reproduces exactly on an untrained
network of the same architecture. This is that reproduction, both halves from one script:

```
=== the broken measurement: no warm-up, no synchronize, one repeat ===
DDPM 100 steps     0.318 s   100 network evaluations
DDIM 100 steps     0.447 s   100 network evaluations
DDIM 50 steps      0.242 s    50 network evaluations
DDIM 20 steps      0.102 s    20 network evaluations

DDPM 100 steps    1.00x the speed of DDPM 100
DDIM 100 steps    0.71x the speed of DDPM 100
DDIM 50 steps     1.32x the speed of DDPM 100
DDIM 20 steps     3.12x the speed of DDPM 100
```

Read the second block. DDIM at 100 steps comes out at **0.71x**, meaning slower than DDPM at the
same number of network evaluations, despite doing strictly less work per step: DDIM skips the
random draw and the noise addition that DDPM performs every step. And DDIM at 50 steps, which makes
exactly half as many network calls, is reported as only 1.32x faster rather than close to 2x.

## 3. How did you find out? What did the failure look like?

Nothing failed. There was no exception, the numbers were all plausible magnitudes, and they were
printed in a tidy table next to the correct evaluation counts.

What gave it away was that the *ordering* was impossible, not that the numbers were off. DDIM's
entire reason for existing is that it is cheaper than DDPM. A measurement saying it is 40% slower at
a matched evaluation count is not a surprising result to write up, it is a broken instrument. If I
had only looked at the DDIM 20 row, which was faster than DDPM and therefore pointed the right way,
I would have published a wrong number and never noticed.

The reason I had the matched-count row at all is the design decision from question 1: I added DDIM
at 100 steps to separate stochasticity from step count. It paid for itself immediately, as a control
that catches a broken measurement rather than as an interesting result.

Once I suspected the measurement, the diagnosis was straightforward. These sampler calls return
almost instantly because MPS work is queued asynchronously; `time.time()` was measuring how long it
took to *enqueue* the operations, not to run them. On top of that, the first call to any sampler
pays a one-off cost while the backend compiles its kernels, and every sampler was being timed on its
first and only call. DDPM ran first and absorbed that cost for the convolutions, which is why DDIM,
measured second, looked disproportionately expensive. I was timing kernel compilation and queue
latency in whatever order the samplers happened to appear.

## 4. What did you change, and why does your version work?

Three changes, each addressing one of those causes:

- call each sampler once and discard the result, so kernel compilation is paid before the clock starts
- call `torch.mps.synchronize()` before and after the timed region, so the elapsed time covers work
  actually finishing rather than work being queued
- average three repeats, because a single sample of a sub-second measurement is not worth reporting

The same script, same machine, same untrained network, with those three changes:

```
=== the fixed measurement: warm up, synchronize, average 3 repeats ===
DDPM 100 steps     0.491 s   100 network evaluations
DDIM 100 steps     0.490 s   100 network evaluations
DDIM 50 steps      0.247 s    50 network evaluations
DDIM 20 steps      0.099 s    20 network evaluations

DDPM 100 steps    1.00x the speed of DDPM 100
DDIM 100 steps    1.00x the speed of DDPM 100
DDIM 50 steps     1.99x the speed of DDPM 100
DDIM 20 steps     4.96x the speed of DDPM 100
```

This version is checkable against something I knew in advance, which is the real reason to trust it.
Sampling cost should be dominated by network evaluations, so halving the steps should give close to
2x and taking a fifth of them should give close to 5x. The fixed measurement returns 1.99x and 4.96x
against predictions of 2x and 5x. The broken one returned 1.32x and 3.12x. The committed notebook
run, on the trained network, gives 1.97x and 5.14x, which agrees.

**The part that cost me a claim.** With the measurement fixed, DDIM at 100 steps sits at 1.00x in
the reproduction above, 0.95x in the committed notebook run, and 1.33x in an earlier full run of the
same notebook. I had written that the matched-count comparison isolates the cost of drawing the
per-step noise, and that DDIM therefore gains about 1.3x from skipping it. Three measurements that
bracket 1.0 do not support that. The per-step noise draw is below the noise floor of this
measurement, so I retracted the claim from `README.md`, `METRICS.md` and the findings PDF and
replaced it with the negative result: the reliable speedup comes entirely from taking fewer steps,
and run-to-run spread on these timings is 10 to 20 percent even after the fix.

That retraction is the actual lesson, and it is a different one from the bug. Fixing the instrument
was the easy half. The harder half was noticing that the fixed instrument still was not precise
enough to support the interpretation I had already written on top of it, and that a ratio measured
once at 1.33x and once at 0.95x is not evidence of anything. A measurement needs a prediction you
can check it against before it is allowed to settle an argument, and where it has no such anchor the
honest output is a stated limit rather than a number.

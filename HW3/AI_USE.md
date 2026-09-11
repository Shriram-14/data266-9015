# AI use — Shriram Dundigalla (SJSU ID 019099015), HW3

**Which parts did I use an assistant for, and which did I write myself?**

I used an AI assistant throughout: the layout of the notebook, the LangChain wiring in Part A,
and the attention implementation in Part B, which follows the structure of the course demo.
What I decided myself was what the submission had to demonstrate. For Part A that meant
reusing the same two problems across all six techniques so the comparison is like-for-like,
pairing example 4a word-for-word with 1a so the effect of the trigger phrase is isolated, and
logging every call into `RESULTS` so the comparison table is generated from the run rather than
typed. For Part B it meant training two separate models instead of training one and viewing it
both ways as the demo does, and re-seeding before each so the mask is the only difference
between them. The reading of the numbers is mine.

**One specific thing it produced that was wrong**

Before writing Part A I screened the candidate questions to find ones that were hard enough to
tell the techniques apart. The screening used the course demo's default budget,
`max_tokens=256`, and the answers came back as **empty strings** on the harder questions. The
conclusion drawn from that was that the model could not solve them zero-shot, and therefore
that those questions would make good material for showing chain-of-thought beating zero-shot.

That conclusion was entirely wrong, and it would have poisoned the whole of Part A. It is the
kind of wrong that is dangerous because it is the result you were hoping for: "zero-shot fails,
CoT succeeds" is the textbook story, so it is easy to accept and move on.

**How did I find out, and what did the failure look like?**

The thing that did not fit was that the *easy* questions also came back empty sometimes, while
harder ones occasionally answered. Genuine capability failure should not look like that, so
instead of trusting the empty string I printed the full response metadata:

```
finish_reason = 'MAX_TOKENS'
output_tokens = 297,  of which reasoning = 297
text          = ''
```

All 297 tokens had been spent on hidden reasoning and the budget ran out before a single
visible character was emitted. `gemma-4-31b-it` is a reasoning model, and reasoning tokens are
billed against `max_output_tokens`. The model had not failed the question at all — it had been
cut off mid-thought, and an empty string is indistinguishable from a refusal unless you look at
`finish_reason`.

I confirmed it by re-running the identical prompt at three budgets:

| max_output_tokens | finish_reason | output tokens | of which reasoning | visible answer |
|---|---|---|---|---|
| 300 | MAX_TOKENS | 297 | 297 | *(empty)* |
| 1200 | STOP | 325 | 323 | `10` |
| 3000 | STOP | 325 | 323 | `10` |

The model needed about 323 reasoning tokens for that question regardless of the budget. Below
roughly 330 it produced nothing; above it, it was correct every time. The demo's default of 256
sits inside that dead zone.

**What did I change, and why does my version work?**

`set_params` now defaults to `max_tokens=2048`, and `get_completion` records
`reasoning_tokens`, `visible_tokens` and `finish` on every call, so a truncated response is
visible in the results table instead of looking like a wrong answer. That instrumentation
caught a second case later on: the tree-of-thoughts evaluation stage still hits `MAX_TOKENS` at
2048, spending 1591 reasoning tokens weighing three branches. That is now reported as a finding
about how expensive that stage is, rather than silently corrupting a row.

The correction also changed the conclusion of Part A. Once the budget was large enough, the
model answered every question correctly under every technique, including plain zero-shot — so
the finding is not "CoT makes the model right" but "this model reasons by default, and
technique buys cost and format control rather than accuracy". That is a less tidy story than
the one I started with, and it is the one the measurements actually support.

**Two smaller corrections worth recording**

The assistant's first explanation of the Part B accuracy gap was that the unmasked model
"cheats by attending to the next token". I measured it before writing it down, and the
attention weight on position *i+1* was only 0.013 to 0.045 — far too small to be doing the
work. The real cause turned out to be repeated words getting identical attention rows, which is
what cells 52 and 53 now demonstrate.

Separately, an early draft of the model carried an unused `self.pos` embedding left over from
the demo scaffolding. It was never called in `forward`, so it changed nothing mathematically,
but constructing it consumed draws from the seeded RNG and shifted every initial weight. That
alone moved the masked model's accuracy between prototype runs. Removing it is why every number
in the notebook is reproducible from `SEED = 9015`.

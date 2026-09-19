# AI use — Shriram Dundigalla (SJSU ID 019099015), HW4

**Which parts did I use an assistant for, and which did I write myself?**

I used an AI assistant throughout: the layout of the notebook, the multi-head attention
implementation (which follows the eight numbered steps given in the course demo's markdown), the
decoder block, the training loop and the plotting. What I decided myself was what the submission
had to demonstrate, and two of those decisions changed the result materially.

The first was the learning rate. The obvious move is to tune for the lowest loss, and `1e-3`
does that — 0.056 against the 0.140 I report. I rejected it, because I checked what it did to
Part 4 rather than only what it did to the loss: at `1e-3` the model becomes so certain that its
next-character distribution is effectively one-hot, and the decoding strategies stop being
distinguishable. Temperatures 0.5, 0.8 and 1.0 produced **byte-identical** text, and so did
k = 5, 10, 20 and 40. A submission built on that model would have had nothing to compare in
Parts 4 and 5. Keeping the demo's `3e-4` gives a model that still reproduces whole speeches
correctly while retaining enough uncertainty for temperature and top-k to mean something — the
better-scoring model was the less useful one.

The second was to measure the comparison instead of describing it. "More coherent" and "more
diverse" are easy to assert and easy to get backwards, so I defined a verbatim copy rate (share
of generated 8-character spans occurring exactly in the corpus) and an invented-word rate, and
let those decide which strategy wins. That is also what surfaced the memorisation honestly: 98%
copied is not a flattering number for greedy decoding, and it is the most important number in
the report. The choice of k values against the real vocabulary of 49 rather than a textbook
`k = 50`, and the reading of the results, are mine.

**One specific thing it produced that was wrong**

Early on, the assistant reported that `shakespeare.txt` was contaminated with gutter line-number
artifacts — that lines 10, 20, 30, 40 and 50 began with `    10|`, `    20|` and so on, pasted
in from a numbered source. It proposed a cleaning step and wrote the regex for it:

```python
text = re.sub(r"^\s*\d+\|", "", raw, flags=re.MULTILINE)
```

The reasoning was plausible. Digits and a `|` in a Shakespeare corpus would genuinely be
junk vocabulary entries, and the model would waste capacity learning to emit them mid-verse, so
stripping them looked like the careful thing to do.

It was wrong. The file was never contaminated. Those `    10|` prefixes were the **file
viewer's own line-number annotations** — the tool displays `LINE_NUMBER|CONTENT` every tenth
line — and the assistant had read its own display furniture as file content. The regex matched
nothing.

**How did I find out, and what did the failure look like?**

Not by rereading the file, which would have shown the same misleading display again. I found it
because a number failed to move when it had to.

I had already run two tuning scripts, one on the raw text and one on the supposedly cleaned
text. Both printed the same corpus statistics: **1,738 characters, vocabulary 49**. That is
impossible if five gutter prefixes had just been stripped — removing `    10|` five times has to
remove roughly 30 characters and should drop the digits and `|` out of the vocabulary entirely.
An invariant that should have changed and didn't is a much stronger signal than anything the
file view could show me, so I checked the vocabulary directly:

```
sorted vocab: '\n !,.:;?ABCDEHIJLMNORSTUWabcdefghiklmnoprstuvwyz’'
contains '|' ?  False
digits present: []
regex gutter matches: []
```

No pipe, no digits, zero matches. The cleaning step was deleted rather than left in as harmless
dead code, because code that silently does nothing still makes a claim — it tells the next
reader the data had a problem it never had, and the writeup would have carried that false claim
about data quality into the findings.

The same check turned up something real that I did keep: the file uses **CRLF** line endings
(1,754 bytes against 1,738 characters). Python's text mode normalises `\r\n` to `\n`
automatically, so there is no stray `\r` in the vocabulary — but only because the notebook uses
a plain `open()`. That is now noted in Part 1 as a reason the read is written the way it is.

**What I take from it**

The lesson is not "the assistant hallucinated." It is that I accepted a claim about the *data*
on the basis of a rendering of the data, and the confirmation only came when two runs disagreed
with the story. Checking the artifact directly — vocabulary, byte count, match count — takes
one command and is the only thing that actually settles it.

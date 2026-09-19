# AI use — Shriram Dundigalla (SJSU ID 019099015), HW4

**Which parts did I use an assistant for, and which did I write myself?**

I used an assistant for the layout of the notebook, the multi-head attention code (which follows
the eight numbered steps in the week 4 demo's markdown), the decoder block, the training loop
and the plotting. What I decided myself was what the submission had to show, and two of those
decisions changed the result.

The first was the learning rate. The obvious move is to tune for the lowest loss, and `1e-3`
does that, 0.056 against the 0.140 I report. I rejected it because I checked what it did to
Part 4 rather than only what it did to the loss. At `1e-3` the model is so certain that its
next-character distribution is nearly one-hot and the decoding methods stop being
distinguishable: T = 0.5, 0.8 and 1.0 gave byte-identical text, and so did k = 5, 10, 20 and 40.
Parts 4 and 5 would have had nothing to compare. Keeping the demo's `3e-4` gives a model that
still reproduces whole speeches while leaving enough uncertainty for temperature and top-k to
do something.

The second was to measure Part 5 instead of describing it. "Most coherent" and "most diverse"
are easy to assert and easy to get backwards, so I defined a verbatim copy rate and an
invented-word rate and let those decide. That is also what made the memorisation visible: 98%
copied is not a flattering number for greedy decoding, and it is the most important number in
the report. Choosing k against the real vocabulary of 49 rather than a textbook `k = 50`, and
the reading of the results, are mine.

**One specific thing it produced that was wrong**

The assistant reported that `shakespeare.txt` was contaminated with gutter line numbers, that
lines 10, 20, 30, 40 and 50 each began with a pasted-in prefix. This is what it told me:

```
shakespeare.txt has gutter line-number artifacts:
      10|It is my lady, O, it is my love!
      20|O Romeo, Romeo! wherefore art thou Romeo?
      30|Thou art thyself, though not a Montague.
gutter lines removed: 5
```

and it added a cleaning step to strip them:

```python
text = re.sub(r"^\s*\d+\|", "", raw, flags=re.MULTILINE)
```

The reasoning sounded right. Digits and a `|` in a Shakespeare corpus would be junk vocabulary
that the model would waste capacity learning to emit mid-verse, so removing them looked careful.

It was wrong. The file was never contaminated. Those prefixes were the **file viewer's own line
numbers** — the tool prints `LINE_NUMBER|CONTENT` every tenth line — so it had read its own
display furniture as file content. The regex matched nothing, and the reported count of 5 was
itself invented.

**How did I find out, and what did the failure look like?**

Not by looking at the file again, which would have shown me the same misleading display. I found
it because a number failed to move when it had to.

I had already run two tuning scripts, one on the raw text and one on the supposedly cleaned
text. Both printed the same statistics:

```
raw:    chars=1738  vocab=49
clean:  chars=1738  vocab=49
```

That is impossible if five prefixes had just been stripped. Removing `    10|` five times has to
remove about 30 characters, and it has to drop the digits and the `|` out of the vocabulary. A
number that should have changed and didn't is far stronger evidence than anything the file view
could show me, so I checked the vocabulary directly:

```
sorted vocab: '\n !,.:;?ABCDEHIJLMNORSTUWabcdefghiklmnoprstuvwyz’'
contains '|' ?  False
digits present: []
regex gutter matches: []
```

No pipe, no digits, zero matches.

**What did I change, and why does my version work?**

I deleted the cleaning step rather than leaving it in as harmless dead code. Code that silently
does nothing still makes a claim: it tells the next reader the data had a problem it never had,
and the writeup would have carried that false claim about data quality into the findings. Part
1.1 of the notebook now loads the file in one line with no preprocessing, which is correct
because the file needs none.

My version works because the check is on the artifact rather than on a rendering of it. The
notebook asserts `decode(encode(text)) == text` and prints the vocabulary in full, so the 49
symbols that actually reach the model are visible in the output. If a stray symbol ever did get
in, that printout would show it instead of my having to trust a description.

The same check found something real that I did keep. The file uses CRLF line endings, 1,754
bytes against 1,738 characters. Python's text mode folds `\r\n` into `\n` automatically, so
there is no stray `\r` in the vocabulary, but only because the notebook uses a plain `open()`.
Reading it with `newline=''` would have produced a 50th symbol. That is now noted in Part 1.1 as
the reason the read is written the way it is.

The lesson is not that the assistant made something up. It is that I accepted a claim about the
data based on a rendering of the data, and the contradiction only surfaced when two runs
disagreed with the story. Checking the artifact itself takes one command and is the only thing
that settles it.

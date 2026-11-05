# HW10 — AI use appendix

Shriram Dundigalla · SJSU ID 019099015

## 1. Which parts did you use an assistant for, and which did you write yourself?

I used an assistant throughout this assignment, mostly as a way of drafting code quickly and
then arguing with it about whether the experiment it had written actually measured anything.

Where it did most of the work: the boilerplate. Streaming the dataset and slicing the first 100
records, the regex normalisation of `@xmath` and `@xcite`, wiring up `CharacterTextSplitter` and
`RecursiveCharacterTextSplitter`, the ChromaDB collection builder and its batching, the
`SentenceTransformer` and `CrossEncoder` calls, the matplotlib layout for all five figures, and
the final zip cell. None of that is interesting and all of it is the kind of thing an assistant
writes faster and more correctly than I do.

Where I drove and it followed: the experiment design, which is most of what this assignment is.
Four decisions were mine and all four changed the result.

The first was insisting that the two chunking strategies differ in exactly one thing. The
assistant's first draft varied the chunk size between them, 500 against 1500, which would have
measured context length rather than chunking. Both strategies now share `chunk_size=1200` and
`chunk_overlap=200` and differ only in sentence awareness.

The second was throwing out the evaluation protocol after seeing it score. The obvious setup —
relevance at document level, full abstract sentences as queries — gave MRR around 0.95 and
Success@50 of exactly 1.000, which makes all three required comparisons vacuous. I had it rebuild
the evaluation as two query hardness levels crossed with two relevance definitions, which is
why the reranking result has anything to say.

The third was refusing the brief's offer to define relevance manually. The brief permits it, and
the assistant was happy to generate a labelled set, but what it would actually have produced is a
heuristic that I then described as human judgement. I would rather ship two automatic definitions
with their biases written down. The passage-level gold set is built from lexical overlap, which is
independent of the dense retriever but not of the cross-encoder, and that caveat is stated in the
notebook rather than buried.

The fourth, and the one I am most glad about, was demanding confidence intervals after I noticed
the chunking effect changing sign between query sets on a small subset. That is what turned
comparison 2 from a claim into a measured null result.

I also wrote the interpretation in section 10 of the notebook and all of `METRICS.md` §9. The
numbers in `METRICS.md` and `RUN_LOG.txt` are generated from `results.json` and from the
notebook's own outputs by scripts, specifically so that nothing in them is retyped and able to
drift from what the run actually printed.

## 2. Name one specific thing the assistant produced that was wrong. Paste the wrong output.

The worst thing it produced was a chunker that hung instead of failing.

Before we settled on LangChain's splitters, the assistant wrote strategy 2 by hand as a greedy
sentence packer that retained one sentence of overlap between chunks:

```python
def sentence_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    sents = re.split(r"(?<=[.!?]) ", text)
    chunks, buf, i = [], [], 0
    while i < len(sents):
        buf.append(sents[i])
        if sum(len(s) for s in buf) >= size:
            chunks.append(" ".join(buf))
            buf = [buf[-1]]        # retain the last sentence so consecutive chunks overlap
        else:
            i += 1                 # only advance while the chunk still has room
    return chunks
```

Reading it, the bug is not obvious, which is the point. The index only advances in the `else`
branch, so progress depends on the buffer sometimes having room. If the single retained sentence
is already longer than `size`, the buffer is over budget the moment it is re-seeded, the `if`
branch fires on every pass, and `i` never moves again. Instrumenting it on this corpus printed:

```
INFINITE LOOP CONFIRMED: i stuck at 1, retained overlap is 2001 chars
which already exceeds size=1200, so every iteration re-flushes
```

A second, smaller one: when it wrote the "partially grounded" follow-up template, it picked the
topic word by taking the first content word of the abstract. The follow-up queries that came out
read like this:

```
what about the gives part of it?
what about the provide part of it?
```

## 3. How did you find out? What did the failure look like?

The chunker did not look like a failure, which is what made it dangerous. There was no traceback
and no error. The cell simply sat there with the spinner going. My first assumption was that the
corpus was just large and chunking 3.6 MB of text was slow — the fixed-size splitter takes 16
seconds on the same input, so "slow" was plausible.

What made me suspect the loop rather than the size was timing the two strategies against each
other on a smaller subset. The fixed-size splitter finished in well under a second on 20
documents; the sentence packer did not finish at all. So I instrumented it: I printed the loop
index and the retained buffer length on every iteration, and the index stopped moving while the
buffer length stayed pinned above the chunk size. Then I went looking for how long the longest
sentence in this corpus actually is, and found 24 sentences over 1200 characters, the longest
8,368, spread across 10 of the 100 documents. So the trigger was not rare — it was present in a
tenth of the corpus and would have hit on the very first full run.

The reason this is the failure I chose to write up is that it would have cost a GPU session with
nothing to show for it. A cell that raises stops the run and tells you where. A cell that hangs
looks exactly like a cell that is working.

The topic-word bug was the opposite kind of discovery: completely obvious the moment I printed
the generated queries instead of trusting the function that made them. "what about the gives part
of it?" is not a question anybody would ask, and the stopword list was letting common verbs
through because it had been written to catch articles and prepositions.

## 4. What did you change, and why does your version work?

For the chunker, I stopped trying to fix it and replaced it with
`RecursiveCharacterTextSplitter`, with an explicit separator list:

```python
"structure": RecursiveCharacterTextSplitter(
    separators=[". ", "? ", "! ", "; ", " ", ""], chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP, keep_separator="end"),
```

The trailing `""` is the part that matters and the part my hand-written version had no equivalent
of. The recursion tries sentence boundaries first, then whitespace, and if a single unit still
does not fit it falls back to splitting on nothing at all — a hard character cut. That makes
termination a property of the algorithm rather than something I have to reason about: there is
always a separator that can split any string, so no unit can ever be both unsplittable and too
large. My version had no fallback, so an oversized sentence was a state it could not make progress
out of.

It also made the notebook match what the course demos use, which I would like to claim was the
reason, but it was not — correctness was.

The measurement that proves the fix did the intended thing, rather than just terminating, is in
section 2 of the notebook: 4.4% of fixed-size chunks end on a sentence boundary against 97.9% of
structure-aware ones, while the two indexes differ in size by only 1.6%. If I had got the
separator list wrong, those two numbers would move together instead of apart. The notebook asserts
no chunk exceeds the target size, which is the specific thing the fallback separator guarantees.

For the topic words, I replaced "first content word" with TF-IDF over the 100 abstracts, weighted
by term length so that long technical terms beat short common ones:

```python
return max(b, key=lambda w: b[w] * math.log(N / dfreq[w]) * min(len(w), 14) / 14)
```

This works because the problem was never the stopword list — extending it would have been an
endless game of adding verbs one at a time. The real requirement is a term that distinguishes this
document from the other 99, which is what inverse document frequency measures directly. The result
is 98 distinct terms across 100 documents: kernel, bifurcation, scintillations, feshbach,
monopole. No verbs, because a verb like "gives" appears in most of the 100 abstracts and its IDF
is therefore near zero.

One more worth recording, found on the first Colab run rather than locally. The generation cell
failed with `AttributeError` on `ids.shape[1]`, because on transformers 5 `apply_chat_template`
with `return_tensors="pt"` returns a `BatchEncoding` and not a bare tensor. The fix asks for the
dict form explicitly and passes the whole encoding to `generate`, which has the side benefit of
forwarding the attention mask that the bare-tensor version silently dropped:

```python
enc = gtok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt",
                               return_dict=True)
enc = {k: v.to(DEVICE) for k, v in enc.items()}
n_in = enc["input_ids"].shape[1]
out = gmodel.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=gtok.eos_token_id)
```

This one is my own fault in a way the others are not. I did execute every cell locally before the
Colab run, 34 cells with no failures — but the dry run sets `RUN_GENERATION = False` to keep
itself fast, so the one cell that broke was the one cell the harness never ran. The lesson is not
about transformers; it is that a cell excluded from the test for speed is a cell with no test,
and I should have run it once with generation on rather than trusting a harness that skipped it.

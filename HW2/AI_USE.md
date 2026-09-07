# AI use — Shriram Dundigalla (SJSU ID 019099015), HW2

**Which parts did I use an assistant for, and which did I write myself?**

I used an AI assistant across all three notebooks: the layout of the cells, the fine-tuning
loop in Part 1, the LangChain wiring in Part 2, and the five timed experiments in Part 3. I
decided what each part had to demonstrate and which controls mattered — the five target words
for Part 1, the ten films and five questions for Part 2, and the rule in Part 3 that every
experiment holds the model, data, batch size, step count and learning rate fixed so only one
technique changes at a time. I ran every cell myself on Colab, and the interpretation of the
numbers in the notebook summaries and the write-up is my own reading of my own output.

**One specific thing it produced that was wrong**

The Part 2 retrieval pipeline. The assistant's version pointed `WebBaseLoader` at the
Wikipedia article body with

```python
SoupStrainer("div", {"id": "mw-content-text"})
```

That div is the whole article, so everything from the References and Bibliography sections
downward was being chunked and embedded along with the actual prose. Nothing crashed and no
warning appeared. What it did instead was answer a question wrong: for "In what year was The
Matrix released?" the pipeline confidently returned **2003**, which is Reloaded and
Revolutions, not the 1999 original.

**How did I find out, and what did the failure look like?**

I only caught it because I checked the answers against the articles rather than trusting the
success table. 2003 was wrong but not absurd, so it would have been easy to skim past.

When I printed the top-3 retrieved chunks for that question, none of them were prose — they
were citation lines out of the reference list, of the form

```
[306] Marikar, Sheila (July 16, 2010). ...
```

That explained the wrong answer. Reference entries are almost entirely film titles, publishers
and years, so against a query like "what year was X released" they score higher on embedding
similarity than a sentence such as "The Matrix is a 1999 science fiction action film". The
references outnumbered the real content, so they crowded the answer-bearing chunk out of the
top-3 entirely and the reader model never saw it. The index had 3,333 chunks, of which roughly
half were bibliography.

**What did I change, and why does my version work?**

I now cut each article at its first appendix heading before chunking:

```python
TAIL = re.compile(r"(?m)^\s*(See also|Notes|References|External links|Further reading|Bibliography)\s*(\[edit\])?\s*$")
cut = TAIL.search(text)
if cut:
    text = text[:cut.start()]
```

Everything the questions can be answered from lives above that line, so dropping the rest
removes the competing chunks instead of trying to out-rank them. The index fell from 3,333
chunks to 1,770, and Q3 now returns 1999 with the correct chunk at rank 2.

Two details I had to get right. The `[edit]` suffix has to be optional: Wikipedia renders it on
some pages and not others, and my first attempt required it, which silently matched only 3 of
the 10 articles — the run looked fixed while 7 articles were still full of references. The
regex is also line-anchored with `(?m)^...$` so it matches a heading on its own line and not
the words "see also" appearing mid-sentence in the body text.

I also changed how the results table is produced, for the same reason the bug survived as long
as it did. It had been typed in by hand, so it kept reporting Q3 as correct after the answer
had changed. Cell 6 now stores each answer and its retrieved chunks in `qa_results`, and Cell 8
computes the ranks and the 4/5 success rate from that list, so the table cannot disagree with
the run above it.

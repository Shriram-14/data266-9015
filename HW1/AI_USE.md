# AI use — Shriram Dundigalla, HW1

**Which parts did I use an assistant for, and which did I write myself?**

I used an AI assistant while putting both notebooks together: the structure of the training
loops, the plotting cells, the CUDA program, and a first draft of the write-up. I chose the
experiment design myself — the fixed stratified split reused across frameworks, fitting the
scaler on training rows only, logit outputs with `BCEWithLogitsLoss` and
`from_logits=True` so both frameworks are scored the same way, and three training seeds per
configuration. I read every cell, ran everything myself, and wrote the interpretation of my
own results.

**One specific thing it produced that was wrong**

The cell that ran the compiled CUDA program built the path in Python and passed the result to
`subprocess.run`. In Colab it failed immediately:

```
FileNotFoundError                         Traceback (most recent call last)
/tmp/ipykernel_614/132396867.py in <cell line: 0>()
      1 # Run all required sizes; 4096 CPU O(N^3) may take substantial time.
----> 2 run = subprocess.run([str(binary)], text=True, capture_output=True, check=True)

FileNotFoundError: [Errno 2] No such file or directory: 'matmul'
```

**How did I find out, and what did the failure look like?**

The compile cell above it had printed no errors, and the file was visibly there in the Colab
Files panel, so the "no such file" message did not add up. What gave it away was the name in
the message: plain `matmul`, with no directory in front of it. A command name without a slash
is looked up on `PATH` rather than in the current folder, so the program was never found even
though it existed right next to the notebook.

**What did I change, and why does my version work?**

I stopped constructing the path in Python and now invoke it as the relative path `./matmul`.
The `./` makes it a path rather than a bare command name, so `subprocess` runs the binary I
just built instead of looking it up on `PATH`. While fixing that I also hit a second problem
caused by the same cell: it filtered the captured output down to the numeric rows, so when the
run failed there was nothing left to read and the next cell died with `EmptyDataError: No
columns to parse from file` instead of showing the real error. I now print `stderr` and keep
`stdout` as the table, so a failure shows its own message.

# DATA 266 HW2 — Shriram Dundigalla

SID4 = 9015, SEED = 9015.

## Files

| File | Contents |
|---|---|
| `part1_word2vec.ipynb` | Pretrained Word2Vec, fine-tuning on IMDB, neighbour and shift analysis |
| `part2_rag_ipynb.ipynb` | RAG pipeline over 10 film articles, 5 questions, failure analysis |
| `part3_optimization.ipynb` | CPU/GPU, init, checkpointing, gradient accumulation, mixed precision |
| `HW2_writeup.docx` | Written discussion of all three parts |
| `METRICS.md` | Every reported number, in tables, for all three parts |
| `RUN_LOG.txt` | Console output from the runs behind the reported numbers |
| `AI_USE.md` | AI-use appendix |

## Running the notebooks

All three were run in Colab and the committed outputs come from those runs. Each notebook
installs its own dependencies in the first cell and downloads its own data, so there are no
files to upload and no paths to edit — open it and choose Runtime > Run all.

`part1_word2vec.ipynb` runs on CPU. The first run downloads
`word2vec-google-news-300`, which is about 1.6 GB and takes a few minutes, and pulls the IMDB
dataset for the 5,000-review fine-tuning slice.

`part2_rag_ipynb.ipynb` runs on CPU. It fetches the ten Wikipedia articles over the network at
run time, then downloads `all-MiniLM-L6-v2` for embeddings and `flan-t5-base` (about 1 GB) as
the local reader, so nothing is sent to an external API. Because the articles are fetched
live, a later Wikipedia edit can move a chunk's rank slightly; the answers are quoted from the
committed run.

`part3_optimization.ipynb` needs a GPU runtime: Runtime > Change runtime type > GPU. The
committed numbers come from a Tesla T4. The CPU-versus-GPU cell measures 5 steps on CPU and
scales to the 100-step budget rather than running the full loop, which would take about 18
minutes on its own.

## Results at a glance

Part 1: `review` shifted most (cosine 0.6613 against its pretrained vector) and `score` least
(0.8105).

Part 2: retrieval success rate 4/5 = 0.80. Q1 is the failure, and larger chunks improved
ranking while making the answers worse.

Part 3: mixed precision was the clear win at about 5x faster with the same loss; gradient
accumulation traded 23% more time for 28% less peak memory; activation checkpointing cost both
time and memory because of how many segments I used.

# HW2 metrics — Shriram Dundigalla (SID4 9015, SEED 9015)

Every number here comes from the notebook runs committed in this folder. `RUN_LOG.txt` holds
the raw console output the tables were read from.

## Part 1 — Word2Vec fine-tuning

Pretrained model `word2vec-google-news-300`, 3,000,000-word vocabulary, 300 dimensions.
Fine-tuned on 5,000 IMDB reviews for 5 epochs; 16,581 words in the IMDB vocabulary received
pretrained vectors.

### Vector shift (original vs fine-tuned, cosine — lower means a bigger shift)

| Word | Cosine | |
|---|---|---|
| review | 0.6613 | shifted most |
| screen | 0.6984 | |
| plot | 0.7167 | used for the t-SNE plot |
| cast | 0.7747 | |
| score | 0.8105 | shifted least |

### Top-3 nearest neighbours, before and after

| Word | Before fine-tuning | After fine-tuning |
|---|---|---|
| cast | casts 0.722, casting 0.719, Cast 0.664 | casting 0.694, actors 0.653, cast. 0.636 |
| score | scoring 0.720, scores 0.660, scored 0.638 | quincy 0.634, scores 0.631, heavy-handed 0.606 |
| plot | plots 0.762, Plot 0.652, plotting 0.633 | story 0.779, storyline 0.704, plot, 0.659 |
| screen | screens 0.773, onscreen 0.612, LCD_screen 0.560 | screen. 0.725, screen, 0.656, screens 0.593 |
| review | reviewed 0.663, reviewing 0.661, reviews 0.638 | review. 0.664, collection. 0.614, reviews 0.607 |

## Part 2 — RAG pipeline

10 Wikipedia film articles; 611,973 characters after reference sections were trimmed; 1,770
chunks at 500 characters with 50 of overlap; `all-MiniLM-L6-v2` embeddings in Chroma;
`google/flan-t5-base` as the reader; retriever k = 3.

**Retrieval success rate = 4/5 = 0.80.**

| # | Question | Gold chunk in top-3 | Rank | Answer | Verdict |
|---|---|---|---|---|---|
| 1 | How many dream levels are there in Inception? | No | – | I don't know | Wrong |
| 2 | Who directed the 1997 film Titanic? | Yes | 1 | James Cameron | Correct |
| 3 | In what year was The Matrix released? | Yes | 2 | 1999 | Correct |
| 4 | What novel is The Godfather based on? | Yes | 1 | Mario Puzo | Correct |
| 5 | Who played the lead role of Maximus in Gladiator? | Yes | 1 | Russell Crowe | Correct |

### Chunk-size experiment (500/50 against 1000/100)

The larger setting produced 921 chunks instead of 1,770.

| Question | 500/50 rank | 500/50 answer | 1000/100 rank | 1000/100 answer |
|---|---|---|---|---|
| Q1 Inception dream levels | not retrieved | I don't know | not retrieved | "that he needed more experience making large-scale films" |
| Q3 Matrix release year | 2 | 1999 | 1 | I don't know |

Larger chunks improved ranking on Q3 and made both answers worse.

### Documents loaded

| Article | Characters after trimming |
|---|---|
| Inception | 54,993 |
| The Matrix | 62,888 |
| Titanic (1997 film) | 85,823 |
| The Dark Knight (film) | 74,456 |
| Interstellar (film) | 46,288 |
| Avatar (2009 film) | 49,628 |
| Jurassic Park (film) | 109,145 |
| The Godfather | 59,859 |
| Forrest Gump | 38,382 |
| Gladiator (2000 film) | 30,511 |

## Part 3 — Training optimizations

Tesla T4. 12 `Linear` layers, 2048 wide, 46.2M parameters, batch 4096, 100 steps, SGD at
lr 0.001. Every row holds model, data, batch size, step count and learning rate constant.

### Memory breakdown (measured from layer shapes, fp32)

| Component | Size |
|---|---|
| Weights | 185 MB |
| Gradients | 185 MB |
| Weights + gradients | 369 MB |
| Activations (estimated) | 738 MB |

Activations are 2.0x the weights and gradients combined, so this model is activation-dominated.

### Results

| Experiment | Time (s) | Peak GPU (MB) | Final loss |
|---|---|---|---|
| cpu_tensor | 1088.142 | n/a | 0.0103 |
| gpu_tensor | 24.884 | 676 | 0.0103 |
| default_init | 25.895 | 676 | 0.0103 |
| xavier_init | 28.110 | 676 | 0.0104 |
| no_checkpointing | 28.174 | 676 | 0.0103 |
| activation_checkpoint | 31.625 | 1075 | 0.0103 |
| grad_accum_off | 29.446 | 676 | 0.0103 |
| grad_accum_x8 | 36.188 | 488 | 0.0014 |
| fp32_baseline | 32.161 | 676 | 0.0103 |
| mixed_precision_amp | 6.475 | 567 | 0.0103 |

### Derived comparisons

| Comparison | Time | Peak memory |
|---|---|---|
| CPU vs GPU | 43.7x faster on GPU | – |
| Xavier vs default init | 8.6% slower | unchanged |
| Checkpointing vs not | 12.2% slower | +399 MB (+59%) |
| Accumulation x8 vs off | 22.9% slower | −188 MB (−27.8%) |
| AMP vs fp32 | 4.97x faster | −109 MB (−16.1%) |

Two caveats on this table. The CPU row is an estimate: 5 steps ran in 54.41 s and the figure
is scaled to the 100-step budget. The 0.0014 loss for `grad_accum_x8` is the final micro-batch
loss after division by the accumulation count, so multiplying by 8 gives roughly 0.011, in
line with the other rows; the optimizer step itself is equivalent.

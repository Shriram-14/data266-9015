# HW10 measured summary

device: Tesla T4, torch 2.11.0+cu130, run 2026-11-05T20:52:04+00:00
embedding mixedbread-ai/mxbai-embed-large-v1 | reranker cross-encoder/ms-marco-MiniLM-L-6-v2

| quantity | value |
|---|---|
| documents | 100 from ccdv/arxiv-summarization (document, train) |
| corpus characters | 3,637,064 |
| placeholder share of corpus | 9.4% |
| distinct @xmath tokens | 1,287 |
| chunks, fixed / structure | 3,377 / 3,431 |
| ends on a sentence boundary | 0.044 / 0.979 |
| embedding time, fixed / structure | 66s / 67s |
| vector store | chromadb, 115 MB on disk |
| index fidelity, tuned vs exact cosine | overlap@10 0.995, rank-1 1.00 |
| index fidelity, chroma defaults | overlap@10 0.995, rank-1 1.00 |
| queries | 100 |
| full query, doc relevance, P@5 base -> rerank | 0.864 -> 0.880 (+1.6 pts) |
| full query, doc relevance, MRR base -> rerank | 0.961 -> 0.973 (+1.2 pts) |
| full query, passage relevance, P@5 base -> rerank | 0.358 -> 0.420 (+6.2 pts) |
| full query, passage relevance, MRR base -> rerank | 0.737 -> 0.849 (+11.2 pts) |
| short query, doc relevance, P@5 base -> rerank | 0.726 -> 0.776 (+5.0 pts) |
| short query, doc relevance, MRR base -> rerank | 0.859 -> 0.918 (+5.9 pts) |
| short query, passage relevance, P@5 base -> rerank | 0.304 -> 0.400 (+9.6 pts) |
| short query, passage relevance, MRR base -> rerank | 0.659 -> 0.841 (+18.2 pts) |
| chunking, full query, structure - fixed | dP@5 +1.4 pts 95% CI [-2.2, +5.0], dMRR +2.5 pts 95% CI [-3.9, +9.0] |
| chunking, short query, structure - fixed | dP@5 +2.0 pts 95% CI [-0.8, +4.8], dMRR +4.8 pts 95% CI [-1.6, +11.2] |
| memory, elliptical follow-up | P@5 0.000 -> 0.208 (+20.8 pts, 95% CI [+17.2, +24.6]) |
| memory, partial follow-up | P@5 0.068 -> 0.238 (+17.0 pts, 95% CI [+12.8, +21.2]) |
| memory, shift follow-up | P@5 0.358 -> 0.116 (-24.2 pts, 95% CI [-28.4, -20.2]) |

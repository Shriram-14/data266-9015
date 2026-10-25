# data266-9015

DATA 266 coursework, Shriram Dundigalla, SJSU ID 019099015.

Personal parameters used across assignments (section 0.1): `SID4 = 9015`, `SEED = 9015`,
`SLICE = 15`, `HP_ID = 3`, `CLS_A = 5` (Sandal), `CLS_B = 7` (Sneaker). Not every assignment needs
all six, so each one records which it used and where.

## Assignments

| Tag | Folder | Contents |
|---|---|---|
| `hw1` | `HW1/` | Diabetes neural networks in PyTorch and TensorFlow, CUDA matrix multiplication, write-up |
| `hw2` | `HW2/` | Word2Vec fine-tuned on IMDB, a RAG pipeline over 10 film articles, and training-optimisation experiments |
| `hw2-5` | `HW2-5/` | GPU work on an RTX 3060: naive against fused attention, precision plateaus, bandwidth and thermal logging |
| `hw3` | `HW3/` | Prompt engineering with LangChain, and single-head scaled dot-product self-attention from scratch, with and without a causal mask |
| `hw4` | `HW4/` | A mini GPT built from scratch: multi-head masked self-attention and decoder blocks, trained on the balcony scene and sampled with greedy, temperature and top-k decoding |
| `hw5` | `HW5/` | LoRA fine-tuning, five trained adapters across two ranks and three alpha scalings |
| `hw6` | `HW6/` | Self-supervised learning: SimCLR contrastive pretraining on STL-10, with nearest-neighbour retrieval |
| `hw7` | `HW7/` | Written answers on GANs, and a fully connected autoencoder against a VAE on FashionMNIST |
| `hw8` | `HW8/` | A mini diffusion model on MNIST: forward diffusion, a noise-prediction CNN, DDPM reverse sampling and DDIM sampling at 100, 50 and 20 steps |

Each folder holds the notebook that produced that assignment, executed with its outputs intact,
plus its figures and its `results.json` where it has one. Every folder carries an `AI_USE.md`, and
all but HW3 carry `METRICS.md` and `RUN_LOG.txt`. Every folder except HW1 and HW2-5 has its own
`README.md`, giving the parameters that assignment used and instructions for running it.

Each assignment is tagged, so `git checkout hw5` gives that submission as it was handed in.

## What is not in here

Datasets are downloaded by the notebooks on first run rather than committed, so STL-10 for HW6,
FashionMNIST for HW7 and MNIST for HW8 are absent by design. The course demo notebooks and
templates handed out in class are also left out, since they are not my work.

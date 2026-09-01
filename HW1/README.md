# DATA 266 HW1 — Shriram Dundigalla

SID4 = 9015, SEED = 9015, SLICE = 15, HP_ID = 3, CLS_A = 5, CLS_B = 7.

HP_ID 3 is the low learning rate arm, so the modified model keeps the baseline
`[64, 32]` architecture and 30 epochs and trains at 0.0003 instead of 0.001.

## Files

| File | Contents |
|---|---|
| `neural_networks.ipynb` | PyTorch and TensorFlow experiments on the diabetes data |
| `cuda.ipynb` | CUDA build, timings and profiler output |
| `matmul.cu` | CPU baseline and tiled GPU matrix multiplication |
| `HW1_writeup.docx` | Autoregressive models and the written discussion |
| `METRICS.md` | Accuracy, loss curve and CUDA timing tables |
| `RUN_LOG.txt` | Console output from the run behind the reported numbers |
| `AI_USE.md` | AI-use appendix |

## Running the notebooks

`neural_networks.ipynb` needs `diabetes.csv` beside it and runs on CPU. In Colab, upload
both and choose Runtime > Run all.

`cuda.ipynb` needs a GPU runtime. Set Runtime > Change runtime type > GPU, upload the
notebook and `matmul.cu`, and point the `nvcc` cell at wherever the source landed. Sizes
256, 1024 and 4096 are timed, and the 4096 CPU multiplication takes a few minutes. The
committed outputs come from a Tesla T4.

To run locally instead, install the packages in `requirements.txt`.

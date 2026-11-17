# HW11 measured summary

device: Tesla T4, torch 2.14.1+cu130, transformers 5.22.1, run 2026-11-17T02:07:08+00:00
model: openai/clip-vit-base-patch32

| quantity | value |
|---|---|
| images | 10,000 from CIFAR-10 test split |
| per class | 1000 (brief requires >= 100) |
| embedding dim | 512 |
| embedding time | 46s (218 img/s) |
| my cosine vs CLIP's logits | max difference 3.8e-06 |
| caption | `a photo of a dog` |
| caption similarity range | 0.1366 .. 0.2981 |
| in-class vs out-of-class mean | 0.2602 vs 0.2156 |
| precision@100 for the caption | 0.91 |
| best single threshold vs always-no | 95.2% vs 90.0% |
| image-image cosine (random pairs) | 0.7581 |
| image-text cosine (correct pair) | 0.2601 |
| **zero-shot accuracy** | **88.80%** |
| accuracy without normalising | 79.98% (+8.82 points) |
| prompt spread, worst to best | 2.81 points |
| prompt ensemble | 89.71% |
| per-class accuracy, airplane | 90.1% (most confused with bird, 51) |
| per-class accuracy, automobile | 97.6% (most confused with truck, 18) |
| per-class accuracy, bird | 88.8% (most confused with horse, 36) |
| per-class accuracy, cat | 86.0% (most confused with dog, 79) |
| per-class accuracy, deer | 76.5% (most confused with horse, 154) |
| per-class accuracy, dog | 88.4% (most confused with cat, 69) |
| per-class accuracy, frog | 77.4% (most confused with cat, 79) |
| per-class accuracy, horse | 97.6% (most confused with dog, 8) |
| per-class accuracy, ship | 95.5% (most confused with airplane, 25) |
| per-class accuracy, truck | 90.1% (most confused with automobile, 89) |
| accuracy at 8x8 effective | 31.45% |
| accuracy at 16x16 effective | 66.20% |
| accuracy at 32x32 effective | 88.85% |

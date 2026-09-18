# AI_USE.md

I used an AI assistant as a coding and review aid. I supplied the assignment requirements, GPU identity, Step 0 values, and outputs from my own GPU runs. The assistant helped organize the notebook, check formulas, identify timing and memory inconsistencies, and draft report files.

I ran the benchmark cells myself on the GPU identified by UUID in `nvidia-smi-q.txt`. The measurements, OOM outcomes, thermal log, figures, and final interpretation are based on those runs. I reviewed the generated code and recorded the FP8 failure and Windows/WDDM allocator caveat rather than treating them as successful measurements.

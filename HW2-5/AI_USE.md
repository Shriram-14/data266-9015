# AI use — Shriram Dundigalla, SJSU ID 019099015, HW2.5

I used an AI assistant to help organize the notebook, write benchmark helpers, format the measurement tables, generate figures, and prepare the report files. I supplied the assignment requirements, the Step 0 values, the RTX 3060 Laptop GPU information, and the outputs from my own local GPU runs. I made the final decisions about the measurements, interpretations, and submission contents.

## One specific issue the assistant produced

An early version of the theoretical-peak calculation used an incorrect tensor-core multiplier. The generated calculation made the FP16 and BF16 theoretical peaks four times too high, which caused the measured BF16 efficiency to appear much lower than expected. I noticed that the resulting percentages were implausibly low, checked the formula against the RTX 3060 Ampere specifications, and corrected the dense theoretical peaks used in the comparison.

A second issue appeared in the attention measurements. One set of naive latency values showed a smaller latency at a larger sequence length, which made the speedup table inconsistent with the expected memory behavior. I checked the timing procedure and re-measured the six required sequence lengths using warmup, CUDA events, and synchronization before recording the result.

## What I changed

I added the GPU UUID to the measurement outputs, recorded the vendor specifications and citations, added the Step 0 seed, and regenerated the precision, attention, and thermal report files from the measured data. I also recorded the FP8 failure instead of treating FP8 as a successful benchmark.

For attention, I kept the raw allocator measurements and documented the Windows/WDDM system-memory fallback behavior. The naive boundary is reported as the largest tested success and first tested failure. The fused result is reported as the largest tested success when no failure was observed within the tested range.

The GPU measurements were run by me on the locally connected NVIDIA GeForce RTX 3060 Laptop GPU identified by UUID in `nvidia-smi-q.txt`. The final numbers, OOM outcomes, thermal log, figures, and interpretation are based on those runs.

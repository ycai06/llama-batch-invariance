# Can a request choose a better CUDA tile hint?

One fixed hint sped up a long 27B request in the earlier study. This separate pilot tests a cheap choice rule on **Qwen2.5-0.5B-Instruct IQ4_XS**. The small model lets us repeat the entire sweep locally. The original 27B result has not been retested with this rule.

For each desired output length, look up the closest calibration prompt length and use its fastest hint. Fit on repeated train-station text at 43, 439 and 1,303 input tokens. Test on robot text at three other lengths. Both templates end with the same instruction. The target output length is known and fixed in advance.

| Held-out input | Output | Chosen hint | Median time in ms |
|---:|---:|---:|---:|
| 127 | 16 | 1 | 53.29 |
| 127 | 128 | 1 | 389.12 |
| 367 | 16 | 16 | 65.31 |
| 367 | 128 | 1 | 404.15 |
| 1,087 | 16 | 16 | 107.57 |
| 1,087 | 128 | 1 | 460.29 |

The sum of six medians was **1,479.74 ms** versus **1,500.09 ms** for the best single hint chosen in hindsight (1). A 1.36% reduction on this small synthetic mix is weak evidence. I would keep the default until a larger workload confirms it. The rule runs offline and excludes selection overhead. It assumes known output lengths, ignores early stops and does not measure answer quality.

## Reproduction

From the repository root, Python 3.11+ can replay the [raw records](../sample/selector.jsonl) without a GPU.

```sh
python3 overnight/policy.py sample/selector.jsonl
python3 -m unittest discover -s overnight -p 'test_*.py'
```

For a new CUDA run, follow the [build instructions](README.md), then use `python3 overnight/policy.py results-new.jsonl --collect .`. The file must be new. The runner verifies the model hash and records probe and CUDA library hashes, GPU and driver. The archived executable and CUDA library hashes match the original overnight manifest.

There are 6 inputs × 2 output lengths × 4 hints × 3 rounds = 144 independently launched processes in seeded shuffled order. Each performs a warmup and three measured greedy generations. Invariance is on and microbatch size is 128 throughout. Replay checks full offload, all 432 token sequences against others in the same input/output group and complete coverage. It reconstructs latency as first-token milliseconds plus remaining tokens divided by measured decode rate, excluding load and context creation. Each cell uses the median of three process medians. The sums give equal weight to all six workloads. There is one GPU and only one held-out text pattern. The selector was evaluated retrospectively without a preregistered analysis.

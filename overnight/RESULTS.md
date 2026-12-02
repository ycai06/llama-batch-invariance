# Overnight experiment results — December 2, 2026

Both runs completed. The baseline remained fastest for token generation. Larger fixed tile-selection hints reduced prompt-processing time on the 27B model at microbatch 128, enough to reduce total response time for the tested long prompt and 128-token output.

These were four preselected configurations of the existing kernel selector. The experiment did not generate new kernels.

## Completion and validation

- Started at 1:23 a.m. Pacific. The small-model run finished at 2:09 a.m.; the 27B follow-up finished at 2:38 a.m. The complete workload took approximately 75 minutes, within its six-hour limit.
- All 1,952 operator checks passed: 168 calibration and 320 held-out checks per configuration, across IQ3_S and IQ4_XS.
- All 576 small-model trials and 48 large-model trials completed. Each trial included a warm-up and three measured generations, giving 1,872 measured 128-token sequences.
- Re-reading the raw outputs confirmed identical token sequences across all tested repetitions, rounds, microbatch sizes, and hints for each prompt within each model.
- Logs confirmed full layer offload: 25/25 for the small model and 66/66 for the 27B model. Highest sampled total GPU memory usage was 13,199 MiB (12.89 GiB), including desktop use.
- Trial coverage, recorded median generation speeds, raw operator results, and the small-run hashes for the probe, CUDA library, patch, probe source, and runner were checked against the saved files.

## Token generation

Median trial throughput, excluding model loading and prompt processing. Each trial value is itself the median of three measurements.

| Fixed selector hint | Qwen2.5 0.5B IQ4_XS, tokens/s | Qwen3.8 27B UD-Q3_K_XL, tokens/s | 27B paired change from baseline |
|---|---:|---:|---:|
| 1 — baseline | 376.88 | 31.62 | — |
| 16 | 353.53 | 29.27 | -7.45% |
| 32 | 314.01 | 25.27 | -20.09% |
| 64 | 262.18 | 20.25 | -35.99% |

Paired changes compare the same round, prompt, and microbatch, then take the median ratio. Every alternative had lower generation throughput than its paired baseline in every trial on both models.

## Long-prompt response time on the 27B model

For the 2,393-token prompt at microbatch 128, the alternatives processed the prompt faster. Time to first token includes prompt processing and first-token selection. Total response time covers that first token plus 127 subsequent tokens, excluding model loading and context creation.

| Fixed selector hint | Time to first token | Generation, tokens/s | Total time for 128 output tokens | Paired total-time reduction |
|---|---:|---:|---:|---:|
| 1 — baseline | 4.575 s | 31.575 | 8.597 s | — |
| 16 | 2.966 s | 29.234 | 7.310 s | 14.96% |
| 32 | 2.104 s | 25.257 | 7.132 s | 17.03% |
| 64 | 1.719 s | 20.242 | 7.992 s | 7.06% |

Values are medians across three rounds, each containing three measurements. Total time is calculated for each measured generation as `ttft_ms / 1000 + 127 / decode_tps`, using the rounded values saved by the probe. Paired reductions are medians of the three round-matched ratios. Hint 32 reduced total time by 17.01–17.46% across the three rounds in this workload.

The baseline remained fastest for total response time on the 19-token prompt at both tested microbatch sizes, and on the long prompt at microbatch 8. Larger hints therefore have a workload-dependent benefit. The automatically generated run reports display generation throughput; this analysis also includes the first-token latency recorded in the raw outputs.

## Interpretation and next experiment

Keep hint 1 as the general baseline. Hint 32 is a promising choice for the tested long-input, short-output workload at microbatch 128. This is evidence of a prompt-processing versus generation tradeoff, rather than a universal speed improvement.

A useful next experiment would vary prompt length and output length to measure where each fixed hint becomes worthwhile. Selecting one hint before a request is a simpler follow-up than switching hints between prompt processing and generation, which would require fresh numerical-consistency checks. No additional run was started during this review.

Coverage is limited to one GPU, a pinned software build, six small-model prompts and two 27B prompts, with greedy fixed-length generation. Only three rounds were measured for each 27B configuration. Token agreement on these inputs does not establish general numerical correctness, answer quality, or throughput under concurrent requests. The operator grid covers two quantizations; the 27B model contains additional quantization types. Selector hints are inputs to the upstream selector and do not guarantee particular tile dimensions.

## Raw evidence

The [published evidence package](../sample/overnight/README.md) contains raw operator and generation outputs, command records, manifests, and final run states. It preserves the original stdout files, with portable paths in JSON metadata. Models, binaries, and verbose stderr remain local.

Recompute and validate the findings without a GPU, using Python 3.11 or newer:

```sh
python3 overnight/report.py
```

The script verifies the archive checksum, all 1,952 operator checks, complete coverage of 624 model trials, token agreement, and the timing summaries. The original local runs are `results/overnight/20261202T092313Z` and `results/overnight/20261202T093820Z-27b`.

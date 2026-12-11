# llama-batch-invariance

Does batch size change what a local LLM says?

On an RTX 5080, changing the prompt microbatch size from 1 to 8 changed the **fifth generated token** of a greedy answer from Qwen2.5-0.5B-Instruct IQ4_XS. Enabling the experimental batch invariance flag made all 32 generated token IDs agree across both sizes. At microbatch 8, median decode throughput fell from 732 to 382 tokens per second.

This study investigates [llama.cpp issue #28111](https://github.com/ggml-org/llama.cpp/issues/28111) using [draft PR #32081](https://github.com/ggml-org/llama.cpp/pull/32081). GPU kernels can add floating-point values in different orders when batch size changes. A small numerical difference can change greedy output when it alters which token has the highest score. The two tests below measure numerical differences and output differences independently. They do not isolate the specific kernel responsible for the model's first divergent token.

## Request-level follow-up

A [held-out selector experiment](overnight/POLICY.md) tested six input lengths and two output budgets on the 0.5B model. Across 432 measured generations the token IDs matched within each workload. Choosing a hint saved only 1.36% against the best fixed hint on the held-out mix.

## Overnight follow-up: a workload-dependent speed improvement

A fixed tile-selection sweep passed **1,952 operator checks** and completed **1,872 measured generations** across a 0.5B model and Qwen3.8-27B UD-Q3_K_XL. Tokens matched across all tested hints and microbatch sizes for each prompt within each model.

On the 27B model, a 2,393-token prompt at microbatch 128 produced its full 128-token response in **7.13 seconds instead of 8.60 seconds**, a **17% reduction** with hint 32. Time to the first token fell from 4.58 to 2.10 seconds. Subsequent token generation was slower; the original setting remained fastest for the tested short prompts. This is a benefit for the measured long-input, short-output workload, not a universal speedup.

Read the [results and limitations](overnight/RESULTS.md), inspect the [published raw evidence](sample/overnight/README.md), or recompute the numbers without a GPU using Python 3.11 or newer:

```sh
python3 overnight/report.py
```

## Initial results on one desktop GPU

| Flag | Prompt microbatch | Median first token (ms) | Median decode (tokens/s) |
|---|---:|---:|---:|
| Off | 1 | 18.425 | 729.3 |
| Off | 8 | 5.566 | 732.3 |
| On | 1 | 42.004 | 382.4 |
| On | 8 | 7.937 | 382.3 |

The operator test compares batched matrix multiplication with serial one-column calls using the same input. With the flag off, all three matrix shapes passed at batch sizes 1 through 4 and failed at 5 and 8 (12/18 passed). With the flag on, all 18 passed. The local patch registers the original issue's IQ3_S and IQ4_XS cases with the draft's existing test harness. It changes only the test grid.

## Inspect the evidence on any computer

From this directory, run:

```sh
python3 report.py sample
```

The report checks the full operator matrix, finds the first differing token across microbatch sizes, and calculates medians from the [raw timing and token records](sample/model.csv). The [disabled](sample/kernel-off.log) and [enabled](sample/kernel-on.log) logs include the GPU identity and per-case outcomes.

## Reproduce on an RTX 5080

The original machine ran x86-64 Linux with NVIDIA driver 595.99.02, CUDA 13.2, and system GCC/G++ 15.2. Use a compatible driver, Git, curl, Bash, Python 3, GCC/G++ at /usr/bin, and micromamba on PATH. Allow several GB of disk space for the toolkit, upstream checkout, model and build.

```sh
./setup.sh
./build-local.sh
./run-study.sh
python3 report.py results
```

Setup fetches the exact upstream commit, applies the diagnostic patch, installs a project-local CUDA toolchain from the Linux package lock, and verifies the model's SHA-256 before use. The build targets SM120a. The runner writes the latest run under results/ and preserves the published sample separately.

## Measurement protocol

Each configuration starts a new process, loads the model with GPU layer offload, and runs one warm-up followed by three measured repetitions with fresh contexts. All runs use the same 20-token English prompt and take 32 greedy steps. First-token timing starts after loading and context setup and ends after the first CPU argmax. Decode throughput counts the remaining 31 steps. Token IDs are compared directly, including repeats within each configuration.

This pilot tests one prompt on a single desktop. The observed throughput difference applies to this build and workload. Configuration order was fixed, repeats share a process, and the GPU was also driving a desktop. For a broader estimate, interleave configurations across independent launches, include multiple prompt lengths and report variation. A separate profiler experiment would be needed to attribute the decode slowdown to a particular kernel.

## Why does the flag slow down single-token decoding?

In the pinned draft, the CUDA backend forces eligible quantized matrix multiplies through MMQ even when the input is just one column. During generation that case occurs every step. We tested the effect of that specific choice by bypassing the forced route only for one-column inputs. Multi-column inputs and the other batch-invariance changes retain their original behavior. The [diagnostic change](single-column.patch) is a causal experiment, not a proposed fix.

| Configuration | Decode tokens/s at prompt microbatch 1 | Decode tokens/s at prompt microbatch 8 | Same 32 tokens across microbatch sizes? |
|---|---:|---:|---|
| Flag off | 725.8 | 726.3 | No, first difference at token 5 |
| Flag on | 376.0 | 376.9 | Yes |
| Flag on, single-column bypass | 700.5 | 690.0 | No, first difference at token 5 |

All three modes used the same diagnostic binary. We ran six paired rounds covering every mode ordering, alternated microbatch order, and used three measured repetitions per launch after warm-up (108 measured generations). Table values are medians of the six within-round medians. At microbatch 8 the paired bypass/invariant throughput ratio ranged from 1.76 to 1.86. The bypass restored most of the decode throughput, but just 3/18 exact operator checks passed, all for one-column inputs. This attributes much of the measured cost to the dispatch decision on this model and GPU. It does not measure individual kernel durations or generalize to other models.

Recompute the summary without a GPU:

```sh
python3 dispatch-study.py --report sample/dispatch.csv
```

After running the original setup and build, reproduce the diagnostic with:

```sh
./build-diagnostic.sh
python3 dispatch-study.py
export LD_LIBRARY_PATH="$PWD/build/diagnostic/bin:$PWD/tools/cuda/lib:$PWD/tools/cuda/targets/x86_64-linux/lib"
env -u LLAMA_TEST_BATCH_INVARIANT_DISABLE STUDY_SKIP_SINGLE_COL_MMQ=1 build/bin/test-backend-ops batch -b CUDA0 -o MUL_MAT -p 'type_a=iq(3_s|4_xs),'
```

The final command is expected to exit with failure when batched and serial products differ. See the [individual operator results](sample/kernel-bypass.log) and [raw timing and token data](sample/dispatch.csv).

## Attribution

The diagnostic patches target the pinned llama.cpp revision. Its [license](licenses/llama.cpp.txt) is included alongside the [project license](LICENSE).

## Overnight tile-selection search

The [overnight experiment](overnight/README.md) tests three fixed tile-selection candidates against the pinned draft, screens them for numerical consistency, and measures survivors across multiple prompts and microbatch sizes. It runs entirely through local scripts, records every trial, and stops at a configurable deadline.

The [completed experiment report](overnight/RESULTS.md) covers both the small model and the local 27B model. These are preselected settings of the existing kernel selector; this experiment does not generate new kernels.

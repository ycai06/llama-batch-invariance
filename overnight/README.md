# Bounded overnight kernel experiment

This search evaluates three fixed tile-selection hints (16, 32, 64) against the draft's hint of 1. Each hint is constant across batch sizes, preserving the intended invariant selection policy. These hints feed the upstream selector and may map to identical tile configurations.

See the [completed results](RESULTS.md) and [published evidence](../sample/overnight/README.md). Recompute the findings without a GPU with `python3 overnight/report.py` (Python 3.11+).

After project setup, run from the project root:

```sh
./overnight/build.sh
python3 overnight/run.py --pilot --hours 1
systemd-run --user --unit=llama-kernel-overnight --collect --property=WorkingDirectory="$PWD" /usr/bin/systemd-inhibit --what=sleep --mode=block --who=llama-batch-invariance --why="GPU kernel experiment" /usr/bin/python3 -u overnight/run.py --hours 6
```

The pilot tests hints 1 and 16 on 56 cases each, then compares 32 greedy tokens across microbatch sizes 1 and 8. The full run tests four hints across three calibration seeds and eight separate final-validation seeds. Calibration and validation use separate matrix dimensions and batch-size grids. Both test IQ3_S and IQ4_XS. The deterministic input initializer uses the same seed and tensor dimensions across hints. Fixed software versions and host thread settings are recorded or enforced.

Candidates with any operator mismatch are excluded from timing trials. Eligible candidates run six prompts, four microbatch sizes, and six rotated/reversed candidate orders. Each launch has a warm-up followed by three measurements of 128 generated tokens. The runner compares tokens between repetitions and across microbatch sizes. A candidate that fails model-level agreement remains documented as a failed experiment.

Each run writes an immutable directory under results/overnight with its manifest, patch and executable hashes, subprocess output, command records, status, and generated REPORT.md. latest.json points at the newest run. An exclusive lock prevents two searches using this runner concurrently. A six-hour deadline terminates a current child process and records partial results. Runs end early when the finite matrix is complete.

The script calls local binaries only. Keep the computer powered on and the user session running. The systemd launch above temporarily blocks automatic sleep for the duration of the job. For clean timings, avoid running other GPU workloads. Use `systemctl --user status llama-kernel-overnight` to inspect the background service and `systemctl --user stop llama-kernel-overnight` to stop it. The runner terminates its active child and saves state.

The experiment changes the private upstream worktree under build/search-src. Results demonstrate behavior on tested inputs. They do not prove correctness for all model shapes or guarantee a speed improvement.

## Larger VRAM workload

The follow-up uses the existing local Qwen3.8-27B UD-Q3_K_XL model described in large-model.json. Its file is 13.15 GB and contains mixed quantization types. The model path is models/qwen38-27b-q3.gguf. It can be a symlink to an existing copy. Size and SHA-256 are verified before testing.

The compatibility smoke test loaded 66/66 layers onto the GPU and reported an 11,671 MiB CUDA weight buffer. GPU use was observed at 13,504 MiB during loading; that includes the desktop and concurrent untimed operator checks. These smoke timings are excluded from the performance report.

Run large.py with --source pointing to the active original run directory. It waits for the same GPU lock, checks the original candidates' eligibility, then compares passing candidates on short and long prompts at microbatch sizes 8 and 128. Three rounds each include a warm-up and three measured generations of 128 tokens per configuration. Total GPU memory usage is sampled every two seconds and reported with results; that includes desktop processes.

The operator screening covers IQ3_S and IQ4_XS. This mixed-format 27B model exercises additional quantizations, so its output-agreement checks are additional evidence. The model has recurrent layers as well as attention; any model-level divergence requires further attribution.

The follow-up shares the original run's six-hour deadline. It writes large-latest.json and its own timestamped report directory. Inspect or stop the queued user service with systemctl --user status llama-large-model or systemctl --user stop llama-large-model.

After making the verified model available at the path above, queue the follow-up during an active small-model run:

```sh
source_run=$(python3 -c 'import json; print(json.load(open("results/overnight/latest.json"))["directory"])')
systemd-run --user --unit=llama-large-model --collect --property=WorkingDirectory="$PWD" /usr/bin/systemd-inhibit --what=sleep --mode=block --who=llama-batch-invariance --why="27B kernel experiment" /usr/bin/python3 -u overnight/large.py --source "$source_run"
```

It waits for the small run to complete and uses the remaining time within that run's deadline. An old completed run whose six-hour window has expired cannot start a new follow-up. Neither service changes screen-lock settings.

# Published overnight evidence

Recompute the findings from the repository root with Python 3.11 or newer. No GPU or third-party Python packages are required.

```sh
python3 overnight/report.py
```

[raw-results.tar.gz](raw-results.tar.gz) contains the completed runs from December 2, 2026:

- `small/`: the 0.5B run started at 09:23:13 UTC, including 44 operator-test stdout files and 576 model-trial stdout files.
- `large/`: the queued 27B follow-up created at 09:38:20 UTC, including 48 model-trial stdout files.
- Each run's manifest, final status, generated report, and command records. The small run also includes the GPU identity record.

All `.out` files are copied byte-for-byte. Each model stdout file has three CSV rows: invariant flag, prompt microbatch size, repetition, prompt token count, first-token milliseconds, decode tokens/second, and space-separated token IDs. One warm-up per process is excluded from these rows.

The original project directory in JSON metadata is replaced with `.` for portable public paths. These are publication copies; local originals are retained. Models, executables, and verbose stderr logs are excluded. Full-layer offload and memory observations in the written report were checked against the retained local stderr logs and run state, respectively.

[SHA256SUMS](SHA256SUMS) records the archive digest. The reporting script checks it, verifies complete trial coverage and raw operator outcomes, checks repeated and cross-configuration token agreement, and recomputes the reported timing summaries. It reads members directly without extracting the archive.

The source manifests retain the run-time binary/source hashes, model identities, prompts, and pinned upstream revision. The generated reports inside the archive reflect the original generation-throughput summaries. [The final analysis](../../overnight/RESULTS.md) additionally examines first-token latency and total response time.

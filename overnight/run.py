"""Bounded local GPU search. No LLM or paid API calls."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
HINTS = (1, 16, 32, 64)
PROMPTS = [
    "Explain in simple terms why the order of additions can affect floating point results. Give one example.",
    "Write a Python function that merges two sorted integer lists. Explain what happens with duplicate values.",
    "A train travels 60 kilometers in 40 minutes. What is its average speed in kilometers per hour? Show the calculation.",
    "Describe how a CPU cache differs from main memory and why this affects matrix multiplication performance.",
    "Summarize the following observations and identify a limitation. " + "A test compares two GPU kernels. One is faster for short sequences and slower for long sequences. Both pass the measured numerical tests. " * 8,
    "Find the repeated name and explain your reasoning. " + "Ada, Linus, Grace, Ken, Margaret, Barbara, Donald, Frances, " * 12,
]


def atomic_json(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def kernel_result(log, expected):
    text = re.sub(r"\x1b\[[0-9;]*m", "", log)
    cases = re.findall(r"MUL_MAT\((type_a=iq[^)]+)\): (OK|FAIL)", text)
    if len(cases) != expected or len({c[0] for c in cases}) != expected:
        raise ValueError(f"Expected {expected} distinct kernel cases, got {len(cases)}")
    return sum(outcome == "OK" for _, outcome in cases)


def model_result(text, token_count):
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) != 3 or [r[2] for r in rows] != ["1", "2", "3"]:
        raise ValueError("Missing model repetitions")
    sequences = set()
    speeds = []
    for row in rows:
        tokens = tuple(map(int, row[6].split()))
        speed = float(row[5])
        if len(tokens) != token_count or not math.isfinite(speed) or speed <= 0:
            raise ValueError("Invalid model result")
        sequences.add(tokens)
        speeds.append(speed)
    if len(sequences) != 1:
        raise ValueError("Model tokens differ between repetitions")
    return list(next(iter(sequences))), statistics.median(speeds)


def main():
    def stop(signum, frame):
        raise KeyboardInterrupt("Stopped by signal")
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--hours", type=float, default=6)
    args = parser.parse_args()
    if not 0 < args.hours <= 12:
        parser.error("--hours must be between 0 and 12")
    parent = ROOT / "results/overnight"
    parent.mkdir(parents=True, exist_ok=True)
    lock = (parent / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run = parent / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("-pilot" if args.pilot else ""))
    run.mkdir()
    deadline = time.monotonic() + args.hours * 3600
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("STUDY_", "GGML_CUDA_", "TEST_ARG_")) or key == "LLAMA_TEST_BATCH_INVARIANT_DISABLE":
            del env[key]
    env["LD_LIBRARY_PATH"] = ":".join(str(ROOT / p) for p in ("build/search/bin", "tools/cuda/lib", "tools/cuda/targets/x86_64-linux/lib"))
    env["TEST_ARG_HARDWARE_CONCURRENCY"] = "8"
    state = {"pid": os.getpid(), "status": "running", "pilot": args.pilot, "current": "", "candidates": {}, "model_trials": []}

    def save():
        atomic_json(run / "status.json", state)
        lines = ["# Overnight tile-selection experiment", "", f"Status: {state['status']}", "",
                 "| Fixed hint | Calibration | Held-out checks |", "|---|---|---|"]
        for hint, info in state["candidates"].items():
            lines.append(f"| {hint} | {info.get('calibration', 'pending')} | {info.get('heldout', 'pending')} |")
        lines += ["", "Model trial medians are in status.json. Each trial includes three measured generations after warm-up.",
                  "Speed rankings apply only to candidates that pass operator checks and token agreement across all tested microbatch sizes.",
                  "The fixed hint is input to the upstream tile selector; different hints may select the same kernel.",
                  "Finite testing establishes agreement on tested inputs, not a general correctness guarantee."]
        if state["status"] == "complete" and state["model_trials"]:
            trials = state["model_trials"]
            lines += ["", "## Model throughput", "",
                      "| Hint | Microbatch | Median tokens/s | Paired ratio to hint 1 | Token agreement |",
                      "|---|---|---|---|---|"]
            baseline = {(t["round"], t["prompt"], t["microbatch"]): t["tokens_per_second"]
                        for t in trials if t["hint"] == 1}
            for hint in sorted({t["hint"] for t in trials}):
                candidate = [t for t in trials if t["hint"] == hint]
                agrees = all(t["matches_microbatch_1"] for t in candidate)
                for batch in sorted({t["microbatch"] for t in candidate}):
                    group = [t for t in candidate if t["microbatch"] == batch]
                    speed = statistics.median(t["tokens_per_second"] for t in group)
                    ratios = [t["tokens_per_second"] / baseline[t["round"], t["prompt"], batch]
                              for t in group if (t["round"], t["prompt"], batch) in baseline]
                    ratio = f"{statistics.median(ratios):.3f}" if ratios else "unavailable"
                    lines.append(f"| {hint} | {batch} | {speed:.1f} | {ratio} | {'pass' if agrees else 'fail'} |")
            lines += ["", "Token agreement compares microbatches within each prompt and hint. Different hints may generate different valid sequences.",
                      "The workload is one small IQ4_XS model. Larger models and speculative verification require separate evaluation."]
        (run / "REPORT.md").write_text("\n".join(lines) + "\n")
        atomic_json(parent / "latest.json", {"directory": str(run), **state})

    def execute(name, command, extra, timeout):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Run deadline reached")
        state["current"] = name
        save()
        atomic_json(run / f"{name}.command.json", {"command": command, "environment_overrides": extra})
        with (run / f"{name}.out").open("w") as out, (run / f"{name}.err").open("w") as err:
            proc = subprocess.Popen(command, cwd=ROOT, env={**env, **extra}, stdout=out, stderr=err, start_new_session=True)
            try:
                rc = proc.wait(timeout=min(timeout, remaining))
            except BaseException:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise
        return rc, (run / f"{name}.out").read_text(), (run / f"{name}.err").read_text()

    hashes = {}
    for p in ("build/search/bin/test-backend-ops", "build/search/probe", "build/search/bin/libggml-cuda.so", "models/qwen-iq4-xs.gguf", "overnight/search.patch", "token-probe.cpp", "overnight/run.py"):
        hashes[p] = hashlib.file_digest((ROOT / p).open("rb"), "sha256").hexdigest()
    atomic_json(run / "manifest.json", {"hashes": hashes, "revision": (ROOT / "revision.txt").read_text().strip(),
                                      "prompts": PROMPTS, "hours": args.hours, "hints": HINTS})
    try:
        execute("gpu", ["nvidia-smi", "--query-gpu=name,driver_version,memory.free,utilization.gpu,temperature.gpu", "--format=csv"], {}, 30)
        hints = (1, 16) if args.pilot else HINTS
        for hint in hints:
            info = {}
            state["candidates"][str(hint)] = info
            valid = True
            for phase, seeds, count in (("calibration", (11,) if args.pilot else (11, 23, 37), 56),
                                        ("heldout", () if args.pilot else tuple(range(101, 109)), 40)):
                passed = total = 0
                for seed in seeds:
                    rc, output, error = execute(f"kernel-{hint}-{phase}-{seed}",
                        ["build/search/bin/test-backend-ops", "batch", "-b", "CUDA0", "-o", "MUL_MAT", "-p", "type_a=iq"],
                        {"STUDY_TILE_HINT": str(hint), "STUDY_GRID": phase, "STUDY_SEED": str(seed)}, 1200)
                    found = kernel_result(output, count)
                    if rc not in (0, 1) or ("NVIDIA GeForce RTX 5080" not in output):
                        raise RuntimeError(f"Kernel process failed: {error[-500:]}")
                    passed += found
                    total += count
                    info[phase] = f"{passed}/{total}"
                    save()
                    if found != count or rc:
                        valid = False
                        break
                if not valid:
                    break
            info["eligible"] = valid
            save()

        eligible = [int(h) for h, info in state["candidates"].items() if info["eligible"]]
        rounds = 1 if args.pilot else 6
        prompts = PROMPTS[:1] if args.pilot else PROMPTS
        batches = (1, 8) if args.pilot else (1, 8, 32, 128)
        for rnd in range(rounds):
            # Rotate and reverse order across rounds to reduce order effects.
            order = eligible[rnd % max(1, len(eligible)):] + eligible[:rnd % max(1, len(eligible))]
            if rnd % 2:
                order.reverse()
            for pi, prompt in enumerate(prompts):
                for hint in order:
                    reference = None
                    for batch in batches:
                        tokens = 32 if args.pilot else 128
                        rc, output, error = execute(f"model-{rnd}-{pi}-{hint}-{batch}",
                            ["build/search/probe", "models/qwen-iq4-xs.gguf", "1", str(batch)],
                            {"STUDY_TILE_HINT": str(hint), "STUDY_PROMPT": prompt, "STUDY_TOKENS": str(tokens)}, 120)
                        if rc or "offloaded 25/25 layers to GPU" not in error:
                            raise RuntimeError(f"Model run failed: {error[-500:]}")
                        sequence, speed = model_result(output, tokens)
                        if reference is None:
                            reference = sequence
                        state["model_trials"].append({"round": rnd, "prompt": pi, "hint": hint,
                            "microbatch": batch, "tokens_per_second": speed, "matches_microbatch_1": sequence == reference})
                        save()
        state["status"] = "complete"
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        state.update(status="time_limit", error=str(exc))
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        state["current"] = ""
        save()
        print(run, flush=True)


if __name__ == "__main__":
    main()

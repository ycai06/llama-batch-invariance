"""Collect a balanced sweep or replay a request-level selector without a GPU."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
from pathlib import Path

HINTS = (1, 16, 32, 64)
HERE = Path(__file__).resolve().parent
MODEL_HASH = (HERE.parent / "model.sha256").read_text().split()[0]
ROUNDS = 3


def prompts():
    for split, lengths, line in [
        ("fit", (4, 48, 144), "The red train reached the station on time. "),
        ("test", (12, 36, 108), "A small robot placed a box on the shelf. "),
    ]:
        for n in lengths:
            yield split, n, line * n + "Summarize the events above."


def grid():
    for r in range(ROUNDS):
        for split, n, prompt in prompts():
            for length in [16, 128]:
                for hint in HINTS:
                    yield (r, split, n, length, hint), prompt


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(root, model, out):
    probe = root / "build/search/probe"
    lib = root / "build/search/bin"
    if digest(model) != MODEL_HASH:
        raise ValueError("Expected the pinned 0.5B model")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GGML_CUDA_", "STUDY_"))
    }
    env["LD_LIBRARY_PATH"] = ":".join(
        map(
            str,
            [
                lib,
                root / "tools/cuda/lib",
                root / "tools/cuda/targets/x86_64-linux/lib",
            ],
        )
    )
    jobs = list(grid())
    random.Random(47).shuffle(jobs)
    meta = dict(
        probe=digest(probe),
        cuda=digest(lib / "libggml-cuda.so"),
        model=MODEL_HASH,
        gpu=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
    )
    with out.open("x") as stream:
        print(json.dumps(meta), file=stream)
        for key, prompt in jobs:
            _, _, _, length, hint = key
            p = subprocess.run(
                [probe, model, "1", "128"],
                text=True,
                capture_output=True,
                timeout=120,
                check=True,
                env=dict(
                    env,
                    STUDY_TILE_HINT=str(hint),
                    STUDY_TOKENS=str(length),
                    STUDY_PROMPT=prompt,
                ),
            )
            layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", p.stderr)
            if not layers or any(a != b for a, b in layers):
                raise RuntimeError("GPU offload incomplete")
            print(
                json.dumps(dict(key=key, rows=p.stdout.splitlines(), layers=layers)),
                file=stream,
                flush=True,
            )


def replay(path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    if data[0]["model"] != MODEL_HASH:
        raise ValueError("Unexpected model")
    measured, inputs, sequences = {}, {}, {}
    for item in data[1:]:
        r, split, n, length, hint = k = tuple(item["key"])
        if (
            k in measured
            or not item["layers"]
            or any(a != b for a, b in item["layers"])
        ):
            raise ValueError("Duplicate or partially offloaded trial")
        times = []
        for rep, row in enumerate(csv.reader(item["rows"]), 1):
            flag, batch, repeat, count = map(int, row[:4])
            ttft, rate = map(float, row[4:6])
            ids = tuple(map(int, row[6].split()))
            if (flag, batch, repeat, len(ids)) != (1, 128, rep, length) or count <= 0:
                raise ValueError("Wrong trial")
            if not all(math.isfinite(v) and v > 0 for v in (ttft, rate)):
                raise ValueError("Invalid timing")
            if inputs.setdefault((split, n), count) != count:
                raise ValueError("Inconsistent prompt length")
            if sequences.setdefault((split, n, length), ids) != ids:
                raise ValueError("Greedy tokens changed")
            times.append(ttft + 1000 * (length - 1) / rate)
        if len(times) != 3:
            raise ValueError("Incomplete measurement")
        measured[k] = statistics.median(times)
    if measured.keys() != dict(grid()).keys():
        raise ValueError("Incomplete matrix")

    def score(split, n, length, hint):
        return statistics.median(
            measured[r, split, n, length, hint] for r in range(ROUNDS)
        )

    fit = sorted(n for s, n in inputs if s == "fit")
    test = sorted(n for s, n in inputs if s == "test")
    print("Input | Output | Chosen hint | Chosen ms | Best observed ms")
    totals = {h: 0.0 for h in HINTS}
    chosen = 0.0
    for n in test:
        near = min(fit, key=lambda m: abs(inputs["fit", m] - inputs["test", n]))
        for length in (16, 128):
            hint = min(HINTS, key=lambda h: score("fit", near, length, h))
            costs = {h: score("test", n, length, h) for h in HINTS}
            chosen += costs[hint]
            for h in HINTS:
                totals[h] += costs[h]
            print(
                inputs["test", n],
                length,
                hint,
                round(costs[hint], 2),
                round(min(costs.values()), 2),
                sep=" | ",
            )
    print("Fixed totals (ms)", {h: round(v, 2) for h, v in totals.items()})
    print(
        f"Selected {chosen:.2f} ms, reduction vs best fixed {100 * (1 - chosen / min(totals.values())):.2f}%"
    )
    return chosen, totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--collect", type=Path, help="Root with overnight build")
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if args.collect:
        collect(
            args.collect.resolve(),
            args.model or args.collect / "models/qwen-iq4-xs.gguf",
            args.data,
        )
    replay(args.data)

"""Verify the published overnight evidence and recompute timing summaries without a GPU."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import tarfile

from run import kernel_result, model_result

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "sample/overnight/raw-results.tar.gz"
HINTS = (1, 16, 32, 64)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(archive, name):
    member = archive.getmember(name)
    require(member.isfile(), f"Not a regular file: {name}")
    with archive.extractfile(member) as stream:
        return stream.read().decode("utf-8")


def check_run(archive, label, rounds, prompts, batches):
    state = json.loads(read(archive, f"{label}/status.json"))
    require(state["status"] == "complete", f"Incomplete {label} run")
    small = label == "small"
    records = state["model_trials" if small else "trials"]
    batch_key = "microbatch" if small else "batch"
    speed_key = "tokens_per_second" if small else "speed"
    expected = set(itertools.product(range(rounds), range(prompts), HINTS, batches))
    actual = {(t["round"], t["prompt"], t["hint"], t[batch_key]) for t in records}
    require(actual == expected and len(records) == len(expected), f"Missing or duplicate {label} trials")
    sequences = {}
    metrics = {}
    for trial in records:
        rnd, prompt, hint, batch = trial["round"], trial["prompt"], trial["hint"], trial[batch_key]
        name = (f"model-{rnd}-{prompt}-{hint}-{batch}" if small else
                f"round-{rnd}-prompt-{prompt}-hint-{hint}-batch-{batch}")
        raw = read(archive, f"{label}/{name}.out")
        tokens, speed = model_result(raw, 128)
        rows = list(csv.reader(raw.splitlines()))
        require(all(int(r[0]) == 1 and int(r[1]) == batch for r in rows), f"Wrong configuration: {name}")
        require(speed == trial[speed_key], f"Recorded speed differs from raw data: {name}")
        sequences.setdefault(prompt, set()).add(tuple(tokens))
        metrics[rnd, prompt, hint, batch] = {
            "speed": speed,
            "ttft": statistics.median(float(r[4]) / 1000 for r in rows),
            "total": statistics.median(float(r[4]) / 1000 + 127 / float(r[5]) for r in rows),
        }
    require(all(len(v) == 1 for v in sequences.values()), f"Token disagreement in {label} run")
    print(f"{label}: {len(records)} trials, {3 * len(records)} measured generations; tokens agree")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    if args.archive.resolve() == DEFAULT.resolve():
        expected = (DEFAULT.parent / "SHA256SUMS").read_text().split()[0]
        with DEFAULT.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "Archive checksum mismatch")
    with tarfile.open(args.archive, "r:gz") as archive:
        checked = 0
        for hint in HINTS:
            for phase, seeds, count in (("calibration", (11, 23, 37), 56), ("heldout", range(101, 109), 40)):
                for seed in seeds:
                    name = f"small/kernel-{hint}-{phase}-{seed}.out"
                    require(kernel_result(read(archive, name), count) == count, f"Operator failure: {name}")
                    checked += count
        print(f"Operator checks: {checked}/{checked} passed")
        small = check_run(archive, "small", 6, 6, (1, 8, 32, 128))
        large = check_run(archive, "large", 3, 2, (8, 128))

    print("\nMedian generation throughput (tokens/s)")
    print("Hint     Small     27B    27B paired change")
    for hint in HINTS:
        s = statistics.median(v["speed"] for k, v in small.items() if k[2] == hint)
        g = [(k, v) for k, v in large.items() if k[2] == hint]
        speed = statistics.median(v["speed"] for _, v in g)
        change = 100 * (statistics.median(v["speed"] / large[k[0], k[1], 1, k[3]]["speed"] for k, v in g) - 1)
        print(f"{hint:4} {s:9.2f} {speed:7.2f} {change:18.2f}%")

    print("\n27B, 2,393-token prompt, microbatch 128, 128 output tokens")
    print("Hint   First token (s)   Total (s)   Paired total-time reduction")
    for hint in HINTS:
        g = [large[r, 1, hint, 128] for r in range(3)]
        ttft = statistics.median(v["ttft"] for v in g)
        total = statistics.median(v["total"] for v in g)
        reduction = 100 * (1 - statistics.median(g[r]["total"] / large[r, 1, 1, 128]["total"] for r in range(3)))
        print(f"{hint:4} {ttft:17.3f} {total:11.3f} {reduction:29.2f}%")
    print("\nTotal time excludes model loading and context creation. Agreement covers only tested inputs.")


if __name__ == "__main__":
    main()

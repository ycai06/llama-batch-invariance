"""Run balanced, paired GPU trials of the single-column MMQ diagnostic."""
import argparse
import csv
import io
import itertools
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parent
MODES = ("default", "invariant", "bypass")
FIELDS = ("round", "mode", "invariant", "ubatch", "rep", "prompt_tokens",
          "ttft_ms", "decode_tps", "token_ids")


def run(out):
    dest = out.with_suffix(".partial")
    env = os.environ.copy()
    env.pop("STUDY_SKIP_SINGLE_COL_MMQ", None)
    lib_paths = ["build/diagnostic/bin", "tools/cuda/lib", "tools/cuda/targets/x86_64-linux/lib"]
    env["LD_LIBRARY_PATH"] = ":".join(str(ROOT / path) for path in lib_paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for index, order in enumerate(itertools.permutations(MODES), 1):
            for batch in ((1, 8) if index % 2 else (8, 1)):
                for mode in order:
                    settings = env.copy()
                    if mode == "bypass":
                        settings["STUDY_SKIP_SINGLE_COL_MMQ"] = "1"
                    args = ["build/diagnostic/probe", "models/qwen-iq4-xs.gguf",
                            str(int(mode != "default")), str(batch)]
                    p = subprocess.run(args, cwd=ROOT, env=settings, capture_output=True, text=True)
                    if p.returncode or "offloaded 25/25 layers to GPU" not in p.stderr:
                        raise RuntimeError(f"GPU trial failed: {p.stderr[-1500:]}")
                    for record in csv.reader(io.StringIO(p.stdout)):
                        writer.writerow([index, mode, *[v.strip() for v in record]])
                    stream.flush()
    summarize(dest)
    dest.replace(out)


def summarize(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    groups = {}
    seqs = {}
    for row in data:
        mode, batch = row["mode"], int(row["ubatch"])
        key = int(row["round"]), mode, batch
        rep = int(row["rep"])
        tokens = tuple(map(int, row["token_ids"].split()))
        if (len(tokens) != 32 or int(row["invariant"]) != int(mode != "default")
                or rep in groups.setdefault(key, {})):
            raise ValueError(f"Invalid trial for {key}")
        groups[key][rep] = float(row["decode_tps"])
        seqs.setdefault((mode, batch), set()).add(tokens)
    expected = set(itertools.product(range(1, 7), MODES, [1, 8]))
    if groups.keys() != expected or any(g.keys() != {1, 2, 3} for g in groups.values()):
        raise ValueError("Incomplete trial matrix")
    med = {key: statistics.median(g.values()) for key, g in groups.items()}
    for batch in (1, 8):
        for mode in MODES:
            values = [med[i, mode, batch] for i in range(1, 7)]
            print(f"microbatch {batch}, {mode}: {statistics.median(values):.1f} tokens/s")
        ratios = [med[i, "bypass", batch] / med[i, "invariant", batch] for i in range(1, 7)]
        print(f"paired bypass/invariant: median {statistics.median(ratios):.3f}x, range {min(ratios):.3f}–{max(ratios):.3f}x")
    for mode in MODES:
        one, eight = seqs[mode, 1], seqs[mode, 8]
        if len(one) != 1 or len(eight) != 1:
            print(f"{mode}: within-configuration token variation")
            continue
        first = next((i for i, (a, b) in enumerate(zip(next(iter(one)), next(iter(eight))), 1) if a != b), None)
        print(f"{mode}: first difference at token {first}" if first else f"{mode}: all 32 tokens agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="read an existing trial CSV without running the GPU")
    args = parser.parse_args()
    if args.report:
        summarize(args.report)
    else:
        run(ROOT / "results/dispatch.csv")

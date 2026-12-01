"""Summarize a complete GPU trial. Usage: python3 report.py [results-directory]."""
import csv
import re
import sys
from pathlib import Path
from statistics import median

def summarize(directory):
    for mode in ("off", "on"):
        log = (directory / f"kernel-{mode}.log").read_text()
        log = re.sub(r"\x1b\[[0-9;]*m", "", log)
        cases = re.findall(r"MUL_MAT\((type_a=iq[^)]+)\): (OK|FAIL)", log)
        expected = {f"type_a={q},m={m},k={k},n={n}"
                    for q, m, k in (("iq3_s",17408,5120), ("iq4_xs",10240,5120), ("iq4_xs",5120,17408))
                    for n in (1,2,3,4,5,8)}
        if len(cases) != 18 or {name for name, _ in cases} != expected or "Backend 1/2: CUDA0" not in log:
            raise ValueError(f"Incomplete CUDA case matrix for {mode}")
        print(f"Flag {mode}: {sum(status == 'OK' for _, status in cases)}/18 identical")

    with (directory / "model.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 12:
        raise ValueError("Expected 12 measured model runs")
    for flag in ("0", "1"):
        outputs = {}
        for batch in ("1", "8"):
            runs = [r for r in rows if (r["invariant"], r["ubatch"]) == (flag, batch)]
            if sorted(r["rep"] for r in runs) != ["1", "2", "3"]:
                raise ValueError("Missing or duplicate repetitions")
            sequences = {tuple(map(int, r["token_ids"].split())) for r in runs}
            if any(len(sequence) != 32 for sequence in sequences):
                raise ValueError("Incomplete token sequence")
            outputs[batch] = sequences
            ttft = median(float(r["ttft_ms"]) for r in runs)
            speed = median(float(r["decode_tps"]) for r in runs)
            print(f"Flag {flag}, microbatch {batch}: {ttft:.3f} ms to first token, {speed:.1f} tokens/s")
        if any(len(s) != 1 for s in outputs.values()):
            print("Token IDs varied between repetitions.")
        else:
            a, b = (next(iter(outputs[n])) for n in ("1", "8"))
            first = next((i for i, pair in enumerate(zip(a, b), 1) if pair[0] != pair[1]), None)
            print(f"First differing generated token: {first}" if first else "All 32 generated token IDs match.")

if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("sample"))

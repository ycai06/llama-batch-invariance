"""Run the local 27B follow-up when the existing GPU search releases its lock."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time

from run import atomic_json, model_result

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    original = json.loads((args.source / "manifest.json").read_text())
    start = datetime.datetime.strptime(args.source.name, "%Y%m%dT%H%M%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
    deadline = start + original["hours"] * 3600
    parent = ROOT / "results/overnight"
    out = parent / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-27b")
    out.mkdir()
    info = json.loads((ROOT / "overnight/large-model.json").read_text())
    model = ROOT / info["path"]
    state = {"pid": os.getpid(), "status": "waiting_for_gpu" if model.exists() else "waiting_for_model", "model": info, "trials": [], "peak_gpu_mib": 0}
    prompts = [
        "Explain why changing the order of floating point additions can change the result. Give an example.",
        "Summarize the following engineering notes and name three limitations. " +
        "The team tested a matrix multiplication kernel on one consumer GPU. Larger tiles increased resource use. Results varied with sequence length. Numerical agreement was evaluated on separate input matrices. " * 70,
    ]
    child = None
    def stop(signum, frame):
        raise KeyboardInterrupt("Stop requested")
    signal.signal(signal.SIGTERM, stop)

    def save():
        atomic_json(out / "status.json", state)
        atomic_json(parent / "large-latest.json", {"directory": str(out), **state})
        lines = ["# Larger-model follow-up", "", f"Status: {state['status']}",
                 f"Highest sampled total GPU memory use: {state['peak_gpu_mib']} MiB.",
                 "", "| Hint | Prompt | Microbatch | Median tokens/s | Matches microbatch 8 |",
                 "|---|---|---|---|---|"]
        for t in state["trials"]:
            lines.append(f"| {t['hint']} | {t['prompt']} | {t['batch']} | {t['speed']:.2f} | {t['matches']} |")
        lines += ["", "Each row has three measured generations after warm-up. Timing excludes model loading.",
                  "Sampled memory includes desktop use. Compare candidates within this 27B study; the small-model rates are a different workload."]
        (out / "REPORT.md").write_text("\n".join(lines) + "\n")

    def check_time():
        if time.time() >= deadline:
            raise TimeoutError("Original overnight deadline reached")

    lock = (parent / "runner.lock").open("a")
    try:
        save()
        while True:
            check_time()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if model.exists():
                    break
                fcntl.flock(lock, fcntl.LOCK_UN)
            except BlockingIOError:
                pass
            time.sleep(10)
        source = json.loads((args.source / "status.json").read_text())
        if source["status"] != "complete":
            raise RuntimeError("Original search did not complete; candidate eligibility is incomplete")
        hints = [int(h) for h, v in source["candidates"].items() if v.get("eligible")]
        hints = [h for h in hints if all(t["matches_microbatch_1"] for t in source["model_trials"] if t["hint"] == h)]
        if 1 not in hints:
            raise RuntimeError("Baseline consistency failed; inspect original results")
        if model.stat().st_size != info["size"] or hashlib.file_digest(model.open("rb"), "sha256").hexdigest() != info["sha256"]:
            raise RuntimeError("Model checksum mismatch")
        atomic_json(out / "manifest.json", {"source": str(args.source), "model": info, "hints": hints,
                                         "prompts": prompts, "deadline_utc": deadline,
                                         "probe_sha256": hashlib.file_digest((ROOT / "build/search/probe").open("rb"),"sha256").hexdigest()})
        env = {k:v for k,v in os.environ.items() if not k.startswith(("STUDY_", "GGML_CUDA_", "TEST_ARG_"))}
        env["LD_LIBRARY_PATH"] = ":".join(str(ROOT / p) for p in ("build/search/bin", "tools/cuda/lib", "tools/cuda/targets/x86_64-linux/lib"))
        state["status"] = "running"
        save()
        for rnd in range(3):
            order = hints[rnd % len(hints):] + hints[:rnd % len(hints)]
            for pi, prompt in enumerate(prompts):
                for hint in order:
                    reference = None
                    for batch in (8, 128):
                        check_time()
                        name = f"round-{rnd}-prompt-{pi}-hint-{hint}-batch-{batch}"
                        state["current"] = name
                        save()
                        extra = {"STUDY_TILE_HINT": str(hint), "STUDY_PROMPT": prompt, "STUDY_TOKENS": "128"}
                        command = ["build/search/probe", str(model), "1", str(batch)]
                        atomic_json(out / f"{name}.command.json", {"command": command, "environment_overrides": extra})
                        with (out / f"{name}.out").open("w") as stdout, (out / f"{name}.err").open("w") as stderr:
                            child = subprocess.Popen(command, cwd=ROOT, env={**env, **extra},
                                                     stdout=stdout, stderr=stderr, start_new_session=True)
                            trial_deadline = min(deadline, time.time() + 1200)
                            while child.poll() is None:
                                if time.time() >= trial_deadline:
                                    raise TimeoutError("Trial or original overnight deadline reached")
                                usage = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                       capture_output=True, text=True, timeout=10)
                                if usage.returncode == 0:
                                    state["peak_gpu_mib"] = max(state["peak_gpu_mib"], int(usage.stdout.strip().splitlines()[0]))
                                time.sleep(2)
                        if child.returncode:
                            raise RuntimeError(f"Trial {name} failed; see its error log")
                        child = None
                        log = (out / f"{name}.err").read_text()
                        counts = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
                        if not counts or any(a != b for a,b in counts):
                            raise RuntimeError("Full GPU offload was not confirmed")
                        tokens, speed = model_result((out / f"{name}.out").read_text(), 128)
                        if reference is None:
                            reference = tokens
                        state["trials"].append(dict(round=rnd,prompt=pi,hint=hint,batch=batch,speed=speed,matches=tokens==reference))
                        save()
        state["status"] = "complete"
    except (TimeoutError, KeyboardInterrupt) as exc:
        state.update(status="stopped", error=str(exc))
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        save()


if __name__ == "__main__":
    main()

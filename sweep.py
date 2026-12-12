#!/usr/bin/env python3
"""Run one full local count with a resumable checkpoint (macOS or Linux)."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
PROGRESS = re.compile(r"^interiors=(\d+) subtotal=(\d+) final=([01]) elapsed_s=")
# Bump this if the ordering or the orbit weights of interiors change.
ORDER = "spiral-v1"


def sweep(path, n, threads):
    state = dict(order=ORDER, n=n, next=0, count=0, seconds=0.0, complete=False)
    if path.exists():
        state = json.loads(path.read_text())
        if state["n"] != n or state["order"] != ORDER:
            raise SystemExit("The checkpoint belongs to a different search.")
        if state["complete"]:
            print(state["count"])
            return
    offset, prior = state["next"], state["count"]
    print(f"Starting at interior {offset:,} with {prior:,} folds counted.", file=sys.stderr)
    cmd = [str(ROOT / "build" / "fold"), str(n), str(threads), "--start", str(offset)]
    start = monotonic()
    elapsed = state["seconds"]

    def save(complete=False):
        state.update(complete=complete, seconds=elapsed + monotonic() - start)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w") as f:
            json.dump(state, f)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)

    with subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            for line in p.stderr:
                match = PROGRESS.match(line)
                if not match:
                    print(line, end="", file=sys.stderr)
                    continue
                done, subtotal, final = map(int, match.groups())
                state.update(next=offset+done, count=prior+subtotal)
                # Commit the final block only after checking the exit status.
                if not final:
                    save()
                print(f'{state["next"]:,} interiors, {state["count"]:,} folds', file=sys.stderr)
            if p.wait():
                raise SystemExit("Counter stopped before completion. Rerun to resume.")
            if prior + int(p.stdout.read()) != state["count"]:
                raise SystemExit("Counter output differs from its progress report.")
            save(complete=True)
        except BaseException:
            if p.poll() is None:
                p.terminate()
            raise
    print(state["count"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=range(5, 10))
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    path = args.checkpoint or ROOT / "build" / f"{args.n}x{args.n}.json"
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sweep(path, args.n, args.threads)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped. Rerun the same command to resume.")

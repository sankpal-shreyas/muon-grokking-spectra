"""Run a named sweep from grokmuon/sweeps.py.

Each job (one ensemble) runs as a separate ``python -m grokmuon.train`` process; up
to ``--workers`` jobs share the GPU at once.  Jobs whose member logs already exist
are skipped, so an interrupted sweep can simply be restarted.

    python scripts/run_sweep.py tune --workers 2
    python scripts/run_sweep.py main wd_frac tasks --workers 2
    python scripts/run_sweep.py main --dry-run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from grokmuon.sweeps import SWEEPS, sweep  # noqa: E402


def to_cli(job: dict) -> list[str]:
    args = []
    for k, v in job.items():
        if isinstance(v, list):
            v = ",".join(f"{x:g}" if isinstance(x, float) else str(x) for x in v)
        args += ["--" + k.replace("_", "-"), str(v)]
    return args


def run_job(i: int, n: int, job: dict, log_dir: str) -> tuple[int, float]:
    cmd = [sys.executable, "-W", "ignore", "-m", "grokmuon.train", *to_cli(job)]
    tag = "_".join(str(job.get(k, "")) for k in ("op", "train_frac", "opt", "mode", "alpha"))
    log = os.path.join(log_dir, f"job{i:03d}_{tag}.log")
    t0 = time.time()
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    print(f"[{i + 1}/{n}] rc={rc} {dt:6.0f}s  {tag}", flush=True)
    return rc, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweeps", nargs="+", choices=SWEEPS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for name in args.sweeps:
        jobs = sweep(name)
        log_dir = os.path.join(ROOT, "results", name, "logs")
        os.makedirs(log_dir, exist_ok=True)
        print(f"== sweep {name}: {len(jobs)} jobs", flush=True)
        if args.dry_run:
            for j in jobs:
                print("  python -m grokmuon.train " + " ".join(to_cli(j)))
            continue
        t0 = time.time()
        with ThreadPoolExecutor(args.workers) as pool:
            codes = list(pool.map(lambda ij: run_job(ij[0], len(jobs), ij[1], log_dir), enumerate(jobs)))
        failed = sum(rc != 0 for rc, _ in codes)
        print(f"== sweep {name} done in {time.time() - t0:.0f}s, {failed} failed", flush=True)


if __name__ == "__main__":
    main()

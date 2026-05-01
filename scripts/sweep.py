"""Simple GPU-queue orchestrator for SSL sweeps on a multi-GPU server.

Usage:
    python scripts/sweep.py \
        --methods fixmatch,flexmatch,freematch,uda \
        --splits n200_r0.250_dermnet \
        --gpus 4,5,6,7 \
        --total_iters 5000

Each (method, split) becomes one job. Jobs run on whichever GPU is free
(memory.used < 1GB). Logs go to runs/ssl_<method>_<split>_s<seed>.log.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ANACONDA = os.environ.get("CONDA_SH", str(Path.home() / "anaconda3/etc/profile.d/conda.sh"))
ENV      = "unissl"
MEM_FREE_THRESHOLD_MIB = 1024  # gpu counts as free below this


def gpu_used_mib(idx: int) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--id", str(idx), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True).strip()
    return int(out.splitlines()[0])


def free_gpus(candidates):
    return [g for g in candidates if gpu_used_mib(g) < MEM_FREE_THRESHOLD_MIB]


def job_alive(p: subprocess.Popen) -> bool:
    return p.poll() is None


def run_job(method: str, split: str, gpu: int, seed: int, total_iters: int) -> subprocess.Popen:
    out_dir = REPO_ROOT / "runs" / f"ssl_{method}_{split}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = REPO_ROOT / "runs" / f"ssl_{method}_{split}.log"
    cmd = (
        f"source {ANACONDA} && conda activate {ENV} && "
        f"cd {REPO_ROOT} && "
        f"CUDA_VISIBLE_DEVICES={gpu} python src/run_ssl.py "
        f"--split {split} --method {method} "
        f"--out_dir {out_dir} --total_iters {total_iters} "
        f"--warmup_iters 500 --val_every 500 --bs_labeled 16 --mu 4 --num_workers 6 "
        f"--seed {seed}"
    )
    print(f"[sweep] LAUNCH gpu{gpu}  {method}  {split}  s{seed}")
    return subprocess.Popen(["bash", "-lc", cmd],
                            stdout=open(log_path, "w"),
                            stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True, help="comma-separated")
    ap.add_argument("--splits",  required=True, help="comma-separated split names")
    ap.add_argument("--gpus",    required=True, help="comma-separated GPU ids to use")
    ap.add_argument("--seeds",   default="42",
                    help="comma-separated list, e.g. '42,1,2'")
    ap.add_argument("--total_iters", type=int, default=5000)
    ap.add_argument("--poll_sec",    type=int, default=15)
    ap.add_argument("--skip_existing", action="store_true",
                    help="skip jobs whose runs/.../test.json already exists")
    args = ap.parse_args()

    methods = args.methods.split(",")
    splits  = args.splits.split(",")
    seeds   = [int(s) for s in args.seeds.split(",")]
    gpus    = [int(g) for g in args.gpus.split(",")]
    jobs    = [(m, s, sd) for m in methods for s in splits for sd in seeds]
    if args.skip_existing:
        jobs = [(m, s, sd) for (m, s, sd) in jobs
                if not (REPO_ROOT / "runs" / f"ssl_{m}_{s}_s{sd}" / "test.json").exists()]
        print(f"[sweep] {len(jobs)} jobs after skip_existing")

    todo = list(jobs)
    running: dict[int, subprocess.Popen] = {}  # gpu -> proc

    while todo or running:
        # reap finished
        for g, p in list(running.items()):
            if not job_alive(p):
                print(f"[sweep] gpu{g} finished (rc={p.returncode})")
                running.pop(g)

        # launch on every free gpu
        for g in free_gpus([x for x in gpus if x not in running]):
            if not todo:
                break
            m, s, sd = todo.pop(0)
            running[g] = run_job(m, s, g, sd, args.total_iters)
            time.sleep(3)  # give CUDA init room before polling next GPU

        time.sleep(args.poll_sec)

    print("[sweep] ALL DONE")


if __name__ == "__main__":
    main()

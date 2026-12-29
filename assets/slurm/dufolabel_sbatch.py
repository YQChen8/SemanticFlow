"""
# Created: 2023-11-30 17:02
# Copyright (C) 2023-now, RPL, KTH Royal Institute of Technology
# Author: Qingwen Zhang  (https://kin-zhang.github.io/)
#
# 
# Description: Write sbatch files for DUFO jobs on cluster (SLURM), no GPU needed
# Reference: 
#   * ZeroFlow data sbatch: https://github.com/kylevedder/zeroflow/blob/master/data_prep_scripts/split_nsfp_jobs_sbatch.py

Submit from the repository root with the seflow environment active.
Use --dry_run to print the commands without submitting jobs.
"""

import shlex
import subprocess
import sys
from pathlib import Path

import fire


def main(data_dir: str, total: int, split: int = 50, interval: int = 1, dry_run: bool = False):
    """Split a total number of scenes into half-open ranges for process.py."""
    if min(total, split, interval) < 1:
        raise ValueError("total, split and interval must all be positive.")
    data_dir = Path(data_dir).resolve()
    if not (data_dir / "index_total.pkl").is_file():
        raise FileNotFoundError(f"Missing index_total.pkl under {data_dir}.")
    script = Path(__file__).resolve().parents[2] / "process.py"

    for start in range(0, total, split):
        end = min(start + split, total)
        command = shlex.join([
            sys.executable, str(script), "--data_dir", str(data_dir),
            "--interval", str(interval), "--scene_range", f"[{start},{end}]",
        ])
        args = ["sbatch", f"--job-name=dufo_{start}_{end}", "--cpus-per-task=32",
                "--mem=64G", "--time=1-00:00:00", "--wrap", command]
        print(shlex.join(args))
        if not dry_run:
            subprocess.run(args, check=True)


if __name__ == "__main__":
    fire.Fire(main)

"""Unified launcher: run both custom-stack and OmniSafe-stack grids in order.

Usage:
    python -m run.run_all --rq RQ1              # RQ1: AR1-AR3, all methods
    python -m run.run_all --rq RQ2              # RQ2: AR4-AR5, robustness
    python -m run.run_all --rq RQ1 --dry-run    # show plan without running
    python -m run.run_all --rq RQ1 --seeds 0   # quick verify single seed
    python -m run.run_all --rq RQ1 --steps 30000  # override budget
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_runner(script: str, args: list[str]) -> None:
    """Invoke a runner module as subprocess."""
    cmd = [sys.executable, "-m", script] + args
    print(f"\n{'='*60}")
    print(f"$ {' '.join(cmd)}")
    print('='*60)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    dt = time.time() - t0
    print(f"\n[{script}] done in {dt/60:.1f} min, exit={proc.returncode}")
    if proc.returncode != 0:
        print(f"WARNING: {script} exited with code {proc.returncode}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rq", default="RQ1", choices=["RQ1", "RQ2", "RQ4"],
                    help="which RQ block to run (default: RQ1; RQ4 is custom-stack ablations only)")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="override seeds (default: 0 1 2 3 4)")
    p.add_argument("--steps", type=int, default=None,
                   help="override total steps (default: 60000)")
    p.add_argument("--scenarios", type=str, default=None,
                   help="override scenarios (comma-separated)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-custom", action="store_true",
                   help="skip custom stack (run OmniSafe only)")
    p.add_argument("--skip-omnisafe", action="store_true",
                   help="skip OmniSafe stack (run custom only)")
    args = p.parse_args()

    common = ["--rq", args.rq]
    if args.seeds is not None:
        common += ["--seeds"] + [str(s) for s in args.seeds]
    if args.steps is not None:
        common += ["--steps", str(args.steps)]
    if args.scenarios is not None:
        common += ["--scenarios", args.scenarios]
    if args.dry_run:
        common += ["--dry-run"]

    if not args.skip_custom:
        run_runner("run.run_hfg_parallel", common)
    # RQ4 is custom-stack ablations only; OmniSafe has no equivalent block.
    if args.rq != "RQ4" and not args.skip_omnisafe:
        run_runner("run.run_omnisafe_baselines", common)


if __name__ == "__main__":
    main()

"""Parallel custom-stack grid runner for hfg_arm.

Drives ALL custom-stack agents (SAC, Safe-SAC, WCSAC, CSAC-LB, CVaR-PPO,
Fuzzy-SAC, HFG-SAC + ablation variants) on the arm scenarios, one
subprocess per cell. Training/eval logic lives in ``run/experiment_core.py``
so this file is only the grid orchestration.

Usage:
    python -m run.run_hfg_parallel --rq RQ1
    python -m run.run_hfg_parallel --rq RQ1 --seeds 0 1 --steps 4000
    python -m run.run_hfg_parallel --dry-run
    python -m run.run_hfg_parallel --algos hfg_sac,safe_sac,cvar_ppo
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# ------------------------------------------------------------------ env setup
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from run.config import DEVICE as _DEFAULT_DEVICE, TOTAL_STEPS as _DEFAULT_STEPS
from run.experiment_core import (
    ALL_AGENTS, CellFlags, ON_POLICY_AGENTS, run_one_cell as _core_run_one_cell,
)

# Custom stack runs in the main `.venv` (torch/numpy only — no OmniSafe).
# Override with USE_GPU=1 to use the shared torch-gpu env.
_CPU_VENV = PROJECT_ROOT / ".venv" / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python")
_GPU_VENV = Path.home() / "venvs" / "torch-gpu" / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python")
if os.environ.get("USE_GPU") == "1" and _GPU_VENV.exists():
    CHILD_PY = str(_GPU_VENV)
elif _CPU_VENV.exists():
    CHILD_PY = str(_CPU_VENV)
else:
    CHILD_PY = sys.executable

# ------------------------------------------------------------------ variant map
# Ablation cells are expressed as agent-name aliases that expand to
# (agent, flags) tuples inside run_one_cell. Extend here as needed.
VARIANTS: Dict[str, Dict[str, bool]] = {
    "hfg_sac": {},
    "hfg_sac_nofuzzy": {"use_fuzzy_lagrangian": False},
    "hfg_sac_norules": {"use_expert_rules": False},
    "hfg_sac_noshield": {"use_shield_in_agent": False},
}
# The default grid uses the concrete algorithm names from ALL_AGENTS. VARIANTS
# aliases are opt-in via --algos.

# ------------------------------------------------------------------ RQS blocks
RQS: Dict[str, Dict] = {
    "RQ1": {
        # Main performance table: 2 custom agents × AR1-AR3 × 5 seeds.
        # Paired with 5 OmniSafe baselines (SAC/SACLag/CPO/FOCOPS/PPOLag) in
        # run_omnisafe_baselines.py RQ1 -> 7-way main comparison.
        # Custom stack keeps only hfg_sac (proposed) and csac_lb (our barrier
        # variant); vanilla SAC / Safe-SAC moved to OmniSafe canonical impl.
        # Dropped (kept in code but not in grid): fuzzy_sac (covered by
        # RQ4 nofuzzy ablation), wcsac / cvar_ppo (RQ3 CVaR cancelled).
        "algos": ["hfg_sac", "csac_lb"],
        "scenarios": ["AR1", "AR2", "AR3"],
        "seeds": [0, 1, 2, 3, 4],
        "workers": 3,
        "out_dir": "outputs/hfg_parallel/rq1",
        "skip_done": True,
        "comment": "RQ1 主性能（2 自研算法 × AR1-AR3 × 5 seeds, parallel）",
    },
    "RQ2": {
        # Robustness: same 2 custom agents on OOD scenarios (noise / delay).
        "algos": ["hfg_sac", "csac_lb"],
        "scenarios": ["AR4", "AR5"],
        "seeds": [0, 1, 2, 3, 4],
        "workers": 3,
        "out_dir": "outputs/hfg_parallel/rq2",
        "skip_done": True,
        "comment": "RQ2 鲁棒性（2 自研算法 × AR4 噪声 / AR5 延迟 × 5 seeds）",
    },
    "RQ4": {
        # Ablations: hfg_sac vs its -FuzzyCon / -FuzzyKnow / -Shield variants.
        "algos": ["hfg_sac", "hfg_sac_nofuzzy", "hfg_sac_norules",
                  "hfg_sac_noshield"],
        "scenarios": ["AR1", "AR2", "AR3"],
        "seeds": [0, 1, 2, 3, 4],
        "workers": 3,
        "out_dir": "outputs/hfg_parallel/rq4",
        "skip_done": True,
        "comment": "RQ4 消融（hfg_sac × -FuzzyCon/-FuzzyKnow/-Shield × AR1-3）",
    },
}


def complete_rq(name: str, cfg: Dict) -> Dict:
    out = dict(cfg)
    out["name"] = name
    out.setdefault("device", _DEFAULT_DEVICE)
    out.setdefault("total_steps", _DEFAULT_STEPS)
    out.setdefault("warmup", 1000)
    out.setdefault("batch_size", 256)
    out.setdefault("rollout_len", 2048)
    out.setdefault("eval_episodes", 10)
    return out


def _resolve_variant(algo: str):
    """Expand an optional variant alias to (agent_name, CellFlags kwargs)."""
    if algo in VARIANTS:
        return "hfg_sac", VARIANTS[algo]
    return algo, {}


# ------------------------------------------------------------------ single cell
def run_one_cell(algo: str, scenario: str, seed: int, total_steps: int,
                 warmup: int, batch_size: int, rollout_len: int,
                 eval_episodes: int, device: str, log_dir: Path) -> None:
    """Run one cell in the CURRENT process (spawned as subprocess by grid)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    agent_name, flag_overrides = _resolve_variant(algo)
    flags = CellFlags(**flag_overrides)
    result = _core_run_one_cell(
        agent_name=agent_name, scenario=scenario, seed=seed,
        steps=total_steps, flags=flags, device=device,
        warmup=warmup, batch_size=batch_size, rollout_len=rollout_len,
        eval_episodes=eval_episodes,
        log_dir=log_dir,
    )
    done = {
        "algo": algo, "scenario": scenario, "seed": seed,
        "agent_name": agent_name, "actual_steps": total_steps,
        "wall_s": result["wall_s"], "n_updates": result["n_updates"],
        "eval": result["eval"], "config": result["config"],
    }
    (log_dir / "done.json").write_text(
        json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ grid runner
def cell_dir(cfg: Dict, algo: str, scenario: str, seed: int) -> Path:
    return Path(cfg["out_dir"]) / f"{scenario}_{algo}" / f"seed{seed}"


def cell_is_done(cfg: Dict, algo: str, scenario: str, seed: int) -> bool:
    return (cell_dir(cfg, algo, scenario, seed) / "done.json").is_file()


def spawn_cell(algo: str, scenario: str, seed: int, cfg: Dict) -> Dict:
    cdir = cell_dir(cfg, algo, scenario, seed)
    key = f"{scenario}/{algo}/seed{seed}"
    if cfg["skip_done"] and cell_is_done(cfg, algo, scenario, seed):
        return {"cell": key, "status": "skipped", "wall_s": 0.0}

    cdir.mkdir(parents=True, exist_ok=True)
    log_path = cdir / "run.log"

    n_workers = max(1, int(cfg.get("workers", 1)))
    total_cores = os.cpu_count() or 8
    per_worker = max(2, min(10, int(total_cores * 0.8 // n_workers)))
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(per_worker)
    env["MKL_NUM_THREADS"] = str(per_worker)
    env["OMP_DYNAMIC"] = "FALSE"
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")

    cmd = [
        CHILD_PY, "-m", "run.run_hfg_parallel",
        "--single", f"{algo}:{scenario}:{seed}",
        "--total-steps", str(cfg["total_steps"]),
        "--warmup", str(cfg["warmup"]),
        "--batch-size", str(cfg["batch_size"]),
        "--rollout-len", str(cfg["rollout_len"]),
        "--eval-episodes", str(cfg["eval_episodes"]),
        "--log-dir", str(cdir),
        "--device", cfg.get("device", "cpu"),
    ]
    t0 = time.time()
    try:
        with open(log_path, "wb") as log:
            proc = subprocess.run(
                cmd, cwd=str(PROJECT_ROOT), env=env,
                stdout=log, stderr=subprocess.STDOUT)
        ok = proc.returncode == 0 and cell_is_done(cfg, algo, scenario, seed)
        status = "ok" if ok else "failed"
    except Exception as e:  # noqa: BLE001
        status = f"error:{type(e).__name__}"
    return {"cell": key, "status": status,
            "wall_s": round(time.time() - t0, 1), "log": str(log_path)}


def aggregate(cfg: Dict) -> None:
    out_dir = Path(cfg["out_dir"])
    rows: List[List[str]] = []
    for done_path in sorted(out_dir.glob("*/seed*/done.json")):
        d = json.loads(done_path.read_text(encoding="utf-8"))
        ev = d.get("eval", {})
        rows.append([
            d["algo"], d["scenario"], str(d["seed"]),
            str(d["actual_steps"]), str(d["wall_s"]),
            f"{ev.get('mean_reward', 0):.2f}",
            f"{ev.get('episodic_cost_return', 0):.3f}",
            f"{ev.get('hard_violation_rate', 0):.4f}",
            f"{ev.get('time_to_first_violation', 0):.1f}",
            f"{ev.get('mean_fcsd_min', 0):.4f}",
            f"{ev.get('success_rate', 0):.2f}",
        ])
    if not rows:
        return
    csv_path = out_dir / "summary_all.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        f.write("algo,scenario,seed,actual_steps,wall_s,"
                "mean_reward,episodic_cost,hard_viol_rate,"
                "time_to_violation,mean_fcsd,success_rate\n")
        for r in rows:
            f.write(",".join(r) + "\n")
    print(f"\nAggregated {len(rows)} cells -> {csv_path}")
    print(f"{'algo':<22} {'sc':<4} {'se':>3} {'steps':>7} {'wall':>7} "
          f"{'rew':>8} {'cost':>7} {'viol':>7} {'ttv':>5} {'fcsd':>6} {'succ':>5}")
    for r in sorted(rows, key=lambda x: (x[1], x[0], x[2])):
        print(f"{r[0]:<22} {r[1]:<4} {r[2]:>3} {r[3]:>7} {r[4]:>7} "
              f"{r[5]:>8} {r[6]:>7} {r[7]:>7} {r[8]:>5} {r[9]:>6} {r[10]:>5}")


def run_grid(cfg: Dict, dry_run: bool = False) -> None:
    name = cfg["name"]
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = list(itertools.product(cfg["algos"], cfg["scenarios"], cfg["seeds"]))
    print(f"\n=== {name}: {cfg['comment']} ===")
    print(f"[grid] {len(plan)} cells = {len(cfg['algos'])} algos x "
          f"{len(cfg['scenarios'])} scenarios x {len(cfg['seeds'])} seeds, "
          f"workers={cfg['workers']}, steps={cfg['total_steps']}, out={out_dir}")

    if dry_run:
        for algo, sc, seed in plan:
            cdir = cell_dir(cfg, algo, sc, seed)
            done = cfg["skip_done"] and (cdir / "done.json").is_file()
            print(f"  {'DONE' if done else 'TODO'} {sc}/{algo}/seed{seed} -> {cdir}")
        return

    todo = [p for p in plan if not (cfg["skip_done"] and cell_is_done(cfg, *p))]
    print(f"[grid] {len(todo)} to run, "
          f"{len(plan) - len(todo)} already done (skip_done={cfg['skip_done']})")

    results: List[Dict] = []
    t_start = time.time()
    if todo:
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=cfg["workers"]) as pool:
            futures = {
                pool.submit(spawn_cell, algo, sc, seed, cfg): (algo, sc, seed)
                for algo, sc, seed in todo
            }
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                results.append(res)
                print(f"[{res['status']:>7}] {res['cell']} ({res['wall_s']}s)",
                      flush=True)

    failed = [r for r in results if r["status"] not in ("ok", "skipped")]
    report = {
        "rq": name,
        "config": {k: v for k, v in cfg.items() if k not in ("name",)},
        "n_ok": sum(1 for r in results if r["status"] == "ok"),
        "n_skipped": sum(1 for r in results if r["status"] == "skipped"),
        "n_failed": len(failed),
        "wall_s": round(time.time() - t_start, 1),
        "cells": sorted(results, key=lambda r: r["cell"]),
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{name}] report -> {out_dir / 'report.json'}")
    if failed:
        print(f"[{name}] FAILED:")
        for r in failed:
            print(f"  - {r['cell']} ({r['status']}) log: {r.get('log')}")
    aggregate(cfg)


# ------------------------------------------------------------------ CLI
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rq", default=",".join(RQS.keys()),
                   help="RQ names to run (comma-separated; default: all)")
    p.add_argument("--algos", default=None,
                   help="override algo list (comma-separated). Includes VARIANTS aliases.")
    p.add_argument("--scenarios", default=None,
                   help="override scenario list, e.g. AR1,AR2,AR3")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--rollout-len", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-skip-done", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--single", default=None, metavar="ALGO:SCENARIO:SEED")
    p.add_argument("--total-steps", type=int, default=60000)
    p.add_argument("--log-dir", default=None)
    return p.parse_args()


def apply_overrides(cfg: Dict, args: argparse.Namespace) -> None:
    if args.algos is not None:
        cfg["algos"] = [a.strip() for a in args.algos.split(",") if a.strip()]
    if args.scenarios is not None:
        cfg["scenarios"] = [s.strip() for s in args.scenarios.split(",")
                            if s.strip()]
    if args.seeds is not None:
        cfg["seeds"] = list(args.seeds)
    if args.steps is not None:
        cfg["total_steps"] = args.steps
    if args.warmup is not None:
        cfg["warmup"] = args.warmup
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.rollout_len is not None:
        cfg["rollout_len"] = args.rollout_len
    if args.eval_episodes is not None:
        cfg["eval_episodes"] = args.eval_episodes
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.device is not None:
        cfg["device"] = args.device
    if args.out_dir is not None:
        cfg["out_dir"] = args.out_dir
    if args.no_skip_done:
        cfg["skip_done"] = False


def main() -> None:
    args = parse_args()

    # ----- single-cell mode (child process) -----
    if args.single is not None:
        algo, scenario, seed_str = args.single.split(":")
        seed = int(seed_str)
        warmup = args.warmup if args.warmup is not None else 1000
        if args.log_dir:
            log_dir = Path(args.log_dir)
        else:
            log_dir = (PROJECT_ROOT / "outputs" / "hfg_parallel" / "single"
                       / f"{scenario}_{algo}" / f"seed{seed}")
        run_one_cell(
            algo=algo, scenario=scenario, seed=seed,
            total_steps=args.total_steps, warmup=warmup,
            batch_size=args.batch_size or 256,
            rollout_len=args.rollout_len or 2048,
            eval_episodes=args.eval_episodes or 10,
            device=args.device or "cpu", log_dir=log_dir,
        )
        return

    # ----- grid mode (parent process) -----
    rq_names = [x.strip() for x in args.rq.split(",") if x.strip()]
    for name in rq_names:
        if name not in RQS:
            print(f"ERROR: unknown RQ '{name}'. Available: {list(RQS.keys())}")
            sys.exit(1)
        cfg = complete_rq(name, RQS[name])
        apply_overrides(cfg, args)
        valid_agents = set(ALL_AGENTS) | set(VARIANTS.keys())
        unknown = [a for a in cfg["algos"] if a not in valid_agents]
        if unknown:
            print(f"ERROR: unknown algos {unknown}; available: {sorted(valid_agents)}")
            sys.exit(1)
        run_grid(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

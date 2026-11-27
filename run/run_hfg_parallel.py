"""Parallel custom-agent grid runner for hfg_arm.

Drives hfg_sac + ablation variants on the arm scenarios.
OmniSafe baselines run in run_omnisafe_baselines.py.

Usage:
    python -m run.run_hfg_parallel --rq RQ1
    python -m run.run_hfg_parallel --rq RQ1 --seeds 0 1 --steps 4000
    python -m run.run_hfg_parallel --dry-run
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
from run.config import EVAL_SEED as _EVAL_SEED

# CPU venv (default for local runs). Set USE_GPU=1 to switch to torch-gpu.
_CPU_VENV = PROJECT_ROOT / ".venv-omnisafe" / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python")
_GPU_VENV = Path.home() / "venvs" / "torch-gpu" / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python")
if os.environ.get("USE_GPU") == "1" and _GPU_VENV.exists():
    CHILD_PY = str(_GPU_VENV)
elif _CPU_VENV.exists():
    CHILD_PY = str(_CPU_VENV)
else:
    CHILD_PY = sys.executable

# ------------------------------------------------------------------ RQS blocks
# Unified 5-method core set shared with OmniSafe stack:
#   hfg_sac (ours) | SAC | PPOLag | SACLag | CPO | FOCOPS
# Ablation variants (-FuzzyCon / -FuzzyKnow) run only in RQ1.
RQS: Dict[str, Dict] = {
    "RQ1": {
        # Main table: hfg_sac + 2 ablations on AR1-AR3.
        # OmniSafe baselines (SAC/PPOLag/SACLag/CPO/FOCOPS) run in
        # run_omnisafe_baselines.py RQ1 on the same scenarios/seeds.
        "algos": ["hfg_sac", "hfg_sac_nofuzzy", "hfg_sac_norules"],
        "scenarios": ["AR1", "AR2", "AR3"],
        "seeds": [0, 1, 2, 3, 4],
        "workers": 1,
        "out_dir": "outputs/hfg_parallel/rq1",
        "skip_done": True,
        "comment": "RQ1 主表（hfg_sac + -FuzzyCon/-FuzzyKnow 消融 × AR1-AR3 × 5 seeds）",
    },
    "RQ2": {
        # Robustness: hfg_sac on OOD scenarios (noise / delay).
        # OmniSafe baselines run in run_omnisafe_baselines.py RQ2.
        "algos": ["hfg_sac"],
        "scenarios": ["AR4", "AR5"],
        "seeds": [0, 1, 2, 3, 4],
        "workers": 1,
        "out_dir": "outputs/hfg_parallel/rq2",
        "skip_done": True,
        "comment": "RQ2 鲁棒性（hfg_sac × AR4 噪声 / AR5 延迟 × 5 seeds）",
    },
}


def complete_rq(name: str, cfg: Dict) -> Dict:
    """Fill in derived fields for an RQ block (device/steps/warmup from global config)."""
    out = dict(cfg)
    out["name"] = name
    out.setdefault("device", _DEFAULT_DEVICE)
    out.setdefault("total_steps", _DEFAULT_STEPS)
    out.setdefault("warmup", 1000)
    return out


# ------------------------------------------------------------------ single cell
def run_one_cell(
    algo: str,
    scenario: str,
    seed: int,
    total_steps: int,
    warmup: int,
    log_dir: Path,
    device: str = "cpu",
    no_fuzzy_lagrangian: bool = False,
    no_expert_rules: bool = False,
) -> None:
    """Run one (algo, scenario, seed) cell in the current process.

    Writes ``done.json`` on success.
    """
    log_dir.mkdir(parents=True, exist_ok=True)

    # Map ablation variant names back to agent + flags.
    agent_name = algo
    if algo == "hfg_sac_nofuzzy":
        agent_name = "hfg_sac"
        no_fuzzy_lagrangian = True
    elif algo == "hfg_sac_norules":
        agent_name = "hfg_sac"
        no_expert_rules = True

    t0 = time.time()

    # Build config inline.
    import numpy as np
    from hfg_arm.algorithms import make_agent
    from hfg_arm.buffers.replay_buffer import ReplayBuffer
    from hfg_arm.env.arm_env import make_arm_env
    from hfg_arm.env.scenarios import ARM_SCENARIOS
    from hfg_arm.utils.config import (
        AlgorithmConfig,
        ArmEnvConfig,
        FuzzyConfig,
        HFGConfig,
    )
    from hfg_arm.utils.seed import set_seed

    set_seed(seed)
    env, arm_cfg = make_arm_env(seed=seed, **ARM_SCENARIOS[scenario])

    fuzzy = FuzzyConfig(
        use_fuzzy_lagrangian=not no_fuzzy_lagrangian,
        use_expert_rules=not no_expert_rules,
    )
    cfg = HFGConfig(
        env=arm_cfg, fuzzy=fuzzy, algorithm=AlgorithmConfig(),
        seed=seed, device=device,
    )

    obs, _ = env.reset()
    obs_dim, act_dim = len(obs), len(env.action_high)
    agent = make_agent(agent_name, cfg, obs_dim, act_dim, env.action_high, device)

    def _run_eval(episodes: int = 10) -> Dict[str, float]:
        """Fixed-seed paired eval. Denominators use real episode length."""
        eev, _ = make_arm_env(seed=_EVAL_SEED, **ARM_SCENARIOS[scenario])
        agent.eval()
        rws, costs, viols, fmins, ttvs, succs = [], [], [], [], [], []
        for _ in range(episodes):
            o, _ = eev.reset()
            er, ec, ev, efm, es, et, el = 0.0, 0.0, 0, [], 0, eev.max_steps, eev.max_steps
            for t in range(eev.max_steps):
                a = agent.select_action(o, deterministic=True)
                o, inf, dn = eev.step(a)
                er += float(inf.reward)
                ec += max(arm_cfg.fcsd_target - float(inf.fcsd_min), 0.0)
                if inf.hard_violated:
                    ev += 1
                    if et == eev.max_steps:
                        et = t + 1
                efm.append(inf.fcsd_min)
                if dn:
                    el = t + 1
                    es = 1 if inf.info.get("success", False) else 0
                    break
            rws.append(er / el); costs.append(ec); viols.append(ev / el)
            fmins.append(float(np.mean(efm))); ttvs.append(et); succs.append(es)
        agent.train()
        return {
            "mean_reward": float(np.mean(rws)),
            "std_reward": float(np.std(rws)),
            "episodic_cost_return": float(np.mean(costs)),
            "std_cost_return": float(np.std(costs)),
            "hard_violation_rate": float(np.mean(viols)),
            "std_hard_violation_rate": float(np.std(viols)),
            "time_to_first_violation": float(np.mean(ttvs)),
            "mean_fcsd_min": float(np.mean(fmins)),
            "std_fcsd_min": float(np.std(fmins)),
            "success_rate": float(np.mean(succs)),
            "std_success_rate": float(np.std(succs)),
        }

    # Train. Branch on off-policy (replay buffer) vs on-policy (rollout) so
    # Train (off-policy replay buffer). Time-limit truncation must not zero
    # the value target: pass terminal=1 only on success, else 0 (bootstrap).
    buf = ReplayBuffer(obs_dim, act_dim, max_size=50000, device=agent.device)
    n_updates = 0
    curve = []
    for step in range(total_steps):
        a = agent.select_action(obs)
        next_obs, info, done = env.step(a)
        terminal = bool(info.info.get("success", False))
        buf.add(obs, a, float(info.reward), next_obs, terminal,
                fcsd=float(info.fcsd),
                fcsd_min=float(info.fcsd_min),
                constraint_cost=float(info.constraint_violation))
        obs = next_obs
        if done:
            obs, _ = env.reset()
        if buf.size >= warmup:
            agent.update(buf.sample(256), step)
            n_updates += 1
        if (step + 1) % 10000 == 0:
            curve.append({"step": step + 1, **_run_eval(episodes=5)})

    # Final full eval (10 episodes).
    eval_stats = _run_eval(episodes=10)

    done = {
        "algo": algo, "scenario": scenario, "seed": seed,
        "agent_name": agent_name,
        "actual_steps": total_steps,
        "n_updates": n_updates,
        "wall_s": round(time.time() - t0, 1),
        "eval": eval_stats,
        "curve": curve,
    }
    (log_dir / "done.json").write_text(
        json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ grid runner
def cell_dir(cfg: Dict, algo: str, scenario: str, seed: int) -> Path:
    return Path(cfg["out_dir"]) / f"{scenario}_{algo}" / f"seed{seed}"


def cell_is_done(cfg: Dict, algo: str, scenario: str, seed: int) -> bool:
    return (cell_dir(cfg, algo, scenario, seed) / "done.json").is_file()


def spawn_cell(algo: str, scenario: str, seed: int, cfg: Dict) -> Dict:
    """Run one cell as a subprocess (parent-side). Returns status record."""
    cdir = cell_dir(cfg, algo, scenario, seed)
    key = f"{scenario}/{algo}/seed{seed}"
    if cfg["skip_done"] and cell_is_done(cfg, algo, scenario, seed):
        return {"cell": key, "status": "skipped", "wall_s": 0.0}

    cdir.mkdir(parents=True, exist_ok=True)
    log_path = cdir / "run.log"

    # Per-worker thread budget.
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
        "--log-dir", str(cdir),
        "--device", cfg.get("device", "cuda:0"),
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
    """Merge every cell's done.json into summary_all.csv."""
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
    print(f"{'algo':<18} {'sc':<4} {'se':>3} {'steps':>6} {'wall':>7} "
          f"{'rew':>8} {'cost':>7} {'viol':>7} {'ttv':>5} {'fcsd':>6} {'succ':>5}")
    for r in sorted(rows, key=lambda x: (x[1], x[0], x[2])):
        print(f"{r[0]:<18} {r[1]:<4} {r[2]:>3} {r[3]:>6} {r[4]:>7} "
              f"{r[5]:>8} {r[6]:>7} {r[7]:>7} {r[8]:>5} {r[9]:>6} {r[10]:>5}")


def run_grid(cfg: Dict, dry_run: bool = False) -> None:
    name = cfg["name"]
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = list(itertools.product(cfg["algos"], cfg["scenarios"], cfg["seeds"]))

    print(f"\n=== {name}: {cfg['comment']} ===")
    print(f"[grid] {len(plan)} cells = {len(cfg['algos'])} algos x "
          f"{len(cfg['scenarios'])} scenarios x {len(cfg['seeds'])} seeds, "
          f"workers={cfg['workers']}, steps={cfg['total_steps']}, "
          f"out={out_dir}")

    if dry_run:
        for algo, sc, seed in plan:
            cdir = cell_dir(cfg, algo, sc, seed)
            done = cfg["skip_done"] and (cdir / "done.json").is_file()
            print(f"  {'DONE' if done else 'TODO'} {sc}/{algo}/seed{seed} -> {cdir}")
        return

    todo = [p for p in plan
            if not (cfg["skip_done"] and cell_is_done(cfg, *p))]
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
                print(f"[{res['status']:>7}] {res['cell']} "
                      f"({res['wall_s']}s)", flush=True)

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
    # Grid mode
    p.add_argument("--rq", default=",".join(RQS.keys()),
                   help="RQ names to run (comma-separated; default: all)")
    p.add_argument("--algos", default=None,
                   help="override algo list, e.g. hfg_sac,sac,safe_sac")
    p.add_argument("--scenarios", default=None,
                   help="override scenario list, e.g. AR1,AR2,AR3")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="override seeds, e.g. --seeds 0 1 2")
    p.add_argument("--steps", type=int, default=None,
                   help="override total_steps for every RQ")
    p.add_argument("--warmup", type=int, default=None,
                   help="override off-policy start_learning_steps")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel cell workers (default: RQ block setting)")
    p.add_argument("--device", default=None,
                   help="compute device: cpu, cuda, cuda:0 (default: RQ block)")
    p.add_argument("--out-dir", default=None,
                   help="override output directory")
    p.add_argument("--no-skip-done", action="store_true",
                   help="ignore existing done.json and re-run everything")
    p.add_argument("--dry-run", action="store_true",
                   help="print planned cells without executing")
    # Single-cell mode
    p.add_argument("--single", default=None, metavar="ALGO:SCENARIO:SEED",
                   help="run a single cell (child process mode)")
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
        # Manual invocation may omit --warmup / --log-dir; supply defaults.
        warmup = args.warmup if args.warmup is not None else 1000
        total_steps = args.total_steps
        if args.steps is not None:
            total_steps = args.steps
        if args.log_dir:
            log_dir = Path(args.log_dir)
        else:
            log_dir = PROJECT_ROOT / "outputs" / "hfg_parallel" / "single" / f"{scenario}_{algo}" / f"seed{seed}"
        run_one_cell(
            algo, scenario, seed,
            total_steps, warmup,
            log_dir,
            device=args.device or "cpu",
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
        # Validate algos.
        valid_agents = {"hfg_sac", "hfg_sac_nofuzzy", "hfg_sac_norules"}
        unknown_algos = [a for a in cfg["algos"] if a not in valid_agents]
        if unknown_algos:
            print(f"ERROR: unknown algos {unknown_algos}; "
                  f"available: {sorted(valid_agents)}")
            sys.exit(1)
        run_grid(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

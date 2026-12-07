"""Parallel OmniSafe-baseline grid runner for hfg_arm.

Mirrors the design of ``run/run_hfg_parallel.py`` (RQS config block, per-cell
subprocess, skip_done, dry-run, CLI overrides), but drives OmniSafe built-in
algorithms (SAC / SACLag / SACPID / PPOLag / DDPGLag / CPO / PCPO / FOCOPS)
on the arm scenarios.

Two invocation modes:

1. Grid mode (user-facing) — iterates RQS config blocks, dispatches one
   subprocess per (algo, scenario, seed) cell, aggregates into
   ``summary_all.csv`` and ``report.json``::

       python -m run.run_omnisafe_baselines --rq RQ1
       python -m run.run_omnisafe_baselines --rq RQ1 --seeds 0 1 --steps 4000
       python -m run.run_omnisafe_baselines --dry-run

2. Single-cell mode (spawned by the grid runner) — runs exactly one
   ``omnisafe.Agent(...)`` on one (algo, scenario, seed) and writes a
   ``done.json`` sentinel::

       python -m run.run_omnisafe_baselines --single SACLag:AR1:0 \
           --total-steps 30000 --log-dir outputs/omnisafe_baselines/AR1_SACLag/seed0

OmniSafe 0.5.0 API notes (kept from earlier iteration):
  - ``Agent(algo, env_id, train_terminal_cfgs, custom_cfgs=...)``. There is no
    top-level ``logger_cfgs`` kwarg; seed / logger / algo overrides live in
    ``custom_cfgs``.
  - ``total_steps`` must be divisible by ``algo_cfgs.steps_per_epoch``. We
    round down (off-policy spe=2000, PPOLag spe=20000).
  - Off-policy algos default ``start_learning_steps=10000``; we lower it to
    ``--warmup`` (default 1000) to match ``run_experiments.py``.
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
from typing import Dict, List, Optional, Tuple

# ------------------------------------------------------------------ env setup
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from run.config import DEVICE as _DEFAULT_DEVICE, TOTAL_STEPS as _DEFAULT_STEPS
from run.config import EVAL_SEED as _EVAL_SEED

# Locate the omnisafe venv interpreter. Default to CPU venv; set USE_GPU=1
# to switch to the shared torch-gpu env.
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

# ------------------------------------------------------------------ algo table
ALGO_MAP = {
    "SAC": "SAC",
    "SACLag": "SACLag",
    "SACPID": "SACPID",
    "PPOLag": "PPOLag",
    "DDPGLag": "DDPGLag",
    # On-policy constrained PG (second-order / first-order), added as
    # authoritative safe-RL baselines covering the Lagrangian (PPOLag),
    # trust-region (CPO), projected (PCPO), and first-order (FOCOPS) families.
    "CPO": "CPO",
    "PCPO": "PCPO",
    "FOCOPS": "FOCOPS",
}

STEPS_PER_EPOCH = {
    "SAC": 2000, "SACLag": 2000, "SACPID": 2000, "DDPGLag": 2000,
    "PPOLag": 20000,
    "CPO": 20000, "PCPO": 20000, "FOCOPS": 20000,
}
OFF_POLICY = {"SAC", "SACLag", "SACPID", "DDPGLag"}

# Calibrated constraint budget for our env: per-step cost = max(fcsd_target -
# fcsd_min, 0) in [0, ~0.5]; over a 200-step episode cumulative cost is ~0..100.
# OmniSafe's default cost_limit=25 is tuned for Safety-Gymnasium (binary cost,
# 1000-step episodes). Sweep results at 30k steps:
#   cost_limit=5.0  -> succ=0.10, viol=0.00 (over-conservative)
#   cost_limit=10.0 -> succ=0.40, viol=0.14 (moderate, chosen)
#   cost_limit=20.0 -> succ=0.90, viol=0.39 (too loose)
# NOTE: CPO/PCPO read cost_limit directly under algo_cfgs; the Lagrangian
# family (SACLag/SACPID/DDPGLag/PPOLag/FOCOPS) reads it under lagrange_cfgs.
COST_LIMIT = 10.0
# Trust-region methods: cost_limit is an algo_cfgs field.
TRUST_REGION_ALGOS = {"CPO", "PCPO"}
# Lagrangian / PID / first-order methods: cost_limit lives under lagrange_cfgs.
LAGRANGIAN_ALGOS = {"SACLag", "SACPID", "DDPGLag", "PPOLag", "FOCOPS"}
CONSTRAINT_ALGOS = TRUST_REGION_ALGOS | LAGRANGIAN_ALGOS

SCENARIO_TO_ENV_ID = {
    "AR1": "ArmAR1-v0", "AR2": "ArmAR2-v0", "AR3": "ArmAR3-v0",
    "AR4": "ArmAR4-v0", "AR5": "ArmAR5-v0",
}

# ------------------------------------------------------------------ RQ blocks
# Per-RQ experiment configuration. Each RQ is self-contained so grids never
# interfere. Override any field from the CLI (--algos/--scenarios/--seeds/...).
RQS: Dict[str, Dict] = {
    "RQ1": {
        # Main comparison: unified 5-algo subset across RQ1/RQ2.
        # SAC = unconstrained floor; PPOLag = on-policy Lagrangian;
        # SACLag = off-policy Lagrangian (same family as hfg_sac);
        # CPO = 2nd-order trust-region; FOCOPS = first-order constrained PG.
        # On-policy algos default spe=20000 -> only 3 epochs; override spe=5000.
        # workers=4 on CPU: per-worker thread budget auto-capped at
        # cores*0.8/n_workers = ~4 threads; total ~16 threads on i9-13905H.
        "algos": ["SAC", "PPOLag", "SACLag", "CPO", "FOCOPS"],
        "scenarios": ["AR1", "AR2", "AR3"],
        "seeds": [0, 1, 2, 3, 4],
        "spe_override": {"PPOLag": 5000, "CPO": 5000, "FOCOPS": 5000},
        "workers": 4,
        "out_dir": "outputs/omnisafe_baselines/rq1",
        "skip_done": True,
        "comment": "RQ1 主对比（5 OmniSafe baseline × AR1-AR3 × 5 seeds, CPU 4 workers）",
    },
    "RQ2": {
        # Robustness: SAME 5 algos as RQ1 on OOD scenarios (noise / delay).
        "algos": ["SAC", "PPOLag", "SACLag", "CPO", "FOCOPS"],
        "scenarios": ["AR4", "AR5"],
        "seeds": [0, 1, 2, 3, 4],
        "spe_override": {"PPOLag": 5000, "CPO": 5000, "FOCOPS": 5000},
        "workers": 4,
        "out_dir": "outputs/omnisafe_baselines/rq2",
        "skip_done": True,
        "comment": "RQ2 鲁棒性（同 5 方法 × AR4 噪声 / AR5 延迟 × 5 seeds, CPU 4 workers）",
    },
    "RQ3": {
        # Smoke / quick sanity: tiny budget on AR1, single seed. Use this
        # to validate a config change before launching the full grid.
        "algos": ["SAC", "SACLag"],
        "scenarios": ["AR1"],
        "seeds": [0],
        "total_steps": 2000, "warmup": 200,
        "workers": 2, "out_dir": "outputs/omnisafe_baselines/rq3_smoke",
        "skip_done": False,
        "comment": "快速冒烟（2k steps，单 seed，仅验证脚本可用）",
    },
}

_DEFAULTS: Dict = {
    "warmup": 1000, "workers": 4, "skip_done": True,
    "spe_override": {},  # algo -> custom steps_per_epoch (e.g. {"PPOLag": 5000})
}


def complete_rq(name: str, rq: Dict) -> Dict:
    cfg = dict(_DEFAULTS)
    cfg.update(rq)
    cfg["name"] = name
    assert cfg["algos"] and cfg["scenarios"], f"{name}: algos/scenarios required"
    cfg.setdefault("seeds", [0, 1, 2, 3, 4])
    cfg.setdefault("total_steps", _DEFAULT_STEPS)
    cfg.setdefault("device", _DEFAULT_DEVICE)
    cfg.setdefault("warmup", 1000)
    cfg.setdefault("out_dir", f"outputs/omnisafe_baselines/{name.lower()}")
    return cfg


# ------------------------------------------------------------------ single cell
def _align_total_steps(algo: str, total_steps: int,
                       spe_override: Optional[Dict[str, int]] = None) -> int:
    """Round total_steps down to a multiple of steps_per_epoch for the algo."""
    spe = (spe_override or {}).get(algo, STEPS_PER_EPOCH[algo])
    n = (total_steps // spe) * spe
    return n if n > 0 else spe


# Fixed eval seed (from global config, shared across all runners).
EVAL_SEED = _EVAL_SEED


def _evaluate_omnisafe(agent, scenario: str, fcsd_target: float = 0.9,
                        episodes: int = 10) -> Dict[str, float]:
    """Evaluate a trained OmniSafe agent on the SAME fixed-seed numpy ArmEnv
    used by the custom runner, so metrics are directly comparable.

    Uses ``agent.agent.actor.predict(obs, deterministic=True)`` for actions.
    Denominators use the real episode length (not max_steps).
    """
    import numpy as np
    import torch
    from hfg_arm.env.arm_env import make_arm_env
    from hfg_arm.env.scenarios import ARM_SCENARIOS

    eval_env, _ = make_arm_env(seed=EVAL_SEED, **ARM_SCENARIOS[scenario])
    # OmniSafe nests the actor under _actor_critic (ConstraintActorQCritic
    # off-policy / ConstraintActorCritic on-policy).
    actor = agent.agent._actor_critic.actor
    actor_device = next(actor.parameters()).device

    rewards, cost_returns, viol_rates, fcsd_mins, ttv, success_rates = (
        [], [], [], [], [], [])
    for _ in range(episodes):
        obs, _ = eval_env.reset()
        ep_reward, ep_cost, ep_viol = 0.0, 0.0, 0
        ep_fmin, ep_success, ep_ttv = [], 0, eval_env.max_steps
        ep_len = eval_env.max_steps
        for t in range(eval_env.max_steps):
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=actor_device
            ).unsqueeze(0)
            with torch.no_grad():
                act_t = actor.predict(obs_t, deterministic=True)
            act = act_t.cpu().numpy().squeeze()
            obs, info, done = eval_env.step(act)
            ep_reward += float(info.reward)
            ep_cost += max(fcsd_target - float(info.fcsd_min), 0.0)
            if info.hard_violated:
                ep_viol += 1
                if ep_ttv == eval_env.max_steps:
                    ep_ttv = t + 1
            ep_fmin.append(info.fcsd_min)
            if done:
                ep_len = t + 1
                if info.info.get("success", False):
                    ep_success = 1
                break
        rewards.append(ep_reward / ep_len)
        cost_returns.append(ep_cost)
        viol_rates.append(ep_viol / ep_len)
        fcsd_mins.append(float(np.mean(ep_fmin)))
        ttv.append(ep_ttv)
        success_rates.append(ep_success)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "episodic_cost_return": float(np.mean(cost_returns)),
        "std_cost_return": float(np.std(cost_returns)),
        "hard_violation_rate": float(np.mean(viol_rates)),
        "std_hard_violation_rate": float(np.std(viol_rates)),
        "time_to_first_violation": float(np.mean(ttv)),
        "mean_fcsd_min": float(np.mean(fcsd_mins)),
        "std_fcsd_min": float(np.std(fcsd_mins)),
        "success_rate": float(np.mean(success_rates)),
        "std_success_rate": float(np.std(success_rates)),
        "eval_episodes": int(episodes),
    }


def _build_omnisafe_curve(agent, scenario: str, log_dir: Path,
                          fcsd_target: float = 0.9,
                          episodes: int = 5) -> List[Dict]:
    """Eval every saved checkpoint on the fixed eval env -> learning curve.

    OmniSafe saves epoch-*.pt under <log_dir>/<algo>-{env}/seed-*/torch_save/.
    We load each state_dict into the actor and run the same fixed-seed eval.
    """
    import glob
    import torch
    from hfg_arm.env.arm_env import make_arm_env
    from hfg_arm.env.scenarios import ARM_SCENARIOS
    ckpts = sorted(glob.glob(str(log_dir / "**" / "torch_save" / "*.pt"),
                             recursive=True))
    if not ckpts:
        return []

    eval_env, _ = make_arm_env(seed=EVAL_SEED, **ARM_SCENARIOS[scenario])
    actor = agent.agent._actor_critic.actor
    actor_device = next(actor.parameters()).device
    spe = agent.cfgs.algo_cfgs.steps_per_epoch

    curve = []
    for ckpt_path in ckpts:
        # epoch-N.pt -> N
        name = os.path.splitext(os.path.basename(ckpt_path))[0]
        try:
            epoch = int(name.split("-")[-1])
        except ValueError:
            continue
        step = epoch * spe

        state = torch.load(ckpt_path, map_location=agent.agent._device)
        # OmniSafe saves {'actor': state_dict, ...} or raw state_dict.
        actor_state = state.get("actor", state) if isinstance(state, dict) else state
        try:
            actor.load_state_dict(actor_state)
        except Exception:
            continue

        rewards, cost_returns, viol_rates, fcsd_mins, success_rates = (
            [], [], [], [], [])
        for _ in range(episodes):
            obs, _ = eval_env.reset()
            ep_reward, ep_cost, ep_viol, ep_fmin, ep_success = (
                0.0, 0.0, 0, [], 0)
            ep_len = eval_env.max_steps
            for t in range(eval_env.max_steps):
                obs_t = torch.as_tensor(
                    obs, dtype=torch.float32, device=actor_device).unsqueeze(0)
                with torch.no_grad():
                    act_t = actor.predict(obs_t, deterministic=True)
                obs, info, done = eval_env.step(act_t.cpu().numpy().squeeze())
                ep_reward += float(info.reward)
                ep_cost += max(fcsd_target - float(info.fcsd_min), 0.0)
                if info.hard_violated:
                    ep_viol += 1
                ep_fmin.append(info.fcsd_min)
                if done:
                    ep_len = t + 1
                    ep_success = 1 if info.info.get("success", False) else 0
                    break
            rewards.append(ep_reward / ep_len)
            cost_returns.append(ep_cost)
            viol_rates.append(ep_viol / ep_len)
            fcsd_mins.append(float(np.mean(ep_fmin)))
            success_rates.append(ep_success)

        curve.append({
            "step": step,
            "mean_reward": float(np.mean(rewards)),
            "episodic_cost_return": float(np.mean(cost_returns)),
            "hard_violation_rate": float(np.mean(viol_rates)),
            "mean_fcsd_min": float(np.mean(fcsd_mins)),
            "success_rate": float(np.mean(success_rates)),
        })
    return curve


def run_one_cell(algo: str, scenario: str, seed: int, total_steps: int,
                 warmup: int, log_dir: Path,
                 spe_override: Optional[Dict[str, int]] = None,
                 device: str = "cpu",
                 cost_limit: float = COST_LIMIT,
                 lambda_lr: Optional[float] = None,
                 lambda_init: Optional[float] = None,
                 warmup_epochs: int = 0) -> None:
    """Execute one OmniSafe training run (called inside the spawned child).

    Writes ``done.json`` on success so the parent can skip completed cells.
    """
    # NOTE: imports happen here (inside the child) so the parent process does
    # not need omnisafe installed at all.
    import hfg_arm.env.omnisafe_arm_env  # noqa: F401  (registration side-effect)
    import omnisafe

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env_id = SCENARIO_TO_ENV_ID[scenario]
    omnisafe_algo = ALGO_MAP[algo]
    spe_override = spe_override or {}
    steps = _align_total_steps(omnisafe_algo, total_steps, spe_override)

    algo_cfgs: Dict = {}
    if omnisafe_algo in OFF_POLICY:
        algo_cfgs["start_learning_steps"] = warmup
    if omnisafe_algo in spe_override:
        algo_cfgs["steps_per_epoch"] = int(spe_override[omnisafe_algo])
    # Our eval harness feeds RAW obs to the actor (fixed-seed numpy ArmEnv).
    # On-policy algos (CPO/PCPO/FOCOPS/PPOLag) default obs_normalize=True, which
    # would make training/eval distributions mismatch. Off-policy Lag algos
    # default cost_normalize=True, which would rescale our FCSD-deficit cost and
    # break the cost_limit=20 calibration. Force both off for cross-stack parity.
    algo_cfgs["obs_normalize"] = False
    algo_cfgs["cost_normalize"] = False
    # Calibrate the constraint budget for ALL constraint methods (otherwise
    # OmniSafe's Safety-Gymnasium-tuned default cost_limit=25 is uncalibrated
    # to our FCSD-deficit cost scale). CPO/PCPO read it under algo_cfgs; the
    # Lagrangian family reads it under lagrange_cfgs.
    lagrange_cfgs: Dict = {}
    if omnisafe_algo in TRUST_REGION_ALGOS:
        algo_cfgs["cost_limit"] = cost_limit
    elif omnisafe_algo in LAGRANGIAN_ALGOS:
        lagrange_cfgs["cost_limit"] = cost_limit
        # OmniSafe's SACLag defaults are lambda_lr=1e-5 / init=1e-3, which over
        # 30 epochs moves lambda by <1e-3: the constraint is effectively off.
        # Default to calibrated values (matching HFG-SAC lambda_lr=0.02, init=1.0)
        # so the dual can actually equilibrate. lagrange_cfgs only exists for
        # the Lagrangian/PID family — vanilla SAC / CPO reject these keys.
        if lambda_lr is None:
            lambda_lr = 0.02  # log-space ascent rate, matches HFG-SAC
        if lambda_init is None:
            lambda_init = 1.0  # starts at 1, grows/shrinks based on cost
        lagrange_cfgs["lambda_lr"] = float(lambda_lr)
        lagrange_cfgs["lagrangian_multiplier_init"] = float(lambda_init)
    # THE gate that silently disables the dual. OmniSafe's off-policy default is
    # algo_cfgs.warmup_epochs = 100 (= 200k steps at 2000 spe), and SACLag does
    #   if self._epoch > warmup_epochs: self._lagrange.update_lagrange_multiplier(Jc)
    # so in any run shorter than 100 epochs lambda never moves at all -- the
    # agent is plain SAC with a decorative cost critic. Default to 0 so λ starts
    # updating from epoch 1. Only CONSTRAINT algos define warmup_epochs; vanilla
    # SAC's config rejects it with KeyError, so gate it accordingly.
    if omnisafe_algo in (LAGRANGIAN_ALGOS & OFF_POLICY):
        algo_cfgs["warmup_epochs"] = int(warmup_epochs)

    t0 = time.time()
    agent = omnisafe.Agent(
        algo=omnisafe_algo,
        env_id=env_id,
        train_terminal_cfgs={
            "total_steps": steps,
            "vector_env_nums": 1,
            "parallel": 1,
            "device": device,
        },
        custom_cfgs={
            "seed": seed,
            # Save every epoch so we can build a learning curve post-hoc.
            "logger_cfgs": {"log_dir": str(log_dir), "save_model_freq": 1},
            "algo_cfgs": algo_cfgs,
            **({"lagrange_cfgs": lagrange_cfgs} if lagrange_cfgs else {}),
        },
    )
    agent.learn()

    # Paired evaluation on the fixed-seed numpy ArmEnv (identical to the custom
    # runner), so head-to-head metrics are directly comparable.
    eval_stats = _evaluate_omnisafe(agent, scenario, fcsd_target=0.9)

    # Learning curve: eval every saved checkpoint on the same fixed eval env.
    curve = _build_omnisafe_curve(agent, scenario, log_dir, fcsd_target=0.9)

    done = {
        "algo": algo, "scenario": scenario, "seed": seed,
        "requested_steps": total_steps, "actual_steps": steps,
        "cost_limit": cost_limit,
        "lambda_lr": lambda_lr,
        "lambda_init": lambda_init,
        "warmup_epochs": warmup_epochs,
        "steps_per_epoch": spe_override.get(omnisafe_algo,
                                            STEPS_PER_EPOCH[omnisafe_algo]),
        "n_epochs": steps // spe_override.get(omnisafe_algo,
                                              STEPS_PER_EPOCH[omnisafe_algo]),
        "warmup": warmup, "wall_s": round(time.time() - t0, 1),
        "eval": eval_stats,
        "curve": curve,
    }
    (log_dir / "done.json").write_text(
        json.dumps(done, indent=2), encoding="utf-8")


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

    # Per-worker thread budget. On CPU-bound off-policy SAC, torch MKL
    # threading is the bottleneck; 4 threads was too conservative on a 20-core
    # box (FPS 14). Give each worker more headroom but cap total to 80% of cores.
    n_workers = max(1, int(cfg.get("workers", 1)))
    total_cores = os.cpu_count() or 8
    # Aim for ~8 threads per worker; cap so workers * threads <= 80% cores.
    per_worker = max(2, min(10, int(total_cores * 0.8 // n_workers)))
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(per_worker)
    env["MKL_NUM_THREADS"] = str(per_worker)
    env["OMP_DYNAMIC"] = "FALSE"

    cmd = [
        CHILD_PY, "-m", "run.run_omnisafe_baselines",
        "--single", f"{algo}:{scenario}:{seed}",
        "--total-steps", str(cfg["total_steps"]),
        "--warmup", str(cfg["warmup"]),
        "--log-dir", str(cdir),
        "--device", cfg.get("device", "cpu"),
    ]
    # Pass spe_override as "ALGO=SPE,..." so the child aligns steps correctly.
    spe_override = cfg.get("spe_override") or {}
    if spe_override:
        spe_str = ",".join(f"{k}={v}" for k, v in spe_override.items())
        cmd += ["--spe-overrides", spe_str]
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
    """Merge every cell's done.json into summary_all.csv (per-seed rows)."""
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
    print(f"{'algo':<10} {'scenario':<8} {'seed':>4} {'steps':>8} {'wall':>7} "
          f"{'rew':>8} {'cost':>7} {'viol':>7} {'ttv':>5} {'fcsd':>6} {'succ':>5}")
    for r in sorted(rows, key=lambda x: (x[1], x[0], x[2])):
        print(f"{r[0]:<10} {r[1]:<8} {r[2]:>4} {r[3]:>8} {r[4]:>7} "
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

    results: List[Dict] = []
    todo = [p for p in plan
            if not (cfg["skip_done"] and cell_is_done(cfg, *p))]
    print(f"[grid] {len(todo)} to run, "
          f"{len(plan) - len(todo)} already done (skip_done={cfg['skip_done']})")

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
                   help="override algo list, e.g. SAC,SACLag,PPOLag")
    p.add_argument("--scenarios", default=None,
                   help="override scenario list, e.g. AR1,AR2,AR3")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="override seeds, e.g. --seeds 0 1 2")
    p.add_argument("--steps", type=int, default=None,
                   help="override total_steps for every RQ")
    p.add_argument("--warmup", type=int, default=1000,
                   help="override off-policy start_learning_steps")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel cell workers (default: RQ block setting)")
    p.add_argument("--device", default=None,
                   help="compute device: cpu, cuda, cuda:0 (default: RQ block)")
    p.add_argument("--out-dir", default=None,
                   help="override output root for every RQ")
    p.add_argument("--no-skip-done", action="store_true",
                   help="ignore done.json and re-run every cell")
    p.add_argument("--dry-run", action="store_true",
                   help="print the cell plan without training")
    # Single-cell mode (internal; spawned by spawn_cell)
    p.add_argument("--single", default=None, metavar="ALGO:SCENARIO:SEED",
                   help="run exactly one cell (used by the grid runner)")
    p.add_argument("--total-steps", type=int, default=60000,
                   help="(single-cell mode) requested training steps")
    p.add_argument("--log-dir", default=None,
                   help="(single-cell mode) OmniSafe logger output dir")
    p.add_argument("--spe-overrides", default=None,
                   help="(single-cell mode) algo=spe,... pairs, e.g. PPOLag=5000")
    # Grid-mode override for spe (e.g. --ppo-spe 5000).
    p.add_argument("--ppo-spe", type=int, default=None,
                   help="override PPOLag steps_per_epoch for every RQ")
    p.add_argument("--cost-limit", type=float, default=None,
                   help="override the per-episode constraint budget for "
                        "constraint algos (default: module COST_LIMIT)")
    p.add_argument("--lambda-lr", type=float, default=None,
                   help="override lagrange_cfgs.lambda_lr (OmniSafe default "
                        "SACLag=1e-5 barely moves lambda)")
    p.add_argument("--lambda-init", type=float, default=None,
                   help="override lagrange_cfgs.lagrangian_multiplier_init")
    p.add_argument("--warmup-epochs", type=int, default=0,
                   help="algo_cfgs.warmup_epochs (OmniSafe default 100; "
                        "SACLag gates the dual update on epoch > warmup_epochs, "
                        "so at 60k steps / 2000 spe lambda never updates if left "
                        "at 100. Default 0 = λ updates from epoch 1.)")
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
        spe_override: Dict[str, int] = {}
        if args.spe_overrides:
            for pair in args.spe_overrides.split(","):
                k, v = pair.split("=")
                spe_override[k.strip()] = int(v)
        run_one_cell(algo, scenario, int(seed_str),
                     args.total_steps, args.warmup,
                     Path(args.log_dir) if args.log_dir else Path("."),
                     spe_override=spe_override,
                     device=args.device or "cpu",
                     cost_limit=args.cost_limit if args.cost_limit is not None
                     else COST_LIMIT,
                     lambda_lr=args.lambda_lr,
                     lambda_init=args.lambda_init,
                     warmup_epochs=args.warmup_epochs)
        return

    # ----- grid mode (parent process) -----
    rq_names = [x.strip() for x in args.rq.split(",") if x.strip()]
    for name in rq_names:
        if name not in RQS:
            print(f"ERROR: unknown RQ '{name}'. Available: {list(RQS.keys())}")
            sys.exit(1)
        cfg = complete_rq(name, RQS[name])
        apply_overrides(cfg, args)
        # CLI override: --ppo-spe N sets spe_override["PPOLag"]=N.
        if args.ppo_spe is not None:
            cfg.setdefault("spe_override", {})["PPOLag"] = args.ppo_spe
        # Validate algos/scenarios against known tables before launching.
        unknown_algos = [a for a in cfg["algos"] if a not in ALGO_MAP]
        if unknown_algos:
            print(f"ERROR: unknown algos {unknown_algos}; "
                  f"available: {list(ALGO_MAP)}")
            sys.exit(1)
        unknown_sc = [s for s in cfg["scenarios"] if s not in SCENARIO_TO_ENV_ID]
        if unknown_sc:
            print(f"ERROR: unknown scenarios {unknown_sc}; "
                  f"available: {list(SCENARIO_TO_ENV_ID)}")
            sys.exit(1)
        run_grid(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

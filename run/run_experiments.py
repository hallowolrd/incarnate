"""RQ1 experiment runner: agent x arm-scenario x seed (hfg_arm).

Trains each agent on each arm scenario for a fixed budget, evaluates, and
writes per-cell JSON to outputs/experiments/ plus a summary CSV.

Usage:
    python -m run.run_experiments --agents hfg_sac,sac,safe_sac \
        --scenarios AR1,AR2,AR3 --seeds 0,1,2 --steps 30000
"""
from __future__ import annotations

import os

# Torch CPU thread budget.
if os.environ.get("OMP_NUM_THREADS") is None:
    os.environ["OMP_NUM_THREADS"] = "4"
if os.environ.get("MKL_NUM_THREADS") is None:
    os.environ["MKL_NUM_THREADS"] = "4"
os.environ.setdefault("OMP_DYNAMIC", "FALSE")

import argparse
import csv
import json
import time
import traceback
from typing import Dict, List

import numpy as np
import torch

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

OFF_POLICY = ["sac", "safe_sac", "fuzzy_sac", "hfg_sac", "csac_lb", "wcsac",
              "cbf_shield", "binary_cost_sac"]
ON_POLICY = ["cvar_ppo"]


def build_cfg(
    arm_cfg: ArmEnvConfig,
    device: str,
    cvar_weight: float = 0.0,
    use_fuzzy_lagrangian: bool = True,
    use_expert_rules: bool = True,
    use_alpha_gate: bool = True,
    kr_radius: float = 0.0,
    learn_membership: bool = False,
) -> HFGConfig:
    # E: KR-Dual W2 bonus. If kr_radius > 0, enable DRO mode (dro_k=1) with
    # linear decay over the training budget; otherwise leave defaults off so
    # existing RQ1 runs stay bit-identical.
    kr_kwargs: dict = {}
    if kr_radius > 0.0:
        kr_kwargs = dict(
            dro_k=1,
            kr_radius=kr_radius,
            kr_radius_final=kr_radius * 0.2,
            kr_radius_decay_steps=30000,
            kr_dynamic_scale=1.0,
        )
    # F: MembershipAdapter.
    membership_kwargs: dict = {}
    if learn_membership:
        membership_kwargs = dict(
            learn_membership=True,
            membership_reg_lambda=1e-3,
        )
    fuzzy = FuzzyConfig(
        cvar_weight=cvar_weight,
        use_fuzzy_lagrangian=use_fuzzy_lagrangian,
        use_expert_rules=use_expert_rules,
        use_alpha_gate=use_alpha_gate,
        **kr_kwargs,
        **membership_kwargs,
    )
    return HFGConfig(
        env=arm_cfg, fuzzy=fuzzy, algorithm=AlgorithmConfig(),
        seed=arm_cfg.seed, device=device,
    )


def evaluate(eval_env, agent, episodes: int = 10,
             fcsd_target: float = 0.9) -> Dict[str, float]:
    """Evaluate a trained agent on a DETERMINISTIC eval set.

    ``eval_env`` must be a freshly built env with a FIXED seed (see
    ``build_eval_env``) so the target / initial-pose sequence is identical for
    every agent — otherwise per-agent training RNG drift made cross-agent
    comparisons unpaired.

    Metrics (per episode, then aggregated):
      - mean_reward: per-step task reward (HIGHER = better; reward = -task_cost
        + 10*success).
      - episodic_cost_return: sum_t max(fcsd_target - fcsd_min_t, 0). The
        Lagrangian constraint objective; distinct from reward.
      - hard_violation_rate: fraction of ACTUALLY-PLAYED steps with a hard
        violation (denominator = real episode length, not max_steps, so fast
        successes are not unfairly deflated).
      - time_to_first_violation: step index of first hard violation (max_steps
        if no violation).
      - mean_fcsd_min: worst-constraint satisfaction degree (higher = safer).
      - success_rate: terminal success flag.
    """
    rewards, cost_returns, viol_rates, fcsd_mins, ttv, success_rates = (
        [], [], [], [], [], []
    )
    for _ in range(episodes):
        obs, info = eval_env.reset()
        ep_reward, ep_cost, ep_viol = 0.0, 0.0, 0
        ep_fmin, ep_success, ep_ttv = [], 0, eval_env.max_steps
        ep_len = eval_env.max_steps
        for t in range(eval_env.max_steps):
            a = agent.select_action(obs, deterministic=True)
            obs, info, done = eval_env.step(a)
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


# Fixed seed for the evaluation set so every agent is scored on identical
# targets / initial poses. Kept distinct from the training seed.
EVAL_SEED = 12345


def build_eval_env(scenario: str) -> object:
    """Fresh env on a fixed seed for paired evaluation across agents."""
    eval_env, _ = make_arm_env(seed=EVAL_SEED, **ARM_SCENARIOS[scenario])
    return eval_env


def _git_hash() -> str:
    """Short git commit hash for reproducibility; 'unknown' if unavailable."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True).strip()
        return out
    except Exception:  # noqa: BLE001
        return "unknown"


def train_off_policy(agent, env, steps: int, warmup: int, batch_size: int) -> Dict:
    obs, _ = env.reset()
    obs_dim, act_dim = len(obs), len(env.action_high)
    buf = ReplayBuffer(obs_dim, act_dim, max_size=50000, device=agent.device)
    n_updates = 0
    last = {}
    t0 = time.time()
    for step in range(steps):
        a = agent.select_action(obs)
        next_obs, info, done = env.step(a)
        # Time-limit truncation (current_step >= max_steps without success)
        # must NOT zero the value target: pass done=0 to the buffer so the
        # critic bootstraps V(next_obs). Only genuine terminal states (success)
        # get done=1. This matches the OmniSafe adapter's terminated/truncated
        # split and avoids biased Q near the horizon.
        terminal = bool(info.info.get("success", False))
        buf.add(obs, a, float(info.reward), next_obs, terminal,
                fcsd=float(info.fcsd),
                fcsd_min=float(info.fcsd_min),
                constraint_cost=float(info.constraint_violation))
        obs = next_obs
        if done:
            obs, _ = env.reset()
        if buf.size >= warmup:
            last = agent.update(buf.sample(batch_size), step)
            n_updates += 1
    return {"n_updates": n_updates, "wall_s": round(time.time() - t0, 1),
            "last_metrics": {k: float(v) for k, v in last.items()}}


def train_on_policy(agent, env, steps: int, rollout_len: int) -> Dict:
    obs, _ = env.reset()
    n_updates = 0
    last = {}
    t0 = time.time()
    for step in range(steps):
        a = agent.select_action(obs)
        next_obs, info, done = env.step(a)
        agent.store_reward_and_done(
            float(info.reward), float(info.constraint_violation), done)
        obs = next_obs
        if done:
            obs, _ = env.reset()
        if (step + 1) % rollout_len == 0:
            last = agent.update({}, step)
            n_updates += 1
    return {"n_updates": n_updates, "wall_s": round(time.time() - t0, 1),
            "last_metrics": {k: float(v) for k, v in last.items()}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agents", default=",".join(OFF_POLICY))
    p.add_argument("--scenarios", default="AR1,AR2,AR3",
                   help="AR1=baseline, AR2=tight limits, AR3=high vel; "
                        "AR4=obs noise, AR5=action delay (RQ2 robustness)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--rollout-len", type=int, default=2048)
    p.add_argument("--cvar-weight", type=float, default=0.0,
                   help="If >0, enables fuzzy-CVaR in hfg_sac (RQ3 run).")
    p.add_argument("--no-fuzzy-lagrangian", action="store_true",
                   help="RQ4 ablation: disable upper fuzzy-Lagrangian safety layer (-FuzzyCon).")
    p.add_argument("--no-expert-rules", action="store_true",
                   help="RQ4 ablation: disable expert-rule TSK initialization (-FuzzyKnow).")
    p.add_argument("--no-alpha-gate", action="store_true",
                   help="Ablation B: disable constraint-gated auto-alpha (freeze entropy under constraint pressure).")
    p.add_argument("--kr-radius", type=float, default=0.0,
                   help="Ablation E: enable KR-Dual W2 worst-case cost-critic bonus with given initial radius (e.g. 0.1).")
    p.add_argument("--learn-membership", action="store_true",
                   help="Ablation F: enable MembershipAdapter (learnable sigmoid anchors) with L2 reg toward expert priors.")
    # Default CPU: arm env 256x256 MLP + NumPy rollout benefits more from
    # parallel CPU workers than from CUDA on this laptop GPU.
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="outputs/experiments")
    args = p.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device)

    agents = args.agents.split(",")
    scenarios = args.scenarios.split(",")
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for scenario in scenarios:
        for seed in args.seeds:
            for agent_name in agents:
                key = f"{scenario}/{agent_name}/seed{seed}"
                print(f"[run] {key}", flush=True)
                try:
                    set_seed(seed)
                    env, arm_cfg = make_arm_env(
                        seed=seed, **ARM_SCENARIOS[scenario])
                    env.seed(seed)
                    cfg = build_cfg(
                        arm_cfg, device, args.cvar_weight,
                        not args.no_fuzzy_lagrangian,
                        not args.no_expert_rules,
                        use_alpha_gate=not args.no_alpha_gate,
                        kr_radius=args.kr_radius,
                        learn_membership=args.learn_membership,
                    )
                    agent = make_agent(
                        agent_name, cfg, len(env.reset()[0]),
                        len(env.action_high), env.action_high, device)
                    agent.train()
                    if agent_name in ON_POLICY:
                        train_info = train_on_policy(
                            agent, env, args.steps, args.rollout_len)
                    else:
                        train_info = train_off_policy(
                            agent, env, args.steps, args.warmup, args.batch_size)
                    # Paired, deterministic evaluation on a fixed-seed env.
                    agent.eval()
                    eval_env = build_eval_env(scenario)
                    eval_stats = evaluate(
                        eval_env, agent, fcsd_target=arm_cfg.fcsd_target)
                    cell = {
                        "agent": agent_name, "scenario": scenario, "seed": seed,
                        "device": device, **train_info, "eval": eval_stats,
                        "config": cfg.to_dict(),
                        "git_hash": _git_hash(),
                    }
                    with open(
                        os.path.join(args.out_dir,
                                     f"{scenario}_{agent_name}_seed{seed}.json"),
                        "w", encoding="utf-8") as f:
                        json.dump(cell, f, indent=2, ensure_ascii=False)
                    rows.append(cell)
                    print(
                        f"  ok reward={eval_stats['mean_reward']:.1f}±{eval_stats['std_reward']:.1f} "
                        f"cost={eval_stats['episodic_cost_return']:.2f} "
                        f"viol={eval_stats['hard_violation_rate']:.3f} "
                        f"ttv={eval_stats['time_to_first_violation']:.0f} "
                        f"fcsd={eval_stats['mean_fcsd_min']:.3f} "
                        f"succ={eval_stats['success_rate']:.2f} "
                        f"({train_info['wall_s']}s)", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"  FAIL {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()

    # Aggregate summary CSV. Every metric is reported as mean +/- std across
    # seeds (ddof=1 for small-n dispersion), not just reward.
    csv_path = os.path.join(args.out_dir, "summary.csv")
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["agent"], r["scenario"])].append(r)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agent", "scenario", "seeds",
                    "mean_reward", "reward_std",
                    "episodic_cost", "cost_std",
                    "hard_viol_rate", "viol_std",
                    "time_to_violation",
                    "mean_fcsd", "fcsd_std",
                    "success_rate", "success_std"])
        for (agent, sc), cells in sorted(grouped.items()):
            rewards = [c["eval"]["mean_reward"] for c in cells]
            costs = [c["eval"]["episodic_cost_return"] for c in cells]
            viols = [c["eval"]["hard_violation_rate"] for c in cells]
            ttv = [c["eval"]["time_to_first_violation"] for c in cells]
            fcsds = [c["eval"]["mean_fcsd_min"] for c in cells]
            succs = [c["eval"]["success_rate"] for c in cells]
            n = len(cells)
            w.writerow([
                agent, sc, n,
                f"{np.mean(rewards):.2f}", f"{np.std(rewards, ddof=1):.2f}",
                f"{np.mean(costs):.3f}", f"{np.std(costs, ddof=1):.3f}",
                f"{np.mean(viols):.4f}", f"{np.std(viols, ddof=1):.4f}",
                f"{np.mean(ttv):.1f}",
                f"{np.mean(fcsds):.4f}", f"{np.std(fcsds, ddof=1):.4f}",
                f"{np.mean(succs):.2f}", f"{np.std(succs, ddof=1):.2f}",
            ])
            if n < 5:
                print(f"  WARN {agent}/{sc}: only {n} seeds (expected 5)")
    print(f"\nSummary written to {csv_path}")


if __name__ == "__main__":
    main()

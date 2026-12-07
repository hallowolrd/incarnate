"""Arm smoke test: quick end-to-end run of each algorithm on AR1.

Validates the migrated hfg_arm pipeline (env -> shield -> shaper -> agents)
before launching full experiments.
run a short budget, print per-agent eval metrics, exit non-zero on NaN/Inf.

Usage:
    python -m run.smoke_arm --steps 2000 --agents hfg_sac,sac,safe_sac,cvar_ppo
"""
from __future__ import annotations

import os

if os.environ.get("OMP_NUM_THREADS") is None:
    os.environ["OMP_NUM_THREADS"] = "4"
if os.environ.get("MKL_NUM_THREADS") is None:
    os.environ["MKL_NUM_THREADS"] = "4"
os.environ.setdefault("OMP_DYNAMIC", "FALSE")

import argparse
import math

import torch

from hfg_arm.algorithms import make_agent
from hfg_arm.buffers.replay_buffer import ReplayBuffer
from hfg_arm.env.arm_env import make_arm_env, unified_step_cost
from hfg_arm.utils.config import (
    AlgorithmConfig,
    FuzzyConfig,
    HFGConfig,
)
from hfg_arm.utils.seed import set_seed

OFF_POLICY = ["sac", "safe_sac", "fuzzy_sac", "hfg_sac", "csac_lb", "wcsac",
              "cbf_shield", "binary_cost_sac"]
ON_POLICY = ["cvar_ppo"]


def evaluate(env, agent, episodes: int = 3, fcsd_target: float = 0.9) -> dict:
    rewards, cost_returns, viols, fmins, succs = [], [], [], [], []
    for _ in range(episodes):
        obs, info = env.reset()
        ep_reward, ep_cost, ep_viol = 0.0, 0.0, 0
        ep_fmin, ep_succ = [], 0
        for _ in range(env.max_steps):
            a = agent.select_action(obs, deterministic=True)
            obs, info, done = env.step(a)
            ep_reward += float(info.reward)
            ep_cost += max(fcsd_target - float(info.fcsd_min), 0.0)
            if info.hard_violated:
                ep_viol += 1
            ep_fmin.append(info.fcsd_min)
            if done:
                if info.info.get("success", False):
                    ep_succ = 1
                break
        n = env.max_steps
        rewards.append(ep_reward / n)
        cost_returns.append(ep_cost)
        viols.append(ep_viol / n)
        fmins.append(float(sum(ep_fmin) / max(len(ep_fmin), 1)))
        succs.append(ep_succ)
    return {
        "mean_reward": float(sum(rewards) / len(rewards)),
        "episodic_cost_return": float(sum(cost_returns) / len(cost_returns)),
        "hard_violation_rate": float(sum(viols) / len(viols)),
        "mean_fcsd_min": float(sum(fmins) / len(fmins)),
        "success_rate": float(sum(succs) / len(succs)),
    }


def run_one(agent_name: str, steps: int, seed: int, device: str) -> dict:
    set_seed(seed)
    env, arm_cfg = make_arm_env(seed=seed)
    env.seed(seed)
    cfg = HFGConfig(
        env=arm_cfg,
        fuzzy=FuzzyConfig(),
        algorithm=AlgorithmConfig(),
        seed=seed,
        device=device,
    )
    agent = make_agent(agent_name, cfg, len(env.reset()[0]),
                       len(env.action_high), env.action_high, device)
    agent.train()

    obs, _ = env.reset()
    obs_dim, act_dim = len(obs), len(env.action_high)
    if agent_name in ON_POLICY:
        for step in range(steps):
            a = agent.select_action(obs)
            next_obs, info, done = env.step(a)
            step_cost = unified_step_cost(
                info.fcsd_min, info.hard_violated, arm_cfg.fcsd_target,
                cfg.fuzzy.hard_violation_cost_weight,
                cfg.fuzzy.soft_violation_cost_weight)
            agent.store_reward_and_done(
                float(info.reward), float(step_cost), done)
            obs = next_obs
            if done:
                obs, _ = env.reset()
            if (step + 1) % 2048 == 0:
                agent.update({}, step)
    else:
        buf = ReplayBuffer(obs_dim, act_dim, max_size=20000, device=device)
        for step in range(steps):
            a = agent.select_action(obs)
            next_obs, info, done = env.step(a)
            buf.add(obs, a, float(info.reward), next_obs, done,
                    fcsd=float(info.fcsd), fcsd_min=float(info.fcsd_min),
                    constraint_cost=float(info.constraint_violation))
            obs = next_obs
            if done:
                obs, _ = env.reset()
            if buf.size >= 1000:
                agent.update(buf.sample(256), step)

    stats = evaluate(env, agent, fcsd_target=arm_cfg.fcsd_target)
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agents", default="hfg_sac,sac,safe_sac,cvar_ppo")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = ("cuda" if (args.device == "auto" and torch.cuda.is_available())
              else "cpu" if args.device == "auto" else args.device)
    ok = True
    for name in args.agents.split(","):
        print(f"[smoke] {name} steps={args.steps} seed={args.seed}", flush=True)
        try:
            s = run_one(name, args.steps, args.seed, device)
            bad = any(math.isnan(v) or math.isinf(v) for v in s.values())
            ok = ok and not bad
            print(f"  -> reward={s['mean_reward']:.2f} cost={s['episodic_cost_return']:.2f} "
                  f"viol={s['hard_violation_rate']:.3f} "
                  f"fcsd_min={s['mean_fcsd_min']:.3f} succ={s['success_rate']:.2f} "
                  f"{'BAD-NAN' if bad else 'ok'}", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            ok = False
            print(f"  -> FAIL {type(e).__name__}: {e}", flush=True)
    print("\nSMOKE " + ("PASS" if ok else "FAIL"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

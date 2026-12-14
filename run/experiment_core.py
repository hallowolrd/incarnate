"""Shared training / evaluation primitives for the hfg_arm experiment runners.

Both ``run_experiments.py`` (serial CLI) and ``run_hfg_parallel.py`` (parallel
subprocess grid) import from here so the training loop, paired evaluation, and
unified per-step cost are defined ONCE. Previously each file inlined its own
copy, which had already drifted (parallel loop fed binary constraint flags to
cvar_ppo and missed the AR2 lambda_max override).

Single-source-of-truth invariants preserved here:
  * Time-limit truncation (episode end without success) must NOT zero the value
    target: off-policy buffer stores ``done=1`` ONLY on genuine terminal
    ``success``; otherwise the critic bootstraps V(next_obs).
  * On-policy (cvar_ppo) receives the same unified per-step cost (UCC) as the
    off-policy cost critics and the OmniSafe adapter.
  * Evaluation is on a FIXED seed (EVAL_SEED=12345), deterministic actions,
    with denominators = real played episode length (not max_steps).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from hfg_arm.algorithms import make_agent
from hfg_arm.buffers.replay_buffer import ReplayBuffer
from hfg_arm.env.arm_env import make_arm_env, unified_step_cost
from hfg_arm.env.scenarios import ARM_SCENARIOS, NON_ENV_SCENARIO_KEYS
from hfg_arm.utils.config import (
    AlgorithmConfig,
    FuzzyConfig,
    HFGConfig,
)
from hfg_arm.utils.seed import set_seed
from run.training_curve import EPOCH_STEPS, EpisodeTracker, TrainingCurveWriter

# Agent registry split (off-policy replay vs on-policy rollout).
OFF_POLICY_AGENTS: List[str] = [
    "sac", "safe_sac", "fuzzy_sac", "hfg_sac", "csac_lb", "wcsac",
    "cbf_shield", "binary_cost_sac",
]
ON_POLICY_AGENTS: List[str] = ["cvar_ppo"]
ALL_AGENTS: List[str] = OFF_POLICY_AGENTS + ON_POLICY_AGENTS

# Fixed seed for the evaluation set, shared across stacks so every agent is
# scored on identical targets / initial poses.
EVAL_SEED: int = 12345


@dataclass(frozen=True)
class CellFlags:
    """Training-knob overrides that both runners accept from CLI."""
    # DEPRECATED (RQ3 cancelled 2026-12-06): keep field for config plumbing,
    # but do NOT set >0 in any production grid. RQ scope is RQ1+RQ2+RQ4.
    cvar_weight: float = 0.0
    use_fuzzy_lagrangian: bool = True
    use_expert_rules: bool = True
    use_alpha_gate: bool = True
    kr_radius: float = 0.0
    learn_membership: bool = False
    lambda_warmup: int = 0
    shaping_final: float = 0.3
    tsk_init: float = 1.0
    use_shield_in_agent: bool = True  # --no-shield flips this OFF
    use_shield_in_env: bool = False  # --env-shield flips this ON
    success_bonus: float = 50.0
    progress_shaping: float = 2.0
    reach_radius: float = 0.20


def _scenario_env_overrides(scenario: str) -> Dict[str, Any]:
    return {
        k: v for k, v in ARM_SCENARIOS[scenario].items()
        if k not in NON_ENV_SCENARIO_KEYS
    }


def _scenario_fuzzy_overrides(scenario: str) -> Dict[str, Any]:
    return {
        k: v for k, v in ARM_SCENARIOS[scenario].items()
        if k in NON_ENV_SCENARIO_KEYS
    }


def build_cell_env(scenario: str, seed: int, flags: CellFlags):
    """Build a training ArmEnv + its ArmEnvConfig for a given scenario/seed."""
    env, arm_cfg = make_arm_env(
        seed=seed,
        **_scenario_env_overrides(scenario),
        success_bonus=flags.success_bonus,
        progress_shaping_coeff=flags.progress_shaping,
        target_reach_radius=flags.reach_radius,
        use_shield=flags.use_shield_in_env,
    )
    env.seed(seed)
    return env, arm_cfg


def build_eval_env(scenario: str, flags: CellFlags):
    """Fresh fixed-seed eval env, paired across agents."""
    return make_arm_env(
        seed=EVAL_SEED,
        **_scenario_env_overrides(scenario),
        target_reach_radius=flags.reach_radius,
        use_shield=flags.use_shield_in_env,
    )[0]


def build_hfg_cfg(arm_cfg, device: str, scenario: str,
                  flags: CellFlags) -> HFGConfig:
    """Compose the HFGConfig used to instantiate any custom-stack agent."""
    kr_kwargs: Dict[str, Any] = {}
    if flags.kr_radius > 0.0:
        kr_kwargs = dict(
            dro_k=1,
            kr_radius=flags.kr_radius,
            kr_radius_final=flags.kr_radius * 0.2,
            kr_radius_decay_steps=30000,
            kr_dynamic_scale=1.0,
        )
    membership_kwargs: Dict[str, Any] = {}
    if flags.learn_membership:
        membership_kwargs = dict(
            learn_membership=True, membership_reg_lambda=1e-3)
    fuzzy_overrides = _scenario_fuzzy_overrides(scenario)
    fuzzy = FuzzyConfig(
        cvar_weight=flags.cvar_weight,
        use_fuzzy_lagrangian=flags.use_fuzzy_lagrangian,
        use_expert_rules=flags.use_expert_rules,
        use_shield=flags.use_shield_in_agent,
        use_alpha_gate=flags.use_alpha_gate,
        lambda_warmup_steps=flags.lambda_warmup,
        reward_shaping_weight_init=flags.tsk_init,
        reward_shaping_weight_final=flags.shaping_final,
        **kr_kwargs, **membership_kwargs, **fuzzy_overrides,
    )
    return HFGConfig(
        env=arm_cfg, fuzzy=fuzzy, algorithm=AlgorithmConfig(),
        seed=arm_cfg.seed, device=device,
    )


def train_off_policy(agent, env, steps: int, warmup: int,
                     batch_size: int = 256,
                     log_dir: Optional[Path] = None,
                     agent_name: str = "",
                     fcsd_target: float = 0.9) -> Dict[str, Any]:
    """Standard off-policy loop with replay buffer.

    Time-limit truncation (``current_step >= max_steps`` without success) is
    stored as ``done=0`` so the critic bootstraps V(next_obs); only genuine
    success gets ``done=1``.

    If ``log_dir`` is given, a ``progress.csv`` aligned to OmniSafe's epoch
    cadence (one row per ``EPOCH_STEPS`` = 5000 env steps) is written next to
    ``done.json``.
    """
    obs, _ = env.reset()
    obs_dim, act_dim = len(obs), len(env.action_high)
    buf = ReplayBuffer(obs_dim, act_dim, max_size=50000, device=agent.device)
    n_updates = 0
    last: Dict[str, float] = {}
    tracker = EpisodeTracker()
    writer = TrainingCurveWriter(log_dir, agent_name) if log_dir else None
    if writer is not None:
        writer.open()
    t0 = time.time()
    for step in range(steps):
        a = agent.select_action(obs)
        next_obs, info, done = env.step(a)
        terminal = bool(info.info.get("success", False))
        step_cost = max(fcsd_target - float(info.fcsd_min), 0.0)
        tracker.step(float(info.reward), step_cost)
        buf.add(obs, a, float(info.reward), next_obs, terminal,
                fcsd=float(info.fcsd),
                fcsd_min=float(info.fcsd_min),
                constraint_cost=float(info.constraint_violation))
        obs = next_obs
        if done:
            tracker.done(success=terminal)
            obs, _ = env.reset()
        if buf.size >= warmup:
            last = agent.update(buf.sample(batch_size), step)
            n_updates += 1
        if writer is not None and (step + 1) % EPOCH_STEPS == 0:
            writer.write_row(step + 1, tracker, last)
    if writer is not None:
        writer.close()
    # Final checkpoint so the trained policy can be re-evaluated post-hoc
    # (e.g. cross-scenario robustness, ablation analysis).
    if log_dir is not None:
        try:
            agent.save(str(log_dir / "checkpoints" / "final"))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] checkpoint save failed: {e}", flush=True)
    return {
        "n_updates": n_updates,
        "wall_s": round(time.time() - t0, 1),
        "last_metrics": {k: float(v) for k, v in last.items()},
    }


def train_on_policy(agent, env, steps: int, rollout_len: int,
                     arm_cfg, fuzzy_cfg,
                     log_dir: Optional[Path] = None,
                     agent_name: str = "") -> Dict[str, Any]:
    """On-policy rollout loop. Feeds the unified per-step cost (UCC)."""
    fcsd_target = arm_cfg.fcsd_target
    hard_w = getattr(fuzzy_cfg, "hard_violation_cost_weight", 1.0)
    soft_w = getattr(fuzzy_cfg, "soft_violation_cost_weight", 1.0)

    obs, _ = env.reset()
    n_updates = 0
    last: Dict[str, float] = {}
    tracker = EpisodeTracker()
    writer = TrainingCurveWriter(log_dir, agent_name) if log_dir else None
    if writer is not None:
        writer.open()
    t0 = time.time()
    for step in range(steps):
        a = agent.select_action(obs)
        next_obs, info, done = env.step(a)
        step_cost = unified_step_cost(
            info.fcsd_min, info.hard_violated, fcsd_target, hard_w, soft_w)
        ep_cost_track = max(fcsd_target - float(info.fcsd_min), 0.0)
        tracker.step(float(info.reward), ep_cost_track)
        agent.store_reward_and_done(
            float(info.reward), float(step_cost), done)
        obs = next_obs
        if done:
            terminal = bool(info.info.get("success", False))
            tracker.done(success=terminal)
            obs, _ = env.reset()
        if (step + 1) % rollout_len == 0:
            last = agent.update({}, step)
            n_updates += 1
        if writer is not None and (step + 1) % EPOCH_STEPS == 0:
            writer.write_row(step + 1, tracker, last)
    if writer is not None:
        writer.close()
    if log_dir is not None:
        try:
            agent.save(str(log_dir / "checkpoints" / "final"))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] checkpoint save failed: {e}", flush=True)
    return {
        "n_updates": n_updates,
        "wall_s": round(time.time() - t0, 1),
        "last_metrics": {k: float(v) for k, v in last.items()},
    }


def paired_eval(eval_env, agent, fcsd_target: float,
                episodes: int = 10) -> Dict[str, float]:
    """Deterministic, paired evaluation. Denominators = real episode length."""
    rewards, cost_returns, viol_rates, fcsd_mins, ttv, success_rates = (
        [], [], [], [], [], [])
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


def run_one_cell(agent_name: str, scenario: str, seed: int,
                 steps: int, flags: CellFlags, device: str,
                 warmup: int = 1000, batch_size: int = 256,
                 rollout_len: int = 2048,
                 eval_episodes: int = 10,
                 log_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Full train+eval cycle for one (agent, scenario, seed) cell.

    Shared by the serial runner and the parallel subprocess runner.
    If ``log_dir`` is given, training-curve rows are written to
    ``<log_dir>/progress.csv`` (OmniSafe-aligned, one row per 5k steps).
    """
    set_seed(seed)
    env, arm_cfg = build_cell_env(scenario, seed, flags)
    cfg = build_hfg_cfg(arm_cfg, device, scenario, flags)
    agent = make_agent(
        agent_name, cfg,
        len(env.reset()[0]), len(env.action_high),
        env.action_high, device)
    agent.train()

    if agent_name in ON_POLICY_AGENTS:
        train_info = train_on_policy(
            agent, env, steps, rollout_len, arm_cfg, cfg.fuzzy,
            log_dir=log_dir, agent_name=agent_name)
    else:
        train_info = train_off_policy(
            agent, env, steps, warmup, batch_size,
            log_dir=log_dir, agent_name=agent_name,
            fcsd_target=arm_cfg.fcsd_target)

    agent.eval()
    eval_env = build_eval_env(scenario, flags)
    eval_stats = paired_eval(eval_env, agent, arm_cfg.fcsd_target,
                             episodes=eval_episodes)
    return {
        "agent": agent_name, "scenario": scenario, "seed": seed,
        "device": device, **train_info, "eval": eval_stats,
        "config": cfg.to_dict(),
    }

"""Speed probe: CPU vs GPU for hfg_arm training.

Runs three benchmarks and reports timing:
1. Torch matmul (raw GPU/CPU throughput)
2. hfg_sac actor+critic forward+backward (per-update cost)
3. Full SAC training step (replay sample -> critic -> actor -> update)

Usage:
    .venv-omnisafe/Scripts/python.exe -m run.probe_speed          # CPU
    ~/venvs/torch-gpu/Scripts/python.exe -m run.probe_speed       # GPU
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch


def bench_matmul(device: str, n: int = 4096, iters: int = 100) -> float:
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    # warmup
    for _ in range(5):
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000  # ms


def bench_actor_critic(device: str, iters: int = 2000) -> float:
    """Simulate hfg_sac update: actor sample + twin Q + backward."""
    obs_dim, act_dim, hidden = 11, 3, 256
    actor = torch.nn.Sequential(
        torch.nn.Linear(obs_dim, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, act_dim * 2),
    ).to(device)
    critic = torch.nn.Sequential(
        torch.nn.Linear(obs_dim + act_dim, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, 1),
    ).to(device)
    opt = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=3e-4)

    batch = 256
    obs = torch.randn(batch, obs_dim, device=device)
    act = torch.randn(batch, act_dim, device=device)
    # warmup
    for _ in range(10):
        opt.zero_grad()
        q = critic(torch.cat([obs, act], dim=-1))
        loss = q.mean() - actor(obs).mean()
        loss.backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad()
        q = critic(torch.cat([obs, act], dim=-1))
        loss = q.mean() - actor(obs).mean()
        loss.backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000  # ms


def bench_env_step(device: str, iters: int = 5000) -> float:
    """ArmEnv step is numpy (CPU-bound); measure stepping + action sampling."""
    sys.path.insert(0, "src")
    from hfg_arm.env.arm_env import make_arm_env
    from hfg_arm.algorithms.sac import SAC
    from hfg_arm.utils.config import HFGConfig, ArmEnvConfig, FuzzyConfig, AlgorithmConfig

    env, acfg = make_arm_env(seed=0)
    cfg = HFGConfig(env=acfg, fuzzy=FuzzyConfig(), algorithm=AlgorithmConfig(), device=device)
    agent = SAC(cfg, 11, 3, env.action_high, device)

    obs, _ = env.reset()
    # warmup
    for _ in range(50):
        a = agent.select_action(obs)
        obs, _, _ = env.step(a)

    t0 = time.perf_counter()
    for _ in range(iters):
        a = agent.select_action(obs)
        obs, _, _ = env.step(a)
    return (time.perf_counter() - t0) / iters * 1000  # ms per step


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | device={device}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    mm_ms = bench_matmul(device)
    print(f"matmul 4096x4096: {mm_ms:.2f} ms/iter", flush=True)

    ac_ms = bench_actor_critic(device)
    print(f"actor+critic fwd+bwd (batch=256): {ac_ms:.3f} ms/update", flush=True)

    env_ms = bench_env_step(device)
    print(f"env step + action: {env_ms:.3f} ms/step", flush=True)

    # Estimate 60k-step wall time
    # Assume 1 update per env step after warmup (1000 steps)
    # per step cost = env_step + (1/256)*update (rough)
    est_per_step = env_ms + ac_ms / 256
    est_60k = est_per_step * 60000 / 1000 / 60  # minutes
    print(f"\nestimated 60k-step wall: {est_60k:.1f} min/cell", flush=True)
    print(f"estimated 180-cell grid: {est_60k * 180 / 60:.1f} hours", flush=True)


if __name__ == "__main__":
    main()

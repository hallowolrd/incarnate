"""Training-curve CSV writer aligned to OmniSafe progress.csv format.

Every seed-cell gets a ``progress.csv`` next to ``done.json`` with rows
sampled every ``EPOCH_STEPS`` (default 5000) — matching OmniSafe's epoch
cadence so downstream plotting scripts can treat both stacks uniformly.

Column names mirror OmniSafe's convention:
  Metrics/EpRet, Metrics/EpCost, Metrics/EpLen,
  Train/Epoch, TotalEnvSteps,
  Loss/Loss_pi, Loss/Loss_reward_critic, Loss/Loss_cost_critic,
  Value/reward, Value/cost,
  Misc/Alpha, Misc/Lambda_star,
  Time/Total, Time/Epoch, Time/FPS

HFG-specific extra columns (only populated when the agent returns them):
  Misc/ShapingWeight, Misc/ShieldHinge, Misc/FcsdMa, Misc/LambdaPinned,
  Misc/FuzzyLoss, Misc/ShapingDelta.
"""
from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

EPOCH_STEPS: int = 5000
WINDOW_EPISODES: int = 10  # rolling window for Metrics/EpRet/EpCost/EpLen

# Canonical column order (OmniSafe-aligned). Agent-specific columns are
# appended at the end so the first N columns are always present.
BASE_COLUMNS: List[str] = [
    "Metrics/EpRet", "Metrics/EpCost", "Metrics/EpLen",
    "Train/Epoch", "TotalEnvSteps",
    "Loss/Loss_pi", "Loss/Loss_reward_critic", "Loss/Loss_cost_critic",
    "Value/reward", "Value/cost",
    "Misc/Alpha", "Misc/Lambda_star",
    "Time/Total", "Time/Epoch", "Time/FPS",
]

HFG_EXTRA_COLUMNS: List[str] = [
    "Misc/ShapingWeight", "Misc/ShieldHinge", "Misc/FcsdMa",
    "Misc/LambdaPinned", "Misc/FuzzyLoss", "Misc/ShapingDelta",
]

# Map agent.update() return keys -> omnisafe column name.
# Missing keys are written as empty string.
UPDATE_KEY_MAP: Dict[str, str] = {
    # off-policy SAC family
    "actor_loss": "Loss/Loss_pi",
    "critic_loss": "Loss/Loss_reward_critic",
    "cost_critic_loss": "Loss/Loss_cost_critic",
    "alpha": "Misc/Alpha",
    "lambda": "Misc/Lambda_star",
    "lambda_val": "Misc/Lambda_star",
    # on-policy cvar_ppo
    "policy_loss": "Loss/Loss_pi",
    "value_loss": "Loss/Loss_reward_critic",
    "cost_value_loss": "Loss/Loss_cost_critic",
    # hfg_sac extras
    "shaping_weight": "Misc/ShapingWeight",
    "shield_penalty": "Misc/ShieldHinge",
    "fcsd_ma": "Misc/FcsdMa",
    "lambda_pinned": "Misc/LambdaPinned",
    "fuzzy_loss": "Misc/FuzzyLoss",
    "shaping_delta_mean": "Misc/ShapingDelta",
}


@dataclass
class EpisodeTracker:
    """Accumulates per-step reward/cost and flushes completed episodes."""
    ep_reward: float = 0.0
    ep_cost: float = 0.0
    ep_len: int = 0
    completed: Deque[Dict[str, float]] = field(default_factory=lambda: deque(maxlen=WINDOW_EPISODES))

    def step(self, reward: float, cost: float) -> None:
        self.ep_reward += reward
        self.ep_cost += cost
        self.ep_len += 1

    def done(self, success: bool = False) -> None:
        """Call when env signals episode termination (success or truncation)."""
        self.completed.append({
            "reward": self.ep_reward,
            "cost": self.ep_cost,
            "len": float(self.ep_len),
            "success": float(success),
        })
        self.ep_reward = 0.0
        self.ep_cost = 0.0
        self.ep_len = 0

    def mean(self, key: str) -> Optional[float]:
        if not self.completed:
            return None
        return sum(e[key] for e in self.completed) / len(self.completed)


class TrainingCurveWriter:
    """Writes progress.csv rows at every EPOCH_STEPS boundary.

    Usage:
        writer = TrainingCurveWriter(log_dir, agent_name="hfg_sac")
        writer.open()
        # inside training loop:
        tracker.step(reward, cost)
        if env_done: tracker.done(success)
        if step % EPOCH_STEPS == 0:
            writer.write_row(step, tracker, update_metrics)
        writer.close()
    """

    def __init__(self, log_dir: Path, agent_name: str,
                 epoch_steps: int = EPOCH_STEPS) -> None:
        self.log_dir = Path(log_dir)
        self.agent_name = agent_name
        self.epoch_steps = epoch_steps
        self._t0: float = time.time()
        self._last_t: float = self._t0
        self._f = None
        self._writer = None
        self._columns: List[str] = []

    def open(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / "progress.csv"
        # HFG extras are included unconditionally — they're empty for agents
        # that don't produce them, which is fine for CSV consumers.
        self._columns = BASE_COLUMNS + HFG_EXTRA_COLUMNS
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._f, fieldnames=self._columns)
        self._writer.writeheader()
        self._f.flush()

    def write_row(self, step: int, tracker: EpisodeTracker,
                  update_metrics: Dict[str, Any]) -> None:
        if self._writer is None:
            return
        now = time.time()
        row: Dict[str, Any] = {c: "" for c in self._columns}

        # --- episode-level metrics (rolling window) ---
        ep_ret = tracker.mean("reward")
        ep_cost = tracker.mean("cost")
        ep_len = tracker.mean("len")
        row["Metrics/EpRet"] = f"{ep_ret:.4f}" if ep_ret is not None else ""
        row["Metrics/EpCost"] = f"{ep_cost:.4f}" if ep_cost is not None else ""
        row["Metrics/EpLen"] = f"{ep_len:.1f}" if ep_len is not None else ""

        # --- step counter ---
        epoch = step // self.epoch_steps
        row["Train/Epoch"] = str(epoch)
        row["TotalEnvSteps"] = str(step)

        # --- update metrics (agent.update() return dict) ---
        for k, v in update_metrics.items():
            col = UPDATE_KEY_MAP.get(k)
            if col is None:
                continue
            try:
                row[col] = f"{float(v):.6f}"
            except (TypeError, ValueError):
                row[col] = str(v)

        # --- timing ---
        total_s = now - self._t0
        epoch_s = now - self._last_t
        fps = step / total_s if total_s > 0 else 0.0
        row["Time/Total"] = f"{total_s:.2f}"
        row["Time/Epoch"] = f"{epoch_s:.2f}"
        row["Time/FPS"] = f"{fps:.1f}"
        self._last_t = now

        self._writer.writerow(row)
        self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None
            self._writer = None

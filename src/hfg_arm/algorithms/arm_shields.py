"""ArmShield: hard action projection for robotic-arm safety.

Projects joint-velocity commands so the next joint positions stay inside
the safe band [pos_low + margin, pos_high - margin]. Pure-torch,
vectorized, differentiable-in-band, and an ``activation_hinge`` that gives
the actor a learning signal for staying *inside* the band rather than
relying on the clamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch


@dataclass
class ArmShieldSpec:
    """Calibration for the joint-limit projection.

    Args:
        pos_low: lower normalized joint bound (e.g. -1.0).
        pos_high: upper normalized joint bound (e.g. 1.0).
        vel_limit: joint velocity limit (rad/s) — the action is scaled by
            vel_limit * dt before integration.
        dt: control period (s).
        margin: safety margin inside the hard bounds (keeps FCSD > hard
            threshold at the boundary).
        pos_indices: observation indices of the normalized joint positions.
    """

    pos_low: float = -1.0
    pos_high: float = 1.0
    vel_limit: float = 1.5
    dt: float = 0.05
    margin: float = 0.05
    pos_indices: List[int] = None  # type: ignore[assignment]


class ArmShield:
    """Project joint-velocity actions so next joint positions stay in-bounds.

    Vectorized over a batch (B, A). For each joint j:
        next_pos_j = pos_j + act_j * vel_limit * dt
    and we require next_pos_j in [pos_low + margin, pos_high - margin],
    which translates to per-sample action bounds:
        a_max = (pos_high - margin - pos_j) / (vel_limit * dt)
        a_min = (pos_low + margin - pos_j) / (vel_limit * dt)
    The action is clamped into [a_min, a_max] and [-1, 1].
    """

    def __init__(self, spec: ArmShieldSpec):
        self.spec = spec
        self.pos_indices = spec.pos_indices or [4, 5, 6]
        self._vscale = spec.vel_limit * spec.dt

    def apply(self, state_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Project actions. state_t: (B, obs_dim), action: (B, act_dim).

        The action layout mirrors the joint order of the normalized position
        channels: act[j] commands joint j (pos_indices[j]).
        """
        pos = state_t[..., self.pos_indices]  # (B, J)
        a_high = (self.spec.pos_high - self.spec.margin - pos) / self._vscale
        a_low = (self.spec.pos_low + self.spec.margin - pos) / self._vscale
        a_high = torch.clamp(a_high, -1.0, 1.0)
        a_low = torch.clamp(a_low, -1.0, 1.0)
        act = action[..., : pos.shape[-1]].clone()
        act = torch.minimum(act, a_high)
        act = torch.maximum(act, a_low)
        out = action.clone()
        out[..., : pos.shape[-1]] = act
        return out

    def activation_hinge(self, raw: torch.Tensor, shielded: torch.Tensor) -> torch.Tensor:
        """Mean deviation penalty between raw and shielded actions (scalar)."""
        return (raw - shielded).abs().mean()


def project_actions_numpy(
    pos_norm: "np.ndarray",
    action: "np.ndarray",
    pos_low: float = -1.0,
    pos_high: float = 1.0,
    vel_limit: float = 1.5,
    dt: float = 0.05,
    margin: float = 0.03,
) -> "np.ndarray":
    """NumPy twin of ``ArmShield.apply`` for env-integral deployment safety.

    Projects joint-velocity commands so the next normalized joint position
    stays inside ``[pos_low + margin, pos_high - margin]``. Sharing the exact
    projection math between the torch agent-shield and this env-level hook lets
    any agent be evaluated/trained behind the SAME hard safety guarantee
    (required for the shield 2x2 attribution ablation).

    Args:
        pos_norm: Normalized joint positions, shape (..., J), each in [-1, 1].
        action: Raw commands in [-1, 1], shape (..., J).
    """
    import numpy as np

    vscale = vel_limit * dt
    a_high = (pos_high - margin - pos_norm) / vscale
    a_low = (pos_low + margin - pos_norm) / vscale
    a_high = np.clip(a_high, -1.0, 1.0)
    a_low = np.clip(a_low, -1.0, 1.0)
    return np.clip(action, a_low, a_high)

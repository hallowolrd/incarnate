"""CBF-Shield baseline: train naively, overlay shield only at deployment.

This baseline mimics the AEGIS / CBF-filtering paradigm:
  1. Train a policy with standard Lagrangian safety (no shield projection
     during training, no hinge penalty — the policy never learns to stay
     inside the safe band).
  2. At deployment (select_action), apply ArmShield to project the raw
     action so next joint positions stay in-bounds.

The key contrast with HFG-SAC:
  - HFG-SAC applies the shield to *every* action (training critic targets,
    actor updates, and select_action) AND adds a hinge penalty so the
    actor learns to stay in-band on its own.
  - CBF-Shield applies the shield *only* at inference, with no training-time
    signal. The shield is a pure safety filter, not a learning aid.

This mirrors the SafeLIBERO finding that CBF filtering (AEGIS) reduces
task success rate while still failing to guarantee safety.
"""

from __future__ import annotations

import numpy as np
import torch

from .base_agent import register_agent
from .safe_sac import SafeSAC
from .arm_shields import ArmShield, ArmShieldSpec


@register_agent("cbf_shield")
class CBFShield(SafeSAC):
    """Safe-SAC + post-hoc ArmShield at deployment time only."""

    def __init__(self, cfg, obs_dim, act_dim, action_space_high, device):
        super().__init__(cfg, obs_dim, act_dim, action_space_high, device)
        e = cfg.env
        # Shield for deployment-time projection only.
        self._shield = ArmShield(
            ArmShieldSpec(
                pos_low=-1.0,
                pos_high=1.0,
                vel_limit=float(e.joint_velocity_limit),
                dt=float(e.dt),
                margin=0.05,
                pos_indices=[4, 5, 6],
            )
        )

    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> np.ndarray:
        state_t = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            action, _, _ = self.actor.sample(state_t, deterministic=deterministic)
            # Deployment-time shield projection (AEGIS-style).
            action = self._shield.apply(state_t, action)
            out = (action * self.action_space_high).cpu().numpy()
        return out[0]

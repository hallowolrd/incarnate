"""BinaryCost-SAC ablation: HFG-SAC with binary (vs. fuzzy) per-step cost.

This ablation isolates the contribution of the continuous FCSD safety signal.
Everything else is identical to HFGSAC: same cost critic, same Lagrange
multiplier, same TSK expert shaping, same ArmShield, same hinge penalty.
The only difference is the per-step cost fed into the cost-critic target:
    Default HFG:  c_t = 1{hard} * 1.0 + (1 - 1{hard}) * 0.1 * max(fcsd_target - fcsd_min, 0)
    BinaryCost:   c_t = 1{hard}    (1.0 when fcsd_min < threshold, else 0.0)

This mirrors what standard CMDP/Lagrangian methods (SafeVLA, CPO, SAC-Lag)
use — a binary violation signal with no gradient in the near-boundary region.
"""

from __future__ import annotations

import torch

from .base_agent import register_agent
from .hfg_sac import HFGSAC


@register_agent("binary_cost_sac")
class BinaryCostSAC(HFGSAC):
    """HFG-SAC with binary per-step cost (no FCSD deficit gradient)."""

    def _compute_per_step_cost(
        self, fcsd_min: torch.Tensor, fcsd_target: float
    ) -> torch.Tensor:
        """Binary cost: 1.0 on hard violation, 0.0 otherwise.

        This is the standard CMDP signal — it provides zero gradient in the
        soft (near-boundary) region, which is exactly what this ablation
        aims to measure.
        """
        hard_mask = (fcsd_min < self._hard_thresh).float()
        return hard_mask.detach()

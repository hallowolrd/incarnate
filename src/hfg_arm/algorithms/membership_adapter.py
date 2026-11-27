"""Learnable fuzzy-membership parameter adapter (RQ6).

Each fuzzy constraint has a sigmoid anchor ``(threshold, width, slope)``.
This module holds those parameters as a flat tensor so they can be optimized
end-to-end with a small L2 anchor pull toward the expert priors.

The adapter does NOT touch the env-side FCSD computation by itself: the
training loop must call ``HFGSAC.sync_membership_to_env(env)`` at episode
boundaries to push the current params into the env's FuzzyConstraintSet.
Without that push, the learned params receive only their own L2 gradient
and the env keeps using frozen expert priors.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MembershipAdapter(nn.Module):
    """Flat learnable vector of sigmoid anchors with an L2 expert anchor.

    Args:
        expert_params: Flat tensor of shape ``(3 * num_constraints,)`` laid out
            as ``[threshold_0, width_0, slope_0, threshold_1, width_1, slope_1, ...]``.
        reg_lambda: L2 weight pulling ``params`` toward ``expert_params``.
    """

    def __init__(self, expert_params: torch.Tensor, reg_lambda: float = 0.0) -> None:
        super().__init__()
        self.reg_lambda = float(reg_lambda)
        self.expert_params = expert_params.detach().clone()
        self.register_buffer("expert_params_buf", self.expert_params)
        # Learnable copy. Positivity of width/slope is enforced at consume time
        # (clamp), so the optimizer sees an unconstrained parameter.
        self.params = nn.Parameter(self.expert_params.detach().clone())

    def regularization_penalty(self) -> torch.Tensor:
        """L2 distance between current params and expert priors."""
        if self.reg_lambda <= 0.0:
            return torch.zeros((), device=self.params.device)
        return self.reg_lambda * ((self.params - self.expert_params_buf) ** 2).sum()

"""Unified budget dual (UCC) — the single lambda update used by every
constraint-sensitive algorithm in this repo.

Replaces two divergent schemes that made cross-algorithm comparison invalid:

  * ``FuzzyLagrangian`` (HFG-SAC): multiplicative ``lambda *= exp(lr * rate)``
    driven by the *whole replay buffer*, so stale saturated transitions pinned
    lambda at ``lambda_max`` within ~2k updates.
  * OmniSafe defaults: ``lambda_lr = 1e-5`` on a raw Adam parameter, so lambda
    moved < 0.1% over the whole run and the constraint was effectively off.

Both are replaced by a single episode-budget dual:

    lambda <- clip(lambda + eta * (J_c_hat - d) / max(d, eps), 0, cap)

where ``J_c_hat`` is the mean *episode* cost of recent rollouts (the same
quantity OmniSafe feeds into ``Lagrange.update_lagrange_multiplier``), ``d`` is
the per-episode budget, and ``eta`` is the dual learning rate.

Design notes
------------
* Episode-level, not minibatch-level: a per-step violation rate is a different
  random variable than the episode cost, and mixing them is what made HFG-SAC
  unrecoverable once bad samples entered the buffer.
* Recent window, not the full buffer: the dual must track the *current*
  policy, otherwise lambda can never come back down.
* Relative error (divide by ``d``): eta stays transferable across scenarios and
  across budgets, so the same 0.02 works for d=0.5 and d=4.0.
* ``cap`` is a numerical guard, not a tuning knob. If lambda sits at the cap the
  budget is infeasible: fix ``d``, do not raise the cap.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np


class BudgetLagrangian:
    """Episode-budget dual ascent with a recent-cost window."""

    def __init__(
        self,
        cost_budget: float = 1.0,
        eta: float = 0.05,
        lambda_init: float = 1.0,
        lambda_cap: float = 30.0,
        window: int = 20,
        grad_clip: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        if cost_budget <= 0:
            raise ValueError("cost_budget must be positive")
        self.cost_budget = float(cost_budget)
        self.eta = float(eta)
        self.lambda_cap = float(lambda_cap)
        self.grad_clip = float(grad_clip)
        self.eps = float(eps)
        self._lam = float(np.clip(lambda_init, 0.0, lambda_cap))
        self._window: Deque[float] = deque(maxlen=window)

    # -- episode bookkeeping ------------------------------------------------
    def observe_episode(self, episode_cost: float) -> None:
        """Record the total cost of one finished episode."""
        self._window.append(float(episode_cost))

    def observe_step(self, per_step_cost: float, done: float) -> float:
        """Accumulate a per-step cost; returns the episode total on ``done``."""
        self._acc = getattr(self, "_acc", 0.0) + float(per_step_cost)
        if done:
            total = self._acc
            self._acc = 0.0
            self.observe_episode(total)
            return total
        return 0.0

    # -- dual update --------------------------------------------------------
    @property
    def lambda_val(self) -> float:
        return self._lam

    @property
    def mean_episode_cost(self) -> Optional[float]:
        if not self._window:
            return None
        return float(np.mean(self._window))

    def update(self) -> float:
        """One dual ascent step. No-op until at least one episode is seen."""
        j_c = self.mean_episode_cost
        if j_c is None:
            return self._lam
        grad = (j_c - self.cost_budget) / max(self.cost_budget, self.eps)
        # Clipping is not cosmetic. Early in training J_c can be ~40x the
        # budget; an unclipped gradient moves lambda by 0.8 per update and the
        # dual overshoots far past the value the actor can survive, after which
        # the slow symmetric decay leaves lambda pinned high -- exactly the
        # failure mode that killed HFG-SAC at lambda_max=10.
        grad = float(np.clip(grad, -self.grad_clip, self.grad_clip))
        self._lam = float(
            np.clip(self._lam + self.eta * grad, 0.0, self.lambda_cap)
        )
        return self._lam

    # -- diagnostics --------------------------------------------------------
    def status(self) -> dict:
        j_c = self.mean_episode_cost
        return {
            "lambda": self._lam,
            "lambda_at_cap": bool(self._lam >= self.lambda_cap - 1e-6),
            "lambda_at_zero": bool(self._lam <= 1e-6),
            "mean_ep_cost": j_c,
            "budget": self.cost_budget,
            # calibration is healthy when cost tracks the budget within 30%
            "calibrated": bool(
                j_c is not None and abs(j_c - self.cost_budget) <= 0.3 * self.cost_budget
            ),
        }
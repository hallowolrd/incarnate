"""WCSAC baseline — Worst-Case Soft Actor-Critic (CVaR on COST, not reward).

Risk-sensitive constrained SAC: actor maximizes

    J_actor = alpha * log pi - Q_reward - lambda * CVaR_alpha(C_hat)

where ``C_hat`` is a twin-Q cost critic trained on per-step FCSD deficit
(same Bellman target as CSAC-LB / Safe-SAC), ``CVaR_alpha`` is the
conditional value-at-risk of the cost-return distribution over the batch,
and ``lambda`` is a log-space Lagrangian multiplier driven by the per-step
budget rho.

Calibration history (root-cause fix 2026-12-05):
- Original WCSAC applied CVaR to the *reward* Q, with no cost channel at
  all — it was not a constrained method, just a conservative-reward SAC.
  That produced "safe-looking" entropy collapse but did nothing for fcsd.
- Fix: introduce cost critic + dual multiplier; the CVaR anchor ``eta``
  now targets the cost distribution (alpha-quantile of C_hat over the
  batch) so the actor sees worst-case soft-cost tail risk.
- Hyperparameters (rho=0.01, lambda_max=3.0, gamma=0.99) match HFG-SAC /
  Safe-SAC so the four methods are comparable on the same unit.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .base_agent import BaseAgent, register_agent
from ..models.actor import SquashedGaussianActor
from ..models.critic import TwinQNetwork
from ..utils.config import HFGConfig

logger = logging.getLogger(__name__)


@register_agent("wcsac")
class WCSAC(BaseAgent):
    """Worst-case-constrained SAC: CVaR_alpha(C_hat) penalty on the actor."""

    def __init__(
        self,
        cfg: HFGConfig,
        obs_dim: int,
        act_dim: int,
        action_space_high: np.ndarray,
        device: str,
    ):
        super().__init__(cfg, obs_dim, act_dim, action_space_high, device)
        a = cfg.algorithm
        f = cfg.fuzzy

        self.actor = SquashedGaussianActor(
            obs_dim, act_dim, a.hidden_dims, a.activation
        ).to(device)
        self.critic = TwinQNetwork(
            obs_dim, act_dim, a.hidden_dims, a.activation
        ).to(device)
        self.critic_target = TwinQNetwork(
            obs_dim, act_dim, a.hidden_dims, a.activation
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Cost critic: C_hat(s,a) ~ Bellman-discounted per-step FCSD deficit.
        self.cost_critic = TwinQNetwork(
            obs_dim, act_dim, a.hidden_dims, a.activation
        ).to(device)
        self.cost_critic_target = TwinQNetwork(
            obs_dim, act_dim, a.hidden_dims, a.activation
        ).to(device)
        self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())

        self.target_entropy = -act_dim
        self.log_alpha = torch.tensor(
            np.log(a.alpha), requires_grad=True, device=device
        )

        # CVaR tail level and VaR anchor on COST.
        self.cv_alpha = a.cv_alpha  # tail probability (e.g. 0.95).
        self.eta = torch.tensor(0.0, requires_grad=True, device=device)

        # Lagrange multiplier on CVaR(C_hat): log-space additive ascent.
        self.rho: float = 0.01
        self.lambda_lr: float = 0.02
        self.lambda_min: float = 0.0
        self.lambda_max: float = 3.0
        self.log_lambda_val: float = math.log(1.0)

        # Per-step cost signal (B2 hard/soft split, shared with Safe-SAC).
        self.hard_thresh = getattr(f, "hard_violation_threshold", 0.5)
        self.hard_w = getattr(f, "hard_violation_cost_weight", 1.0)
        self.soft_w = getattr(f, "soft_violation_cost_weight", 1.0)
        self.fcsd_target = getattr(f, "fcsd_target", 0.9)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=a.lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=a.lr_critic)
        self.cost_critic_optimizer = optim.Adam(
            self.cost_critic.parameters(), lr=a.lr_critic
        )
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=a.lr_alpha)
        self.eta_optimizer = optim.Adam([self.eta], lr=a.cv_lr)

        self.gamma = a.gamma
        self.tau = a.tau
        self.auto_alpha = a.auto_alpha
        self._training = True

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @property
    def lambda_val(self) -> float:
        return math.exp(self.log_lambda_val)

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
        out = (action * self.action_space_high).cpu().numpy()
        return out[0]

    def _per_step_cost(self, fcsd_min: torch.Tensor) -> torch.Tensor:
        hard_mask = (fcsd_min < self.hard_thresh).float()
        soft_deficit = torch.clamp(self.fcsd_target - fcsd_min, min=0.0)
        return hard_mask * self.hard_w + (1.0 - hard_mask) * self.soft_w * soft_deficit

    def update(self, batch: Dict[str, torch.Tensor], step: int) -> Dict[str, float]:
        obs = batch["observations"]
        actions = batch["actions"]
        rewards = batch["rewards"].view(-1)
        next_obs = batch["next_observations"]
        dones = batch["dones"].view(-1)
        fcsd_min = batch.get("fcsd_min", torch.ones_like(rewards)).view(-1)

        # --- Reward critic ---
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_obs)
            next_actions_scaled = next_actions * self.action_space_high
            nq1, nq2 = self.critic_target(next_obs, next_actions_scaled)
            next_q = (
                torch.min(nq1, nq2).view(-1) - self.alpha * next_log_probs.view(-1)
            )
            target_q = rewards + self.gamma * (1.0 - dones) * next_q

        q1, q2 = self.critic(obs, actions)
        critic_loss = (
            F.smooth_l1_loss(q1.view(-1), target_q)
            + F.smooth_l1_loss(q2.view(-1), target_q)
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # --- Cost critic ---
        per_step_cost = self._per_step_cost(fcsd_min)
        with torch.no_grad():
            nc1, nc2 = self.cost_critic_target(next_obs, next_actions_scaled)
            # max not min: avoid negative bias on small-magnitude cost Q
            next_c = torch.max(nc1, nc2).view(-1)
            target_c = per_step_cost.detach() + self.gamma * (1.0 - dones) * next_c

        cc1, cc2 = self.cost_critic(obs, actions)
        cost_critic_loss = (
            F.smooth_l1_loss(cc1.view(-1), target_c)
            + F.smooth_l1_loss(cc2.view(-1), target_c)
        )
        self.cost_critic_optimizer.zero_grad()
        cost_critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.cost_critic.parameters(), max_norm=1.0)
        self.cost_critic_optimizer.step()

        # --- Actor: Q_reward - alpha*log_p - lambda * CVaR_alpha(C_hat) ---
        new_actions, log_probs, _ = self.actor.sample(obs)
        new_actions_scaled = new_actions * self.action_space_high
        q = torch.min(*self.critic(obs, new_actions_scaled)).view(-1)
        # max not min: avoid negative bias on small-magnitude cost Q
        cost_hat = torch.max(*self.cost_critic(obs, new_actions_scaled)).view(-1)

        eta_d = self.eta.detach()
        # CVaR_alpha over the batch's cost-hat distribution.
        # Standard formula: CVaR = eta + (1/(1-alpha)) * E[relu(C - eta)]
        # Normalize by horizon (1-gamma) so the penalty scale matches Q.
        cvar = eta_d + (1.0 / (1.0 - self.cv_alpha)) * torch.relu(
            cost_hat - eta_d
        ).mean()
        # Per-step equivalent: multiply by (1-gamma) to match Q scale.
        cvar_per_step = cvar * (1.0 - self.gamma)
        actor_loss = (
            self.alpha * log_probs.view(-1) - q
        ).mean() + self.lambda_val * cvar_per_step.mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # --- VaR anchor: pinball on cost_hat (detached) ---
        # Correct sign: minimize eta + (1/(1-alpha)) * E[relu(C - eta)]
        eta_loss = self.eta + (1.0 / (1.0 - self.cv_alpha)) * torch.relu(
            cost_hat.detach() - self.eta
        ).mean()
        self.eta_optimizer.zero_grad()
        eta_loss.backward()
        self.eta_optimizer.step()
        # Cost (and its VaR anchor) are non-negative: keep eta in the feasible
        # domain so the CVaR tail cannot be inflated by a negative anchor.
        with torch.no_grad():
            self.eta.clamp_(min=0.0)

        # --- Lambda update (log-space additive ascent on per-step cost) ---
        with torch.no_grad():
            mean_per_step = float(per_step_cost.mean().item())
            log_growth = self.lambda_lr * (mean_per_step - self.rho)
            new_log_lambda = self.log_lambda_val + log_growth
            new_log_lambda = max(
                math.log(max(self.lambda_min, 1e-8)),
                min(math.log(self.lambda_max), new_log_lambda),
            )
            self.log_lambda_val = new_log_lambda

        # --- Alpha update ---
        if self.auto_alpha:
            alpha_loss = -(
                self.log_alpha * (log_probs.view(-1) + self.target_entropy).detach()
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        # --- Target updates ---
        pairs = getattr(self, "_soft_pairs", None)
        if pairs is None:
            pairs = [
                list(zip(self.critic.parameters(), self.critic_target.parameters())),
                list(zip(self.cost_critic.parameters(), self.cost_critic_target.parameters())),
            ]
            self._soft_pairs = pairs
        for pair_list in pairs:
            for param, target_param in pair_list:
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )

        self.total_steps += 1

        return {
            "critic_loss": critic_loss.detach().item(),
            "cost_critic_loss": cost_critic_loss.detach().item(),
            "actor_loss": actor_loss.detach().item(),
            "cvar": cvar.detach().item(),
            "eta": self.eta.item(),
            "alpha": self.alpha.item(),
            "lambda": self.lambda_val,
            "mean_per_step_cost": mean_per_step,
        }

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "cost_critic": self.cost_critic.state_dict(),
                "cost_critic_target": self.cost_critic_target.state_dict(),
                "log_alpha": self.log_alpha,
                "eta": self.eta,
                "log_lambda_val": self.log_lambda_val,
                "actor_optim": self.actor_optimizer.state_dict(),
                "critic_optim": self.critic_optimizer.state_dict(),
                "cost_critic_optim": self.cost_critic_optimizer.state_dict(),
                "alpha_optim": self.alpha_optimizer.state_dict(),
                "eta_optim": self.eta_optimizer.state_dict(),
                "total_steps": self.total_steps,
            },
            os.path.join(path, "wcsac.pt"),
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(os.path.join(path, "wcsac.pt"), map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.cost_critic.load_state_dict(ckpt["cost_critic"])
        self.cost_critic_target.load_state_dict(ckpt["cost_critic_target"])
        self.log_alpha.data = ckpt["log_alpha"].data
        self.eta.data = ckpt["eta"].data
        self.log_lambda_val = float(ckpt.get("log_lambda_val", math.log(1.0)))
        self.actor_optimizer.load_state_dict(ckpt["actor_optim"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optim"])
        self.cost_critic_optimizer.load_state_dict(ckpt["cost_critic_optim"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optim"])
        self.eta_optimizer.load_state_dict(ckpt["eta_optim"])
        self.total_steps = ckpt["total_steps"]

    def train(self) -> None:
        self.actor.train()
        self.critic.train()
        self.cost_critic.train()
        self._training = True

    def eval(self) -> None:
        self.actor.eval()
        self.critic.eval()
        self.cost_critic.eval()
        self._training = False

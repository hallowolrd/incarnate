"""Safe SAC baseline with standard Lagrangian constraint handling.

Standard constrained SAC (SAC-Lag) used as a baseline for comparison with
HFG-SAC. Calibrated to the same per-step budget rho as HFG-SAC so the
constraint semantics are like-for-like.

Calibration history (root-cause fix 2026-12-05):
- Original implementation had three bugs:
  1. No cost critic: actor loss only contained Q(reward), the Lagrange
     multiplier only modified the Q *target*, so the actor never saw a
     direct cost gradient.
  2. ``target_constraint = 0``: the env's per-step FCSD deficit is
     O(0.0005..0.05), so 0 is unreachable; lambda could only climb.
  3. ``log_lambda`` optimized with Adam lr=1e-3: 12k steps only moved
     log_lambda by ~3 e-folds, far too slow for safety to engage.
- Fixes:
  - Add a twin-Q cost critic (same architecture as HFG-SAC's cost_critic)
    trained on the per-step FCSD deficit.
  - Actor loss includes ``-lambda * cost_hat(s, new_action)`` directly.
  - Lambda updated in log-space with additive ascent
    ``log_lambda += lr * (mean_per_step_cost - rho)``, clamped to
    ``[log(lambda_min), log(lambda_max)]``.
  - rho = 0.01 (matches HFG-SAC's per-step soft-cost budget).
"""

from __future__ import annotations

import logging
import math
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .base_agent import BaseAgent, register_agent
from ..models.actor import SquashedGaussianActor
from ..models.critic import TwinQNetwork
from ..utils.config import HFGConfig

logger = logging.getLogger(__name__)


@register_agent("safe_sac")
class SafeSAC(BaseAgent):
    """SAC-Lag: SAC + twin cost critic + log-space Lagrangian multiplier."""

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

        # Networks (reward).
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

        # Networks (cost): twin-Q Bellman on per-step FCSD deficit, same
        # architecture / gamma / tau as the reward critic. C_hat is a
        # CUMULATIVE cost estimate (horizon ~1/(1-gamma)~100).
        self.cost_critic = TwinQNetwork(
            obs_dim, act_dim, a.hidden_dims, a.activation
        ).to(device)
        self.cost_critic_target = TwinQNetwork(
            obs_dim, act_dim, a.hidden_dims, a.activation
        ).to(device)
        self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())

        # Entropy temperature.
        self.target_entropy = -act_dim
        self.log_alpha = torch.tensor(np.log(a.alpha), requires_grad=True, device=device)

        # Lagrange multiplier (log-space additive ascent, NOT Adam).
        # Calibrated against HFG-SAC: per-step budget rho=0.01, lambda_max=3.0
        # so the penalty lambda * C_hat is ~3% of the SAC task term at
        # equilibrium (same regime as HFG-SAC lambda_max=3).
        self.rho: float = 0.01  # per-step FCSD deficit budget
        self.lambda_lr: float = 0.02  # log-space ascent rate
        self.lambda_min: float = 0.0
        self.lambda_max: float = 3.0
        self.log_lambda_val: float = math.log(1.0)  # lambda_init = 1.0

        # Per-step cost signal (matches HFG-SAC's B2 hard/soft split).
        f = cfg.fuzzy
        self.hard_thresh = getattr(f, "hard_violation_threshold", 0.5)
        self.hard_w = getattr(f, "hard_violation_cost_weight", 1.0)
        self.soft_w = getattr(f, "soft_violation_cost_weight", 1.0)
        self.fcsd_target = getattr(f, "fcsd_target", 0.9)

        # Optimizers.
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=a.lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=a.lr_critic)
        self.cost_critic_optimizer = optim.Adam(
            self.cost_critic.parameters(), lr=a.lr_critic
        )
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=a.lr_alpha)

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
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, _, _ = self.actor.sample(state_t, deterministic=deterministic)
        action = action.cpu().numpy()[0]
        return action * self.action_space_high.cpu().numpy()

    def _per_step_cost(self, fcsd_min: torch.Tensor) -> torch.Tensor:
        """Per-step FCSD deficit (B2 hard/soft split, same as HFG-SAC)."""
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

        # --- Reward critic target ---
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_obs)
            # Buffer stores actions scaled by action_space_high; critic expects
            # the same scale. Scale actor samples before feeding the critic.
            next_actions_scaled = next_actions * self.action_space_high
            next_q1, next_q2 = self.critic_target(next_obs, next_actions_scaled)
            next_q = (
                torch.min(next_q1, next_q2).squeeze(-1)
                - self.alpha * next_log_probs.squeeze(-1)
            )
            target_q = rewards + self.gamma * (1.0 - dones) * next_q

        current_q1, current_q2 = self.critic(obs, actions)
        critic_loss = (
            F.mse_loss(current_q1.squeeze(-1), target_q)
            + F.mse_loss(current_q2.squeeze(-1), target_q)
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # --- Cost critic target ---
        per_step_cost = self._per_step_cost(fcsd_min)
        with torch.no_grad():
            nc1, nc2 = self.cost_critic_target(next_obs, next_actions_scaled)
            # max not min: avoid negative bias on small-magnitude cost Q
            next_c = torch.max(nc1, nc2).squeeze(-1)
            target_c = per_step_cost.detach() + self.gamma * (1.0 - dones) * next_c

        cc1, cc2 = self.cost_critic(obs, actions)
        cost_critic_loss = (
            F.mse_loss(cc1.squeeze(-1), target_c)
            + F.mse_loss(cc2.squeeze(-1), target_c)
        )
        self.cost_critic_optimizer.zero_grad()
        cost_critic_loss.backward()
        self.cost_critic_optimizer.step()

        # --- Actor update: Q - alpha*log_p - lambda * C_hat(s, a_new) ---
        new_actions, log_probs, _ = self.actor.sample(obs)
        new_actions_scaled = new_actions * self.action_space_high
        q1_new, q2_new = self.critic(obs, new_actions_scaled)
        min_q_new = torch.min(q1_new, q2_new).squeeze(-1)
        ac1, ac2 = self.cost_critic(obs, new_actions_scaled)
        # max not min: avoid negative bias on small-magnitude cost Q
        cost_hat_new = torch.max(ac1, ac2).squeeze(-1)

        # Warmup: hold lambda at 0 for first N updates so the actor learns
        # the basic reach task before safety pressure engages (matches HFG-SAC).
        warmup_steps = 5000
        lam_scale = 0.0 if (warmup_steps > 0 and step < warmup_steps) else 1.0

        # Normalize cumulative cost_hat by horizon (1-gamma) so the penalty
        # scale is comparable to Q (per-step equivalent cost).
        cost_hat_per_step = cost_hat_new * (1.0 - self.gamma)
        constraint_penalty = (
            self.lambda_val * cost_hat_per_step.mean() * lam_scale
        )
        # CMDP objective is minimize -Q_r + lambda * Q_c; the safety term is
        # ADDED (same sign as hfg_sac / wcsac). A minus here would reward the
        # policy for *increasing* predicted cost.
        actor_loss = (
            self.alpha * log_probs - min_q_new
        ).mean() + constraint_penalty

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # --- Alpha update ---
        if self.auto_alpha:
            alpha_loss = -(
                self.log_alpha * (log_probs + self.target_entropy).detach()
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        # --- Lambda update (log-space additive ascent on per-step cost) ---
        with torch.no_grad():
            mean_per_step = float(per_step_cost.mean().item())
            # Drive lambda up if the batch average per-step cost exceeds rho.
            log_growth = self.lambda_lr * (mean_per_step - self.rho)
            new_log_lambda = self.log_lambda_val + log_growth
            new_log_lambda = max(
                math.log(max(self.lambda_min, 1e-8)),
                min(math.log(self.lambda_max), new_log_lambda),
            )
            self.log_lambda_val = new_log_lambda

        # --- Target soft updates ---
        if step % self.cfg.algorithm.target_update_interval == 0:
            self._soft_update_target()

        self.total_steps += 1

        return {
            "critic_loss": critic_loss.item(),
            "cost_critic_loss": cost_critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha.item(),
            "lambda": self.lambda_val,
            "mean_per_step_cost": mean_per_step,
            "cost_hat_new": float(cost_hat_new.mean().item()),
        }

    def _soft_update_target(self) -> None:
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

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "cost_critic": self.cost_critic.state_dict(),
            "cost_critic_target": self.cost_critic_target.state_dict(),
            "log_alpha": self.log_alpha,
            "log_lambda_val": self.log_lambda_val,
            "actor_optim": self.actor_optimizer.state_dict(),
            "critic_optim": self.critic_optimizer.state_dict(),
            "cost_critic_optim": self.cost_critic_optimizer.state_dict(),
            "alpha_optim": self.alpha_optimizer.state_dict(),
            "total_steps": self.total_steps,
        }, os.path.join(path, "safe_sac.pt"))

    def load(self, path: str) -> None:
        ckpt = torch.load(os.path.join(path, "safe_sac.pt"), map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.cost_critic.load_state_dict(ckpt["cost_critic"])
        self.cost_critic_target.load_state_dict(ckpt["cost_critic_target"])
        self.log_alpha.data = ckpt["log_alpha"].data
        self.log_lambda_val = float(ckpt.get("log_lambda_val", math.log(1.0)))
        self.actor_optimizer.load_state_dict(ckpt["actor_optim"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optim"])
        self.cost_critic_optimizer.load_state_dict(ckpt["cost_critic_optim"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optim"])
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

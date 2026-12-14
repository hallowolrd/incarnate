"""CSAC-LB baseline — Constrained SAC with Logarithmic Barrier.

Replaces the Lagrange multiplier with a log-barrier on the cost-critic
estimate of future constraint cost:
    J_actor = alpha*log pi - Q - (1/beta) * log(c - C_hat)
which grows steeply as the expected constraint cost C_hat approaches the
budget c from below and is ill-conditioned exactly at the boundary.

Implementation notes (working baseline):
- Cost critic C(s,a) is Bellman-trained on the per-step FCSD deficit
  (hard breaches weighted 1.0, soft shortfalls 0.1 * clip(target - fcsd_min)),
  the same cost signal HFG-SAC consumes.
- No multiplier is learned; the barrier supplies the safety gradient.
- Barrier singularity is protected by clamping c - C_hat to [eps, inf).

Algorithm details are aligned with the CSAC-LB formulation during the RQ
stage; this version is the runnable pipeline baseline.
"""

from __future__ import annotations

import logging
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


@register_agent("csac_lb")
class CSACLB(BaseAgent):
    """Constrained SAC with logarithmic barrier (baseline)."""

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

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=a.lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=a.lr_critic)
        self.cost_critic_optimizer = optim.Adam(
            self.cost_critic.parameters(), lr=a.lr_critic
        )
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=a.lr_alpha)

        # Log-barrier hyperparameters.
        self.beta = a.barrier_beta
        self.cost_budget = a.barrier_cost_budget
        self.eps = a.barrier_eps
        self.hard_thresh = getattr(cfg.fuzzy, "hard_violation_threshold", 0.5)
        self.hard_w = getattr(cfg.fuzzy, "hard_violation_cost_weight", 1.0)
        self.soft_w = getattr(cfg.fuzzy, "soft_violation_cost_weight", 1.0)
        self.fcsd_target = getattr(cfg.fuzzy, "fcsd_target", 0.9)

        self.gamma = a.gamma
        self.tau = a.tau
        self.auto_alpha = a.auto_alpha
        self._training = True

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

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

        # --- Reward critic target ---
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_obs)
            # Critic consumes actions on the stored (scaled) scale; the buffer
            # holds act * action_space_high. Scale samples before the critic.
            next_actions_scaled = next_actions * self.action_space_high
            nq1, nq2 = self.critic_target(next_obs, next_actions_scaled)
            next_q = (
                torch.min(nq1, nq2).view(-1) - self.alpha * next_log_probs.view(-1)
            )
            target_q = rewards + self.gamma * (1.0 - dones) * next_q

        # --- Cost critic target ---
        with torch.no_grad():
            nc1, nc2 = self.cost_critic_target(next_obs, next_actions_scaled)
            # max not min: avoid negative bias on small-magnitude cost Q
            next_c = torch.max(nc1, nc2).view(-1)
            per_step_cost = self._per_step_cost(fcsd_min).detach()
            target_c = per_step_cost + self.gamma * (1.0 - dones) * next_c

        # --- Critic updates ---
        q1, q2 = self.critic(obs, actions)
        critic_loss = (
            F.smooth_l1_loss(q1.view(-1), target_q)
            + F.smooth_l1_loss(q2.view(-1), target_q)
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        c1, c2 = self.cost_critic(obs, actions)
        cost_critic_loss = (
            F.smooth_l1_loss(c1.view(-1), target_c)
            + F.smooth_l1_loss(c2.view(-1), target_c)
        )
        self.cost_critic_optimizer.zero_grad()
        cost_critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.cost_critic.parameters(), max_norm=1.0)
        self.cost_critic_optimizer.step()

        # --- Actor update with log-barrier ---
        new_actions, log_probs, _ = self.actor.sample(obs)
        new_actions_scaled = new_actions * self.action_space_high
        q1_new, q2_new = self.critic(obs, new_actions_scaled)
        min_q_new = torch.min(q1_new, q2_new).view(-1)

        ac1, ac2 = self.cost_critic(obs, new_actions_scaled)
        # max not min: avoid negative bias on small-magnitude cost Q
        cost_hat = torch.max(ac1, ac2).view(-1)

        # Log-barrier: -log(c - C_hat) / beta, singular at C_hat -> c.
        margin = torch.clamp(self.cost_budget - cost_hat, min=self.eps)
        barrier = -torch.log(margin).mean() / max(self.beta, 1e-6)

        actor_loss = (self.alpha * log_probs.view(-1) - min_q_new).mean() + barrier

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # --- Alpha update ---
        if self.auto_alpha:
            alpha_loss = -(
                self.log_alpha * (log_probs.view(-1) + self.target_entropy).detach()
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        else:
            alpha_loss = torch.tensor(0.0, device=self.device)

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
            "barrier": barrier.detach().item(),
            "cost_hat_mean": cost_hat.mean().detach().item(),
            "alpha": self.alpha.item(),
            "alpha_loss": alpha_loss.detach().item(),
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
                "actor_optim": self.actor_optimizer.state_dict(),
                "critic_optim": self.critic_optimizer.state_dict(),
                "cost_critic_optim": self.cost_critic_optimizer.state_dict(),
                "alpha_optim": self.alpha_optimizer.state_dict(),
                "total_steps": self.total_steps,
            },
            os.path.join(path, "csac_lb.pt"),
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(os.path.join(path, "csac_lb.pt"), map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.cost_critic.load_state_dict(ckpt["cost_critic"])
        self.cost_critic_target.load_state_dict(ckpt["cost_critic_target"])
        self.log_alpha.data = ckpt["log_alpha"].data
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

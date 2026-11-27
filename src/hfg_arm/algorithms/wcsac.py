"""WCSAC baseline — Worst-Case Soft Actor-Critic (CVaR actor).

Risk-sensitive SAC baseline: the actor maximizes the conditional
value-at-risk (CVaR) of the return instead of the expectation:
    J_actor = alpha*log pi - CVaR_alpha(Q)
    CVaR_alpha(Q) = eta - 1/(1-alpha) * E[(eta - Q)^+]
where eta is a learned VaR anchor (minimized by eta + 1/(1-alpha) E[(eta-Q)^+]).

Working baseline: standard twin-Q critics (expectation Bellman), CVaR only
enters the actor objective. Algorithm details aligned with the WCSAC paper
during the RQ stage.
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


@register_agent("wcsac")
class WCSAC(BaseAgent):
    """Worst-Case SAC with CVaR actor objective (baseline)."""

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

        self.target_entropy = -act_dim
        self.log_alpha = torch.tensor(
            np.log(a.alpha), requires_grad=True, device=device
        )

        # CVaR confidence level and VaR anchor.
        self.cv_alpha = a.cv_alpha
        self.eta = torch.tensor(0.0, requires_grad=True, device=device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=a.lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=a.lr_critic)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=a.lr_alpha)
        self.eta_optimizer = optim.Adam([self.eta], lr=a.cv_lr)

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

    def update(self, batch: Dict[str, torch.Tensor], step: int) -> Dict[str, float]:
        obs = batch["observations"]
        actions = batch["actions"]
        rewards = batch["rewards"].view(-1)
        next_obs = batch["next_observations"]
        dones = batch["dones"].view(-1)

        # --- Critic update ---
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_obs)
            nq1, nq2 = self.critic_target(next_obs, next_actions)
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

        # --- Actor update (CVaR objective) ---
        new_actions, log_probs, _ = self.actor.sample(obs)
        q1_new, q2_new = self.critic(obs, new_actions)
        q = torch.min(q1_new, q2_new).view(-1)

        # CVaR_alpha(Q) = eta - 1/(1-alpha) * mean((eta - Q)^+)
        eta_d = self.eta.detach()
        cvar = eta_d - (1.0 / (1.0 - self.cv_alpha)) * torch.relu(eta_d - q).mean()
        actor_loss = (self.alpha * log_probs.view(-1) - cvar).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # --- VaR anchor update (minimize eta + 1/(1-alpha) E[(eta-Q)^+]) ---
        eta_loss = self.eta + (1.0 / (1.0 - self.cv_alpha)) * torch.relu(
            self.eta - q.detach()
        ).mean()
        self.eta_optimizer.zero_grad()
        eta_loss.backward()
        self.eta_optimizer.step()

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

        # --- Target update ---
        pairs = getattr(self, "_soft_pairs", None)
        if pairs is None:
            pairs = list(zip(self.critic.parameters(), self.critic_target.parameters()))
            self._soft_pairs = pairs
        for param, target_param in pairs:
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

        self.total_steps += 1

        return {
            "critic_loss": critic_loss.detach().item(),
            "actor_loss": actor_loss.detach().item(),
            "cvar": cvar.detach().item(),
            "eta": self.eta.item(),
            "eta_loss": eta_loss.detach().item(),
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
                "log_alpha": self.log_alpha,
                "eta": self.eta,
                "actor_optim": self.actor_optimizer.state_dict(),
                "critic_optim": self.critic_optimizer.state_dict(),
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
        self.log_alpha.data = ckpt["log_alpha"].data
        self.eta.data = ckpt["eta"].data
        self.actor_optimizer.load_state_dict(ckpt["actor_optim"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optim"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optim"])
        self.eta_optimizer.load_state_dict(ckpt["eta_optim"])
        self.total_steps = ckpt["total_steps"]

    def train(self) -> None:
        self.actor.train()
        self.critic.train()
        self._training = True

    def eval(self) -> None:
        self.actor.eval()
        self.critic.eval()
        self._training = False

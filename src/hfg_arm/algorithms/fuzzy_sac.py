"""Fuzzy SAC baseline — SAC with fuzzy reward shaping only (arm instance).

SAC + fuzzy knowledge reward shaping, but without the upper fuzzy
constraint protection layer. Used as an ablation to measure the
contribution of fuzzy constraint protection (RQ4 variant).
"""

from __future__ import annotations

import logging
import os
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .base_agent import BaseAgent, register_agent
from ..fuzzy_system.reward_shaper import FuzzyRewardShaper
from ..fuzzy_system.fuzzy_rules import arm_expert_rule_base
from ..models.actor import SquashedGaussianActor
from ..models.critic import TwinQNetwork
from ..utils.config import HFGConfig

logger = logging.getLogger(__name__)


@register_agent("fuzzy_sac")
class FuzzySAC(BaseAgent):
    """Fuzzy SAC: SAC + fuzzy reward shaping (no constraint protection).

    Ablation variant: keeps the lower fuzzy knowledge (TSK potential-based
    shaping) but removes BOTH the upper fuzzy-Lagrangian cost-critic AND the
    ArmShield hard projection. The shield is reserved exclusively for
    hfg_sac (the full proposed method); this agent is a pure SAC + TSK
    shaping baseline, so its joint-limit behavior is unshielded and any
    safety signal it exhibits comes solely from the expert rules.
    """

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

        # SAC Networks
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

        # Entropy temperature
        self.target_entropy = -act_dim
        self.log_alpha = torch.tensor(
            np.log(a.alpha), requires_grad=True, device=device
        )

        # Fuzzy reward shaping (arm expert rules; no constraint protection).
        # Consumes only the 4 aggregated safety channels (obs[0..3]) — see
        # hfg_sac for why feeding the full obs dilutes rule firing.
        expert_rule_base = arm_expert_rule_base(
            sigma_close=cfg.fuzzy.tsk_sigma_close or 0.08,
            sigma_near_done=cfg.fuzzy.tsk_sigma_near_done or 0.10,
        )
        rule_base = expert_rule_base if cfg.fuzzy.use_expert_rules else None
        self._shaper_input_dim = cfg.fuzzy.num_inputs
        self.fuzzy_reward_shaper = FuzzyRewardShaper(
            cfg.fuzzy,
            num_inputs=self._shaper_input_dim,
            rule_base=rule_base,
            num_rules=len(expert_rule_base),
        ).to(device)

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=a.lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=a.lr_critic)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=a.lr_alpha)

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

        # Step fuzzy reward shaper weight decay
        if self._training:
            self.fuzzy_reward_shaper.step()

        # Fuzzy reward shaping (pass dones so terminal transitions use
        # F = -Phi(s), preserving Ng et al. policy-invariance).
        with torch.no_grad():
            shaped_rewards = self.fuzzy_reward_shaper.shape_reward(
                rewards.unsqueeze(-1),
                obs[:, :self._shaper_input_dim],
                next_obs[:, :self._shaper_input_dim],
                self.gamma,
                dones=dones,
            ).squeeze(-1).view(-1)

        # --- Critic Update ---
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_obs)
            next_actions_scaled = next_actions * self.action_space_high
            next_q1, next_q2 = self.critic_target(next_obs, next_actions_scaled)
            next_q = torch.min(next_q1, next_q2).view(-1) - self.alpha * next_log_probs.view(-1)
            target_q = shaped_rewards + self.gamma * (1.0 - dones) * next_q

        current_q1, current_q2 = self.critic(obs, actions)
        critic_loss = (
            F.smooth_l1_loss(current_q1.view(-1), target_q)
            + F.smooth_l1_loss(current_q2.view(-1), target_q)
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # --- Actor Update ---
        new_actions, log_probs, _ = self.actor.sample(obs)
        new_actions_scaled = new_actions * self.action_space_high
        q1_new, q2_new = self.critic(obs, new_actions_scaled)
        min_q_new = torch.min(q1_new, q2_new).view(-1)

        actor_loss = (self.alpha * log_probs.view(-1) - min_q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # --- Alpha Update ---
        if self.auto_alpha:
            alpha_loss = -(
                self.log_alpha * (log_probs.view(-1) + self.target_entropy).detach()
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        else:
            alpha_loss = torch.tensor(0.0, device=self.device)

        # NOTE: the TSK potential is intentionally *not* fine-tuned here.
        fuzzy_loss = torch.tensor(0.0, device=self.device)

        # --- Target update ---
        if step % self.cfg.algorithm.target_update_interval == 0:
            self._soft_update_target()

        self.total_steps += 1

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "fuzzy_loss": fuzzy_loss.item(),
            "shaping_weight": self.fuzzy_reward_shaper.current_weight,
        }

    def _soft_update_target(self) -> None:
        pairs = getattr(self, "_soft_pairs", None)
        if pairs is None:
            pairs = list(zip(self.critic.parameters(), self.critic_target.parameters()))
            self._soft_pairs = pairs
        for param, target_param in pairs:
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha,
                "fuzzy_reward_shaper": self.fuzzy_reward_shaper.state_dict(),
                "actor_optim": self.actor_optimizer.state_dict(),
                "critic_optim": self.critic_optimizer.state_dict(),
                "alpha_optim": self.alpha_optimizer.state_dict(),
                "total_steps": self.total_steps,
            },
            os.path.join(path, "fuzzy_sac.pt"),
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(
            os.path.join(path, "fuzzy_sac.pt"), map_location=self.device
        )
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.log_alpha.data = ckpt["log_alpha"].data
        self.fuzzy_reward_shaper.load_state_dict(ckpt["fuzzy_reward_shaper"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optim"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optim"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optim"])
        self.total_steps = ckpt["total_steps"]

    def train(self) -> None:
        self.actor.train()
        self.critic.train()
        self.fuzzy_reward_shaper.train()
        self._training = True

    def eval(self) -> None:
        self.actor.eval()
        self.critic.eval()
        self.fuzzy_reward_shaper.eval()
        self._training = False

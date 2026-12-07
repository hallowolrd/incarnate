"""CVaR-PPO baseline — clipped-Lagrangian CVaR-PPO (RQ3 crisp baseline).

On-policy PPO extended with a Conditional Value-at-Risk constraint on the
cumulative constraint cost (per-step ``constraint_violation`` emitted by the
env, in [0, 1]).

Mechanism (crisp form of the clipped-Lagrangian CVaR-PPO recipe referenced in
the proposal §2.5 / §4.6 — no fuzzy grading):
  1. Reward policy / value networks with GAE (standard PPO backbone).
  2. Cost value network V_c trained on discounted cost returns.
  3. VaR anchor ``eta`` (learnable) fit by pinball loss to the alpha-quantile
     of cost returns;  CVaR_est = eta + 1/(1-alpha) * E[relu(R_c - eta)].
  4. Actor loss adds the clipped-Lagrangian CVaR surrogate
        lambda_tail * ( eta + 1/(1-alpha) * E[ clip(ratio) * relu(R_c - eta) ] )
     where the (clipped) importance ratio supplies the policy gradient.
  5. Dual multiplier lambda_tail ascends on (CVaR_est - budget) and is clamped
     to [0, lambda_max] — the "clipped" Lagrangian update.

The tail probability ``alpha`` and the CVaR formula deliberately mirror
HFG-SAC's fuzzy-CVaR term (``FuzzyConfig.cvar_alpha``, same convention) so the
RQ3 comparison (expectation vs crisp-CVaR vs fuzzy-CVaR) is like-for-like.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

from .base_agent import BaseAgent, register_agent
from ..utils.config import HFGConfig

logger = logging.getLogger(__name__)


class CVaRPPOPolicy(nn.Module):
    """Gaussian policy network (tanh-squashed) for CVaR-PPO."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())
            prev = h
        layers.append(nn.Linear(prev, act_dim))
        self.mean_net = nn.Sequential(*layers)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_net(obs)
        log_std = self.log_std.clamp(min=-20, max=2)
        return mean, log_std.exp()

    def sample(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self.forward(obs)
        dist = Normal(mean, std)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        action = torch.tanh(action)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        return action, log_prob, torch.tanh(mean)


class CVaRPPOValue(nn.Module):
    """Value network (shared architecture for reward and cost value)."""

    def __init__(self, obs_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


@register_agent("cvar_ppo")
class CVaRPPO(BaseAgent):
    """Clipped-Lagrangian CVaR-PPO baseline (crisp, on-policy)."""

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

        # PPO hyperparameters (same defaults as the removed vanilla PPO so the
        # on-policy comparison is not confounded by backbone tuning).
        self.clip_eps = 0.2
        self.gae_lambda = 0.95
        self.entropy_coef = 0.01
        self.value_coef = 0.5
        self.max_grad_norm = 0.5
        self.n_epochs = 10
        self.batch_size = 64

        # CVaR terms — same tail convention as HFG-SAC fuzzy-CVaR.
        # Budget calibration: returns_c is a GAE-discounted cumulative cost
        # return (horizon ~1/(1-gamma)~100), so cv_budget defaults to 1.0
        # (= per-step rho=0.01). lambda_tail_max=3 matches Safe-SAC / HFG-SAC
        # so the tail penalty stays ~3% of the policy-gradient term.
        self.alpha = f.cvar_alpha
        self.cvar_budget = float(getattr(a, "cv_budget", 1.0))
        self.lambda_tail = float(getattr(a, "cv_lambda_init", 1.0))
        self.lambda_tail_lr = float(getattr(a, "cv_lambda_lr", 0.01))
        self.lambda_tail_max = 3.0

        self.policy = CVaRPPOPolicy(obs_dim, act_dim, a.hidden_dims).to(device)
        self.value = CVaRPPOValue(obs_dim, a.hidden_dims).to(device)
        self.cost_value = CVaRPPOValue(obs_dim, a.hidden_dims).to(device)
        self.optimizer = optim.Adam(
            list(self.policy.parameters())
            + list(self.value.parameters())
            + list(self.cost_value.parameters()),
            lr=a.lr_actor,
        )

        # VaR anchor: alpha-quantile of cost returns, fit by pinball loss.
        self.eta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=device))
        self.eta_optimizer = optim.Adam([self.eta], lr=getattr(a, "cv_lr", a.lr_critic))

        self.gamma = a.gamma
        self._training = True

        self._rollout_buf = {
            "obs": [],
            "actions": [],
            "rewards": [],
            "costs": [],
            "log_probs": [],
            "values": [],
            "cost_values": [],
            "dones": [],
        }

    # ------------------------------------------------------------------ #
    # Rollout interface
    # ------------------------------------------------------------------ #
    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> np.ndarray:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if deterministic:
                _, _, mean = self.policy.sample(state_t)
                action = mean.cpu().numpy()[0]
            else:
                action, log_prob, _ = self.policy.sample(state_t)
                action = action.cpu().numpy()[0]
                self._rollout_buf["obs"].append(state.copy())
                self._rollout_buf["actions"].append(action.copy())
                self._rollout_buf["log_probs"].append(log_prob.cpu().numpy()[0])
                self._rollout_buf["values"].append(
                    self.value(state_t).cpu().numpy()[0]
                )
                self._rollout_buf["cost_values"].append(
                    self.cost_value(state_t).cpu().numpy()[0]
                )
        return action * self.action_space_high.cpu().numpy()

    def store_reward_and_done(self, reward: float, cost: float, done: bool) -> None:
        """Store reward, per-step constraint cost, and done — called by trainer."""
        self._rollout_buf["rewards"].append(reward)
        self._rollout_buf["costs"].append(float(cost))
        self._rollout_buf["dones"].append(float(done))

    # ------------------------------------------------------------------ #
    # GAE helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _gae(
        values: np.ndarray,
        signals: np.ndarray,
        dones: np.ndarray,
        gamma: float,
        lam: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized advantage estimation.

        Returns (advantages, returns) with returns = advantages + values.
        """
        n = len(signals)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_value = 0.0 if t == n - 1 else values[t + 1]
            next_non_terminal = 1.0 - dones[t]
            delta = (
                signals[t] + gamma * next_value * next_non_terminal - values[t]
            )
            advantages[t] = last_gae = (
                delta + gamma * lam * next_non_terminal * last_gae
            )
        return advantages, advantages + values

    # ------------------------------------------------------------------ #
    # Update
    # ------------------------------------------------------------------ #
    def update(self, batch: Dict[str, torch.Tensor], step: int) -> Dict[str, float]:
        obs_arr = np.array(self._rollout_buf["obs"], dtype=np.float32)
        actions_arr = np.array(self._rollout_buf["actions"], dtype=np.float32)
        rewards_arr = np.array(self._rollout_buf["rewards"], dtype=np.float32)
        costs_arr = np.array(self._rollout_buf["costs"], dtype=np.float32)
        log_probs_arr = np.array(self._rollout_buf["log_probs"], dtype=np.float32)
        values_arr = np.array(self._rollout_buf["values"], dtype=np.float32)
        cost_values_arr = np.array(self._rollout_buf["cost_values"], dtype=np.float32)
        dones_arr = np.array(self._rollout_buf["dones"], dtype=np.float32)

        n = len(rewards_arr)

        # Reward GAE (standard PPO).
        adv_r, returns_r = self._gae(
            values_arr, rewards_arr, dones_arr, self.gamma, self.gae_lambda
        )
        adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        # Cost GAE: cost returns used both for V_c training and the CVaR tail.
        adv_c, returns_c = self._gae(
            cost_values_arr, costs_arr, dones_arr, self.gamma, self.gae_lambda
        )

        obs_t = torch.FloatTensor(obs_arr).to(self.device)
        actions_t = torch.FloatTensor(actions_arr).to(self.device)
        old_log_probs = torch.FloatTensor(log_probs_arr).to(self.device)
        adv_r_t = torch.FloatTensor(adv_r).to(self.device)
        returns_r_t = torch.FloatTensor(returns_r).to(self.device)
        returns_c_t = torch.FloatTensor(returns_c).to(self.device)

        # --- VaR anchor: pinball loss on (detached) cost returns ---
        # cvar_alpha is the TAIL probability (0.1), and the CVaR term uses
        # 1/(1-alpha), which is tail-above-the-(1-alpha)-quantile. So eta must
        # be the (1-alpha)=0.9 quantile, not the alpha=0.1 quantile.
        quantile_tau = 1.0 - self.alpha
        diff = returns_c_t.detach() - self.eta
        pinball_loss = (diff * (quantile_tau - (diff < 0.0).float())).mean()
        self.eta_optimizer.zero_grad()
        pinball_loss.backward()
        self.eta_optimizer.step()
        # Cost (and its VaR anchor) are non-negative: keep eta in the feasible
        # domain so the CVaR tail cannot be inflated by a negative anchor.
        with torch.no_grad():
            self.eta.clamp_(min=0.0)

        # --- CVaR estimate for the dual update (detached batch statistic) ---
        with torch.no_grad():
            cvar_est = float(
                self.eta.item()
                + (1.0 / (1.0 - self.alpha))
                * torch.relu(returns_c_t - self.eta.detach()).mean().item()
            )
        self.lambda_tail = min(
            self.lambda_tail_max,
            max(
                0.0,
                self.lambda_tail
                + self.lambda_tail_lr * (cvar_est - self.cvar_budget),
            ),
        )

        # --- PPO epochs ---
        policy_loss_total = 0.0
        value_loss_total = 0.0
        cost_value_loss_total = 0.0
        cvar_surr_total = 0.0
        n_batches = 0

        indices = torch.randperm(n).to(self.device)
        batch_size = min(self.batch_size, n)

        for _ in range(self.n_epochs):
            for start in range(0, n, batch_size):
                end = start + batch_size
                idx = indices[start:end]

                b_obs = obs_t[idx]
                b_actions = actions_t[idx]
                b_old_log_probs = old_log_probs[idx]
                b_adv_r = adv_r_t[idx]
                b_returns_r = returns_r_t[idx]
                b_returns_c = returns_c_t[idx]

                mean, std = self.policy.forward(b_obs)
                atanh_actions = torch.atanh(torch.clamp(b_actions, -0.999, 0.999))
                dist = Normal(mean, std)
                log_probs_new = dist.log_prob(atanh_actions).sum(dim=-1)
                log_probs_new -= torch.log(1 - b_actions.pow(2) + 1e-6).sum(dim=-1)

                ratio = (log_probs_new - b_old_log_probs).exp()
                surr1 = ratio * b_adv_r
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * b_adv_r
                policy_loss = -torch.min(surr1, surr2).mean()

                entropy = dist.entropy().sum(dim=-1).mean()
                policy_loss -= self.entropy_coef * entropy

                value_loss = F.mse_loss(self.value(b_obs), b_returns_r)
                cost_value_loss = F.mse_loss(self.cost_value(b_obs), b_returns_c)

                # Clipped-Lagrangian CVaR surrogate (policy gradient via ratio).
                cvar_surr = (
                    self.eta.detach()
                    + (1.0 / (1.0 - self.alpha))
                    * (
                        torch.min(ratio, torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps))
                        * torch.relu(b_returns_c.detach() - self.eta.detach())
                    ).mean()
                )

                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.value_coef * cost_value_loss
                    + self.lambda_tail * cvar_surr
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.policy.parameters())
                    + list(self.value.parameters())
                    + list(self.cost_value.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                policy_loss_total += policy_loss.item()
                value_loss_total += value_loss.item()
                cost_value_loss_total += cost_value_loss.item()
                cvar_surr_total += cvar_surr.item()
                n_batches += 1

        self._rollout_buf = {
            "obs": [],
            "actions": [],
            "rewards": [],
            "costs": [],
            "log_probs": [],
            "values": [],
            "cost_values": [],
            "dones": [],
        }

        self.total_steps += 1

        return {
            "policy_loss": policy_loss_total / max(n_batches, 1),
            "value_loss": value_loss_total / max(n_batches, 1),
            "cost_value_loss": cost_value_loss_total / max(n_batches, 1),
            "cvar_surrogate": cvar_surr_total / max(n_batches, 1),
            "cvar_est": cvar_est,
            "eta_var": float(self.eta.item()),
            "lambda_tail": self.lambda_tail,
        }

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "value": self.value.state_dict(),
                "cost_value": self.cost_value.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "eta": self.eta,
                "eta_optimizer": self.eta_optimizer.state_dict(),
                "lambda_tail": self.lambda_tail,
                "total_steps": self.total_steps,
            },
            os.path.join(path, "cvar_ppo.pt"),
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(os.path.join(path, "cvar_ppo.pt"), map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
        self.cost_value.load_state_dict(ckpt["cost_value"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.eta.data = ckpt["eta"].data
        self.eta_optimizer.load_state_dict(ckpt["eta_optimizer"])
        self.lambda_tail = float(ckpt["lambda_tail"])
        self.total_steps = ckpt["total_steps"]

    def train(self) -> None:
        self.policy.train()
        self.value.train()
        self.cost_value.train()
        self._training = True

    def eval(self) -> None:
        self.policy.eval()
        self.value.eval()
        self.cost_value.eval()
        self._training = False

"""HFG-SAC: Hierarchical Fuzzy-Guided Soft Actor-Critic (robotic-arm instance).

Main algorithm combining:
1. Fuzzy-Lagrangian constraint satisfaction (upper layer: safety)
2. Fuzzy reward shaping from expert knowledge (lower layer: guidance)
3. Standard SAC with twin Q-networks and automatic entropy tuning

The upper safety layer is implemented with a *differentiable FCSD estimator*
(cost critic) that predicts the fuzzy constraint-satisfaction degree for the
sampled actions and propagates true constraint gradients into the policy.
Hard deployment safety is provided by a single ArmShield
(joint-limit projection), and expert knowledge by the arm rule base.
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
from .arm_shields import ArmShield, ArmShieldSpec
from .fuzzy_lagrangian import FuzzyLagrangian
from .membership_adapter import MembershipAdapter
from ..fuzzy_system.reward_shaper import FuzzyRewardShaper
from ..fuzzy_system.fuzzy_rules import arm_expert_rule_base
from ..models.actor import SquashedGaussianActor
from ..models.critic import TwinQNetwork
from ..utils.config import HFGConfig

logger = logging.getLogger(__name__)


@register_agent("hfg_sac")
class HFGSAC(BaseAgent):
    """Hierarchical Fuzzy-Guided SAC for robotic-arm safe operation.

    Two-layer fuzzy mechanism:
    - Upper layer: Fuzzy-Lagrangian constraint protection (safety guarantee)
      via a learned FCSD estimator (cost critic) + adaptive Lagrange multiplier.
    - Lower layer: Fuzzy reward shaping from expert rules (learning acceleration).

    Hard safety: ArmShield projects joint-velocity commands so the next joint
    positions stay inside the joint-limit band; a hinge penalty (mu) teaches
    the actor to stay inside the band on its own.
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
        e = cfg.env

        # --- Fuzzy flags: needed before network construction so the cost
        # critic can be omitted entirely in the -FuzzyCon ablation. ---
        self._fuzzy_cfg = cfg.fuzzy
        self._use_fuzzy_lagrangian = cfg.fuzzy.use_fuzzy_lagrangian

        # --- SAC Networks ---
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

        # --- Cost-return critic C(s,a): estimates cumulative future fuzzy
        # deficit E[sum_t gamma^t * clamp(fcsd_target - fcsd_min_t)]. ---
        # A: when the upper fuzzy-Lagrangian layer is disabled (-FuzzyCon
        # ablation) AND the CVaR term is off, the cost critic is NOT
        # constructed at all. Keeping a dead network in the ablation confounds
        # "layer removed" with "extra network capacity present".
        self._use_cost_critic = (
            self._use_fuzzy_lagrangian or cfg.fuzzy.cvar_weight > 0.0
        )
        if self._use_cost_critic:
            self.cost_critic = TwinQNetwork(
                obs_dim, act_dim, a.hidden_dims, a.activation
            ).to(device)
            self.cost_critic_target = TwinQNetwork(
                obs_dim, act_dim, a.hidden_dims, a.activation
            ).to(device)
            self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())
        else:
            self.cost_critic = None
            self.cost_critic_target = None

        # --- Entropy Temperature ---
        self.target_entropy = -act_dim
        self.log_alpha = nn.Parameter(
            torch.tensor(np.log(a.alpha), dtype=torch.float32, device=device)
        )

        # --- Fuzzy Layer 1: Fuzzy-Lagrangian Constraint Protection ---
        if self._use_fuzzy_lagrangian:
            self.fuzzy_lagrangian = FuzzyLagrangian(cfg.fuzzy).to(device)
        else:
            self.fuzzy_lagrangian = None

        # --- F: MembershipAdapter (learnable sigmoid anchors). ---
        # Expert priors mirror the ArmEnv FuzzyConstraintSet:
        #   joint_limit  (threshold=0.95, width=0.10)
        #   joint_velocity (threshold=0.90, width=0.12)
        #   torque_proxy (threshold=0.95, width=0.10)
        # slope=5.0 matches the hardcoded sigmoid slope in FuzzyConstraint.fcsd.
        if cfg.fuzzy.learn_membership:
            expert = torch.tensor([
                e.joint_limit_ceiling, 0.10, 5.0,   # joint_limit
                e.vel_ceiling, 0.12, 5.0,            # joint_velocity
                e.torque_ceiling, 0.10, 5.0,         # torque_proxy
            ], dtype=torch.float32, device=device)
            self.membership_adapter = MembershipAdapter(
                expert, reg_lambda=cfg.fuzzy.membership_reg_lambda
            ).to(device)
            self.membership_optimizer = optim.Adam(
                self.membership_adapter.parameters(), lr=a.lr_actor
            )
        else:
            self.membership_adapter = None
            self.membership_optimizer = None

        # --- Fuzzy Layer 2: Fuzzy Reward Shaping ---
        # Arm mode: expert rule base over the aggregated arm safety channels
        # (mean_pos, max_vel, dist_to_target, success_progress) at obs[0..3].
        # The TSK potential consumes ONLY these 4 channels. Feeding the full
        # obs (11/13-dim) diluted rule firing: torch.prod over uninitialized
        # memberships on obs[4..] plus zero-consequent empty rules flattened
        # the expert signal and made -FuzzyKnow non-equivalent. Structural
        # size is pinned to the expert rule-base count so the ablation differs
        # only in expert initialization, not capacity.
        expert_rule_base = arm_expert_rule_base(
            sigma_close=cfg.fuzzy.tsk_sigma_close or 0.08,
            sigma_near_done=cfg.fuzzy.tsk_sigma_near_done or 0.10,
        )
        rule_base = expert_rule_base if cfg.fuzzy.use_expert_rules else None
        self._shaper_input_dim = cfg.fuzzy.num_inputs  # 4 aggregated channels
        self.fuzzy_reward_shaper = FuzzyRewardShaper(
            cfg.fuzzy,
            num_inputs=self._shaper_input_dim,
            rule_base=rule_base,
            num_rules=len(expert_rule_base),
        ).to(device)

        # --- Optimizers ---
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=a.lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=a.lr_critic)
        if self._use_cost_critic:
            self.cost_critic_optimizer = optim.Adam(
                self.cost_critic.parameters(), lr=a.lr_critic
            )
        else:
            self.cost_critic_optimizer = None
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=a.lr_alpha)

        # --- Fuzzy-CVaR (RQ3): learnable VaR anchor eta_var. ---
        if cfg.fuzzy.cvar_weight > 0.0:
            self.eta_var = nn.Parameter(
                torch.tensor(0.0, dtype=torch.float32, device=device)
            )
            self.eta_optimizer = optim.Adam(
                [self.eta_var], lr=getattr(a, "cv_lr", a.lr_critic)
            )
        else:
            self.eta_var = None
            self.eta_optimizer = None

        # --- Hard deployment shield: ArmShield (joint-limit projection) ---
        # Normalized joint positions live at obs[4..6] (ArmEnv layout); the
        # action is scaled by vel_limit * dt before integration.
        self._arm_shield = ArmShield(
            ArmShieldSpec(
                pos_low=-1.0,
                pos_high=1.0,
                vel_limit=float(e.joint_velocity_limit),
                dt=float(e.dt),
                margin=getattr(cfg.fuzzy, "shield_margin", 0.02),
                pos_indices=[4, 5, 6],
            )
        )
        self._shield_act_penalty_mu = getattr(cfg.fuzzy, "shield_act_penalty_mu", 8.0)
        # Hard-shield toggle for the shield 2x2 attribution ablation. When off,
        # select_action / critic-target / actor all use RAW actions and the
        # hinge penalty is zeroed; pair with an unshielded env.
        self._use_shield = getattr(cfg.fuzzy, "use_shield", True)

        # B2: Hard/soft violation separation in cost-critic target.
        self._hard_thresh = getattr(cfg.fuzzy, "hard_violation_threshold", 0.5)
        self._hard_w = getattr(cfg.fuzzy, "hard_violation_cost_weight", 1.0)
        self._soft_w = getattr(cfg.fuzzy, "soft_violation_cost_weight", 1.0)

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
        is_single = isinstance(state, np.ndarray) and state.ndim == 1
        state_t = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        )
        if is_single:
            state_t = state_t.unsqueeze(0)
        with torch.no_grad():
            action, _, _ = self.actor.sample(state_t, deterministic=deterministic)
            action = self._apply_shield(state_t, action)
            # Scale on GPU before D2H transfer (avoids CPU multiply + extra copy).
            out = (action * self.action_space_high).cpu().numpy()
        return out[0] if is_single else out

    def _apply_shield(
        self, state_t: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Pure-torch ArmShield: project joint-velocity commands so the next
        joint positions stay inside [pos_low+margin, pos_high-margin]. No-op
        passthrough when the hard shield is disabled (2x2 ablation)."""
        if not self._use_shield:
            return action
        return self._arm_shield.apply(state_t, action)

    # ------------------------------------------------------------------
    # F: MembershipAdapter plumbing
    # ------------------------------------------------------------------
    def sync_membership_to_env(self, env) -> None:
        """Push learned sigmoid anchors into ``env`` at episode boundaries."""
        if self.membership_adapter is None:
            return
        setter = getattr(env, "set_membership_params", None)
        if setter is None:
            return
        with torch.no_grad():
            params = self.membership_adapter.params.detach().clone()
            # width/slope must stay > 0 or the sigmoid collapses.
            params[1::3] = params[1::3].clamp(min=1e-3)
            params[2::3] = params[2::3].clamp(min=1e-3)
            self.membership_adapter.params.copy_(params)
        setter(params)

    def membership_drift(self) -> float:
        """L1 drift ||theta - theta_expert||; 0.0 when disabled."""
        if self.membership_adapter is None:
            return 0.0
        with torch.no_grad():
            return float(
                (self.membership_adapter.params
                 - self.membership_adapter.expert_params).abs().sum().item()
            )

    # ------------------------------------------------------------------
    # B: Constraint-gated alpha update
    # ------------------------------------------------------------------
    def _should_update_alpha(self, fcsd_ma_val: float) -> bool:
        """Freeze alpha unless fcsd_ma is clearly above target + deadband."""
        if not self._fuzzy_cfg.use_alpha_gate:
            return True
        if self.fuzzy_lagrangian is None:
            return True
        target = self.fuzzy_lagrangian.cfg.fcsd_target
        deadband = self._fuzzy_cfg.alpha_gate_deadband
        return fcsd_ma_val > target + deadband

    # ------------------------------------------------------------------
    # E: KR-Dual W2 worst-case cost-critic bonus
    # ------------------------------------------------------------------
    def _kr_dual_bonus(
        self,
        next_obs: torch.Tensor,
        grad_C: torch.Tensor,
        fcsd_min: "torch.Tensor | None" = None,
        step: int = 0,
    ) -> torch.Tensor:
        """eps * ||W * grad_x C(x)||_2 restricted to the 11-dim obs.

        W_diag = 4*x*(1-x) per obs channel, largest at the fuzzy decision
        boundary. Radius linearly decays from kr_radius to kr_radius_final.
        """
        decay_steps = self._fuzzy_cfg.kr_radius_decay_steps
        if decay_steps > 0 and step < decay_steps:
            frac = step / decay_steps
            base_radius = (
                self._fuzzy_cfg.kr_radius
                + (self._fuzzy_cfg.kr_radius_final - self._fuzzy_cfg.kr_radius) * frac
            )
        else:
            base_radius = self._fuzzy_cfg.kr_radius_final
        # Fuzzy weight on all obs channels (arm obs is already normalized).
        obs_env = next_obs
        fuzzy_weight = 4.0 * obs_env * (1.0 - obs_env)
        if fcsd_min is not None:
            dynamic_scale = 1.0 + self._fuzzy_cfg.kr_dynamic_scale * (
                1.0 - fcsd_min
            ).view(-1)
        else:
            dynamic_scale = torch.ones(
                next_obs.shape[0], device=next_obs.device
            )
        weighted_grad = fuzzy_weight * grad_C
        grad_norm = torch.norm(weighted_grad, p=2, dim=-1, keepdim=True)
        max_grad_norm = self._fuzzy_cfg.kr_grad_clip
        clipped = weighted_grad / torch.clamp(grad_norm, min=max_grad_norm) * max_grad_norm
        clipped_norm = torch.norm(clipped, p=2, dim=-1)
        return base_radius * dynamic_scale * clipped_norm

    def _mc_fw_bonus(self, next_c: torch.Tensor) -> torch.Tensor:
        """Value-based MC-FW perturbation: kr_mc_weight * dro_arrival_radius * |next_c|."""
        weight = self._fuzzy_cfg.kr_mc_weight
        if weight <= 0.0:
            return torch.zeros_like(next_c)
        return weight * self._fuzzy_cfg.dro_arrival_radius * next_c.abs()

    def _compute_per_step_cost(
        self, fcsd_min: torch.Tensor, fcsd_target: float
    ) -> torch.Tensor:
        """Per-step cost for the cost-critic target.

        Default: hard/soft separation — hard violations get weight 1.0,
        soft shortfalls get 0.1 * clamp(fcsd_target - fcsd_min, 0).
        Override in subclasses (e.g. BinaryCostSAC) to use binary cost.
        """
        hard_mask = (fcsd_min < self._hard_thresh).float()
        soft_deficit = torch.clamp(fcsd_target - fcsd_min, min=0.0)
        return (
            hard_mask * self._hard_w
            + (1.0 - hard_mask) * self._soft_w * soft_deficit
        ).detach()

    def update(self, batch: Dict[str, torch.Tensor], step: int) -> Dict[str, float]:
        # Replay buffer stores tensors directly on self.device, so no
        # .to(self.device) transfer needed per update.
        obs = batch["observations"]
        actions = batch["actions"]
        rewards = batch["rewards"].view(-1)
        next_obs = batch["next_observations"]
        dones = batch["dones"].view(-1)
        fcsd = batch.get("fcsd", torch.ones_like(rewards)).view(-1)
        fcsd_min = batch.get("fcsd_min", fcsd).view(-1)

        # --- Step fuzzy reward shaper weight decay ---
        if self._training:
            self.fuzzy_reward_shaper.step()

        # --- Fuzzy reward shaping (potential-based) ---
        # Feed only the 4 aggregated safety channels the expert rules consume.
        with torch.no_grad():
            shaped_rewards = self.fuzzy_reward_shaper.shape_reward(
                rewards.unsqueeze(-1),
                obs[:, :self._shaper_input_dim],
                next_obs[:, :self._shaper_input_dim],
                self.gamma,
                dones=dones,
            ).squeeze(-1).view(-1)

        # D: diagnostic — mean shaping delta to confirm TSK shaper is not inert.
        shaping_delta_mean = (shaped_rewards - rewards).mean().detach().item()

        # --- Shared next-action sampling (critic target + cost target) ---
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_obs)
            next_actions = self._apply_shield(next_obs, next_actions)
            next_actions_scaled = next_actions * self.action_space_high

            # Reward critic target
            next_q1, next_q2 = self.critic_target(next_obs, next_actions_scaled)
            next_q = (
                torch.min(next_q1, next_q2).view(-1)
                - self.alpha * next_log_probs.view(-1)
            )
            target_q = shaped_rewards + self.gamma * (1.0 - dones) * next_q

            # Cost critic target (reuse same next_actions).
            # Use max not min: on small-magnitude cost signals (~0.02/step),
            # the min operator creates a systematic negative bias (random head
            # variance ±0.3 dominates), which then feeds back into negative
            # cost-Q estimates. Reward Q keeps min for overestimation control.
            if self._use_cost_critic:
                nc1, nc2 = self.cost_critic_target(next_obs, next_actions_scaled)
                next_c = torch.max(nc1, nc2).view(-1)
            else:
                next_c = torch.zeros_like(rewards)

        # --- B2: hard/soft violation separation for cost target ---
        fcsd_target = (
            self.fuzzy_lagrangian.cfg.fcsd_target
            if self._use_fuzzy_lagrangian
            else self.cfg.fuzzy.fcsd_target
        )
        per_step_cost = self._compute_per_step_cost(fcsd_min, fcsd_target)

        # --- E: KR-Dual W2 worst-case cost-critic bonus. ---
        dro_k = self._fuzzy_cfg.dro_k
        if dro_k > 0 and self._use_cost_critic:
            next_obs_g = next_obs.detach().requires_grad_(True)
            nc1, nc2 = self.cost_critic_target(next_obs_g, next_actions_scaled)
            grad_C1 = torch.autograd.grad(
                nc1.sum(), next_obs_g, create_graph=False, retain_graph=True
            )[0]
            grad_C2 = torch.autograd.grad(
                nc2.sum(), next_obs_g, create_graph=False
            )[0]
            grad_C = 0.5 * (grad_C1 + grad_C2)
            kr_bonus = self._kr_dual_bonus(
                next_obs, grad_C, fcsd_min=fcsd_min, step=step
            )
            mc_bonus = self._mc_fw_bonus(next_c)
            next_c_worst = next_c + kr_bonus.detach() + mc_bonus.detach()
            target_c = per_step_cost + self.gamma * (1.0 - dones) * next_c_worst
        else:
            target_c = per_step_cost + self.gamma * (1.0 - dones) * next_c

        # --- Reward Critic Update ---
        current_q1, current_q2 = self.critic(obs, actions)
        critic_loss = (
            F.smooth_l1_loss(current_q1.view(-1), target_q)
            + F.smooth_l1_loss(current_q2.view(-1), target_q)
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # --- Cost Critic Update ---
        if self._use_cost_critic:
            c1, c2 = self.cost_critic(obs, actions)
            cost_critic_loss = (
                F.smooth_l1_loss(c1.view(-1), target_c)
                + F.smooth_l1_loss(c2.view(-1), target_c)
            )

            self.cost_critic_optimizer.zero_grad()
            cost_critic_loss.backward()
            nn.utils.clip_grad_norm_(self.cost_critic.parameters(), max_norm=1.0)
            self.cost_critic_optimizer.step()
        else:
            cost_critic_loss = torch.tensor(0.0, device=self.device)

        # --- Actor Update (with Fuzzy-Lagrangian constraint) ---
        new_actions, log_probs, _ = self.actor.sample(obs)
        shielded_actions = self._apply_shield(obs, new_actions)
        shielded_actions_scaled = shielded_actions * self.action_space_high
        q1_new, q2_new = self.critic(obs, shielded_actions_scaled)
        min_q_new = torch.min(q1_new, q2_new).view(-1)

        actor_sac_loss = (self.alpha * log_probs.view(-1) - min_q_new).mean()

        if self._use_cost_critic:
            cost_q1_new, cost_q2_new = self.cost_critic(obs, shielded_actions_scaled)
            # max not min: avoid systematic negative bias on small-magnitude cost Q
            cost_hat = torch.max(cost_q1_new, cost_q2_new).view(-1)
        else:
            cost_hat = torch.zeros(obs.shape[0], device=self.device)
        if self._use_fuzzy_lagrangian:
            # Tier-1 lambda warmup: during the first lambda_warmup_steps updates
            # the actor is trained on the pure SAC objective so it can learn the
            # basic reach task before safety pressure ramps in. We still keep
            # the cost-critic running (so it is already warm when λ engages).
            warmup = getattr(self._fuzzy_cfg, "lambda_warmup_steps", 0)
            if warmup > 0 and step < warmup:
                lam_scale = 0.0
            else:
                lam_scale = 1.0
            constraint_penalty = (
                self.fuzzy_lagrangian.lambda_val * cost_hat
            ).mean() * lam_scale
        else:
            constraint_penalty = torch.tensor(0.0, device=self.device)

        # Shield-activation penalty: hinge on raw-vs-shielded deviation so the
        # actor learns to stay inside the joint-limit band on its own.
        shield_penalty = (
            self._shield_act_penalty_mu
            * self._arm_shield.activation_hinge(new_actions, shielded_actions)
        )

        # Fuzzy-CVaR (RQ3): primal-dual tail risk over cost-critic deficit.
        if self._fuzzy_cfg.cvar_weight > 0.0 and self.eta_var is not None:
            diff = cost_hat - self.eta_var
            alpha = self._fuzzy_cfg.cvar_alpha
            cvar_tail = self.eta_var + (1.0 / (1.0 - alpha)) * torch.relu(diff).mean()
            cvar_penalty = self._fuzzy_cfg.cvar_weight * cvar_tail
            with torch.no_grad():
                cost_hat_det = cost_hat.detach()
            diff_det = cost_hat_det - self.eta_var
            pinball_loss = (
                diff_det * (alpha - (diff_det < 0.0).float())
            ).mean()
        else:
            cvar_tail = torch.tensor(0.0, device=self.device)
            cvar_penalty = torch.tensor(0.0, device=self.device)
            pinball_loss = torch.tensor(0.0, device=self.device)

        # F: membership L2 regularization toward expert priors.
        if self.membership_adapter is not None:
            membership_reg = self.membership_adapter.regularization_penalty()
        else:
            membership_reg = torch.tensor(0.0, device=self.device)

        actor_loss = (
            actor_sac_loss + constraint_penalty + shield_penalty
            + cvar_penalty + membership_reg
        )

        self.actor_optimizer.zero_grad()
        if self.membership_optimizer is not None:
            self.membership_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()
        if self.membership_optimizer is not None:
            self.membership_optimizer.step()

        # --- Fuzzy-CVaR anchor update (eta_var) ---
        if self.eta_optimizer is not None:
            self.eta_optimizer.zero_grad()
            pinball_loss.backward()
            self.eta_optimizer.step()

        # --- B: Alpha Update (constraint-gated with deadband) ---
        # Low entropy under constraint pressure is a safety requirement, not
        # entropy collapse. Freeze alpha unless fcsd_ma clearly exceeds target.
        if self.auto_alpha:
            if self.fuzzy_lagrangian is None:
                fcsd_ma_gate = 1.0
            else:
                fcsd_ma_gate = self.fuzzy_lagrangian.fcsd_ma.item()
            if self._should_update_alpha(fcsd_ma_gate):
                alpha_loss = -(
                    self.log_alpha * (log_probs + self.target_entropy).detach()
                ).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
            else:
                alpha_loss = torch.tensor(0.0, device=self.device)
            with torch.no_grad():
                alpha_max = 2.0 if self._fuzzy_cfg.use_alpha_gate else 5.0
                self.log_alpha.clamp_(np.log(0.05), np.log(alpha_max))
        else:
            alpha_loss = torch.tensor(0.0, device=self.device)

        # --- Update Fuzzy-Lagrangian (lambda) ---
        # Tier-1: hold lambda_val at 0 during warmup so the dual state does not
        # grow while the actor is still ignoring the constraint.
        if self._use_fuzzy_lagrangian:
            warmup = getattr(self._fuzzy_cfg, "lambda_warmup_steps", 0)
            if warmup > 0 and step < warmup:
                with torch.no_grad():
                    self.fuzzy_lagrangian.lambda_val.fill_(0.0)
                lambda_val = 0.0
            else:
                lambda_val = self.fuzzy_lagrangian.update_lambda(fcsd_min)
        else:
            lambda_val = 0.0

        # NOTE: the TSK potential is intentionally *not* fine-tuned.
        fuzzy_loss = torch.tensor(0.0, device=self.device)

        # --- Target update (reward critic + cost critic) ---
        if step % self.cfg.algorithm.target_update_interval == 0:
            self._soft_update_target()

        self.total_steps += 1

        if self._use_fuzzy_lagrangian:
            fl_state = self.fuzzy_lagrangian.get_state()
            fcsd_ma_val = fl_state.fcsd_ma
        else:
            fcsd_ma_val = fcsd_min.mean().item()

        # C: lambda_pinned diagnostic — 1.0 when multiplier saturates at max.
        if self.fuzzy_lagrangian is not None:
            lambda_pinned = float(
                self.fuzzy_lagrangian.lambda_val.item()
                >= self.fuzzy_lagrangian.cfg.lambda_max - 1.0
            )
        else:
            lambda_pinned = 0.0

        # Batch all .item() calls into a single GPU->CPU transfer.
        return {
            "critic_loss": critic_loss.detach().item(),
            "cost_critic_loss": cost_critic_loss.detach().item(),
            "actor_loss": actor_loss.detach().item(),
            "actor_sac_loss": actor_sac_loss.detach().item(),
            "constraint_penalty": constraint_penalty.detach().item() if torch.is_tensor(constraint_penalty) else constraint_penalty,
            "shield_penalty": shield_penalty.detach().item(),
            "alpha_loss": alpha_loss.detach().item(),
            "alpha": self.alpha.item(),
            "lambda_val": lambda_val,
            "lambda_pinned": lambda_pinned,
            "cvar_tail": float(cvar_tail.detach().item()) if torch.is_tensor(cvar_tail) else float(cvar_tail),
            "eta_var": float(self.eta_var.item()) if self.eta_var is not None else 0.0,
            "fcsd_ma": fcsd_ma_val,
            "fcsd_batch_mean": fcsd.mean().item(),
            "fcsd_min_batch_mean": fcsd_min.mean().item(),
            "fuzzy_loss": fuzzy_loss.detach().item() if torch.is_tensor(fuzzy_loss) else fuzzy_loss,
            "shaping_weight": self.fuzzy_reward_shaper.current_weight,
            "shaping_delta_mean": float(shaping_delta_mean),
            "membership_reg": float(membership_reg.detach().item()) if torch.is_tensor(membership_reg) else 0.0,
            "membership_drift": self.membership_drift(),
        }

    def _soft_update_target(self) -> None:
        """Soft update reward-critic and cost-critic target networks."""
        pairs = getattr(self, "_soft_pairs", None)
        if pairs is None:
            pairs = [
                list(zip(self.critic.parameters(), self.critic_target.parameters())),
            ]
            if self._use_cost_critic:
                pairs.append(list(zip(
                    self.cost_critic.parameters(),
                    self.cost_critic_target.parameters(),
                )))
            self._soft_pairs = pairs
        for pair_list in pairs:
            for param, target_param in pair_list:
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        ckpt = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha,
            "fuzzy_reward_shaper": self.fuzzy_reward_shaper.state_dict(),
            "actor_optim": self.actor_optimizer.state_dict(),
            "critic_optim": self.critic_optimizer.state_dict(),
            "alpha_optim": self.alpha_optimizer.state_dict(),
            "total_steps": self.total_steps,
        }
        if self._use_cost_critic:
            ckpt["cost_critic"] = self.cost_critic.state_dict()
            ckpt["cost_critic_target"] = self.cost_critic_target.state_dict()
            ckpt["cost_critic_optim"] = self.cost_critic_optimizer.state_dict()
        if self.fuzzy_lagrangian is not None:
            ckpt["fuzzy_lagrangian"] = self.fuzzy_lagrangian.state_dict()
        if self.membership_adapter is not None:
            ckpt["membership_adapter"] = self.membership_adapter.state_dict()
            ckpt["membership_optim"] = self.membership_optimizer.state_dict()
        torch.save(ckpt, os.path.join(path, "hfg_sac.pt"))

    def load(self, path: str) -> None:
        ckpt = torch.load(
            os.path.join(path, "hfg_sac.pt"), map_location=self.device
        )
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.log_alpha.data = ckpt["log_alpha"].data
        if self._use_cost_critic and "cost_critic" in ckpt:
            self.cost_critic.load_state_dict(ckpt["cost_critic"])
            self.cost_critic_target.load_state_dict(ckpt["cost_critic_target"])
            self.cost_critic_optimizer.load_state_dict(ckpt["cost_critic_optim"])
        if self.fuzzy_lagrangian is not None and "fuzzy_lagrangian" in ckpt:
            self.fuzzy_lagrangian.load_state_dict(ckpt["fuzzy_lagrangian"])
        self.fuzzy_reward_shaper.load_state_dict(ckpt["fuzzy_reward_shaper"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optim"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optim"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optim"])
        if self.membership_adapter is not None and "membership_adapter" in ckpt:
            self.membership_adapter.load_state_dict(ckpt["membership_adapter"])
            if "membership_optim" in ckpt:
                self.membership_optimizer.load_state_dict(ckpt["membership_optim"])
        self.total_steps = ckpt["total_steps"]

    def train(self) -> None:
        self.actor.train()
        self.critic.train()
        if self._use_cost_critic:
            self.cost_critic.train()
        if self.fuzzy_lagrangian is not None:
            self.fuzzy_lagrangian.train()
        self.fuzzy_reward_shaper.train()
        self._training = True

    def eval(self) -> None:
        self.actor.eval()
        self.critic.eval()
        if self._use_cost_critic:
            self.cost_critic.eval()
        if self.fuzzy_lagrangian is not None:
            self.fuzzy_lagrangian.eval()
        self.fuzzy_reward_shaper.eval()
        self._training = False

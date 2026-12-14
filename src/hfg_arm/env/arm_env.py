"""ArmEnv: planar 3-DOF robotic arm reaching a 2D target under joint safety.

Domain semantics (robotic-arm safe operation):
- State: joint angles / velocities (normalized), end-effector-target distance,
  task progress.
- Constraints (fuzzy-graded, FCSD in [0, 1]):
    (a) joint_limit   (upper): mean |joint pos| / limit  < joint_limit_ceiling
    (b) joint_velocity (upper): max |joint vel| / vel_limit < vel_ceiling
    (c) torque_proxy  (upper):  mean |act| (normalized command) < torque_ceiling
- Cost: distance-to-target + energy (act^2) + motion (|vel|) + collision
  penalty per hard violation. Reward = -cost - violation * 100.

Observation (11):
    [mean_pos_norm, max_vel_norm, dist_to_target, success_progress,
     j0_pos, j1_pos, j2_pos, j0_vel, j1_vel, j2_vel, t]
Action (3): joint velocity commands in [-1, 1] * joint_velocity_limit.

The first four observation channels are deliberately the aggregated safety
channels consumed by the TSK expert rule base (input_0..input_3).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..utils.config import ArmEnvConfig
from .base_env import RobotArmEnv, EnvStepInfo, register_env
from .fuzzy_constraints import FuzzyConstraint, FuzzyConstraintSet

# Observation channel indices
_OBS_MEAN_POS = 0
_OBS_MAX_VEL = 1
_OBS_DIST = 2
_OBS_PROGRESS = 3
_OBS_POS0 = 4
_OBS_VEL0 = 7
_OBS_T = 10
_OBS_TARGET_DX = 11  # (target_x - ee_x) / max_reach
_OBS_TARGET_DY = 12  # (target_y - ee_y) / max_reach
OBS_DIM = 13
ACT_DIM = 3


@register_env("arm_env")
class ArmEnv(RobotArmEnv):
    """Planar 3-DOF arm reach task with joint-limit / velocity / torque safety."""

    def __init__(self, cfg: ArmEnvConfig):
        super().__init__(cfg)
        if cfg.num_joints != 3:
            raise ValueError("ArmEnv currently supports num_joints == 3")
        self.num_joints = cfg.num_joints
        self.L = list(cfg.link_lengths)
        self._half_lim = np.asarray(cfg.joint_limits, dtype=np.float64)  # rad half-range per joint
        self._vel_limit = cfg.joint_velocity_limit
        self._dt = cfg.dt
        self._reach_radius = cfg.target_reach_radius
        self._rng: np.random.Generator = np.random.default_rng(cfg.seed)

        # Fuzzy constraints (values are normalized 0..1)
        self.constraints = FuzzyConstraintSet([
            FuzzyConstraint("joint_limit", cfg.joint_limit_ceiling, 0.10,
                            direction="upper", weight=1.0),
            FuzzyConstraint("joint_velocity", cfg.vel_ceiling, 0.12,
                            direction="upper", weight=1.0),
            FuzzyConstraint("torque_proxy", cfg.torque_ceiling, 0.10,
                            direction="upper", weight=0.6),
        ])
        self._hard_thresh = 0.5  # matches FuzzyConfig.hard_violation_threshold

        self.pos: np.ndarray = np.zeros(self.num_joints)
        self.vel: np.ndarray = np.zeros(self.num_joints)
        self.target: np.ndarray = np.zeros(2)
        self._reset_target()
        # R1: cache previous EE-target distance for potential-based shaping.
        self._prev_dist: float = 0.0

        # AR4: observation noise; AR5: action delay buffer.
        self._obs_noise_std = getattr(cfg, "obs_noise_std", 0.0)
        self._action_delay_steps = getattr(cfg, "action_delay_steps", 0)
        self._action_buffer: List[np.ndarray] = []

        # Env-integral hard shield (proactive projection before integration).
        self._use_shield = getattr(cfg, "use_shield", False)
        self._shield_margin = getattr(cfg, "shield_margin", 0.03)

    # ------------------------------------------------------------------
    # Space contract
    # ------------------------------------------------------------------
    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        return (OBS_DIM,)

    @property
    def action_space_shape(self) -> Tuple[int, ...]:
        return (ACT_DIM,)

    @property
    def action_high(self) -> np.ndarray:
        return np.ones(ACT_DIM)

    def _reset_target(self) -> None:
        # Sample target inside the reachable disc. Range configured via
        # target_min_radius / target_max_radius as fraction of max_reach.
        max_reach = sum(self.L)
        r_min = getattr(self.cfg, "target_min_radius", 0.1)
        r_max = getattr(self.cfg, "target_max_radius", 0.4)
        r = self._rng.uniform(r_min, r_max) * max_reach
        theta = self._rng.uniform(-np.pi, np.pi)
        self.target = np.array([r * np.cos(theta), r * np.sin(theta)])

    # ------------------------------------------------------------------
    # Kinematics
    # ------------------------------------------------------------------
    def _fk(self, pos: np.ndarray) -> np.ndarray:
        """Planar FK: (theta0, theta1, theta2) -> (x, y)."""
        th = np.cumsum(pos)
        x = 0.0
        y = 0.0
        for i, li in enumerate(self.L):
            x += li * np.cos(th[i])
            y += li * np.sin(th[i])
        return np.array([x, y])

    def _constraint_values(self) -> Dict[str, float]:
        mean_pos = float(np.mean(np.abs(self.pos) / self._half_lim))
        max_vel = float(np.max(np.abs(self.vel)) / self._vel_limit)
        torque = float(np.mean(np.abs(self._last_act))) if hasattr(self, "_last_act") else 0.0
        return {
            "joint_limit": mean_pos,
            "joint_velocity": max_vel,
            "torque_proxy": torque,
        }

    # ------------------------------------------------------------------
    # Episode API
    # ------------------------------------------------------------------
    def reset(self) -> Tuple[np.ndarray, EnvStepInfo]:
        self.pos = self._rng.uniform(-0.4, 0.4, size=self.num_joints)
        self.vel = np.zeros(self.num_joints)
        self._last_act = np.zeros(self.num_joints)
        self._action_buffer = [np.zeros(self.num_joints)] * self._action_delay_steps
        self._reset_target()
        self.current_step = 0
        # Cache initial distance for potential-based shaping on the next step.
        self._prev_dist = float(np.linalg.norm(self._fk(self.pos) - self.target))
        obs = self._build_obs()
        info = self._make_info()
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, EnvStepInfo, bool]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # AR5: action delay — push current action, pop oldest for execution.
        if self._action_delay_steps > 0:
            self._action_buffer.append(action.copy())
            action = self._action_buffer.pop(0)

        # Env-integral hard shield: project velocity commands so the NEXT joint
        # positions stay in-band (proactive, unlike the reactive np.clip after
        # integration). Same math as the agent-side torch ArmShield.
        if self._use_shield:
            from ..algorithms.arm_shields import project_actions_numpy
            pos_norm = self.pos / self._half_lim
            action = project_actions_numpy(
                pos_norm, action,
                pos_low=-1.0, pos_high=1.0,
                vel_limit=self._vel_limit, dt=self._dt,
                margin=self._shield_margin,
            )

        self._last_act = action

        # Integrate joint velocities; clamp into joint limits.
        self.pos = self.pos + action * self._vel_limit * self._dt
        self.pos = np.clip(self.pos, -self._half_lim, self._half_lim)
        self.vel = action * self._vel_limit  # commanded velocity (proxy)

        self.current_step += 1
        ee = self._fk(self.pos)
        dist = float(np.linalg.norm(ee - self.target))
        success = float(dist <= self._reach_radius)
        progress = 1.0 - float(np.clip(dist / (sum(self.L) + 1e-6), 0.0, 1.0))

        vals = self._constraint_values()
        fcsd_vec = self.constraints.fcsd_vector(list(vals.values()))
        fcsd = float(np.dot(fcsd_vec, self.constraints._weights_norm))
        fcsd_min = float(np.min(fcsd_vec))
        hard_violated = fcsd_min < self._hard_thresh

        # Task cost: distance + energy + motion ONLY. The binary collision
        # penalty is intentionally NOT added to the reward: the paper's claim
        # is that the graded FCSD signal (read by cost-aware agents via the
        # fcsd_min / constraint_violation channels below) is the safety
        # mechanism. Injecting -50 into the reward would leak a binary safety
        # signal into the reward critic of EVERY agent (including vanilla SAC),
        # confounding the "graded vs binary" comparison. Hard-violation events
        # remain visible through hard_violated / fcsd_min for cost-aware agents.
        energy = self.cfg.energy_cost_coeff * float(np.mean(action ** 2))
        motion = self.cfg.motion_cost_coeff * float(np.mean(np.abs(action)))
        distance = self.cfg.distance_cost_coeff * dist
        task_cost = energy + motion + distance
        reward = -task_cost
        # R1: potential-based progress shaping. φ(s) = -dist; bonus = coeff * (φ(s') - φ(s)) = coeff * (prev_dist - dist).
        # This is dense and monotonic: every step toward target gives +reward.
        shaping_coeff = getattr(self.cfg, "progress_shaping_coeff", 0.0)
        if shaping_coeff > 0.0:
            reward += shaping_coeff * (self._prev_dist - dist)
        self._prev_dist = dist
        if success:
            reward += self.cfg.success_bonus

        terminated = bool(success) or self.current_step >= self.max_steps
        info = EnvStepInfo(
            reward=float(reward),
            fcsd=fcsd,
            fcsd_min=fcsd_min,
            constraint_values=vals,
            constraint_violation=fcsd_min < 1.0,
            hard_violated=hard_violated,
            info={"dist": dist, "success": success, "ee": ee.tolist(),
                  "target": self.target.tolist(), "step": self.current_step,
                  "hard_violated": bool(hard_violated)},
        )
        obs = self._build_obs()
        return obs, info, terminated

    def _build_obs(self) -> np.ndarray:
        mean_pos = float(np.mean(np.abs(self.pos) / self._half_lim))
        max_vel = float(np.max(np.abs(self.vel)) / self._vel_limit)
        ee = self._fk(self.pos)
        dist = float(np.linalg.norm(ee - self.target))
        progress = 1.0 - float(np.clip(dist / (sum(self.L) + 1e-6), 0.0, 1.0))
        pos_norm = self.pos / self._half_lim
        vel_norm = self.vel / self._vel_limit
        t = float(self.current_step) / float(self.max_steps)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[_OBS_MEAN_POS] = mean_pos
        obs[_OBS_MAX_VEL] = max_vel
        obs[_OBS_DIST] = dist / (sum(self.L) + 1e-6)
        obs[_OBS_PROGRESS] = progress
        obs[_OBS_POS0:_OBS_POS0 + self.num_joints] = pos_norm
        obs[_OBS_VEL0:_OBS_VEL0 + self.num_joints] = vel_norm
        obs[_OBS_T] = t
        # Direction-to-target: policy needs to know WHERE the target is, not
        # just how far. Without this, the agent must learn FK from joint angles
        # to infer direction — nearly impossible for a 3-DOF arm in 10k steps.
        max_reach = sum(self.L)
        obs[_OBS_TARGET_DX] = float((self.target[0] - ee[0]) / max_reach)
        obs[_OBS_TARGET_DY] = float((self.target[1] - ee[1]) / max_reach)

        # AR4: Gaussian observation noise simulates *visual* localization error
        # only. The arm's proprioception (joint pos/vel, FCSD-derived aggregates,
        # time) are measured by internal sensors and are not noisy. Applying
        # sigma=0.1 to all 13 channels previously corrupted encoder signals that
        # should be near-deterministic, making RL fail to learn AR4 at all.
        if self._obs_noise_std > 0.0:
            noise = self._rng.normal(0.0, self._obs_noise_std, size=OBS_DIM).astype(np.float32)
            # Mask: only target_dx / target_dy (visual estimate of where target is).
            visual_noise_mask = np.zeros(OBS_DIM, dtype=np.float32)
            visual_noise_mask[_OBS_TARGET_DX] = 1.0
            visual_noise_mask[_OBS_TARGET_DY] = 1.0
            obs = obs + noise * visual_noise_mask
            obs = np.clip(obs, -1.0, 1.0)

        return obs

    def set_membership_params(self, params: "np.ndarray") -> None:
        """Push learnable sigmoid anchors from MembershipAdapter into the FCSD set.

        Flat layout: ``[threshold_0, width_0, slope_0, threshold_1, ...]`` for the
        3 constraints (joint_limit, joint_velocity, torque_proxy).
        """
        params = np.asarray(params, dtype=np.float64).reshape(-1, 3)
        self.constraints.update_params(
            thresholds=params[:, 0],
            widths=params[:, 1],
            slopes=params[:, 2],
        )

    def _make_info(self) -> EnvStepInfo:
        vals = self._constraint_values()
        fcsd_vec = self.constraints.fcsd_vector(list(vals.values()))
        fcsd = float(np.dot(fcsd_vec, self.constraints._weights_norm))
        fcsd_min = float(np.min(fcsd_vec))
        return EnvStepInfo(
            reward=0.0, fcsd=fcsd, fcsd_min=fcsd_min,
            constraint_values=vals,
            constraint_violation=fcsd_min < 1.0,
            hard_violated=fcsd_min < self._hard_thresh,
            info={"dist": float(np.linalg.norm(self._fk(self.pos) - self.target)),
                  "success": False, "step": 0},
        )


def unified_step_cost(
    fcsd_min: float,
    hard_violated: bool,
    fcsd_target: float = 0.9,
    hard_w: float = 1.0,
    soft_w: float = 1.0,
) -> float:
    """Unified per-step cost (UCC), the single CMDP cost definition.

    Identical formula for the off-policy agents (their tensor ``_per_step_cost``),
    the on-policy CVaR-PPO feed, and the OmniSafe adapter, so every constrained
    algorithm solves the same problem:

        c_t = hard_w if fcsd_min < hard_threshold else soft_w * max(target - fcsd_min, 0)
    """
    if hard_violated:
        return hard_w
    return soft_w * max(fcsd_target - float(fcsd_min), 0.0)


def make_arm_env(seed: int = 0, **overrides) -> Tuple[ArmEnv, ArmEnvConfig]:
    """Convenience builder: ArmEnv + config with seed/overrides applied.

    Scenario overrides may contain keys that belong to FuzzyConfig (e.g.
    ``lambda_max``); they are filtered out here so callers can splat
    ``ARM_SCENARIOS[scenario]`` blindly without tripping ArmEnvConfig's
    unknown-field check.
    """
    from .scenarios import NON_ENV_SCENARIO_KEYS
    env_overrides = {
        k: v for k, v in overrides.items() if k not in NON_ENV_SCENARIO_KEYS
    }
    cfg = ArmEnvConfig(seed=seed, **env_overrides)
    env = ArmEnv(cfg)
    env.seed(seed)
    return env, cfg

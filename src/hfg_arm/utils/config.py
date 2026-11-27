"""Configuration management using dataclasses (immutable).

hfg_arm: robotic-arm-safe-operation instantiation of the HFG-SRL framework.
The two-layer mechanism (upper Fuzzy-Lagrangian cost critic + lower TSK
potential-based shaping) is domain-agnostic; this config defines the arm
environment's physical parameters and safety anchors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ArmEnvConfig:
    """Robotic-arm environment configuration (planar 3-DOF arm, task space).

    The env is a simplified planar 3-joint arm tracking a 2D target. Joint
    angles are normalized to [-1, 1] over their limits; velocities to
    [-1, 1] over ``joint_velocity_limit``.

    Observation (11):
        [mean_pos_norm, max_vel_norm, dist_to_target, success_progress,
         j0_pos, j1_pos, j2_pos, j0_vel, j1_vel, j2_vel, t]
    Action (3): joint velocity commands in [-1, 1] * joint_velocity_limit.
    """

    mode: str = "arm_env"
    # Kinematics
    num_joints: int = 3
    link_lengths: List[float] = field(default_factory=lambda: [1.0, 0.8, 0.6])
    joint_limits: List[float] = field(default_factory=lambda: [2.4, 2.4, 2.4])  # rad half-range
    joint_velocity_limit: float = 1.5  # rad/s
    dt: float = 0.05  # control period (s)
    # Safety anchors (normalized ceilings)
    joint_limit_ceiling: float = 0.95  # |pos| fraction of limit = hard ceiling
    vel_ceiling: float = 0.9  # |vel| fraction of velocity limit
    torque_ceiling: float = 0.95  # mean |act| proxy ceiling (normalized command)
    fcsd_target: float = 0.9
    # Task
    target_reach_radius: float = 0.20  # success radius (workspace units)
    max_episode_steps: int = 200
    # Costs (per-step, cost-unit calibration ~O(1))
    energy_cost_coeff: float = 0.1  # per unit^2 of joint command
    motion_cost_coeff: float = 0.05  # per unit of |vel|
    distance_cost_coeff: float = 1.0  # per unit EE-target distance
    collision_penalty: float = 50.0  # per hard-violated step (joint limit breach)
    seed: int = 42
    # Robustness scenarios (AR4 / AR5):
    obs_noise_std: float = 0.0  # AR4: Gaussian noise std added to observations
    action_delay_steps: int = 0  # AR5: delay action by N steps (FIFO buffer)


@dataclass(frozen=True)
class FuzzyConfig:
    """Fuzzy system configuration."""
    # TSK fuzzy system
    num_rules: int = 16
    num_inputs: int = 4  # mean_pos, max_vel, dist_to_target, success_progress
    num_outputs: int = 1  # safety potential bias
    membership_type: str = "gaussian"  # gaussian | trapezoidal
    # Reward shaping
    reward_shaping_weight_init: float = 1.0
    reward_shaping_weight_final: float = 0.1
    reward_shaping_decay_steps: int = 50000
    # Fuzzy-Lagrangian. Lambda is in cost units: the actor penalty is
    # lambda * cost_hat where cost_hat is the cost-critic's predicted
    # *discounted cumulative* FCSD deficit (effective horizon ~1/(1-gamma)~100).
    # Calibration: the penalty must be on the same order as the SAC actor loss
    # (~O(100) task Q). lambda_init=500 was sized for a *per-step* cost, but the
    # implementation multiplies by cumulative cost (~100x per step), which made
    # the safety term ~100x the task gradient and pinned lambda at the cap.
    # Recalibrated so lambda * cost_hat ~ O(100) at init and lambda can both grow
    # under violation and relax under surplus (dual equilibrium), guarded by
    # tests/test_fuzzy_lagrangian.py.
    lambda_init: float = 1.0
    lambda_lr: float = 0.02  # log-space growth rate (tuned: 0.05 pinned at cap)
    lambda_min: float = 0.0
    lambda_max: float = 10.0  # tuned: 50 made safety term dominate actor loss
    fcsd_target: float = 0.9  # target min-FCSD (worst-constraint satisfaction degree)
    # Shield-activation penalty: mu * hinge(raw, shielded) so the policy
    # learns to stay *inside* the shield band instead of relying on the clamp.
    shield_act_penalty_mu: float = 8.0
    # Shield margin (fraction of normalized joint range). 0.05 was too wide —
    # hinge never activated. 0.02 forces the actor to stay tightly in-band.
    shield_margin: float = 0.03
    # B2: Cost-critic target separates hard violations (fcsd_min < threshold)
    # from soft shortfalls.
    hard_violation_threshold: float = 0.5
    hard_violation_cost_weight: float = 1.0
    soft_violation_cost_weight: float = 0.1
    # Dual-equilibrium control: when the batch has zero hard violations AND
    # fcsd is above target (soft surplus), lambda DECAYS gently so the
    # multiplier reaches a stable equilibrium instead of being pinned at the
    # cap. The decay only fires above the target+deadband (not while fcsd is
    # below target or any hard crossing occurred), so it cannot collapse the
    # multiplier while the policy is one bad step from a hard violation.
    # Guarded by test_lambda_relaxes_when_fcsd_above_target.
    freeze_lambda_on_no_violation: bool = False
    # Fuzzy rules
    use_expert_rules: bool = True
    expert_rule_confidence: float = 0.8
    # Ablation switch: disable the upper fuzzy-Lagrangian safety layer.
    use_fuzzy_lagrangian: bool = True
    # Fuzzy-CVaR: risk-sensitive tail term over graded FCSD deficits.
    cvar_alpha: float = 0.1
    cvar_weight: float = 0.0
    # Alpha gating (B): freeze SAC auto-alpha when constraints are not yet met
    # (within deadband of fcsd_target). Low entropy under constraint pressure
    # is a safety requirement, not entropy collapse.
    use_alpha_gate: bool = True
    alpha_gate_deadband: float = 0.05
    # KR-Dual W2 worst-case cost-critic bonus (E). Default off (dro_k=0) so
    # existing RQ1 runs are bit-identical; enable via config for DRO ablations.
    dro_k: int = 0
    kr_radius: float = 0.0
    kr_radius_final: float = 0.0
    kr_radius_decay_steps: int = 0
    kr_dynamic_scale: float = 0.0
    kr_grad_clip: float = 1.0
    kr_mc_weight: float = 0.0
    dro_arrival_radius: float = 0.0
    # MembershipAdapter (F): learnable sigmoid anchors for the fuzzy constraint
    # set. When False, the expert priors baked into ArmEnv are frozen.
    learn_membership: bool = False
    membership_reg_lambda: float = 0.0


@dataclass(frozen=True)
class AlgorithmConfig:
    """Algorithm hyperparameters."""
    name: str = "hfg_sac"
    # SAC basics
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2
    auto_alpha: bool = True
    target_update_interval: int = 1
    # Network architecture
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = "relu"
    # Training
    batch_size: int = 256
    updates_per_step: int = 1
    # Baseline-specific hyperparameters
    cv_alpha: float = 0.95  # CVaR confidence level (WCSAC)
    cv_lr: float = 3e-4  # VaR-anchor learning rate (WCSAC)
    cv_budget: float = 0.1  # CVaR cost budget d (CVaR-PPO dual)
    cv_lambda_init: float = 1.0  # initial tail multiplier (CVaR-PPO)
    cv_lambda_lr: float = 0.01  # tail multiplier ascent rate (CVaR-PPO)
    barrier_beta: float = 1.0  # log-barrier steepness (CSAC-LB)
    barrier_cost_budget: float = 0.1  # constraint budget c inside barrier (CSAC-LB)
    barrier_eps: float = 1e-3  # barrier singularity protection
    # Logging
    log_interval: int = 1000


@dataclass(frozen=True)
class HFGConfig:
    """Top-level configuration for HFG-SRL (arm instantiation)."""
    env: ArmEnvConfig = field(default_factory=ArmEnvConfig)
    fuzzy: FuzzyConfig = field(default_factory=FuzzyConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    seed: int = 42
    device: str = "auto"  # auto | cpu | cuda
    output_dir: str = "outputs"
    experiment_name: str = "default"

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to nested dictionary."""
        return _dataclass_to_dict(self)


def _dataclass_to_dict(obj: Any) -> Any:
    """Recursively convert dataclass to dict."""
    from dataclasses import asdict, is_dataclass
    if is_dataclass(obj):
        return {k: _dataclass_to_dict(v) for k, v in asdict(obj).items()}
    elif isinstance(obj, list):
        return [_dataclass_to_dict(v) for v in obj]
    elif isinstance(obj, dict):
        return {k: _dataclass_to_dict(v) for k, v in obj.items()}
    return obj

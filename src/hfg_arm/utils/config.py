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

    Observation (13):
        [mean_pos_norm, max_vel_norm, dist_to_target, success_progress,
         j0_pos, j1_pos, j2_pos, j0_vel, j1_vel, j2_vel, t,
         target_dx, target_dy]
    The dx/dy channels (normalized by max_reach) give the policy the target
    direction; without them it must learn FK from joint angles to infer where
    the target is, which is intractable within 30k steps for a 3-DOF arm.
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
    # Target sampling range (fraction of max_reach). Default [0.1, 0.4] means
    # target distance = 0.1*2.4 ~ 0.4*2.4 = 0.24 ~ 0.96. Old range [0.15, 0.6]
    # pushed targets to 1.44 (60% of max reach), making 0.20-radius success
    # nearly impossible in 200 steps.
    target_min_radius: float = 0.1
    target_max_radius: float = 0.4
    max_episode_steps: int = 200
    # Sparse success bonus added to reward on the terminal success step.
    # Default 50.0: 30k single-seed validation on AR1/AR3 showed 10.0 leaves
    # the bonus too small relative to cumulative distance cost (~-200/ep), so
    # the critic never learns to chase the sparse terminal signal. 50.0 gives
    # a competitive terminal reward without destabilizing Q scale.
    success_bonus: float = 50.0
    # R1: dense potential-based progress shaping. reward += coeff * (prev_dist
    # - dist) = coeff * (φ(s) - γφ(s')) with φ=-dist. Default 2.0: 30k single-
    # seed validation on AR1/AR3 showed 0.0/1.0 left the policy stuck in the
    # "do nothing = no loss" local optimum (success 0.0-0.10), while 2.0 broke
    # through (success 0.40 AR1 / 0.50 AR3, cost ~0). Ng 1999 PBRS guarantee:
    # potential-based shaping does not change optimal policy, only learning speed.
    progress_shaping_coeff: float = 2.0
    # Costs (per-step, cost-unit calibration ~O(1))
    energy_cost_coeff: float = 0.1  # per unit^2 of joint command
    motion_cost_coeff: float = 0.05  # per unit of |vel|
    distance_cost_coeff: float = 1.0  # per unit EE-target distance
    collision_penalty: float = 50.0  # per hard-violated step (joint limit breach)
    seed: int = 42
    # Robustness scenarios (AR4 / AR5):
    obs_noise_std: float = 0.0  # AR4: Gaussian noise std added to observations
    action_delay_steps: int = 0  # AR5: delay action by N steps (FIFO buffer)
    # Env-integral hard shield (joint-velocity projection before integration).
    # Default OFF: the main RQ1 table keeps baselines unshielded; hfg_sac
    # carries its own internal torch shield. Enabled explicitly for the shield
    # 2x2 attribution cells (e.g. --env-shield) so any agent is trained behind
    # the SAME proactive joint-limit guarantee. Must match FuzzyConfig margin.
    use_shield: bool = False
    shield_margin: float = 0.03


@dataclass(frozen=True)
class FuzzyConfig:
    """Fuzzy system configuration."""
    # TSK fuzzy system
    num_rules: int = 16
    num_inputs: int = 4  # mean_pos, max_vel, dist_to_target, success_progress
    num_outputs: int = 1  # safety potential bias
    membership_type: str = "gaussian"  # gaussian | trapezoidal
    # Reward shaping. Final weight 0.3 (upgraded from 0.1): 3-seed 10k smoke
    # on AR1/AR2/AR3 showed AR2 cost dropping ~100x (2.08 -> 0.02 mean) with
    # no AR1/AR3 regression, because keeping TSK expert rules active past
    # decay anchors the policy inside the tight joint-limit band.
    reward_shaping_weight_init: float = 1.0
    reward_shaping_weight_final: float = 0.3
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
    # λ_max recalibrated 10.0 -> 3.0 (validated 20k seed0 AR1/AR3).
    # Old value 10 let lambda saturate in <2k updates: the safety penalty
    # lambda*C_hat reached -24 ~ -150, comparable in magnitude to the SAC
    # task term (44 ~ 129), pushing the deterministic policy into an |a|->0
    # absorbing state ("safe but idle", success 0.15 +/- 0.05).
    # At lambda_max=3 the penalty shrinks to ~3% of the task term: the policy
    # dares to move again, success = 0.70 AR1 / 0.80 AR3, episodic cost ~0,
    # hard violation = 0, episode length drops from 200 to ~42 steps.
    # Reason: C_hat is a *cumulative* cost estimate (horizon ~1/(1-gamma)~100),
    # so even lambda=1 already amplifies per-step cost ~100x; lambda=10 was
    # sized for a per-step cost, not cumulative.
    #
    # Per-scenario override (see env/scenarios.py):
    #   AR2 (tight joint_limits=1.8) needs lambda_max=5 to keep cost=0.14 /
    #     viol=0.5% while preserving success=0.40; at lambda_max=3 cost
    #     ballooned to 9.9 with 6.3% hard violations.
    #   Global lambda_max=5 was tried and REGRESSED AR1 success 0.70 -> 0.30
    #     (tighter lambda over-suppresses AR1). Hence the default stays 3 and
    #     AR2 sets lambda_max=5 via ARM_SCENARIOS override.
    # 3.0 caps the penalty at ~3% of a typical task-term magnitude on AR1/AR3.
    lambda_max: float = 3.0
    # Tier-1 warmup: hold lambda=0 for the first N actor-update steps so the
    # policy learns the basic reach task before the safety pressure ramps in.
    # Default 0 = existing behaviour (safety from step 1). Recommended range:
    # 3000-8000 updates (roughly 1/2 to 1/8 of a 60k training budget).
    lambda_warmup_steps: int = 0
    fcsd_target: float = 0.9  # target min-FCSD (worst-constraint satisfaction degree)
    # Shield-activation penalty: mu * hinge(raw, shielded) so the policy
    # learns to stay *inside* the shield band instead of relying on the clamp.
    shield_act_penalty_mu: float = 8.0
    # Shield margin (fraction of normalized joint range). 0.05 was too wide —
    # hinge never activated. 0.02 forces the actor to stay tightly in-band.
    shield_margin: float = 0.03
    # TSK membership sigma override. Defaults of 0.08 (CLOSE) / 0.10 (NEAR_DONE)
    # are narrower than AR4 obs_noise_std=0.1, causing rule-firing jitter at the
    # approach phase. AR4 scenario sets these wider (0.15) so expert shaping
    # stays stable under perceptual noise. None = use hard-coded default in
    # fuzzy_rules.py.
    tsk_sigma_close: Optional[float] = None
    tsk_sigma_near_done: Optional[float] = None
    # B2: Cost-critic target separates hard violations (fcsd_min < threshold)
    # from soft shortfalls.
    hard_violation_threshold: float = 0.5
    hard_violation_cost_weight: float = 1.0
    # Soft deficit weight: set to 1.0 so train-time cost matches eval-time
    # episodic_cost_return = max(fcsd_target - fcsd_min, 0). Previously 0.1
    # created a 10x train/eval mismatch. HFG-SAC is unaffected because its
    # fcsd_min saturates > 0.9 (deficit = 0); WCSAC (fcsd~0.54) is the main
    # consumer.
    soft_violation_cost_weight: float = 1.0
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
    # Hard ArmShield toggle inside hfg_sac. When False, the agent emits raw
    # actions (no proactive projection, no hinge penalty); pair with an
    # unshielded env (ArmEnvConfig.use_shield=False) to isolate the pure
    # fuzzy-Lagrangian safety contribution in the shield 2x2 ablation.
    use_shield: bool = True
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
    # CVaR-PPO budget calibration. ``returns_c`` is the GAE-discounted cost
    # return over the rollout window (horizon ~1/(1-gamma)~100, so at typical
    # per-step FCSD deficit ~0.01, returns_c ~ 1). Old default cv_budget=0.1
    # was sized for a PER-STEP cost and was always << returns_c, driving
    # lambda_tail straight to its cap 100. Re-calibrated to rho/(1-gamma) =
    # 0.01/0.01 = 1.0, matching Safe-SAC / CSAC-LB / HFG-SAC cumulative units.
    cv_budget: float = 1.0  # CVaR cumulative cost budget (CVaR-PPO dual)
    cv_lambda_init: float = 1.0  # initial tail multiplier (CVaR-PPO)
    cv_lambda_lr: float = 0.01  # tail multiplier ascent rate (CVaR-PPO)
    barrier_beta: float = 1.0  # log-barrier steepness (CSAC-LB)
    # CSAC-LB budget calibration.
    # The barrier is applied to cost_hat = Bellman-discounted C(s,a), which is
    # a CUMULATIVE cost estimate (effective horizon ~1/(1-gamma)~100 at
    # gamma=0.99). Per-step FCSD deficit is O(0.0005..0.05), so cumulative
    # C_hat is O(0.05..5). Old default c=0.1 was sized for a PER-STEP budget
    # and was always << C_hat, clamping margin to eps=1e-3 and freezing the
    # barrier into a constant -log(1e-3)/beta (~6.9) with zero actor gradient.
    # Re-calibrated to the per-step budget rho=0.01 we used for HFG-SAC:
    #   c = rho / (1 - gamma) = 0.01 / 0.01 = 1.0
    # This makes the barrier active when C_hat ~ 1 (i.e. cumulative soft cost
    # ~100x per-step), matching the dual equilibrium of HFG-SAC lambda=3.
    barrier_cost_budget: float = 1.0  # cumulative budget c inside barrier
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

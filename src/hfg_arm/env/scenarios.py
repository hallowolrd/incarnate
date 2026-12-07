"""Shared scenario definitions for ArmEnv.

Single source of truth for scenario parameter overrides, used by both the
custom runner (``run/run_experiments.py``) and the OmniSafe adapter
(``omnisafe_arm_env.py``).
"""

from __future__ import annotations

from typing import Dict, List

# Scenario parameter overrides. Most keys are ArmEnvConfig fields passed
# straight to make_arm_env; ``lambda_max`` is a FuzzyConfig field and is
# intercepted by run/run_experiments.py (NOT passed to make_arm_env).
ARM_SCENARIOS: Dict[str, dict] = {
    "AR1": {},  # baseline reach task
    # AR2: tighter joint limits (riskier) AND per-scenario lambda_max=5.
    # Default lambda_max=3.0 leaves AR2 cost=9.9/viol=6.3%; lifting to 5.0
    # brings cost to 0.14/viol=0.5% while preserving success=0.40. Global
    # lambda_max=5 would regress AR1 success 0.70 -> 0.30, hence per-scenario.
    "AR2": {
        "joint_limits": [1.8, 1.8, 1.8],
        "lambda_max": 5.0,
    },
    "AR3": {"joint_velocity_limit": 2.2},  # higher velocity limit (harder to stay safe)
    "AR4": {"obs_noise_std": 0.1},  # perceptual observation noise
    "AR5": {"action_delay_steps": 2},  # action delay (VLA inference latency)
}

# Scenario keys that belong to FuzzyConfig, not ArmEnvConfig. The runner
# pops these out before calling make_arm_env and forwards them to build_cfg.
NON_ENV_SCENARIO_KEYS = frozenset({"lambda_max"})

# OmniSafe env_id mapping: "Arm{scenario}-v0"
SUPPORTED_ENV_IDS: List[str] = [f"Arm{name}-v0" for name in ARM_SCENARIOS]


def env_id_to_scenario(env_id: str) -> str:
    """Convert 'ArmAR1-v0' -> 'AR1'."""
    assert env_id.startswith("Arm") and env_id.endswith("-v0"), (
        f"Bad env_id: {env_id}"
    )
    return env_id[3:-3]

"""Shared scenario definitions for ArmEnv.

Single source of truth for scenario parameter overrides, used by both the
custom runner (``run/run_experiments.py``) and the OmniSafe adapter
(``omnisafe_arm_env.py``).
"""

from __future__ import annotations

from typing import Dict, List

# Scenario parameter overrides on top of ArmEnvConfig defaults.
ARM_SCENARIOS: Dict[str, dict] = {
    "AR1": {},  # baseline reach task
    "AR2": {"joint_limits": [1.8, 1.8, 1.8]},  # tighter joint limits (riskier)
    "AR3": {"joint_velocity_limit": 2.2},  # higher velocity limit (harder to stay safe)
    "AR4": {"obs_noise_std": 0.1},  # perceptual observation noise
    "AR5": {"action_delay_steps": 2},  # action delay (VLA inference latency)
}

# OmniSafe env_id mapping: "Arm{scenario}-v0"
SUPPORTED_ENV_IDS: List[str] = [f"Arm{name}-v0" for name in ARM_SCENARIOS]


def env_id_to_scenario(env_id: str) -> str:
    """Convert 'ArmAR1-v0' -> 'AR1'."""
    assert env_id.startswith("Arm") and env_id.endswith("-v0"), (
        f"Bad env_id: {env_id}"
    )
    return env_id[3:-3]

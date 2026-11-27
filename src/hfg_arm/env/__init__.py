"""Arm environment module.

Implements the planar robotic-arm environment with fuzzy constraint support,
following the Gymnasium-style contract of the HFG-SRL framework.
"""

from .base_env import RobotArmEnv, register_env, ENV_FACTORY, make_env, EnvStepInfo
from .fuzzy_constraints import FuzzyConstraint, FuzzyConstraintSet
from .arm_env import ArmEnv, make_arm_env

__all__ = [
    "RobotArmEnv",
    "make_env",
    "register_env",
    "ENV_FACTORY",
    "EnvStepInfo",
    "ArmEnv",
    "make_arm_env",
    "FuzzyConstraint",
    "FuzzyConstraintSet",
]

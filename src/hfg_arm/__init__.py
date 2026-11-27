"""
hfg_arm: Hierarchical Fuzzy-Guided Safe Reinforcement Learning (HFG-SRL)
for planar 3-DOF robotic-arm reach under joint-limit / joint-velocity /
torque-proxy constraints.
"""

from .utils.config import HFGConfig

__all__ = [
    "HFGConfig",
]

__version__ = "0.1.0"

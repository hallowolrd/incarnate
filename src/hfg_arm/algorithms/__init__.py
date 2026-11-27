"""Algorithm module (hfg_arm, robotic-arm safe operation).

Core algorithms and baselines:
- HFG-SAC: Hierarchical Fuzzy-Guided Soft Actor-Critic (main algorithm)
- Safe SAC: Standard Lagrangian SAC baseline
- SAC: Vanilla Soft Actor-Critic
- Fuzzy SAC: SAC + fuzzy reward shaping (no constraint protection) — RQ4 ablation variant
- CSAC-LB: Constrained SAC with logarithmic barrier
- WCSAC: Worst-Case SAC with CVaR actor (off-policy CVaR baseline)
- CVaR-PPO: Clipped-Lagrangian CVaR-PPO (on-policy CVaR baseline, RQ3)
- Fuzzy-Lagrangian: fuzzy constraint satisfaction module (upper layer of HFG-SAC)
"""

from .base_agent import BaseAgent, register_agent, AGENT_FACTORY, make_agent
from .hfg_sac import HFGSAC
from .fuzzy_lagrangian import FuzzyLagrangian
from .safe_sac import SafeSAC
from .sac import SAC
from .fuzzy_sac import FuzzySAC
from .csac_lb import CSACLB
from .wcsac import WCSAC
from .cvar_ppo import CVaRPPO
from .cbf_shield import CBFShield
from .binary_cost_sac import BinaryCostSAC

__all__ = [
    "BaseAgent",
    "register_agent",
    "AGENT_FACTORY",
    "make_agent",
    "HFGSAC",
    "FuzzyLagrangian",
    "SafeSAC",
    "SAC",
    "FuzzySAC",
    "CSACLB",
    "WCSAC",
    "CVaRPPO",
    "CBFShield",
    "BinaryCostSAC",
]

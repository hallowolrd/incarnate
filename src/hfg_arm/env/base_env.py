"""Base environment interface for hfg_arm (robotic-arm safe operation).

Follows the Gymnasium-style contract used across the HFG-SRL family:
reset/step return (observation, EnvStepInfo) and (observation, EnvStepInfo,
terminated); EnvStepInfo carries the fuzzy safety scalars (fcsd, fcsd_min)
plus per-constraint values, so the fuzzy-Lagrangian cost critic can be
trained from environment feedback without extra machinery.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..utils.config import ArmEnvConfig

# Global environment registry (decorator + factory pattern)
ENV_FACTORY: Dict[str, type] = {}


def register_env(name: str):
    """Decorator to register an environment class by name."""
    def decorator(cls: type) -> type:
        ENV_FACTORY[name] = cls
        return cls
    return decorator


@dataclass
class EnvStepInfo:
    """Step metadata consumed by the algorithm and logging layers.

    Attributes:
        reward: Environment reward (may include shaping in the caller).
        fcsd: Aggregate fuzzy constraint satisfaction degree (weighted mean).
        fcsd_min: Worst-constraint FCSD (the safety scalar used by the
            cost critic / Lagrangian).
        constraint_values: Per-constraint values (keyed by name).
        constraint_violation: Any soft shortfall (1 - fcsd > 0).
        hard_violated: Any hard threshold crossing (fcsd_min < hard_threshold).
        info: Free-form diagnostics.
    """

    reward: float
    fcsd: float
    fcsd_min: float
    constraint_values: Dict[str, float] = field(default_factory=dict)
    constraint_violation: bool = False
    hard_violated: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


class RobotArmEnv(ABC):
    """Abstract base class for arm environments.

    Concrete environments implement reset/step plus the observation/action
    space contract. The fuzzy constraint set (FuzzyConstraintSet) is owned
    by the concrete env and evaluated inside step().
    """

    def __init__(self, cfg: ArmEnvConfig):
        self.cfg = cfg
        self.current_step: int = 0
        self.max_steps: int = cfg.max_episode_steps
        self._seed: Optional[int] = None
        self._np_random: Optional[np.random.Generator] = None

    def seed(self, seed: int) -> None:
        self._seed = seed
        self._np_random = np.random.default_rng(seed)

    @property
    def mode(self) -> str:
        return self.cfg.mode

    @property
    @abstractmethod
    def observation_space_shape(self) -> Tuple[int, ...]:
        """Shape of the observation space."""
        ...

    @property
    @abstractmethod
    def action_space_shape(self) -> Tuple[int, ...]:
        """Shape of the action space."""
        ...

    @property
    @abstractmethod
    def action_high(self) -> np.ndarray:
        """Upper bound of the action space (per dimension)."""
        ...

    @abstractmethod
    def reset(self) -> Tuple[np.ndarray, EnvStepInfo]:
        """Reset the episode; return (obs, info)."""
        ...

    @abstractmethod
    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, EnvStepInfo, bool]:
        """Advance one control step; return (obs, info, terminated)."""
        ...


def make_env(name: str, cfg: ArmEnvConfig, **kwargs) -> RobotArmEnv:
    """Factory: build an env from the registry by name."""
    if name not in ENV_FACTORY:
        raise ValueError(
            f"Unknown environment '{name}'. Available: {list(ENV_FACTORY.keys())}"
        )
    return ENV_FACTORY[name](cfg, **kwargs)

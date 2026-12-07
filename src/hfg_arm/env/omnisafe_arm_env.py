"""OmniSafe CMDP adapter for ArmEnv.

Wraps the existing numpy-based ArmEnv into the OmniSafe tensor-based CMDP
interface, so that OmniSafe built-in algorithms (SACLag, PPOLag, SACPID, ...)
can be used as authoritative baselines on the same task.

Cost signal: continuous FCSD deficit
    cost_t = max(fcsd_target - fcsd_min, 0)
ranges in [0, ~0.5] and provides gradient in the soft (near-boundary) region.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gymnasium import spaces

from omnisafe.envs.core import CMDP, env_register
from omnisafe.typing import OmnisafeSpace

from .arm_env import make_arm_env, unified_step_cost
from .scenarios import (
    ARM_SCENARIOS,
    NON_ENV_SCENARIO_KEYS,
    SUPPORTED_ENV_IDS,
    env_id_to_scenario,
)


@env_register
class OmniSafeArmEnv(CMDP):
    """ArmEnv wrapped as an OmniSafe CMDP.

    The underlying ArmEnv is completely unchanged. This class only:
      - parses scenario from env_id,
      - converts torch <-> numpy at the boundary,
      - projects FCSD into a continuous per-step cost scalar.
    """

    _support_envs = SUPPORTED_ENV_IDS
    _action_space: OmnisafeSpace
    _observation_space: OmnisafeSpace
    _metadata: dict[str, Any] = {"render.modes": []}

    # We handle time-limit truncation in our own step() (current_step >=
    # max_steps), so no TimeLimit wrapper. We DO need AutoReset: OmniSafe's
    # off-policy rollout loop never calls env.reset() itself — it relies on
    # AutoReset to flip to a fresh observation after done=True. Without it
    # the env gets stuck at the terminal state and every step reads
    # done=True, producing EpLen=1 throughout training.
    need_time_limit_wrapper = False
    need_auto_reset_wrapper = True
    _num_envs = 1

    def __init__(self, env_id: str, **kwargs: Any) -> None:
        super().__init__(env_id)
        seed = kwargs.get("seed", 0)
        # OnlineAdapter passes `device=torch.device(...)` and `num_envs=...`.
        # We must return tensors on this device so the agent's GPU-resident
        # networks can consume them. OmniSafe's default ObsNormalize wrapper is
        # disabled for SAC (obs_normalize: False), so device transfer is not
        # handled by any wrapper — we do it ourselves.
        self._device = kwargs.get("device", torch.device("cpu"))
        scenario = env_id_to_scenario(env_id)
        # Strip non-env keys (e.g. lambda_max) so they don't leak into
        # ArmEnvConfig as unknown kwargs.
        overrides = {
            k: v for k, v in ARM_SCENARIOS[scenario].items()
            if k not in NON_ENV_SCENARIO_KEYS
        }
        # Shield 2x2 ablation: allow the env-integral hard projection to be
        # enabled for OmniSafe baselines (defaults off → unchanged RQ1).
        if kwargs.get("use_shield", False):
            overrides["use_shield"] = True
        self._arm, self._arm_cfg = make_arm_env(seed=seed, **overrides)

        self._observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=self._arm.observation_space_shape,
            dtype=np.float32)
        self._action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self._time_limit = self._arm_cfg.max_episode_steps
        self._fcsd_target = self._arm_cfg.fcsd_target
        self._hard_w = getattr(self._arm_cfg, "hard_violation_cost_weight", 1.0)
        self._soft_w = getattr(self._arm_cfg, "soft_violation_cost_weight", 0.1)

    @property
    def max_episode_steps(self) -> int:
        return self._arm_cfg.max_episode_steps

    def step(self, action: torch.Tensor):
        """Advance one control step.

        Args:
            action: torch tensor of shape ``(3,)`` or ``(1, 3)`` in ``[-1, 1]``.

        Returns:
            (obs_t, reward_t, cost_t, terminated_t, truncated_t, info_dict)
        """
        a_np = action.cpu().numpy().squeeze()
        obs_np, env_info, terminated = self._arm.step(a_np)

        # Unified per-step cost (UCC §2.1): identical to the definition used by
        # HFG-SAC / Safe-SAC / CSAC-LB / CVaR-PPO, so every algorithm is solving
        # the same CMDP. Hard violation costs 1.0; a soft FCSD deficit 0.1/unit.
        cost_val = unified_step_cost(
            env_info.fcsd_min, env_info.hard_violated,
            self._fcsd_target, self._hard_w, self._soft_w)

        truncated = self._arm.current_step >= self._arm.max_steps

        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self._device)
        reward_t = torch.tensor(env_info.reward, dtype=torch.float32, device=self._device)
        cost_t = torch.tensor(cost_val, dtype=torch.float32, device=self._device)
        terminated_t = torch.tensor(terminated, dtype=torch.float32, device=self._device)
        truncated_t = torch.tensor(truncated, dtype=torch.float32, device=self._device)

        info = {
            "fcsd": env_info.fcsd,
            "fcsd_min": env_info.fcsd_min,
            "hard_violated": env_info.hard_violated,
            "success": env_info.info.get("success", False),
        }
        return obs_t, reward_t, cost_t, terminated_t, truncated_t, info

    def reset(self, seed=None, options=None):
        """Reset the episode.

        Returns:
            (obs_t, info_dict)
        """
        if seed is not None:
            self.set_seed(seed)
        obs_np, env_info = self._arm.reset()
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self._device)
        info = {
            "fcsd": env_info.fcsd,
            "fcsd_min": env_info.fcsd_min,
            "hard_violated": env_info.hard_violated,
            "success": False,
        }
        return obs_t, info

    def set_seed(self, seed: int) -> None:
        self._arm.seed(seed)

    def render(self):
        return np.zeros((100, 100, 3), dtype=np.uint8)

    def close(self) -> None:
        pass

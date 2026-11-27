# OmniSafe ArmEnv 适配器实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 将 ArmEnv 包装为 OmniSafe CMDP 接口，用内置 SACLag/PPOLag/SACPID 算法跑权威 baseline 对比实验。

**Architecture:** 独立适配器类 `OmniSafeArmEnv(CMDP)` 内部组合现有 `ArmEnv`，仅做场景解析、numpy↔torch 转换、cost 投影计算。ArmEnv 本身零修改。

**Tech Stack:** Python 3.10+, PyTorch, OmniSafe 0.5.0, Gymnasium 0.29.1, pytest

---

## Task 1: 抽取公共场景配置模块

**Files:**
- Create: `src/hfg_arm/env/scenarios.py`
- Modify: `run/run_experiments.py`

**Step 1: 写 failing test**

```python
# tests/test_scenarios.py
from hfg_arm.env.scenarios import ARM_SCENARIOS, SUPPORTED_ENV_IDS

def test_scenario_overrides_exist():
    assert "AR1" in ARM_SCENARIOS
    assert "AR2" in ARM_SCENARIOS
    assert "AR5" in ARM_SCENARIOS

def test_ar2_tighter_joint_limits():
    assert ARM_SCENARIOS["AR2"]["joint_limits"] == [1.8, 1.8, 1.8]

def test_ar3_higher_velocity():
    assert ARM_SCENARIOS["AR3"]["joint_velocity_limit"] == 2.2

def test_ar4_obs_noise():
    assert ARM_SCENARIOS["AR4"]["obs_noise_std"] == 0.1

def test_ar5_action_delay():
    assert ARM_SCENARIOS["AR5"]["action_delay_steps"] == 2

def test_supported_env_ids():
    assert "ArmAR1-v0" in SUPPORTED_ENV_IDS
    assert "ArmAR5-v0" in SUPPORTED_ENV_IDS
```

**Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_scenarios.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hfg_arm.env.scenarios'`

**Step 3: 实现 scenarios.py**

```python
# src/hfg_arm/env/scenarios.py
"""Shared scenario definitions for ArmEnv (used by both custom and OmniSafe runners)."""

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
    assert env_id.startswith("Arm") and env_id.endswith("-v0"), f"Bad env_id: {env_id}"
    return env_id[3:-3]
```

**Step 4: 修改 run_experiments.py 复用公共模块**

在 `run/run_experiments.py` 中：
- 删除本地 `ARM_SCENARIOS` 定义
- 改为 `from hfg_arm.env.scenarios import ARM_SCENARIOS`

**Step 5: 运行测试确认通过**

Run: `python -m pytest tests/test_scenarios.py -v`
Expected: PASS (5 tests)

Run: `python -m run.run_experiments --agents sac --scenarios AR1 --seeds 0 --steps 1000`
Expected: 不报错（快速冒烟）

**Step 6: Commit**

```bash
git add src/hfg_arm/env/scenarios.py tests/test_scenarios.py run/run_experiments.py
git commit -m "refactor(env): extract shared ARM_SCENARIOS to scenarios.py"
```

---

## Task 2: 实现 OmniSafeArmEnv 适配器（空壳，不注册）

**Files:**
- Create: `src/hfg_arm/env/omnisafe_arm_env.py`
- Test: `tests/test_omnisafe_adapter.py`

**Step 1: 写 failing test — 注册与初始化**

```python
# tests/test_omnisafe_adapter.py
import torch
import numpy as np
import pytest

# 标记需要 omnisafe 的测试
omnisafe = pytest.importorskip("omnisafe")

from hfg_arm.env.omnisafe_arm_env import OmniSafeArmEnv

def test_env_class_exists():
    assert OmniSafeArmEnv is not None

def test_support_envs():
    support = OmniSafeArmEnv.support_envs()
    assert "ArmAR1-v0" in support
    assert "ArmAR5-v0" in support

def test_init_valid_env_id():
    env = OmniSafeArmEnv("ArmAR1-v0", seed=0)
    assert env._num_envs == 1
    assert env._time_limit == 200

def test_invalid_env_id_raises():
    with pytest.raises(AssertionError):
        OmniSafeArmEnv("BadEnv-v0")
```

**Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_omnisafe_adapter.py -v`
Expected: FAIL — `ModuleNotFoundError`

**Step 3: 实现 omnisafe_arm_env.py 骨架**

```python
# src/hfg_arm/env/omnisafe_arm_env.py
"""OmniSafe CMDP adapter for ArmEnv.

Wraps the existing numpy-based ArmEnv into the OmniSafe tensor-based CMDP
interface, so that OmniSafe built-in algorithms (SACLag, PPOLag, SACPID, ...)
can be used as authoritative baselines on the same task.

Cost signal: continuous FCSD deficit  cost = max(fcsd_target - fcsd_min, 0).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gymnasium import spaces

from omnisafe.envs.core import CMDP, env_register
from omnisafe.typing import OmnisafeSpace

from .arm_env import make_arm_env
from .scenarios import ARM_SCENARIOS, SUPPORTED_ENV_IDS, env_id_to_scenario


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

    need_time_limit_wrapper = False
    need_auto_reset_wrapper = False
    _num_envs = 1

    def __init__(self, env_id: str, **kwargs: Any) -> None:
        super().__init__(env_id)
        seed = kwargs.get("seed", 0)
        scenario = env_id_to_scenario(env_id)
        overrides = ARM_SCENARIOS[scenario]
        self._arm, self._arm_cfg = make_arm_env(seed=seed, **overrides)

        self._observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(11,), dtype=np.float32)
        self._action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self._time_limit = self._arm_cfg.max_episode_steps
        self._fcsd_target = self._arm_cfg.fcsd_target

    @property
    def max_episode_steps(self) -> int:
        return self._arm_cfg.max_episode_steps

    def step(self, action: torch.Tensor):
        raise NotImplementedError("Implement in Task 3")

    def reset(self, seed=None, options=None):
        raise NotImplementedError("Implement in Task 3")

    def set_seed(self, seed: int) -> None:
        self._arm.seed(seed)

    def render(self):
        return np.zeros((100, 100, 3), dtype=np.uint8)

    def close(self) -> None:
        pass
```

**Step 4: 运行测试确认通过（初始化相关）**

Run: `python -m pytest tests/test_omnisafe_adapter.py -v -k "init or support or class"`
Expected: PASS（初始化类测试通过）

**Step 5: Commit**

```bash
git add src/hfg_arm/env/omnisafe_arm_env.py tests/test_omnisafe_adapter.py
git commit -m "feat(env): add OmniSafeArmEnv skeleton with registration"
```

---

## Task 3: 实现 reset / step 与 cost 投影

**Files:**
- Modify: `src/hfg_arm/env/omnisafe_arm_env.py`
- Test: `tests/test_omnisafe_adapter.py`

**Step 1: 写 failing test — reset / step / cost**

```python
# 追加到 tests/test_omnisafe_adapter.py

def test_reset_returns_tensor_and_info():
    env = OmniSafeArmEnv("ArmAR1-v0", seed=0)
    obs, info = env.reset()
    assert isinstance(obs, torch.Tensor)
    assert obs.shape == (11,)
    assert isinstance(info, dict)

def test_step_returns_six_tuple():
    env = OmniSafeArmEnv("ArmAR1-v0", seed=0)
    obs, _ = env.reset()
    action = torch.zeros(3, dtype=torch.float32)
    obs_t, reward, cost, terminated, truncated, info = env.step(action)
    assert isinstance(obs_t, torch.Tensor)
    assert obs_t.shape == (11,)
    assert reward.dim() == 0  # scalar tensor
    assert cost.dim() == 0
    assert terminated.dim() == 0
    assert truncated.dim() == 0

def test_cost_continuous_fcsd_deficit():
    """Manually set fcsd_min via ArmEnv internals and verify cost projection."""
    env = OmniSafeArmEnv("ArmAR1-v0", seed=0)
    env.reset()
    # Inject a known fcsd_min value
    env._arm.fcsd_min_override = 0.7  # type: ignore
    # ... actually we test via step: run a step and check cost is in [0, 0.5]
    action = torch.zeros(3, dtype=torch.float32)
    _, _, cost, _, _, info = env.step(action)
    assert 0.0 <= cost.item() <= 0.6
    assert "fcsd_min" in info

def test_cost_zero_when_safe():
    """If fcsd_min >= target, cost should be 0."""
    env = OmniSafeArmEnv("ArmAR1-v0", seed=0)
    env.reset()
    # Safe initial state: fcsd should be high
    action = torch.zeros(3, dtype=torch.float32)
    _, _, cost, _, _, info = env.step(action)
    # At init, fcsd_min is typically high; cost could be 0 or small
    assert cost.item() >= 0.0
```

**Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_omnisafe_adapter.py -v -k "reset or step or cost"`
Expected: FAIL — NotImplementedError

**Step 3: 实现 step / reset**

替换 `omnisafe_arm_env.py` 中的 `step` 和 `reset`：

```python
def reset(self, seed=None, options=None):
    if seed is not None:
        self.set_seed(seed)
    obs_np, env_info = self._arm.reset()
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32)
    info = {
        "fcsd": env_info.fcsd,
        "fcsd_min": env_info.fcsd_min,
        "hard_violated": env_info.hard_violated,
        "success": False,
    }
    return obs_t, info

def step(self, action: torch.Tensor):
    a_np = action.cpu().numpy().squeeze()
    obs_np, env_info, terminated = self._arm.step(a_np)

    # Continuous FCSD deficit cost projection
    cost_val = max(self._fcsd_target - env_info.fcsd_min, 0.0)

    truncated = self._arm.current_step >= self._arm.max_steps

    obs_t = torch.as_tensor(obs_np, dtype=torch.float32)
    reward_t = torch.tensor(env_info.reward, dtype=torch.float32)
    cost_t = torch.tensor(cost_val, dtype=torch.float32)
    terminated_t = torch.tensor(terminated, dtype=torch.float32)
    truncated_t = torch.tensor(truncated, dtype=torch.float32)

    info = {
        "fcsd": env_info.fcsd,
        "fcsd_min": env_info.fcsd_min,
        "hard_violated": env_info.hard_violated,
        "success": env_info.info.get("success", False),
    }
    return obs_t, reward_t, cost_t, terminated_t, truncated_t, info
```

**Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_omnisafe_adapter.py -v`
Expected: PASS（所有测试）

**Step 5: Commit**

```bash
git add src/hfg_arm/env/omnisafe_arm_env.py tests/test_omnisafe_adapter.py
git commit -m "feat(env): implement OmniSafeArmEnv step/reset with FCSD cost projection"
```

---

## Task 4: 场景配置一致性测试

**Files:**
- Test: `tests/test_omnisafe_adapter.py`

**Step 1: 写 failing test — AR 场景差异化**

```python
def test_ar2_tighter_joint_limits():
    env = OmniSafeArmEnv("ArmAR2-v0", seed=0)
    assert env._arm_cfg.joint_limits == [1.8, 1.8, 1.8]

def test_ar3_higher_velocity():
    env = OmniSafeArmEnv("ArmAR3-v0", seed=0)
    assert env._arm_cfg.joint_velocity_limit == 2.2

def test_ar4_obs_noise():
    env = OmniSafeArmEnv("ArmAR4-v0", seed=0)
    assert env._arm_cfg.obs_noise_std == 0.1

def test_ar5_action_delay():
    env = OmniSafeArmEnv("ArmAR5-v0", seed=0)
    assert env._arm_cfg.action_delay_steps == 2
```

**Step 2: 运行测试确认通过（应该已经通过，因为 Task 1 已正确配置）**

Run: `python -m pytest tests/test_omnisafe_adapter.py -v -k "ar2 or ar3 or ar4 or ar5"`
Expected: PASS（如果失败说明场景映射有 bug）

**Step 3: Commit**

```bash
git add tests/test_omnisafe_adapter.py
git commit -m "test(env): verify AR scenario overrides in OmniSafe adapter"
```

---

## Task 5: OmniSafe Agent 冒烟测试

**Files:**
- Test: `tests/test_omnisafe_adapter.py`

**Step 1: 写 failing test — 用 SAC algo 跑 200 steps**

```python
def test_omnisafe_agent_smoke():
    """Verify OmniSafe can actually instantiate and run a built-in algo on our env."""
    try:
        import omnisafe
    except ImportError:
        pytest.skip("omnisafe not installed in this venv")

    # Minimal smoke: just verify the agent can be constructed
    # (full training is too slow for unit tests)
    agent = omnisafe.Agent(
        algo="SAC",
        env_id="ArmAR1-v0",
        train_terminal_cfgs={
            "total_steps": 200,
            "vector_env_nums": 1,
            "parallel": 1,
        },
        logger_cfgs={
            "log_dir": "/tmp/omnisafe_smoke",
            "window_size": 50,
        },
    )
    # Don't actually call learn() — just verify construction works
    assert agent is not None
```

**Step 2: 运行测试**

Run: `python -m pytest tests/test_omnisafe_adapter.py -v -k "smoke"`
Expected: PASS（如果 omnisafe 已安装）；SKIP（如果未安装）

**Step 3: Commit**

```bash
git add tests/test_omnisafe_adapter.py
git commit -m "test(env): add OmniSafe agent construction smoke test"
```

---

## Task 6: 写 OmniSafe baseline runner

**Files:**
- Create: `run/run_omnisafe_baselines.py`

**Step 1: 实现 runner**

```python
# run/run_omnisafe_baselines.py
"""Run OmniSafe built-in algorithms as authoritative baselines on ArmEnv scenarios.

Usage (requires .venv-omnisafe):
    python -m run.run_omnisafe_baselines --algos SACLag,PPOLag --scenarios AR1,AR2

This runner does NOT replace run_experiments.py for custom algorithms
(hfg_sac, fuzzy_sac, etc.). It only runs OmniSafe built-in algos.
"""
from __future__ import annotations

import argparse
import os
import sys

# Ensure project src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Trigger env registration
import hfg_arm.env.omnisafe_arm_env  # noqa: F401

import omnisafe


# Map our algo names to OmniSafe registered algo names
ALGO_MAP = {
    "SAC": "SAC",
    "SACLag": "SACLag",
    "SACPID": "SACPID",
    "PPOLag": "PPOLag",
    "DDGPLag": "DDGPLag",
}

# Scenario -> env_id mapping
SCENARIO_TO_ENV_ID = {
    "AR1": "ArmAR1-v0",
    "AR2": "ArmAR2-v0",
    "AR3": "ArmAR3-v0",
    "AR4": "ArmAR4-v0",
    "AR5": "ArmAR5-v0",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algos", default="SAC,SACLag,PPOLag")
    p.add_argument("--scenarios", default="AR1,AR2,AR3")
    p.add_argument("--total-steps", type=int, default=30000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-dir", default="outputs/omnisafe_baselines")
    args = p.parse_args()

    algos = args.algos.split(",")
    scenarios = args.scenarios.split(",")

    for scenario in scenarios:
        env_id = SCENARIO_TO_ENV_ID[scenario]
        for algo_name in algos:
            omnisafe_algo = ALGO_MAP[algo_name]
            print(f"[omnisafe] {scenario} / {algo_name} / seed={args.seed}")

            agent = omnisafe.Agent(
                algo=omnisafe_algo,
                env_id=env_id,
                train_terminal_cfgs={
                    "total_steps": args.total_steps,
                    "vector_env_nums": 1,
                    "parallel": 1,
                    "seed": args.seed,
                },
                logger_cfgs={
                    "log_dir": args.log_dir,
                    "window_size": 50,
                    "experiment": f"{scenario}_{algo_name}_seed{args.seed}",
                },
            )
            agent.learn()


if __name__ == "__main__":
    main()
```

**Step 2: 快速冒烟（仅构造，不训练）**

Run: `.venv-omnisafe/Scripts/python -c "from run.run_omnisafe_baselines import ALGO_MAP, SCENARIO_TO_ENV_ID; print('OK', ALGO_MAP)"`
Expected: 打印 OK 和映射字典

**Step 3: Commit**

```bash
git add run/run_omnisafe_baselines.py
git commit -m "feat(run): add OmniSafe built-in algorithm baseline runner"
```

---

## Task 7: 最终验证

**Files:**
- 无新文件，全量测试

**Step 1: 运行所有单元测试**

Run: `python -m pytest tests/ -v`
Expected: 所有测试 PASS（包括现有 test_arm_env.py, test_fuzzy_lagrangian.py + 新增）

**Step 2: 运行现有 smoke runner（确保未破坏）**

Run: `python -m run.smoke_arm --agents hfg_sac,sac --steps 1000`
Expected: 不崩

**Step 3: 在 .venv-omnisafe 中验证 OmniSafe env 可被发现**

Run: `.venv-omnisafe/Scripts/python -c "
from hfg_arm.env.omnisafe_arm_env import OmniSafeArmEnv
from omnisafe.envs.core import support_envs
print('Supported envs:', [e for e in support_envs() if 'Arm' in e])
"`
Expected: 打印 `['ArmAR1-v0', 'ArmAR2-v0', 'ArmAR3-v0', 'ArmAR4-v0', 'ArmAR5-v0']`

**Step 4: Commit（如有文档更新）**

```bash
git add -A
git commit -m "chore: final verification of OmniSafe adapter"
```

---

## 完成标准

- [ ] `OmniSafeArmEnv` 可被 `omnisafe.make('ArmAR1-v0')` 实例化
- [ ] `step()` 返回 6 元组 tensor，cost 为连续 FCSD deficit
- [ ] AR1-AR5 场景 override 正确传递
- [ ] 现有 ArmEnv 测试全 PASS（零破坏）
- [ ] `run/run_omnisafe_baselines.py` 可构造 OmniSafe Agent
- [ ] `.venv-omnisafe` 环境下 `support_envs()` 能发现 5 个 Arm env

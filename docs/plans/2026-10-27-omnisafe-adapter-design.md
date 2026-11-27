# OmniSafe 适配器设计文档

**日期**: 2026-10-27
**目标**: 将 ArmEnv 接入 OmniSafe 框架，用 OmniSafe 内置算法（SACLag / PPOLag / SACPID 等）作为权威 baseline 跑 RQ1 对比实验。

---

## 1. 架构总览

```
┌────────────────────────────────────────────────────────────────┐
│  OmniSafe 框架                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ SACLag       │  │ PPOLag       │  │ SACPID / DDGPLag ...  │  │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘  │
│         │                 │                      │              │
│         └─────────────────┴──────────────────────┘              │
│                           │                                     │
│                  omnisafe.make('ArmAR1-v0')                     │
│                           │                                     │
│         ┌─────────────────┴───────────────────────┐              │
│         │  OmniSafeArmEnv(CMDP)  ← 新增           │              │
│         │  src/hfg_arm/env/omnisafe_arm_env.py   │              │
│         │                                        │              │
│         │  内部组合：                              │              │
│         │   self._arm = ArmEnv(cfg)             │              │
│         │   self._support_envs = [               │              │
│         │     'ArmAR1-v0' ... 'ArmAR5-v0']       │              │
│         └─────────────────┬──────────────────────┘              │
│                           │                                     │
│         ┌─────────────────┴──────────────────────┐              │
│         │  ArmEnv (现有, 零修改)                  │              │
│         │  src/hfg_arm/env/arm_env.py            │              │
│         │  numpy reset/step, EnvStepInfo         │              │
│         └─────────────────────────────────────────┘              │
└────────────────────────────────────────────────────────────────┘
```

**不变量**:
- ArmEnv 本身不改一行（保护现有 smoke / RQ1-RQ4 实验）
- 适配器只做三件事：scenario 解析、numpy↔torch 转换、cost 投影计算
- 所有 5 个场景 AR1-AR5 复用同一个 ArmEnv，通过 `env_id` 区分

---

## 2. step / reset 数据流

`OmniSafeArmEnv.step(action: Tensor) -> (obs, reward, cost, terminated, truncated, info)`

```python
def step(self, action):
    # 1. torch → numpy (action shape [1, 3] 或 [3])
    a_np = action.cpu().numpy().squeeze()

    # 2. 调底层 ArmEnv
    obs_np, env_info, terminated = self._arm.step(a_np)

    # 3. cost 投影（连续 FCSD deficit）
    cost = max(self._fcsd_target - env_info.fcsd_min, 0.0)  # ∈ [0, ~0.5]

    # 4. truncated: ArmEnv 用 max_steps 控制 episode 长度
    truncated = self._arm.current_step >= self._arm.max_steps

    # 5. numpy → torch（OmniSafe 期望 tensor）
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32)
    reward_t = torch.tensor(env_info.reward, dtype=torch.float32)
    cost_t = torch.tensor(cost, dtype=torch.float32)
    terminated_t = torch.tensor(terminated, dtype=torch.float32)
    truncated_t = torch.tensor(truncated, dtype=torch.float32)

    # 6. info 保留 fuzzy 原语供自定义日志
    info = {
        'fcsd': env_info.fcsd,
        'fcsd_min': env_info.fcsd_min,
        'hard_violated': env_info.hard_violated,
        'success': env_info.info.get('success', False),
    }
    return obs_t, reward_t, cost_t, terminated_t, truncated_t, info
```

**关键设计**:
- `need_time_limit_wrapper = False` — ArmEnv 自己管理 max_steps
- `need_auto_reset_wrapper = False` — 避免双重 reset 逻辑
- `fcsd_target` 从 `ArmEnvConfig.fcsd_target = 0.9` 读取

---

## 3. 场景映射与初始化

```python
SUPPORT = ['ArmAR1-v0', 'ArmAR2-v0', 'ArmAR3-v0', 'ArmAR4-v0', 'ArmAR5-v0']

SCENARIO_OVERRIDES = {
    'ArmAR1-v0': {},
    'ArmAR2-v0': {'joint_limits': [1.8, 1.8, 1.8]},
    'ArmAR3-v0': {'joint_velocity_limit': 2.2},
    'ArmAR4-v0': {'obs_noise_std': 0.1},
    'ArmAR5-v0': {'action_delay_steps': 2},
}

def __init__(self, env_id, **kwargs):
    assert env_id in self._support_envs
    seed = kwargs.get('seed', 0)
    overrides = SCENARIO_OVERRIDES[env_id]
    self._arm, self._arm_cfg = make_arm_env(seed=seed, **overrides)
    self._observation_space = spaces.Box(
        low=-1.0, high=1.0, shape=(11,), dtype=np.float32)
    self._action_space = spaces.Box(
        low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    self._metadata = {'render.modes': []}
    self._num_envs = 1
    self._time_limit = self._arm_cfg.max_episode_steps  # 200
    self._fcsd_target = self._arm_cfg.fcsd_target  # 0.9
```

**注意**: `SCENARIO_OVERRIDES` 与 `run/run_experiments.py` 中的 `ARM_SCENARIOS` 保持一致。实现时抽到公共模块 `src/hfg_arm/env/scenarios.py` 避免双源不一致。

---

## 4. 训练入口与对比实验

新建 `run/run_omnisafe_baselines.py`:

```python
import omnisafe
from hfg_arm.env.omnisafe_arm_env import OmniSafeArmEnv  # 触发 @env_register

agent = omnisafe.Agent(
    algo='SACLag',           # 或 PPOLag / SACPID / SAC / PPOLag
    env_id='ArmAR1-v0',
    train_terminal_cfgs={
        'total_steps': 30000,
        'vector_env_nums': 1,
        'parallel': 1,
    },
    logger_cfgs={
        'log_dir': 'outputs/omnisafe_baselines',
        'window_size': 50,
    },
)
agent.learn()
```

**对比实验矩阵**:

| OmniSafe algo | 对应现有 baseline | 角色 |
|---|---|---|
| `SAC` | `sac` | 无安全层上界 |
| `SACLag` | `safe_sac` | Lagrangian 安全 |
| `SACPID` | `csac_lb` 类比 | PID-Lagrangian |
| `PPOLag` | `cvar_ppo`（on-policy 安全版） | on-policy baseline |
| `SAC` + cost_normalize | （新增） | cost 归一化消融 |

**不重复跑**: `fuzzy_sac`, `wcsac`, `cbf_shield`, `binary_cost_sac`, `hfg_sac` 仍走 `run/run_experiments.py`。

---

## 5. 错误处理与测试

**错误处理**:
- `env_id` 不在 `SUPPORT` 列表 → CMDP 基类 `__init__` 自动抛 `AssertionError`
- action shape 不匹配 → `.squeeze()` 后 ArmEnv 内部 numpy clip 兜底
- 不做额外 try/except——让错误显式暴露

**测试** (`tests/test_omnisafe_adapter.py`):
1. `test_env_registered` — `omnisafe.envs.support_envs()` 包含 `ArmAR1-v0`...`ArmAR5-v0`
2. `test_step_tensor_shapes` — step 返回 6 元组，obs shape `(11,)`
3. `test_cost_is_continuous_fcsd_deficit` — fcsd_min=0.7, target=0.9 → cost=0.2
4. `test_no_hard_violation_cost_zero` — fcsd_min ≥ 0.9 → cost=0
5. `test_scenarios_distinct_config` — AR2 的 joint_limits 确实是 1.8
6. `test_reset_returns_tensor_and_info` — reset 返回 `(obs_tensor, info_dict)`
7. `test_omnisafe_agent_smoke` — `SAC` algo 在 `ArmAR1-v0` 上跑 200 steps 不崩

---

## 6. 文件清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `src/hfg_arm/env/scenarios.py` | 新增 | 抽取 AR1-AR5 场景 override |
| `src/hfg_arm/env/omnisafe_arm_env.py` | 新增 | OmniSafeArmEnv(CMDP) 适配器 |
| `run/run_omnisafe_baselines.py` | 新增 | OmniSafe 内置算法对比 runner |
| `tests/test_omnisafe_adapter.py` | 新增 | 适配器单元测试 |
| `src/hfg_arm/env/arm_env.py` | **零修改** | 保护现有实验 |
| `run/run_experiments.py` | 微调 | import 场景 override 从公共模块 |

---

## 7. 依赖

- `.venv-omnisafe` 已安装 `omnisafe==0.5.0` + `gymnasium==0.29.1`
- 主 venv 不需要安装 omnisafe（仅 OmniSafe runner 用）
- 运行 OmniSafe 实验需激活 `.venv-omnisafe`

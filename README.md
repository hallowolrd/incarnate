# hfg-arm: HFG-SRL for Robotic-Arm Safe Operation

将 edge 场景的 **HFG-SRL（Hierarchical Fuzzy-Guided Safe Reinforcement Learning）**
双层机制复用到**机械臂安全操作**的独立研究项目（论文方向：具身智能 / 机械臂安全强化学习）。

## 机制复用（来自 edgesaferl，包名 hfg_srl → hfg_arm）

| 组件 | edge 版 | arm 版 |
| --- | --- | --- |
| 上层安全 | Fuzzy-Lagrangian 成本评论家 C(s,a) + 自适应乘子 λ | 同左（机械臂成本量级校准 λ_init=500） |
| 下层引导 | TSK 势函数整形（专家规则，势静止、权重衰减 1.0→0.1） | 同左（8 条机械臂专家规则） |
| 硬安全 | EdgeShield（backlog 投影）+ hinge | **ArmShield**（关节限位投影）+ hinge |
| 风险敏感 | Fuzzy-CVaR（eta_var 锚点 + pinball 损失） | 同左（RQ3） |
| 约束集 | 队列/利用率/截止期 FCSD | 关节限位/关节速度/力矩代理 FCSD |

删除内容：edge 突发负载环境、microgrid 双模式分支、数据加载器、greedy 基线、
edge 特有 shield（SOC / 频率电压）。

## 环境

`ArmEnv`：平面 3-DOF 机械臂追踪 2D 目标。

- 观测 (11)：`[mean_pos_norm, max_vel_norm, dist_to_target, success_progress,
  j0..j2 pos_norm, j0..j2 vel_norm, t]`
- 动作 (3)：关节速度命令 `[-1,1] × joint_velocity_limit`
- 约束：关节限位（upper）、关节速度（upper）、力矩代理（upper，mean |act|）
- 成本：距离 + 能耗(act²) + 运动(|vel|) + 硬违例惩罚
- 场景：AR1（基准）/ AR2（更紧限位）/ AR3（更高速度极限）

## 算法

`hfg_sac`（主算法）、`sac`、`safe_sac`、`fuzzy_sac`（RQ4 −FuzzyCon 变体）、
`csac_lb`、`wcsac`、`cvar_ppo`（on-policy 基线）。

## 运行

```bash
# 冒烟（每算法 2000 步）
python -m run.smoke_arm --agents hfg_sac,sac,safe_sac,cvar_ppo --steps 2000

# RQ1 全量（7 算法 × 3 场景 × 5 seeds）
python -m run.run_experiments --agents hfg_sac,sac,safe_sac,fuzzy_sac,csac_lb,wcsac,cvar_ppo \
    --scenarios AR1,AR2,AR3 --seeds 0 1 2 3 4 --steps 30000

# 测试
python -m pytest tests/ -q
```

环境要求：`PYTHONPATH=src`；依赖 numpy / torch / gymnasium（见 pyproject.toml）。

## 目录

```
src/hfg_arm/
  algorithms/    # hfg_sac, fuzzy_sac, 基线 + ArmShield + Fuzzy-Lagrangian
  env/           # ArmEnv, 模糊约束集, 基类
  fuzzy_system/  # TSK 模糊系统, 专家规则, 势函数整形
  models/        # actor/critic
  buffers/       # 重放缓冲
  utils/         # 配置, 种子, 指标
run/             # run_experiments, smoke_arm
tests/           # pytest 套件
```

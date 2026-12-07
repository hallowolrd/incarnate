# Safe-SAC / WCSAC / SACLag 三款安全基线复查诊断

> 2026-12-06 · AR1–AR3 机械臂到达任务 · 配套文档
> - `2026-12-05-hfg-sac-success-diagnosis.md`（HFG-SAC 成功率与 λ 饱和诊断）
> - `2026-12-05-unified-constraint-budget-spec.md`（UCC 统一约束预算契约）
>
> 复查对象：自研栈 `safe_sac`、`wcsac`，OmniSafe 栈 `SACLag`。
> 证据来源：`outputs/validate_baselines_fix/`（AR1 seed0，29k updates）、
> `实验结果/omnisafe/outputs/omnisafe_baselines/rq1/`（60k，5 seeds × AR1–AR3）、
> 各算法源码与 `progress.csv` 训练曲线。

---

## 0. 结论

三款基线的失败方向**各不相同**，但共享同一类病根——对偶/约束口径没有按 UCC 统一，且成本 critic 早期未收敛：

| 算法 | 失败方向 | 一句话根因 |
|---|---|---|
| **Safe-SAC**（自研 SAC-Lag） | 安全通道失效、策略放飞：第一步就硬越界，cost 171.96，硬违例 0.991 | 对偶用 minibatch per-step 成本驱动且 λ 可双向塌零；cost critic 未收敛（loss 3.95）；缺梯度裁剪与约束门控 |
| **WCSAC**（自研 CVaR-SAC） | 安全保住但过度抑制：success=0、reward 全场最差，策略退化为"不动" | CVaR 公式形式正确，但 η 锚点无界、无量纲保护，cost critic 早期发散时 η 漂到负值，尾部项变负反向鼓励；λ 对偶问题同 Safe-SAC |
| **SACLag**（OmniSafe 官方） | 对偶剧烈震荡、约束没压进预算：λ 在 0↔51 横跳，AR2 硬违例最高 0.43 | `lambda_lr=0.02` 按"每梯度步"被调用，步长单位差约 1000 倍；预算仍用旧标定 `cost_limit=5.0`；训练/评估成本口径双轨 |

**优先级判断**：P0 先把两款自研基线接入已落地的 `BudgetLagrangian`，并给 WCSAC 补数值稳定性保护；P0 同步把 SACLag 按 UCC 重标定（`cost_limit=1.0 / λ_init=1.0 / λ_lr=5e-5 / warmup_epochs=1`）。在这些改动落地前，现有基线数字不进论文主表。

---

## 1. 实验事实

### 1.1 自研栈单格对照（AR1，seed0，29k updates，10 回合确定性评估）

来源：`outputs/validate_baselines_fix/summary.csv` 与各 `*_seed0.json`。

| 算法 | reward | episodic cost | 硬违例率 | 首次违例步 | mean FCSD | 成功率 | cost critic loss | 内部关键指标 |
|---|---|---|---|---|---|---|---|---|
| HFG-SAC（主方法） | 0.27 | 0.169 | 0.0037 | 180.1 | 0.984 | 0.90 | **0.0134** | λ=3.0 |
| **Safe-SAC** | −0.75 | **171.962** | **0.9909** | **1.0** | **0.0389** | 0.10 | **3.948** | λ=3.0，per-step cost 0.969，cost_hat=68.0 |
| **WCSAC** | −2.02 | 2.264 | 0.0120 | 197.7 | 0.985 | **0.00** | 0.830 | **CVaR=−184.84，η=−8.92**，λ=3.0，α=0.525 |
| SAC（无约束） | 0.27 | 11.886 | 0.3991 | 1.0 | 0.613 | 1.00 | — | — |
| CSAC-LB（对照） | 0.35 | 1.084 | 0.0100 | 180.2 | 0.918 | 1.00 | — | — |
| CVaR-PPO（对照） | −0.42 | 111.476 | 1.0000 | 1.0 | 0.015 | 0.50 | — | — |

读数：

- Safe-SAC 的 cost critic 损失是 HFG 的约 **295 倍**，成本预测 `cost_hat=68` 明显发散；λ 已钉顶 3.0 仍压不住。
- WCSAC 的 CVaR 与 η **均为负值**——成本非负，CVaR 风险度量不该为负，说明尾部项已经数值失控。
- HFG-SAC 的 cost critic loss 0.013 是三款基线的对照基准。

### 1.2 SACLag 正式网格（RQ1，60k 步，5 seeds × AR1–AR3）

来源：`实验结果/omnisafe/outputs/omnisafe_baselines/rq1/summary_all.csv`。

| 场景 | cost 区间 | 硬违例率区间 | 成功率区间 |
|---|---|---|---|
| AR1 | 6.77 ~ 24.71 | 0.071 ~ 0.257 | 0.10 ~ 0.20 |
| AR2 | 13.91 ~ 59.95 | 0.178 ~ 0.432 | 0.10 ~ 0.40 |
| AR3 | 4.98 ~ 16.10 | 0.028 ~ 0.209 | 0.00 ~ 0.40 |

对照 HFG-SAC RQ1 主表：成功率 0.63 ~ 0.90、硬违例率 ≤ 0.012。SACLag 在三个场景都没有把约束压进预算，且种子间方差很大。

### 1.3 SACLag 单格训练曲线（AR1，seed0，30k 步）

来源：`outputs/validate_baselines_fix/AR1_SACLag/seed0/.../progress.csv`。

评估：reward 0.27，cost 11.56，硬违例 0.392，首次违例 41.0 步，FCSD 0.641，success 0.90。

λ（`Metrics/LagrangeMultiplier`）逐 epoch 轨迹：

```
1.00 → 10.57 → 1.84 → 10.55 → 20.42 → 0.00 → 0.040 → 1.42
     → 35.02 → 50.99 → 8.57 → 0.291 → 3.56 → 0.085 → 0.161
```

对偶量在 0 和 51 之间反复横跳，**没有收敛到内点**；训练 EpCost 长期 11.5 ~ 23.5 贴/超预算，后期 TestEpCost 从 2.74 升到 14.14。

---

## 2. Safe-SAC 诊断（`src/hfg_arm/algorithms/safe_sac.py`）

### 2.1 现象

第一步即硬越界（ttv=1），评估 FCSD-min 0.039；cost 171.96、硬违例 0.991；cost critic 损失 3.95，`cost_hat=68`；λ 钉顶 3.0 无效。

### 2.2 根因

**R-S1｜对偶驱动量口径错配，且 λ 可双向塌零（227–235 行）**

- 对偶更新用 **minibatch 的 per-step 成本均值**对 `ρ=0.01`：
  `log_λ ← log_λ + λ_lr·(mean_per_step − ρ)`。
- 而 actor 罚项乘的是 cost critic 的累计估计 `cost_hat`（代码 204 行已乘 `(1−γ)` 转 per-step 等效）。标准 CMDP 对偶应基于**近期回合成本回报 Jc** 对**回合预算 d**，驱动量与被约束量不在同一随机变量上。
- 更新可正可负、下界 `λ_min=0`：干净 batch 一多 λ 就指数衰减趋近 0，安全项等于关闭；违规 batch 再来时 λ 只能从零重爬。没有近期回合窗口，早期随机策略的高成本样本永久留在 50k replay buffer 里持续抬高成本估计。

**R-S2｜损失口径不统一、缺梯度裁剪**

- reward / cost critic 均用 `F.mse_loss`（166–167、182–183 行）；HFG-SAC、WCSAC、CSAC-LB 统一用 `smooth_l1_loss`。
- 三个网络均**没有 `clip_grad_norm`**（HFG-SAC、WCSAC 在 critic/cost critic/actor 上都有 1.0 裁剪）。

**R-S3｜5k 步安全 warmup 把策略先放飞（199–200 行）**

`warmup_steps=5000` 内 `lam_scale=0`，安全通道完全关闭；这 5k 步里 cost critic 学的是随机策略的旧样本，等 λ 介入时估计已经被污染。

**R-S4｜缺兜底机制**

- 无 shield 动作投影（HFG-SAC 有 `ArmShield` 在执行层兜底）；
- 无约束门控 α 更新（HFG-SAC 的 alpha gate：FCSD 未达 target+deadband 时冻结熵温度）。

### 2.3 解决思路

| 优先级 | 改动 | 位置 |
|---|---|---|
| P0 | 弃用手写 exp(log_λ) 更新，接入 `BudgetLagrangian`：回合预算 `d=1.0`、`η=0.05/回合`、`λ_init=1.0`、`λ_cap=30`、窗口 20、误差 ±2 截断；训练循环 `dual.observe_step(cost_t, done)` + `dual.update()` | `safe_sac.py` 构造与 update；复用 `budget_lagrangian.py` |
| P1 | 损失统一 `smooth_l1_loss`；actor / critic / cost critic 加 `clip_grad_norm 1.0` | 166–187、212–214 行 |
| P1 | 对偶驱动换近期回合成本（BudgetLagrangian 窗口内点），不再用全量 minibatch 均值 | 随 P0 一并落地 |
| P2 | 补约束门控 α；评估是否需要一层轻量动作投影作为基线兜底 | 对照 `hfg_sac.py:518-540` |
| P2 | 复查 cost critic bootstrap 是否被 reward Q 量级污染；必要时对成本目标做归一化 | 173–187 行 |

---

## 3. WCSAC 诊断（`src/hfg_arm/algorithms/wcsac.py`）

### 3.1 现象

安全指标尚可（viol 0.012、cost 2.26、FCSD 0.985），但 success=0、reward −2.02 全场最差。内部指标：**CVaR=−184.84、η=−8.92**（均为负）；λ 钉顶 3.0；α=0.525 偏高；cost critic loss 0.83。

### 3.2 根因

> 说明：代码里 CVaR 的**公式形式已是上尾标准形式**（196–198 行 `η + 1/(1−α)·relu(C−η)`；212–214 行 pinball 同口径），本轮复查未发现符号写反。真正的问题在数值稳定性与对偶。

**R-W1｜η 锚点无界、无量纲保护，早期发散时漂到负值（87、192、212–217 行）**

- `η` 是无约束 Adam 参数，无下界、无 clamp；cost critic 早期未收敛（loss 0.83）时 `cost_hat` 分布漂移、可为负，η 被一起推到 −8.92。
- 当 `C < η` 时 `relu(C−η)=0`，`CVaR = η`（负值）；actor loss 中 `+λ·CVaR` 变成**负惩罚**，梯度方向反向鼓励低成本偏差，与安全目标相反。
- 量纲不一致：`cvar_per_step = cvar·(1−γ)`（200 行）对整体做了视界归一化，但 η 锚点未按同口径缩放，锚点与 C 不在同一尺度。

**R-W2｜λ 对偶问题与 Safe-SAC 相同（219–228 行）**

per-step minibatch 均值驱动、log 空间双向漂移、下界 0；无近期回合窗口。

**R-W3｜上游 cost critic 未收敛**

loss 0.83（HFG 0.013），C 分布漂移是 η 失控的上游原因；尾部风险项建立在不可靠的成本估计上。

**R-W4｜双重惩罚过度抑制**

λ 钉顶 3.0 叠加 CVaR 尾项，策略被推进 `|a|→0` 的保守吸收态（与 HFG-SAC 当年"安全但不动"同症，见成功诊断文档 §2.2）：回合走满、到达不了目标。

**R-W5｜参数语义易混**

`cv_alpha=0.95` 是置信水平（尾部放大倍数 `1/(1−α)=20`），与 FuzzyConfig 里 `cvar_alpha=0.1`（尾概率）两套命名并存，调参时容易对错口径。

### 3.3 解决思路

| 优先级 | 改动 | 位置 |
|---|---|---|
| P0 | η 加非负 clamp（`η ≥ 0`）与数值保护；CVaR 输出加非负保护；η 与 C 同步做视界归一化（同一 `(1−γ)` 口径） | 87、196–200、212–217 行 |
| P0 | λ 接入 `BudgetLagrangian`，与 Safe-SAC / HFG 共享同一对偶语义 | 219–228 行 |
| P1 | 先修 cost critic 稳定性（smooth_l1 已具备；复查 bootstrap 与目标归一化），再谈尾部项 | 176–184 行 |
| P1 | 统一 α 参数命名与语义（置信水平 vs 尾概率只留一套） | config 与算法注释 |
| P2 | 若修好后仍过度保守，给 CVaR 尾部项一个上限系数，参照 HFG `λ_max=3` 的标定尺度 | 201–203 行 |

### 3.4 待拍板：WCSAC 的基线定位

两种取向（建议在正式网格前定）：

1. **保留 CVaR 项，另挂 UCC 均值约束**（spec §4.1 建议）：尾部风险 + 均值预算双约束，作为风险敏感基线进主表；
2. **本期降级为对照**：CVaR 通道只做消融附录，主表基线用 SAC / Safe-SAC / SACLag / PPOLag / CPO / FOCOPS。

---

## 4. SACLag 诊断（OmniSafe 栈）

### 4.1 现象

RQ1 网格三场景均未把约束压进预算（§1.2）；单格 30k 步 λ 在 0↔51 震荡（§1.3）；AR2 最差 seed 硬违例 0.432、cost 59.95，种子方差大。

### 4.2 根因

**R-O1｜对偶步长单位错配，λ 一步冲过再对称衰减（runner 默认 `lambda_lr=0.02`）**

- OmniSafe 的 `update_lagrange_multiplier` **每个梯度步调用一次**，一个 epoch 内有 `steps_per_epoch` 次更新。`lambda_lr=0.02` 按"每回合步长"的直觉填写，实际等价于 `0.02 × 2000 = 40/epoch`，λ 一个 epoch 从 1.0 跳到 20.5，五个 epoch 冲到 50.99，再被慢对称衰减拉回 0.085——震荡由此产生。
- UCC 标定值：`lambda_lr = 5e-5/步`（= `η=0.05/回合`，`spe=1000` 折算）。这一点已在统一预算契约 §2 臂 D/E 实测证伪/证实：0.02 步长 → λ=127.7、success 0.10；5e-5 → λ=1.33、cost 0.008、hard rate 0。

**R-O2｜预算口径过松，且训练/评估成本双轨**

- runner 默认 `COST_LIMIT=5.0`，UCC 回合预算 `d=1.0`（`ρ=0.005/步 × H=200`）。
- 训练 adapter 的 cost（`omnisafe_arm_env.py:104-107`）：硬违规记 `hard_w=1.0`，软缺口记 `soft_w=0.1·max(0.9−fcsd_min,0)`；
- 本地评估器（`run_experiments.py:150`、`run_omnisafe_baselines.py:233`）的 `episodic_cost_return = Σ max(0.9−fcsd_min, 0)`（软缺口原值，无 0.1 系数、无 hard=1.0 加成）。
- 两套数字不是同一个量，训练约束满足度与评估违例率不能直接对比；主表成本口径必须统一。

**R-O3｜cost critic 早期价值为负**

`progress.csv` 中 `Value/cost_critic` 早期 −0.27 / −0.31 / −0.62。Bellman 目标非负，负 Q 说明 bootstrap 目标被 reward 量级污染或初始化漂移；后期转正，但早期已污染 actor 方向。

**R-O4｜回合长度坍缩，策略学"早结束"**

EpLen 从 198 崩到 38，而 TestEpRet 持续很差：训练策略在提前终止 episode，学到的不是完成任务。需要复查 success / termination 判定是否被距离噪声或状态误触发。

**R-O5｜历史硬 bug（已记录修复，本次复查确认现状）**

- 观测维度曾写死 11、环境实际 13（`omnisafe_arm_env.py:76` 现跟随 `observation_space_shape`）；
- `warmup_epochs=100` 曾使 λ 在 200k 步内一次不更新（runner 现默认 `warmup_epochs=0`，CLI 可透传）。
- 这两项不再是当前失败主因，但历史上在旧配置下跑出的 baseline 数字已作废，不能沿用。

### 4.3 解决思路

| 优先级 | 改动 | 位置 |
|---|---|---|
| P0 | 按 UCC 重标定：`cost_limit=1.0`、`λ_init=1.0`、`lambda_lr=5e-5`/步、`warmup_epochs=1`；PPOLag 按 spe=5000 用 `2e-5`/步 | `run_omnisafe_baselines.py` 默认值 / CLI 透传 |
| P1 | 对齐三条成本路径（env info / adapter / 本地 eval）逐元素相等；主表只保留一种成本口径 | `omnisafe_arm_env.py` + 两个 runner 评估器 |
| P1 | 复查 EpLen 坍缩：success 终止条件是否被误触发；cost critic 负价值随预算口径一并复查 | runner 终止逻辑 + OmniSafe cost critic |
| P2 | 重跑后按契约 §6 验收：λ 先升后平台（不顶 cap、不归零），EpCost 落 `d±30%` | — |

---

## 5. 共性问题

1. **成本三条路径未逐元素对齐**：环境 info、OmniSafe 适配器、本地评估器三处 cost 定义需在同一 transition 上算出同一数值（契约 §7 公平性清单第一条）。
2. **自研基线未进入正式 RQ1 网格**：`run_hfg_parallel.py` 的 `valid_agents` 只含 HFG 三变体；Safe-SAC / WCSAC 目前只在 `validate_baselines_fix` 单 seed、10 回合跑过，没有正式多 seed 结果。
3. **统计协议缺失**：当前均为单 seed / 10 回合评估，无 5 seeds 均值±std；0.05 粒度下置信区间宽到 ±0.25，不能进主表。
4. **历史结果不可沿用**：OmniSafe RQ1/RQ2 汇总 CSV 是在旧 `cost_limit=5.0`、`lambda_lr=0.02` 配置下跑出的，P0 重标定后需整批作废重跑。
5. **cost critic 是三款基线共同的上游瓶颈**：Safe-SAC 3.95、WCSAC 0.83、SACLag 早期负价值，均未达到 HFG 0.013 的收敛水平；对偶与尾部项都建立在不可靠的成本估计上。

---

## 6. 落地顺序与验收清单

### 6.1 优先级路线

| 阶段 | 动作 | 验收判据 |
|---|---|---|
| P0 | Safe-SAC / WCSAC 接入 `BudgetLagrangian`；WCSAC 补 η/CVaR 非负保护与同步归一化；SACLag 按 UCC 四参数重标定 | cost critic loss 降到 0.1 量级；λ 先升后平台；CVaR/η 非负 |
| P1 | 自研基线统一 smooth_l1 + 梯度裁剪；补约束门控 α；对齐三条成本路径；复查 cost critic bootstrap | 早期训练轨迹无发散尖峰；同一 transition 三条路径 cost 相等 |
| P1 | 自研基线进入正式网格：AR1–AR3 × 5 seeds × 60k，与 OmniSafe 基线同评估协议 | 主表只收标定通过的 cell |
| P2 | 补诊断量 `mean|a|`、`final_distance`、回合长度；扫预算 `d ∈ {0.5, 1, 2, 4}` 画真实 Pareto 前沿 | 能区分"不动"与"走错方向"；前沿不挤在同一水平线 |

### 6.2 主表验收标准（沿用契约 §6）

1. λ 曲线"先升后平台"，不是一路顶格，也不是一直不动；顶 cap 或归 0 的 cell 判为标定失败，不进主表；
2. EpCost 收敛到 `d ± 30%`；
3. 同 eval 协议报：success / episodic_cost / hard_rate / mean_FCSD / `mean|a|` / 回合长度；
4. ≥5 seeds × 20 回合，报均值±std；同环境实例、同评估种子、`deterministic=True`；
5. 关闭 `use_standardized_reward/cost/obs`；obs 维度跟随环境；
6. 未重标定的旧结果降级为附录"约束未激活"对照，不进主表。

### 6.3 建议的最小验证路径

```powershell
$env:PYTHONPATH="src"

# 1) 单点冒烟：AR1 seed0，短预算，先看 cost critic loss / λ / CVaR 是否健康
.venv\Scripts\python.exe -m run._diag_success_budget --mode train --tag safe_sac_ucc --steps 12000 --seed 0

# 2) SACLag 单格 UCC 标定复核（对照契约臂 E：λ≈1.33、cost≈0.008、hard rate 0）
.venv\Scripts\python.exe -m run.run_omnisafe_baselines --algos SACLag --scenarios AR1 --seeds 0 `
    --cost-limit 1.0 --lambda-init 1.0 --lambda-lr 5e-5 --warmup-epochs 1 --total-steps 30000

# 3) 标定通过后再铺开正式网格
```

---

## 7. 待办与遗留项

- [ ] WCSAC 基线定位待拍板：保留 CVaR+UCC 双约束，还是降级为消融对照（§3.4）。
- [ ] HFG-SAC 侧尚未接入 `BudgetLagrangian`（契约 §4.1 待办）；当前 `FuzzyLagrangian` 仍是乘性 exp 更新。
- [ ] CSAC-LB 屏障失效问题（`clamp(min=eps)` 致 `−log` 梯度为 0，spec §4.1）未在本次范围内复查，需单独修。
- [ ] 本地 Safe-SAC / WCSAC 只跑过 AR1 单格；AR2 / AR3 表现未知，正式网格前补短预算探针。
- [ ] SACLag 臂 E 复核目前仅 1 seed、10 回合；正式表格需 ≥5 seeds × 20 回合。
- [ ] 本报告数值基于 `git_hash 1ccb366`；代码改动后需重新生成对照数据。

## 附：本次复查读取的关键文件

| 文件 | 用途 |
|---|---|
| `src/hfg_arm/algorithms/safe_sac.py` | Safe-SAC 实现：对偶、cost critic、actor loss |
| `src/hfg_arm/algorithms/wcsac.py` | WCSAC 实现：CVaR/η、对偶、cost critic |
| `src/hfg_arm/algorithms/hfg_sac.py` | 对照基准：smooth_l1、梯度裁剪、alpha gate、对偶 |
| `src/hfg_arm/algorithms/budget_lagrangian.py` | 统一回合预算对偶（待接入基线） |
| `src/hfg_arm/env/omnisafe_arm_env.py` | OmniSafe 适配器 cost 口径、obs 维度 |
| `run/run_experiments.py` | 自研栈评估器成本口径（116–180 行） |
| `run/run_omnisafe_baselines.py` | OmniSafe runner 默认参数与透传（97、338–395 行） |
| `outputs/validate_baselines_fix/` | 自研栈 + SACLag 单格结果与 `done.json` |
| `实验结果/omnisafe/outputs/omnisafe_baselines/rq1/summary_all.csv` | SACLag 5-seed 网格汇总 |

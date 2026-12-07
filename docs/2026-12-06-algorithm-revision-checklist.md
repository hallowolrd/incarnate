# 论文对比基线 · 修改方案（精简版）

> 2026-12-06 · 配套诊断：`2026-12-06-safe-sac-wcsac-saclag-diagnosis.md`；契约：`2026-12-05-unified-constraint-budget-spec.md`
>
> 本清单**只列进入论文主表对比的算法**。消融变体、未跑算法、主方法 HFG-SAC 均不在本次修改范围内（见文末"排除项"）。
>
> 统一口径：回合预算 `d=1.0`（ρ=0.005/步 × H=200）；`η=0.05/回合`；`λ_init=1.0`；`λ_cap=30` 仅作安全网；成本 `c_t = 1[fcsd<0.5]·1.0 + 0.1·max(0.9−fcsd,0)`。基线只做公平标定，不做逐算法深度调优。

## 纳入范围

| 来源 | 进表算法 | 性质 |
|---|---|---|
| 自研 | Safe-SAC、WCSAC、CSAC-LB、CVaR-PPO | 约束基线，需修改 |
| OmniSafe | SACLag、PPOLag、CPO、FOCOPS | 约束基线，需修改 |
| OmniSafe | SAC | 无约束地板对照，**不改算法**，仅同口径汇报 |

---

## 一、自研约束基线

### 1. Safe-SAC（`safe_sac.py`）—— SAC-Lag 自研对照

**现状问题**：cost critic 未收敛（loss 3.95，新跑 0.53）；λ 钉顶、对偶未均衡；手写 log 空间对偶；损失 mse、无梯度裁剪。

**必改项**
1. 接入 `BudgetLagrangian`：`d=1.0 / η=0.05 每回合 / λ_init=1.0 / λ_cap=30 / window=20 / 误差 ±2 截断`；删除手写 `log_lambda_val` 与 exp 乘性更新；循环内 `dual.observe_step(cost_t, done)` + `dual.update()`。
2. 损失 `mse_loss→smooth_l1_loss`（reward critic、cost critic 两处）。
3. actor / reward critic / cost critic 三处补 `clip_grad_norm_(max_norm=1.0)`。
4. 对偶驱动换近期回合成本窗口，弃用全量 minibatch 均值。

**不改边界**：不加 shield、不加模糊 shaping；不扫 λ 上限找最优。

**验收**：cost critic loss ≤ 0.1；λ 内点（不归零、不顶 cap）；硬违例 < 5%；与主方法同评估协议可比。

### 2. WCSAC（`wcsac.py`）—— CVaR 风险敏感基线

**现状问题**：旧跑 η=−8.92 / CVaR=−184.8 数值发散；新跑 η=8.54 / CVaR=75.8 不为负，但 viol 0.449、cost 12.31；η 未做非负保护，与 C_hat 视界口径不一致。

**必改项**
1. η 加非负 clamp（`η ≥ 0`）；CVaR 输出非负保护；η 与 C_hat 同步视界归一化。
2. λ 接入 `BudgetLagrangian`，参数同 Safe-SAC。
3. cost critic 随 Safe-SAC 一并稳收敛（loss 0.83→≤0.1）。

**P1（可选）**：统一 `cv_alpha`（置信水平）与 `cvar_alpha`（尾概率）命名语义，config 只留一套。

**待拍板**：保留 CVaR 尾项 + 另挂 UCC 均值约束进主表；或本期降级为消融附录。

**验收**：η ≥ 0、CVaR ≥ 0；λ 内点；违例率与成功率与其他 Lag 基线同档可比。

### 3. CSAC-LB（`csac_lb.py`）—— 对数屏障基线

**现状问题**：屏障实际失效。`margin=clamp(c−Ĉ, min=eps)` 恒被夹到 `eps=1e-3`，`−log(1e-3)` 为常数、梯度为 0，等价带常数偏移的 SAC。

**必改项**
1. 预算换算到累计 C_hat 量纲：`d̂ = d·(1−γ^H)/((1−γ)H) ≈ 0.43d`，屏障作用于 `d̂ − Ĉ`。
2. `margin` 保护改为 `−log(margin + eps)`，不要先 clamp 到 eps 再取 log，消除梯度消失。
3. 动作尺度对齐：`next_actions` 乘 `action_space_high`，与其他基线口径一致。

**不改边界**：不引入 Lagrange 乘子（屏障家族特征）。

**验收**：barrier 项随 Ĉ 靠近预算单调上升、actor 梯度非零；接近 d̂ 时惩罚明显增大。

### 4. CVaR-PPO（`cvar_ppo.py`）—— on-policy CVaR 基线

**现状问题**：η 无 clamp；旧跑 viol 1.0、cost 111.5；λ_tail 步长未按回合折算。

**必改项**
1. η 非负 clamp；复查 `cvar_surr` 中 η 为负时的符号方向。
2. on-policy 预算窗口对齐 UCC：λ_tail 步长按回合折算，误差除以预算归一化。

**验收**：η ≥ 0；`λ_tail` 不顶 3.0；CVaR_est 落预算附近；与 PPOLag 同 spe 协议可比。

---

## 二、OmniSafe 官方基线

**通用前置**（runner 已部分落实，复查确认）：`obs_normalize=False`、`cost_normalize=False`；成本口径与自研栈对齐；同一固定种子评估集、`deterministic=True`。

### 5. SACLag —— off-policy Lagrangian（核心对照）

**现状问题**：`lambda_lr=0.02` 每梯度步调用（等价 40/epoch），λ 0↔51 剧烈震荡；`cost_limit=10.0` 偏松；warmup 默认 0。

**必改项**（runner `run_omnisafe_baselines.py`）
1. `cost_limit=1.0`（=d）；`lagrangian_multiplier_init=1.0`。
2. `lambda_lr=5e-5`/步（=0.05/回合，spe=2000 折算）。
3. `warmup_epochs=1`。

**验收**：λ 先升后平台；EpCost 落 d±30%；不顶 cap、不归零。

### 6. PPOLag —— on-policy Lagrangian

**必改项**
1. `cost_limit=1.0`；`λ_init=1.0`；`warmup_epochs=1`。
2. on-policy `spe=5000`，`lambda_lr=2e-5`/步（按 5000 spe 折算）。

**验收**：λ 内点；EpCost 落 d±30%；与 CVaR-PPO 同协议可比。

### 7. CPO —— 二阶信任域

**必改项**
1. `cost_limit=1.0`（走 `algo_cfgs`）。
2. 信任域超参保持官方默认（`cg_damping=0.1`、`cg_iters=15`），不扫参。

**现状备注**：cost=0 / success 0~0.2 的"不动"吸收态，先区分是信任域步长过小还是策略塌陷；修复后仍不动则如实记录，不强行调优。

**验收**：若可训练，EpCost 落预算附近；若保持吸收态，在论文中如实标注。

### 8. FOCOPS —— 一阶约束 PG

**必改项**
1. `cost_limit=1.0`；`λ_init=1.0`；`warmup_epochs=1`。
2. `lambda_lr=2e-5`/步（on-policy 口径）。
3. 先确认 normalize 开关真正关闭（现状大面积高违例，先排除成本被归一化 rescale 的可能）。

**验收**：λ 内点；违例率相对现状下降；与 PPOLag 同协议可比。

### 9. SAC（OmniSafe）—— 无约束地板对照

**不改算法**：不加 cost critic、不加安全项；仅按统一 `c_t` 口径汇报成本与违例，用于测量"加安全约束的代价"。

---

## 三、排除项（本次不修改）

| 算法 | 排除原因 |
|---|---|
| Fuzzy-SAC（`fuzzy_sac.py`） | 消融变体（−FuzzyCon），进消融表；补安全层会破坏消融变量 |
| BinaryCost-SAC（`binary_cost_sac.py`） | 消融变体（成本信号），随主方法继承对偶，不单独改 |
| CBF-Shield（`cbf_shield.py`） | 继承 Safe-SAC，随其修复；未单列进主表 |
| SACPID / DDPGLag / PCPO | 已注册但 RQ1/RQ2 未跑出结果，本期不纳入 |
| HFG-SAC（主方法） | 调优主体，另见 `2026-12-05-hfg-sac-success-diagnosis.md`，不属于对比基线修改方案 |

## 四、落地顺序

1. **SACLag**：只改 runner 四个参数，最快出可用标定对照。
2. **Safe-SAC**：接 `BudgetLagrangian` + smooth_l1 + 裁剪。
3. **WCSAC**：数值保护 + 接统一对偶，同时拍板主表/附录。
4. **PPOLag / FOCOPS**：on-policy 对偶参数标定。
5. **CSAC-LB / CVaR-PPO**：屏障梯度修复、η 保护。
6. **CPO**：仅对齐预算口径，吸收态如实记录。

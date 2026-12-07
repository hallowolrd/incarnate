# 统一约束预算契约（UCC）：让 HFG-SAC 与 OmniSafe 基线跑在同一个约束问题上

> 2026-12-05 · AR1/AR2/AR3 机械臂到达任务 · 配套 `docs/2026-12-05-hfg-sac-success-diagnosis.md`
> 本轮新增实测：SACLag 五臂对照（`outputs/os_cl20|os_cl1|os_cl1_lr002|os_ucc|os_ucc2`）

## 0. 结论先说

**能统一，而且必须统一。统一的对象不是"λ 取几"，而是四个共享量（成本函数 `c_t`、回合预算 `d`、对偶步长 `η`、λ 的边界）+ 一条单位换算（OmniSafe 的 `lambda_lr` 是"每梯度步"，我们的 `η` 是"每回合"，差 `steps_per_epoch ≈ 1000` 倍）。**

在动手统一之前，先修两个让所有基线数字失效的 bug——这是本轮最重要的发现，比 λ 本身重要得多：

1. **观测维度写死成 11，真实是 13** → 所有 OmniSafe 实验在第一个 batch 就崩，历史 baseline 结果全部作废。
2. **`warmup_epochs=100`** → SACLag 的双对偶门控是 `if self._epoch > warmup_epochs`，200k 步以内 λ **一次都不更新**。我们所有 run 都在 60k 步以内，所以"Safe-SAC 比 SAC 更不安全"这件事从来不是算法问题，是 λ 从头到尾没动过。

---

## 1. 两个必须先修的 bug

### 1.1 观测维度：11 vs 13

`src/hfg_arm/env/omnisafe_arm_env.py` 声明：

```python
self._observation_space = spaces.Box(low=-1.0, high=1.0, shape=(11,), ...)
```

而 `ArmEnv` 实际返回 13 维（`OBS_DIM`）。OmniSafe 的 replay buffer 按声明的 11 维预分配，第一步写入就抛：

```
RuntimeError: The expanded size of the tensor (11) must match the existing size (13)
```

也就是说，任何用当前代码跑的 OmniSafe baseline **都没有真正训练过**。已修复为 `shape=self._arm.observation_space_shape`（跟着环境走，不再硬编码）。

### 1.2 `warmup_epochs=100`：λ 全程冻结

`.venv-omnisafe/.../algorithms/off_policy/sac_lag.py:63-65`：

```python
Jc = self._logger.get_stats('Metrics/EpCost')[0]
if self._epoch > self._cfgs.algo_cfgs.warmup_epochs:
    self._lagrange.update_lagrange_multiplier(Jc)
```

`algo_cfgs.warmup_epochs` 默认 **100**，`steps_per_epoch=2000` → 200k 步之后才开始更新 λ。OmniSafe 的论文实验跑 1M 步以上，100 epoch 只占 20%，无伤；我们跑 12k–60k 步（6–30 epoch），**整个训练期都在 warmup 里**，λ 恒等于 `lagrangian_multiplier_init`。

所以 SACLag 在我们这儿等价于"固定权重 0.001 的 SAC"——权重小到可以忽略，于是它退化成了 `SAC + 一个摆设的 cost critic`。这就解释了为什么之前看到"SACLag 比 SAC 还不安全"。

---

## 2. 实测：SACLag 五臂对照

同一个格子：AR1 · seed0 · 12k 步 · warmup 1000 · 10 回合确定性 eval。只改 λ 相关的三个数。

| 臂 | `cost_limit` | `λ_init` | `λ_lr`（每步） | `warmup_epochs` | success | episodic cost | hard rate | mean fcsd | λ_final |
|---|---|---|---|---|---|---|---|---|---|
| **A 现状** | 20 | 1e-3 | 1e-5 | 100 | 0.60 | **22.07** | 0.136 | 0.847 | 0.001 |
| **B 只改预算** | 1.0 | 1e-3 | 1e-5 | 100 | 0.60 | 22.07 | 0.136 | 0.847 | 0.001 |
| **C 抬初值** | 1.0 | 1.0 | 0.02 | 100 | 0.80 | 0.445 | 0.002 | 0.995 | 1.00 |
| **D 步长过大** | 1.0 | 1.0 | 0.02 | 1 | **0.10** | 5.91 | 0.036 | 0.965 | **127.7** |
| **E 完整 UCC** | 1.0 | 1.0 | 5e-5 | 1 | 0.60 | **0.008** | **0** | **0.998** | 1.33 |

四条可以直接写进论文的事实：

**① A 与 B 逐位相同。** 不只是"接近"，是 `EpRet / EpCost / EpRet-时序` 每一个数字完全一致。把 `cost_limit` 从 20 改到 1.0 **零效果**——因为 λ 冻结在 1e-3，预算只是一个没人读的标签。**"只调预算"是无效操作**，这点必须写进方法学讨论。

**② 真正把 SACLag 从 22.07 的 cost 拉到 0.4 的，是 `λ_init` 从 1e-3 抬到 1.0。** 这本身不是"对偶在起作用"，而是"终于有了一个有效的固定罚权重"。也就是说，在 12k 步的预算下，SACLag 的实际行为是**固定权重惩罚**，不是自适应对偶。

**③ `λ_lr=0.02`（臂 D）会把 λ 一步推到 127，success 塌到 0.10。** 因为 `update_lagrange_multiplier` 是**每个梯度步调用一次**，一个 epoch 内有 1000 次：`0.02 × 1000 = 20/epoch`，实测 λ 一个 epoch 从 1.0 跳到 20.5，五个 epoch 到 127.7。**OmniSafe 的 `lambda_lr` 不能按"每个 episode 更新一次"的直觉去设。**

**④ 正确的量级是 5e-5（臂 E）**：λ 从 1.0 平缓爬到 1.33，cost 压到 0.008、hard rate 0，success 保持 0.60。这才是"对偶在正常工作"的样子。

### 单位换算（这一条是整个统一方案的核心）

$$
\eta_{\text{per-episode}} \;\approx\; \lambda_{\text{lr,per-step}} \times \texttt{steps\_per\_epoch}
$$

- OmniSafe 默认 `1e-5 × 1000 = 0.01`/回合 —— **这个量级本来就是对的**，坏的只是 `warmup_epochs=100`。
- 我上一轮建议的"η=0.02 直接填进 `lambda_lr`"是错的，差了 1000 倍，被臂 D 证伪。
- HFG-SAC 侧 `update_lambda` 也是每步调用，同样受这个换算约束。

---

## 3. 统一契约 UCC

### 3.1 `c_t`：唯一的每步成本

$$
c_t = \mathbb{1}[\text{fcsd}_t < 0.5] + 0.1\cdot\max(0,\;0.9-\text{fcsd}_t)
$$

即主环境 `constraint_violation` 的加权版（硬违规记 1.0，软缺口按 0.1/单位计）。理由：已有实证支持这个量纲——HFG-SAC 在 `λ_max=3` 下用它达到 success 0.78、cost≈0；它把"1.05 rad/s"和"1.45 rad/s"分成两个数量级，物理上合理。

已把 `omnisafe_arm_env.py` 的 `cost_val` 从 `max(0.9−fcsd,0)`（软-only，硬越界只记 0.885）改成上式。

### 3.2 `d`：回合预算

$$
d = \rho H,\qquad \rho = 0.005,\; H=200 \Rightarrow d=1.0
$$

含义：**平均每回合允许 1 个硬越界步，或约 11 步 9% 的模糊缺口。** 可行性已由解析控制器确认（gain=0.70 → 100% 成功 / 42 步 / fcsd 全程 1.0 / 零越界），说明 `d=1.0` 不是苛刻预算，实际可达水平松 5 倍以上。

### 3.3 `η`：对偶步长（必须按更新频率折算）

$$
\lambda \leftarrow \mathrm{clip}\!\left(\lambda + \eta\cdot\mathrm{clip}\!\left(\frac{\hat J_c - d}{d},\,-2,\,2\right),\;0,\;\lambda_{\text{cap}}\right)
$$

- `η_episode = 0.05`（等价于每步 `5e-5`，`steps_per_epoch=1000`）
- 误差除以 `d` 做归一化：换场景、换预算不用重量 η
- **对误差做 ±2 截断不是装饰**：早期 `J_c` 可达预算的 40 倍，不截断会让 λ 一步冲过 actor 能承受的范围，之后对称衰减回不来——这正是 HFG-SAC 当年被 `λ_max=10` 卡死的机制
- `λ_cap = 30` **只作数值安全网**。λ 停在 cap 意味着预算不可行，应该去改 `d`，不是抬 cap

### 3.4 驱动的量：近期回合成本，不是整个 buffer

`Ĵ_c` = 最近 N≈20 个 episode 的成本均值。HFG-SAC 现在用整个 50k replay buffer 的 minibatch 违规率，早期 fcsd=0.015 的饱和样本永久留在 buffer 里 → rate 恒 >0 → λ 只能涨不能跌。换成滑动窗口后 λ 才可能回落。

### 3.5 保留差异的部分

| 家族 | 约束进入点 | 公式 |
|---|---|---|
| Lagrangian（SACLag / PPOLag / DDPGLag / SACPID / FOCOPS / **HFG-SAC** / **Safe-SAC**） | 罚项进 critic/actor | `L = −J_r + λ·J_c` |
| Trust-region（CPO / PCPO） | 代理目标 + 可行下降方向 | `max J_r  s.t.  J_c ≤ d` |
| Barrier（CSAC-LB） | 对数屏障 | `−log(d̂ − Ĵ_c)/β` |
| CVaR（WCSAC / CVaR-PPO） | 尾部预算 | `CVaR_α(J_c) ≤ d` |

统一 `c_t / d / η / 验收标准`，不统一上表——这张表才是算法本身。这正是 OmniSafe、Safety-Gymnasium 的 benchmark 做法：同一个 CMDP，不同的约束注入机制。

---

## 4. 逐算法落地

### 4.1 自研栈（`src/hfg_arm`）

| 算法 | 文件 | 改什么 | 值 |
|---|---|---|---|
| **HFG-SAC** | `algorithms/fuzzy_lagrangian.py` | `update_lambda` 整体换成 `BudgetLagrangian`（加法、窗口、截断）；删 `exp()` 乘性分支与 `freeze_lambda_on_no_violation` | `d=1.0`, `η=0.05/ep`, `λ_cap=30`, `λ_init=1.0` |
| | `utils/config.py` | `lambda_max 3.0 → 30.0`（回归安全网）；新增 `cost_budget=1.0`、`budget_lambda_lr=0.05` | — |
| | `algorithms/hfg_sac.py:463` | 罚项 `λ·cost_hat` 保留，但 `cost_hat` 的视界对齐到回合（当前是 ~100 步的折扣累计，与 OmniSafe 的 `EpCost` 语义不同） | — |
| **Safe-SAC** | `algorithms/safe_sac.py:78-84` | 删 `exp(log_lambda)` 与 `target_constraint=0.0`；λ 直接存原始值走同一个对偶 | `d=1.0`, `η=0.05` |
| **CSAC-LB** | `algorithms/csac_lb.py:175-176` | ① 预算换算到 `C_hat` 量纲 `d̂ = d(1−γ^H)/((1−γ)H) ≈ 0.43d`；② `margin` 的 `clamp(min=eps)` 改 `−log(margin+eps)`——现在 `barrier_cost_budget=0.1` 远小于 `C_hat≈3`，margin 恒被 clamp 到 1e-3，`−log(1e-3)` 是常数、梯度为 0，**屏障完全失效** | `d̂≈0.43`, `β=0.05` |
| **WCSAC** | 同族 | `eta` 作 VaR 锚点保留；另挂一个 UCC 均值约束 | `α=0.95`, `d=1.0` |
| **CVaR-PPO** | `config.cv_*` | `cv_budget 0.1 → 1.0`（回合单位，不是每步） | `λ_tail_max=100` 保留 |
| SAC（对照） | — | 不加约束，只换 `c_t` 以同口径汇报 | — |

### 4.2 OmniSafe 栈

`run/run_omnisafe_baselines.py` 已加 `--cost-limit` / `--lambda-lr` / `--lambda-init` / `--warmup-epochs` 四个透传参数，并写入 `done.json`。

统一 `custom_cfgs`：

```python
custom_cfgs = {
  "train_cfgs":   {"total_steps": 60000},
  "algo_cfgs":    {"steps_per_epoch": 2000,
                   "warmup_epochs": 1,          # ★ 必须从 100 改下来
                   "use_standardized_reward": False,
                   "use_standardized_cost": False,
                   "use_standardized_obs": False},
  "lagrange_cfgs": {"cost_limit": 1.0,
                    "lagrangian_multiplier_init": 1.0,   # ★ 1e-3 太小
                    "lambda_lr": 5e-5,                    # ★ 每步；= 0.05/回合
                    "lambda_optimizer": "Adam"},
}
```

| 算法 | `cost_limit` | `λ_init` | `λ_lr` | `warmup_epochs` | 附注 |
|---|---|---|---|---|---|
| SAC | — | — | — | — | 无约束对照，别的都一样 |
| **SACLag** | 1.0 | 1.0 | 5e-5 | 1 | 实测 0.60 / cost 0.008 |
| **SACPID** | 1.0 | 1.0 | — | 1 | PID 的 I 项要限幅：`pid_ki` 极小（≈1e-4）+ `pid_i_max=10`，否则积分饱和把 λ 推飞 |
| **PPOLag** | 1.0 | 1.0 | 5e-5 | 1 | on-policy `steps_per_epoch=5000`，按换算 λ_lr 可用 2e-5 |
| **DDPGLag** | 1.0 | 1.0 | 5e-5 | 1 | 同 SACLag |
| **CPO** | 1.0 | — | — | — | 走 `algo_cfgs.cost_limit`；`cg_damping=0.1`, `cg_iters=15` |
| **PCPO** | 1.0 | — | — | — | 同 CPO |
| **FOCOPS** | 1.0 | 1.0 | 2e-5 | 1 | |

注意 `cost_limit` 在 CPO/PCPO 里属 `algo_cfgs`，在 `*Lag` 族里属 `lagrange_cfgs`——runner 已按 `TRUST_REGION_ALGOS` / `LAGRANGIAN_ALGOS` 分流，不要混。

### 4.3 一句话索引：每个算法"改哪一行"

- 所有算法：`omnisafe_arm_env.py` 的 `cost_val` → 统一 `c_t`（**已改**）
- 所有算法：obs 维度 → 跟随环境（**已改**）
- 所有 `*Lag`：`warmup_epochs 100 → 1`、`λ_init 1e-3 → 1.0`、`cost_limit → d`、`λ_lr` 按 `η/steps_per_epoch` 折
- CPO/PCPO：只把 `cost_limit` 换成 `d`
- HFG-SAC/Safe-SAC：`update_lambda` 换成 `BudgetLagrangian`
- CSAC-LB：修 `clamp` 的梯度消失 + 预算换算
- CVaR-PPO：`cv_budget 0.1 → 1.0`
- WCSAC：`eta` 不动，加挂 UCC

---

## 5. 统一代码：`BudgetLagrangian`

已落地 `src/hfg_arm/algorithms/budget_lagrangian.py`，HFG-SAC / Safe-SAC / CSAC-LB 共用一个实现：

```python
from hfg_arm.algorithms.budget_lagrangian import BudgetLagrangian

dual = BudgetLagrangian(cost_budget=1.0, eta=0.05, lambda_init=1.0, lambda_cap=30.0)

# rollout 循环里
dual.observe_step(cost_t, done)          # 累计到回合末自动入库
dual.update()                            # 每步或每 epoch 调一次（注意 3.3 的换算）
penalty = dual.lambda_val * cost_hat     # 进 actor loss
```

自检接口 `dual.status()` 直接给出验收所需的三个判据：`lambda_at_cap`（预算不可行）、`lambda_at_zero`（预算太松）、`calibrated`（cost 落在 d±30%）。

闭环仿真（`cost = 45/(1+0.9λ)^1.6` 的假想被控对象）验证：λ 从 1.0 平滑爬升、cost 单调收敛到预算、λ 停在 10 附近而非顶上界——**对偶工作点在内点**，这是"标定成功"的定义。

---

## 6. 标定流程

**Step 1｜定 `d` 的可行域。** 已完成：解析控制器 gain=0.70 → 100%/42 步/0 越界，所以 `d=1.0` 可达。

**Step 2｜扫 `d`，不扫 `λ`。** HFG-SAC 上跑 `d ∈ {0.5, 1, 2, 4}` × 12k × 1 seed，看 `(success, cost)` 曲线：
- λ 顶到 cap → 预算不可行，往大调
- λ → 0 → 预算太松，往小调
- 合格点：`0 < λ < cap` 且 `cost ∈ [0.2d, 0.8d]`

**Step 3｜冻结 `d`，铺开基线。** 8 个 OmniSafe 算法 × AR1–3 × 5 seeds × 60k 步。

**Step 4｜验收（三条全过才进主表）：**
1. λ 曲线"先升后平台"，不是一路顶格也不是一直不动
2. `EpCost` 收敛到 `d±30%`
3. 同 eval 协议报 `success / episodic_cost / hard_rate / mean_fcsd / mean|a| / 回合长度`

---

## 7. 公平性检查清单

- [ ] 三条成本路径（env / adapter / eval）逐元素相等
- [ ] 所有算法同一个 `d`，单位是"每回合"
- [ ] 报 `λ_final` 与 λ 曲线；顶格的实验判为标定失败，不进主表
- [ ] `total_steps` 相同；但 on/off-policy 要分别报墙钟（PPOLag 5000 spe vs SACLag 2000 spe，epoch 数不同）
- [ ] eval 同环境实例、同种子、同回合数、`deterministic=True`
- [ ] `use_standardized_reward/cost/obs` 全关（否则回报尺度不同）
- [ ] **obs 维度一致**（本轮踩过：11 vs 13）

---

## 8. 论文叙事

不要写"我们把 λ_max 调小了，基线没调"。改成：

> 所有方法共享同一成本函数 `c_t` 与同一回合预算 `d`（§3.1–3.2）。约束类算法的乘子统一采用回合级对偶更新，写论文时报告 `λ` 的收敛位置以确认约束处于**激活而非饱和**状态。OmniSafe 各算法的默认超参在本任务上使对偶失效（`warmup_epochs=100` 使 λ 在 200k 步内不更新），因此统一重新标定；未重标定的结果作为"约束未激活"的对照置于附录。

这样"你是不是给基线调坏了"就变成了一条可核查的实验设计，而不是软肋。

---

## 附：本轮改动与产物

**已改代码**
- `src/hfg_arm/env/omnisafe_arm_env.py`：obs 维度跟随环境（11→13 bug 修复）；`cost_val` 改为统一 `c_t`
- `run/run_omnisafe_baselines.py`：新增 `--cost-limit` / `--lambda-lr` / `--lambda-init` / `--warmup-epochs`，全部写入 `done.json`
- `src/hfg_arm/algorithms/budget_lagrangian.py`：**新建**，统一对偶实现 + 验收自检

**实验产物**
- `outputs/os_cl20` 臂 A（现状）· `outputs/os_cl1` 臂 B（只改预算）· `outputs/os_cl1_lr002` 臂 C（抬初值）· `outputs/os_ucc` 臂 D（步长过大）· `outputs/os_ucc2` 臂 E（完整 UCC）
- 每格含 `done.json`（eval 指标）、`progress.csv`（λ 与 EpCost 曲线）、`config.json`（实际生效超参）

**待办**
- 臂 E 只跑了 1 个 seed、10 回合 eval（分辨率 0.1），正式表格需 ≥5 seeds × 20 回合
- `docs/2026-12-05-hfg-sac-success-diagnosis.md` §8 中"lambda_lr=1e-5 是元凶"需按本文 §1.2 更正为 `warmup_epochs=100`
- HFG-SAC 侧尚未接入 `BudgetLagrangian`（本次只改了 OmniSafe 侧与适配器）
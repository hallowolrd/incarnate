# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`hfg_arm` — an independent research project applying the **HFG-SRL (Hierarchical Fuzzy-Guided Safe Reinforcement Learning)** two-layer mechanism to a planar 3-DOF robotic-arm reach task under joint-limit / joint-velocity / torque-proxy constraints. It is a port of an earlier `edgesaferl` codebase (package renamed `hfg_srl` → `hfg_arm`); edge/microgrid branches, data loaders, and the original edge-specific shields were removed.

Research questions this code exists to support:
- **RQ1**: `hfg_sac` vs. baselines across scenarios AR1/AR2/AR3 (full factorial runner).
- **RQ2**: Robustness on OOD scenarios AR4 (obs noise) / AR5 (action delay).
- **RQ4**: Ablations `-FuzzyCon` (`--no-fuzzy-lagrangian`), `-FuzzyKnow` (`--no-expert-rules`), and `-Shield` (`use_shield_in_agent=False`).
- ~~RQ3 (Fuzzy-CVaR tail risk)~~ cancelled 2026-12-06; `--cvar-weight` flag kept for compatibility but DO NOT enable.

## Common commands

The project uses a `src/` layout — set `PYTHONPATH=src` (Windows bash: `export PYTHONPATH=src`; PowerShell: `$env:PYTHONPATH="src"`). No editable install is required.

```bash
# Smoke: short end-to-end sanity of each agent (exits non-zero on NaN/Inf)
python -m run.smoke_arm --agents hfg_sac,sac,safe_sac,cvar_ppo --steps 2000

# Unified parallel runner: RQ1 (7 custom agents x AR1-3 x 5 seeds)
python -m run.run_all --rq RQ1

# RQ2 (robustness: AR4/AR5) / RQ4 (ablations: hfg_sac + 3 variants)
python -m run.run_all --rq RQ2
python -m run.run_all --rq RQ4

# Quick verify (1 seed, 3k steps) before launching full grid
python -m run.run_all --rq RQ1 --seeds 0 --steps 3000

# Dry-run: print grid plan without executing
python -m run.run_all --rq RQ1 --dry-run

# Tests
python -m pytest tests/ -q
python -m pytest tests/test_fuzzy_lagrangian.py -q          # single file
python -m pytest tests/test_arm_env.py::test_name -q       # single test

# Lint
ruff check .
```

Outputs land in `outputs/experiments/` (per-cell JSON + `summary.csv`). The directory is gitignored.

Runners pre-set `OMP_NUM_THREADS=4` / `MKL_NUM_THREADS=4` themselves — do not override when launching on a shared box.

## Architecture you cannot discover from a single file

### Registry + factory pattern (agents and envs)

- Agents: decorate a class with `@register_agent("name")` in `src/hfg_arm/algorithms/<file>.py`, then import it from `algorithms/__init__.py`. Instantiate via `make_agent(name, cfg, obs_dim, act_dim, action_high, device)`.
- Envs: `@register_env("arm_env")` in `env/base_env.py`'s `ENV_FACTORY`. `make_arm_env(seed, **overrides)` in `env/arm_env.py` is the current convenience builder.

To add a new baseline: write the file, decorate, re-export from `algorithms/__init__.py`, and add the name to either `OFF_POLICY` or `ON_POLICY` in both `run/run_experiments.py` and `run/smoke_arm.py` (the runners dispatch on that list).

### Two-layer fuzzy mechanism (the actual research contribution)

`HFGSAC` (`algorithms/hfg_sac.py`) is SAC (twin-Q, auto-temperature) plus three add-ons:

1. **Upper layer — Fuzzy-Lagrangian safety.** A second twin-Q network `cost_critic` predicts cumulative FCSD deficit; an adaptive Lagrange multiplier `λ` (log-space growth, `FuzzyLagrangian` in `algorithms/fuzzy_lagrangian.py`) multiplies it into the actor loss. `λ_init=500` is calibrated to the arm env's per-step cost scale (~O(1)) — do not copy the edge value without recalibrating.
2. **Lower layer — TSK potential-based reward shaping.** `FuzzyRewardShaper` consumes 8 hand-written arm expert rules (`fuzzy_system/fuzzy_rules.py`). The shaping weight decays linearly `1.0 → 0.1` over `reward_shaping_decay_steps`. **The TSK parameters are intentionally *not* fine-tuned** — `fuzzy_loss = 0` in the update loop.
3. **Hard safety — `ArmShield`** (`algorithms/arm_shields.py`). Pure-torch joint-velocity projection so the *next* joint positions stay inside `[±1.0 ∓ margin]`. A hinge penalty `shield_act_penalty_mu=8.0 * |raw − shielded|` teaches the actor to stay in-band on its own. This is applied to *every* policy sample (select_action, next-actions for critic targets, actor update) — keep it that way.

### Observation / action layout contract (load-bearing)

`ArmEnv` obs is 11-dim; the indices are referenced from `hfg_sac.py` and `arm_shields.py`, so **reordering obs silently breaks the shield and the rule base**:

| idx | channel | consumer |
| --- | --- | --- |
| 0 | mean \|joint pos\| / limit | TSK rule input 0 |
| 1 | max \|joint vel\| / limit | TSK rule input 1 |
| 2 | dist_to_target (normalized) | TSK rule input 2 |
| 3 | success_progress | TSK rule input 3 |
| 4–6 | j0..j2 pos / limit | **ArmShield `pos_indices=[4,5,6]`** |
| 7–9 | j0..j2 vel / limit | — |
| 10 | t / max_steps | — |

Action (3) = joint velocity commands in `[-1, 1] * joint_velocity_limit`; integration is `pos += act * vel_limit * dt`. The shield's projection math depends on exactly this scale.

### FCSD is the safety signal, not binary constraint violation

`EnvStepInfo` carries three things the algorithms read:
- `fcsd` (weighted mean across constraints)
- `fcsd_min` (worst constraint — this is what drives the cost critic and λ)
- `hard_violated` = `fcsd_min < hard_violation_threshold` (0.5)

Cost-critic targets split hard vs. soft violations (`B2`): hard steps get weight `hard_violation_cost_weight=1.0`, soft shortfalls get `soft_violation_cost_weight=1.0 * clamp(fcsd_target − fcsd_min, min=0)` (was 0.1; changed so train-time cost matches eval-time `episodic_cost_return`). If you change `hard_violation_threshold` in config, also update `ArmEnv._hard_thresh` — they must agree.

### Off-policy vs. on-policy split

- `sac`, `safe_sac`, `fuzzy_sac`, `hfg_sac`, `csac_lb`, `wcsac` are off-policy: trained via `ReplayBuffer` (`buffers/replay_buffer.py`). The buffer stores tensors already on `agent.device`, so updates do **no** `.to(device)` transfer per batch — don't add one.
- `cvar_ppo` is on-policy: calls `agent.store_reward_and_done(...)` each step and `agent.update({}, step)` every `rollout_len`. The empty-batch contract is required.

### Config

All config is frozen dataclasses in `utils/config.py` (`ArmEnvConfig`, `FuzzyConfig`, `AlgorithmConfig`, composed into `HFGConfig`). Scenarios AR1/AR2/AR3 are **override dicts** in `run/run_experiments.py`, not separate config files:
- `AR1`: baseline.
- `AR2`: `joint_limits=[1.8, 1.8, 1.8]` (tighter — riskier).
- `AR3`: `joint_velocity_limit=2.2` (harder to stay safe).

To add a scenario, extend `ARM_SCENARIOS`; do not fork `ArmEnvConfig`.

### Device / performance notes

- `hfg_sac.update` batches all `.item()` calls into one dict at the end — preserve this pattern when adding new logged scalars (per-call `.item()` stalls the GPU pipeline).
- `_soft_pairs` is cached on first target update to avoid rebuilding the zip every step.
- `select_action` scales action by `action_space_high` on GPU before D2H transfer.

## Tests

`tests/` covers `ArmEnv`, Fuzzy-Lagrangian, and Fuzzy-CVaR primitives. They are unit-level (no training runs) — the smoke runner is the integration test. When touching the shield or FCSD math, add a case to `test_arm_env.py` or `test_fuzzy_lagrangian.py` rather than writing a new training loop.

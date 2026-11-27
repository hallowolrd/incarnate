"""Tests for ArmEnv: kinematics, fuzzy constraints, and ArmShield projection.

Verifies the migrated robotic-arm environment contract:
- observation/action spaces and normalization channels
- forward kinematics sanity (end-effector within max reach)
- joint-limit clamping keeps normalized position bounded
- FCSD/FCSD-min wiring used by the fuzzy-Lagrangian layer
- ArmShield projection keeps the next joint positions inside the band
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from hfg_arm.env.arm_env import ArmEnv, make_arm_env
from hfg_arm.utils.config import ArmEnvConfig
from hfg_arm.algorithms.arm_shields import ArmShield, ArmShieldSpec

OBS_DIM = 11
ACT_DIM = 3


def _env(seed: int = 0) -> ArmEnv:
    e, _ = make_arm_env(seed=seed)
    return e


def test_spaces():
    e = _env()
    assert e.observation_space_shape == (OBS_DIM,)
    assert e.action_space_shape == (ACT_DIM,)
    assert len(e.action_high) == ACT_DIM


def test_reset_obs_normalized():
    e = _env()
    obs, info = e.reset()
    assert obs.shape == (OBS_DIM,)
    # joint positions normalized to [-1, 1]
    assert np.all(np.abs(obs[4:7]) <= 1.0 + 1e-6)
    # velocities start at zero
    assert np.allclose(obs[7:10], 0.0)
    # aggregated channels in [0, 1]
    assert 0.0 <= obs[0] <= 1.0
    assert 0.0 <= obs[1] <= 1.0
    assert 0.0 <= obs[3] <= 1.0
    assert info.fcsd_min > 0.0


def test_fk_within_max_reach():
    e = _env()
    ee = e._fk(np.zeros(3))
    max_reach = sum(e.L)
    assert np.linalg.norm(ee) <= max_reach + 1e-9


def test_step_clamps_joint_positions():
    e = _env()
    obs, _ = e.reset()
    # Push every joint hard to one side for many steps; normalized pos must
    # stay within [-1, 1] (env clips into limits).
    for _ in range(100):
        obs, info, done = e.step(np.array([1.0, 1.0, 1.0]))
    assert np.all(np.abs(obs[4:7]) <= 1.0 + 1e-6)


def test_hard_violation_flag_when_pushing_limits():
    e = _env()
    obs, _ = e.reset()
    # Drive joints toward limits aggressively; at some point the mean
    # |pos|/limit must push fcsd_min below the hard threshold (0.5),
    # which the fuzzy-Lagrangian cost critic consumes.
    saw_hard = False
    for _ in range(400):
        obs, info, done = e.step(np.array([0.9, 0.9, 0.9]))
        if info.hard_violated:
            saw_hard = True
            break
    # A stationary command near the limit must eventually breach.
    assert saw_hard, "hard violation never triggered under sustained limit pressure"


def test_arm_shield_projection():
    sh = ArmShield(ArmShieldSpec(pos_indices=[4, 5, 6]))
    # Positions already near the upper band; raw actions would overshoot.
    state = torch.zeros(2, OBS_DIM)
    state[:, 4:7] = torch.tensor([[0.9, 0.9, 0.9], [-0.9, -0.9, -0.9]])
    raw = torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    shielded = sh.apply(state, raw)
    spec = sh.spec
    # Next position must stay inside [pos_low+margin, pos_high-margin].
    next_pos = state[:, 4:7] + shielded[:, :3] * spec.vel_limit * spec.dt
    assert torch.all(next_pos <= spec.pos_high - spec.margin + 1e-5)
    assert torch.all(next_pos >= spec.pos_low + spec.margin - 1e-5)


def test_arm_shield_noop_inside_band():
    sh = ArmShield(ArmShieldSpec(pos_indices=[4, 5, 6]))
    state = torch.zeros(2, OBS_DIM)
    state[:, 4:7] = torch.tensor([[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]])
    raw = torch.tensor([[0.3, 0.3, 0.3], [-0.3, -0.3, -0.3]])
    shielded = sh.apply(state, raw)
    assert torch.allclose(shielded, raw)


def test_scenario_overrides():
    e2, c2 = make_arm_env(seed=0, joint_limits=[1.8, 1.8, 1.8])
    assert c2.joint_limits[0] == 1.8
    assert np.allclose(e2._half_lim, [1.8, 1.8, 1.8])

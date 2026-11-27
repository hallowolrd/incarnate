"""Tests for FuzzyLagrangian multiplier dynamics.

Guards against the M1 pathology: with lambda_lr=1.0 (log-space), lambda
multiplicatively grows ~7% per step whenever fcsd_ma is below target and
pins at lambda_max=1e5 within ~50 updates, turning the Lagrangian into a
fixed huge penalty with no dual equilibrium.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from hfg_arm.algorithms.fuzzy_lagrangian import FuzzyLagrangian
from hfg_arm.utils.config import FuzzyConfig


def test_lambda_does_not_pin_at_max_after_mild_deficit():
    """Steady-state mild fcsd deficit (0.85 vs target 0.9) must not drive
    lambda to its cap within 200 updates."""
    cfg = FuzzyConfig()
    lag = FuzzyLagrangian(cfg)

    # Feed a steady fcsd batch matching the M1-observed deficit (0.82 vs
    # target 0.9, deadband 0.05 → below the deadband floor 0.85).
    batch = torch.full((64,), 0.82)
    for _ in range(200):
        lag.update_lambda(batch)

    lam = lag.lambda_val.item()
    assert lam < cfg.lambda_max * 0.5, (
        f"lambda pinned to {lam:.1f} after 200 mild-deficit updates; "
        f"expected stable equilibrium well below lambda_max={cfg.lambda_max}"
    )


def test_lambda_grows_when_fcsd_below_target():
    """When fcsd is clearly below target, lambda must increase (not freeze)."""
    cfg = FuzzyConfig()
    lag = FuzzyLagrangian(cfg)
    start = lag.lambda_val.item()

    batch = torch.full((64,), 0.6)  # deep deficit
    for _ in range(50):
        lag.update_lambda(batch)

    end = lag.lambda_val.item()
    assert end > start, (
        f"lambda did not grow under sustained deficit: {start:.1f} -> {end:.1f}"
    )


def test_lambda_relaxes_when_fcsd_above_target():
    """When fcsd exceeds target, lambda must decay."""
    cfg = FuzzyConfig()
    lag = FuzzyLagrangian(cfg)
    # Push lambda up first.
    lag.update_lambda(torch.full((64,), 0.6))
    start = lag.lambda_val.item()

    # Now over-satisfy.
    for _ in range(100):
        lag.update_lambda(torch.full((64,), 0.99))

    end = lag.lambda_val.item()
    assert end < start, (
        f"lambda did not relax under surplus: {start:.1f} -> {end:.1f}"
    )

"""Tests for fuzzy-CVaR extension (RQ3 headline contribution).

Fuzzy-CVaR replaces the expectation-cost term in the actor loss with the
tail conditional value-at-risk over graded FCSD deficits. Given a batch of
fcsd_min values and a target, CVaR_alpha is the expected deficit in the
worst-alpha tail.
"""
from __future__ import annotations

import numpy as np
import torch

from hfg_arm.algorithms.fuzzy_lagrangian import FuzzyLagrangian
from hfg_arm.utils.config import FuzzyConfig


def _cvar_deficit(fcsd_min: torch.Tensor, target: float, alpha: float) -> torch.Tensor:
    """Conditional value-at-risk of FCSD deficit in the worst-alpha tail.

    deficit_i = max(0, target - fcsd_min_i).
    CVaR_alpha = mean of the smallest (worst-alpha) deficits... wait, deficit
    is POSITIVE when fcsd is below target, so we want the LARGEST deficits.
    CVaR_alpha = mean of the top-alpha fraction of deficits.
    """
    deficit = torch.clamp(target - fcsd_min, min=0.0)
    k = max(1, int(alpha * deficit.numel()))
    topk, _ = torch.topk(deficit, k)
    return topk.mean()


def test_cvar_deficit_zero_when_all_satisfied():
    """If fcsd_min >= target for all batch members, CVaR = 0."""
    fcsd = torch.ones(64) * 0.95
    cvar = _cvar_deficit(fcsd, target=0.9, alpha=0.1)
    assert cvar.item() < 1e-6


def test_cvar_deficit_catches_tail():
    """When 10% of batch has severe deficit, CVaR should equal that tail's mean."""
    fcsd = torch.ones(100) * 0.95  # most are satisfied
    fcsd[0:10] = torch.tensor([0.5, 0.6, 0.7, 0.55, 0.65, 0.4, 0.45, 0.5, 0.6, 0.55])
    cvar = _cvar_deficit(fcsd, target=0.9, alpha=0.1)
    # Expected: mean of deficits for the worst 10 samples.
    deficits = torch.clamp(0.9 - fcsd, min=0.0)
    expected = torch.topk(deficits, 10).values.mean().item()
    assert abs(cvar.item() - expected) < 1e-5


def test_cvar_larger_than_mean_deficit():
    """CVaR over the tail should be >= mean deficit (it conditions on worst cases)."""
    torch.manual_seed(0)
    fcsd = torch.rand(256) * 0.5 + 0.4  # range [0.4, 0.9]
    cvar = _cvar_deficit(fcsd, target=0.9, alpha=0.1).item()
    mean_deficit = torch.clamp(0.9 - fcsd, min=0.0).mean().item()
    assert cvar >= mean_deficit - 1e-6


def test_cvar_config_flag_exists():
    """FuzzyConfig must expose cvar_alpha and cvar_weight for RQ3 ablation."""
    cfg = FuzzyConfig()
    assert hasattr(cfg, "cvar_alpha"), "FuzzyConfig needs cvar_alpha (tail quantile)"
    assert hasattr(cfg, "cvar_weight"), "FuzzyConfig needs cvar_weight (CVaR term weight)"
    assert 0.0 < cfg.cvar_alpha < 1.0
    assert cfg.cvar_weight >= 0.0

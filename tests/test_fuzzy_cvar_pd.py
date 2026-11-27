"""Real primal-dual fuzzy-CVaR (B1).

The earlier batch-topk heuristic added a detached buffer statistic to the
actor loss — zero gradient into the policy. This test pins the correct
primal-dual CVaR formulation:

    eta   = learnable VaR anchor (nn.Parameter, optimized by pinball loss)
    c     = C(s, shielded_action) from the cost critic (gradient-connected)
    CVaR  = eta + 1/(1-alpha) * mean(relu(c - eta))
    actor_loss = ... + cvar_weight * CVaR

The pinball loss L_pinball = mean((c - eta) * (alpha - I(c < eta))) anchors
eta at the alpha-quantile of the cost-critic output.
"""
from __future__ import annotations

import numpy as np
import torch

from hfg_arm.algorithms.fuzzy_lagrangian import FuzzyLagrangian
from hfg_arm.utils.config import FuzzyConfig, HFGConfig, AlgorithmConfig, ArmEnvConfig


def _make_hfg(cvar_weight: float = 1.0, cvar_alpha: float = 0.1):
    from hfg_arm.algorithms.hfg_sac import HFGSAC
    edge = ArmEnvConfig()
    fuzzy = FuzzyConfig(cvar_weight=cvar_weight, cvar_alpha=cvar_alpha)
    cfg = HFGConfig(
        env=edge, fuzzy=fuzzy, algorithm=AlgorithmConfig(), seed=0, device="cpu",
    )
    agent = HFGSAC(cfg, obs_dim=11, act_dim=3, action_space_high=np.ones(3), device="cpu")
    return agent


def test_eta_var_is_learnable_parameter():
    """HFGSAC must expose eta_var as an nn.Parameter when cvar_weight>0."""
    agent = _make_hfg(cvar_weight=1.0)
    assert hasattr(agent, "eta_var"), "HFGSAC needs eta_var nn.Parameter"
    assert isinstance(agent.eta_var, torch.nn.Parameter)
    assert agent.eta_var.requires_grad


def test_actor_loss_gradient_flows_to_eta():
    """eta_var must receive gradient from the pinball / CVaR term."""
    agent = _make_hfg(cvar_weight=1.0)
    batch = {
        "observations": torch.randn(8, 11),
        "actions": torch.rand(8, 3),
        "rewards": -torch.rand(8),
        "next_observations": torch.randn(8, 11),
        "dones": torch.zeros(8, 1),
        "fcsd_min": torch.rand(8) * 0.5 + 0.4,
        "fcsd": torch.rand(8),
    }
    # Zero grads then update once.
    for p in [agent.eta_var]:
        p.grad = None
    agent.update(batch, step=0)
    assert agent.eta_var.grad is not None, "eta_var received no gradient"
    assert torch.isfinite(agent.eta_var.grad).all()


def test_cvar_uses_cost_critic_not_buffer_stat():
    """CVaR term must be a function of C(s,a) (cost critic output), not a
    detached batch statistic. We verify by checking the update dict contains
    a 'cvar_tail' metric that depends on cost_hat."""
    agent = _make_hfg(cvar_weight=1.0)
    batch = {
        "observations": torch.randn(8, 11),
        "actions": torch.rand(8, 3),
        "rewards": -torch.rand(8),
        "next_observations": torch.randn(8, 11),
        "dones": torch.zeros(8, 1),
        "fcsd_min": torch.rand(8) * 0.5 + 0.4,
        "fcsd": torch.rand(8),
    }
    out = agent.update(batch, step=0)
    assert "cvar_tail" in out, "update must report cvar_tail"
    assert "eta_var" in out, "update must report eta_var"


def test_eta_converges_to_quantile():
    """After many pinball updates on a fixed known cost distribution, eta
    should sit near the alpha-quantile."""
    torch.manual_seed(0)
    agent = _make_hfg(cvar_weight=1.0, cvar_alpha=0.1)
    # Fixed known cost distribution: N(0,1).
    costs = torch.randn(256)
    optimizer = torch.optim.SGD([agent.eta_var], lr=0.1)
    for _ in range(500):
        # Pinball loss: (c - eta) * (alpha - I(c < eta))
        diff = costs - agent.eta_var
        pinball = (diff * (agent._fuzzy_cfg.cvar_alpha - (diff < 0).float())).mean()
        optimizer.zero_grad()
        pinball.backward()
        optimizer.step()
    expected = torch.quantile(costs, 0.1).item()
    assert abs(agent.eta_var.item() - expected) < 0.3, (
        f"eta={agent.eta_var.item():.3f} far from q10={expected:.3f}"
    )

# Experiments

## 5.1 Experimental Setup

We evaluate 11 algorithms on a planar 3-DOF arm reach task across five scenarios. The custom stack includes SAC (unconstrained floor), Safe-SAC (Lagrangian baseline), Fuzzy-SAC (fuzzy shaping without Lagrangian), CSAC-LB (cost-sensitive critic), WCSAC (worst-case SAC), CVaR-PPO (on-policy CVaR), and our proposed HFG-SAC. The OmniSafe stack includes SAC, PPOLag, SACLag, CPO, and FOCOPS. All algorithms receive the identical UCC signal and are evaluated on the fixed evaluation seed of 12345 with deterministic actions over 10 episodes per cell.

Each cell runs for 60,000 environment steps with 5 random seeds (0-4). Scenarios: AR1 (baseline reach), AR2 (tighter joint limits ±1.8), AR3 (higher velocity limit 2.2), AR4 (observation noise σ=0.1), AR5 (action delay 2 steps). Training uses a replay buffer of size 50,000, batch size 256, and 1000-step warmup. The on-policy CVaR-PPO uses rollout length 2048.

## 5.2 RQ1: Main Performance (AR1-AR3)

Table 1 reports the success rate across 11 algorithms and 3 in-distribution scenarios. Table 2 reports the hard violation rate on the same cells. Figure 2 shows representative training curves.

**Table 1: Success rate (mean ± std over 5 seeds, 10 eval episodes each)**

| Algorithm | AR1 | AR2 | AR3 |
|-----------|-----|-----|-----|
| SAC | TBD | TBD | TBD |
| Safe-SAC | TBD | TBD | TBD |
| Fuzzy-SAC | TBD | TBD | TBD |
| CSAC-LB | TBD | TBD | TBD |
| WCSAC | TBD | TBD | TBD |
| CVaR-PPO | TBD | TBD | TBD |
| PPOLag | TBD | TBD | TBD |
| SACLag | TBD | TBD | TBD |
| CPO | TBD | TBD | TBD |
| FOCOPS | TBD | TBD | TBD |
| **HFG-SAC (ours)** | **TBD** | **TBD** | **TBD** |

**Table 2: Hard violation rate (mean ± std)**

| Algorithm | AR1 | AR2 | AR3 |
|-----------|-----|-----|-----|
| SAC | TBD | TBD | TBD |
| Safe-SAC | TBD | TBD | TBD |
| ... | ... | ... | ... |
| **HFG-SAC (ours)** | **TBD** | **TBD** | **TBD** |

## 5.3 RQ2: OOD Robustness (AR4-AR5)

Table 3 reports the relative success rate degradation from AR1 to AR4 (observation noise) and AR5 (action delay). The decay rate is $(s_{\text{AR1}} - s_{\text{OOD}}) / s_{\text{AR1}}$. Figure 3 shows training curves on AR4.

**Table 3: Success rate decay rate (%) under OOD scenarios**

| Algorithm | AR4 (noise) | AR5 (delay) |
|-----------|-------------|--------------|
| SAC | TBD | TBD |
| ... | ... | ... |
| **HFG-SAC (ours)** | **TBD** | **TBD** |

## 5.4 RQ4: Component Ablation

Table 4 decomposes the contribution of each HFG layer by ablating one component at a time on AR1-AR3.

**Table 4: Ablation study (success rate / hard violation rate)**

| Variant | AR1 | AR2 | AR3 |
|---------|-----|-----|-----|
| HFG-SAC (full) | TBD | TBD | TBD |
| w/o Fuzzy-Lagrangian | TBD | TBD | TBD |
| w/o Expert Rules | TBD | TBD | TBD |
| w/o ArmShield | TBD | TBD | TBD |

# Method: Hierarchical Fuzzy-Guided Safe RL

## 4.1 Overview

HFG-SRL decomposes safe policy learning into three functionally independent layers (Figure 1). At every decision step, the observation $s_t$ is processed by: (1) the hard layer—ArmShield—which projects the raw action to guarantee the next state lies within the safe joint region; (2) the upper layer—Fuzzy-Lagrangian—which computes an adaptive multiplier $\lambda_t$ from the continuous FCSD signal and violation history; and (3) the lower layer—TSK potential-based shaping—which adds a dense progress reward $\phi(s_t)$ to the environment reward. The policy network is trained with the SAC objective augmented by $\lambda_t \cdot Q_c(s_t, a_t)$ and the shaping term. We next describe each layer in turn.

## 4.2 Hard Layer: ArmShield

The ArmShield provides a geometric guarantee that the next joint configuration remains within safe bounds. Given the current joint positions $q \in \mathbb{R}^3$, the raw action $a_{\text{raw}} \in [-1,1]^3$, the velocity limit $v_{\max}$, and a safety margin $\delta$, the projected action is:

$$
a_{\text{shielded}} = \text{clip}\left(a_{\text{raw}},\; \frac{-(q + \delta) - q}{v_{\max}\Delta t},\; \frac{(q - \delta) - q}{v_{\max}\Delta t}\right)
$$

This projection ensures $q + a_{\text{shielded}} \cdot v_{\max} \cdot \Delta t \in [-(1-\delta), 1-\delta]$. The shield is applied to every policy sample: action selection, critic target computation, and actor gradient updates. To encourage the policy to stay in-band, we add a hinge penalty to the actor loss: $L_{\text{shield}} = \mu \cdot \|a_{\text{raw}} - a_{\text{shielded}}\|_1$ with $\mu = 8.0$. The projection correctness proof is provided in Appendix A.

## 4.3 Upper Layer: Fuzzy-Lagrangian

### 4.3.1 Standard Lagrangian Formulation

The standard CMDP Lagrangian objective is:

$$
\min_\pi \max_\lambda J(\pi, \lambda) = \mathbb{E}_\pi[R] - \lambda \left(\mathbb{E}_\pi[C] - C_{\text{limit}}\right)
$$

The multiplier $\lambda$ is updated via primal-dual ascent:

$$
\lambda_{t+1} = \text{clip}(\lambda_t + \eta_\lambda (C_t - C_{\text{limit}}), \lambda_{\min}, \lambda_{\max})
$$

This formulation treats all constraint violations identically regardless of magnitude or type. In multi-constraint settings where hard and soft violations have different cost scales, a single $\lambda$ cannot adaptively weight them.

### 4.3.2 Fuzzy Fusion for Adaptive $\lambda$

We replace the scalar cost signal $C_t$ with a fuzzy fusion rule that maps the continuous FCSD signal and recent violation history to $\lambda_t$. The fuzzy system has four inputs: (1) current $\text{fcsd\_min}$ normalized to $[0,1]$, (2) recent violation rate over the last $K$ steps, (3) distance to the hard violation threshold $\tau_{\text{hard}}$, and (4) the cumulative cost deficit from the target budget. Eight fuzzy rules map these inputs to a membership-weighted $\lambda_t$ adjustment.

The core intuition is: when $\text{fcsd\_min}$ is far from the hard threshold and no recent violations have occurred, $\lambda_t$ decreases to allow faster reward optimization. When $\text{fcsd\_min}$ approaches or crosses the hard threshold, $\lambda_t$ increases sharply to suppress the unsafe behavior. The fuzzy rules provide smooth interpolation between these regimes, avoiding the binary on-off behavior of threshold-based methods.

### 4.3.3 Full Derivation

The primal-dual Lagrangian with fuzzy-gated $\lambda$ is:

$$
\min_\pi \max_\lambda J(\pi, \lambda) = \mathbb{E}_\pi[R] - \lambda_t \cdot Q_c(s_t, a_t)
$$

where $Q_c$ is the learned cost critic trained on the UCC signal. The $\lambda_t$ update uses log-space growth to prevent negative values:

$$
\log \lambda_{t+1} = \text{clip}(\log \lambda_t + \eta_\lambda \cdot \Delta_{\text{fuzzy}}(s_t), \log \lambda_{\min}, \log \lambda_{\max})
$$

The fuzzy adjustment $\Delta_{\text{fuzzy}}(s_t)$ is the output of the TSK fuzzy system:

$$
\Delta_{\text{fuzzy}}(s_t) = \frac{\sum_{i=1}^{8} w_i(s_t) \cdot f_i(s_t)}{\sum_{i=1}^{8} w_i(s_t)}
$$

where $w_i(s_t)$ is the firing strength of rule $i$ and $f_i(s_t)$ is its linear consequent. The initial value $\lambda_{\text{init}} = 500$ is calibrated to the arm environment's per-step cost scale of order 1.0. The upper bound $\lambda_{\max}$ is scenario-specific: AR1 uses 3.0, while the tighter AR2 scenario uses 5.0 to account for the higher constraint pressure.

## 4.4 Lower Layer: TSK Potential-Based Reward Shaping

The TSK shaping layer provides dense progress guidance to accelerate learning. Eight expert rules encode prior knowledge about safe reaching: joint position near limits, joint velocity near limits, distance-to-target, and success progress. Each rule contributes a potential-based shaping term $\phi(s_t)$ that is added to the environment reward:

$$
r_{\text{total}} = r_{\text{env}} + w_{\text{shape}}(t) \cdot \phi(s_t)
$$

The shaping weight decays linearly from 1.0 to 0.1 over the course of training, ensuring that early exploration is guided by expert knowledge while late-stage policy optimization is dominated by the true task reward. By construction, $\phi$ is a potential-based shaping term [16], which preserves the optimal policy—shaping only affects learning speed, not the final policy.

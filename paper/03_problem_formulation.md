# Problem Formulation

## 3.1 Constrained Markov Decision Process

We formulate the robotic arm reach task as a constrained Markov decision process (CMDP) defined by the tuple $(S, A, P, r, d, \gamma, C)$, where $S \subset \mathbb{R}^{11}$ is the state space, $A = [-1, 1]^3$ is the joint velocity action space, $P(s'|s,a)$ is the transition dynamics, $r(s,a) \in \mathbb{R}$ is the task reward, $d$ is the constraint cost function, $\gamma \in [0,1)$ is the discount factor, and $C$ is the expected cumulative cost budget. The agent seeks a policy $\pi_\theta(a|s)$ that maximizes $\mathbb{E}_{\pi}\left[\sum_t \gamma^t r(s_t, a_t)\right]$ subject to $\mathbb{E}_{\pi}\left[\sum_t \gamma^t d(s_t, a_t)\right] \leq C$.

Our concrete instantiation uses a planar 3-DOF arm with link lengths $(1.0, 0.8, 0.6)$ meters. The state is 11-dimensional: normalized joint positions, normalized joint velocities, distance-to-target, success progress, and time fraction. The action is a 3-dimensional joint velocity command scaled by the velocity limit. The transition integrates $q_{t+1} = q_t + a_t \cdot v_{\max} \cdot \Delta t$ with $\Delta t = 0.05$ s. This diagnostic platform is deliberately chosen to expose safety mechanism behavior without confounding high-dimensional perception or contact dynamics.

## 3.2 Fuzzy Constraint Satisfaction Degree

Standard Safe RL treats constraint violation as a binary indicator: either the constraint is satisfied (0) or violated (1). This step-level binary signal is inadequate for continuous control because it cannot distinguish between approaching a constraint boundary and deep violation. We define the Fuzzy Constraint Satisfaction Degree (FCSD) as a continuous signal that measures proximity to constraint boundaries.

For joint position constraint $k$, the satisfaction degree is $\text{FCSD}_k = 1 - |q_k| / q_{\max, k}$. The aggregate FCSD used for cost computation is the minimum across all constraints: $\text{fcsd\_min} = \min_k \text{FCSD}_k$. This worst-constraint signal captures the most violated constraint at each step. A hard violation is defined as $\text{fcsd\_min} < \tau_{\text{hard}}$ where $\tau_{\text{hard}} = 0.5$—below this threshold, the joint is within 50% of its limit and we classify the step as a hard violation. Above this threshold, the constraint is satisfied but may still have a soft deficit from the target FCSD level of 0.9.

## 3.3 Unified Per-Step Cost

Different Safe RL algorithms use incompatible cost definitions: binary violation indicators, continuous deficit accumulations, and hinge penalties from projection gaps. To enable fair comparison, we define a Unified Per-step Cost (UCC) function used by all algorithms:

$$
c_t = \begin{cases} 1.0 & \text{if } \text{hard\_violated} \\ 0.1 \cdot \max(\text{fcsd\_target} - \text{fcsd\_min}, 0) & \text{otherwise} \end{cases}
$$

The hard violation weight is 1.0, reflecting the categorical nature of physical constraint breach. The soft deficit weight is 0.1, creating an order-of-magnitude gap that prevents soft deficits from dominating the cost signal. This definition is used by all 11 algorithms in our benchmark: the 7 custom implementations consume it directly, and the OmniSafe baselines are adapted via a wrapper that converts the environment step info into the UCC signal.

## 3.4 Evaluation Protocol

All algorithms are evaluated on a fixed evaluation environment seeded at $E_{\text{eval}} = 12345$, independent of training seed. Evaluation uses deterministic actions (no exploration noise) over 10 episodes per cell. The reported metrics are: success rate (fraction of episodes reaching the target), hard violation rate (fraction of steps with $\text{hard\_violated} = \text{True}$), episodic cost return (sum of UCC over the episode), time to first violation (step index of the first hard violation), and mean FCSD minimum. Rate denominators use the actual played episode length rather than the maximum step limit, ensuring that truncated episodes are not penalized for unrealized steps.

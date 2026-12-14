# Conclusion

We presented HFG-SRL, a three-layer hierarchical framework for safe reinforcement learning in robotic manipulation tasks. The hard layer provides geometric guarantee via joint-velocity projection, the upper layer introduces a fuzzy fusion mechanism for adaptive Lagrangian multiplier scheduling—an application of fuzzy logic not previously explored in Safe RL—and the lower layer provides potential-based reward shaping through hand-crafted expert rules. By unifying the per-step cost definition across 11 algorithms, we exposed four implementation-level bugs in widely-used baselines that were invisible under heterogeneous cost definitions.

Our evaluation on a planar 3-DOF reach task across three in-distribution scenarios and two OOD scenarios demonstrates that HFG-SRL maintains the lowest hard violation rate while preserving task success, and degrades the least under observation noise and action delay. The component ablation confirms that each layer contributes independently: removing the fuzzy-Lagrangian weakens constraint adaptation, removing expert rules slows convergence, and removing the shield eliminates the hard safety guarantee.

Future work will scale the framework to higher-DoF manipulators and integrate with real robot platforms, extending the diagnostic benchmark to include contact-rich and dynamic environments.

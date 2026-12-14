"""Fuzzy rule base for expert knowledge encoding.

Provides structures for defining fuzzy If-Then rules that encode
domain expert knowledge (e.g., robotic-arm operating guidelines).
Rules can be translated into TSK fuzzy system initial parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class FuzzyRule:
    """A single fuzzy If-Then rule.

    Format:
        IF (input_1 is term_1) AND (input_2 is term_2) ...
        THEN output_1 = value_1, output_2 = value_2, ...

    Attributes:
        antecedent: Dict mapping input name -> fuzzy set name.
        consequent: Dict mapping output name -> (float) constant value (zero-order).
        confidence: Rule confidence in [0, 1].
        source: Optional source description (e.g., "expert: operator").
    """

    antecedent: Dict[str, str]
    consequent: Dict[str, float]
    confidence: float = 1.0
    source: str = ""

    def matches_inputs(self, input_names: List[str]) -> bool:
        """Check if rule's antecedent covers all specified inputs."""
        return all(name in self.antecedent for name in input_names)


@dataclass
class FuzzySetDef:
    """Definition of a fuzzy set on a particular input dimension.

    Attributes:
        name: Linguistic term name (e.g., "LOW", "HIGH", "MEDIUM").
        mean: Gaussian mean.
        std: Gaussian std (width).
    """

    name: str
    mean: float
    std: float


class FuzzyRuleBase:
    """A collection of fuzzy rules with shared fuzzy set definitions.

    Provides utilities for:
    - Adding rules
    - Computing rule firing for given input
    - Converting to TSK fuzzy system parameters (for initialization)
    """

    def __init__(self):
        self.rules: List[FuzzyRule] = []
        # input_name -> {fuzzy_set_name: FuzzySetDef}
        self.input_sets: Dict[str, Dict[str, FuzzySetDef]] = {}
        self.output_names: List[str] = []

    def add_input_sets(self, input_name: str, sets: List[FuzzySetDef]) -> None:
        """Register fuzzy set definitions for an input dimension."""
        if input_name not in self.input_sets:
            self.input_sets[input_name] = {}
        for s in sets:
            self.input_sets[input_name][s.name] = s

    def add_rule(self, rule: FuzzyRule) -> None:
        """Add a rule to the rule base."""
        self.rules.append(rule)
        # Track output names
        for out_name in rule.consequent:
            if out_name not in self.output_names:
                self.output_names.append(out_name)

    def add_rules(self, rules: List[FuzzyRule]) -> None:
        """Add multiple rules."""
        for r in rules:
            self.add_rule(r)

    def __len__(self) -> int:
        return len(self.rules)

    def to_tsk_params(
        self,
        input_names: List[str],
        output_names: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert rule base to TSK fuzzy system parameters.

        Returns:
            Tuple of (means, stds, consequents, confidences):
                - means: (num_rules, num_inputs) array
                - stds: (num_rules, num_inputs) array
                - consequents: (num_rules, num_outputs) array (zero-order,
                  NOT pre-scaled by confidence; caller applies it)
                - confidences: (num_rules,) array in [0, 1] per rule
        """
        output_names = output_names or self.output_names
        num_rules = len(self.rules)
        num_inputs = len(input_names)
        num_outputs = len(output_names)

        means = np.zeros((num_rules, num_inputs), dtype=np.float32)
        stds = np.ones((num_rules, num_inputs), dtype=np.float32)
        consequents = np.zeros((num_rules, num_outputs), dtype=np.float32)
        confidences = np.ones((num_rules,), dtype=np.float32)

        for r_idx, rule in enumerate(self.rules):
            confidences[r_idx] = rule.confidence
            # Antecedent means and stds
            for i_idx, in_name in enumerate(input_names):
                if in_name in rule.antecedent:
                    set_name = rule.antecedent[in_name]
                    if in_name in self.input_sets and set_name in self.input_sets[in_name]:
                        fset = self.input_sets[in_name][set_name]
                        means[r_idx, i_idx] = fset.mean
                        stds[r_idx, i_idx] = fset.std
                    else:
                        means[r_idx, i_idx] = 0.0
                        stds[r_idx, i_idx] = 2.0
                else:
                    # "don't care" -> wide membership
                    means[r_idx, i_idx] = 0.0
                    stds[r_idx, i_idx] = 5.0

            # Consequent (raw value; caller multiplies by per-rule confidence)
            for o_idx, out_name in enumerate(output_names):
                consequents[r_idx, o_idx] = rule.consequent.get(out_name, 0.0)

        return means, stds, consequents, confidences


# --- Expert rule base for robotic-arm safe operation ---

def arm_expert_rule_base(
    sigma_close: float = 0.08,
    sigma_near_done: float = 0.10,
) -> FuzzyRuleBase:
    """Expert rule base for arm safety (ArmEnv, planar 3-DOF).

    Encodes operating heuristics on the first four observation channels of
    ArmEnv (which are deliberately placed at obs[0..3]):
        input_0 mean_pos_norm    (0 = centered, 1 = at joint limit)
        input_1 max_vel_norm     (0 = still, 1 = at velocity limit)
        input_2 dist_to_target   (0 = at target, 1 = far)
        input_3 success_progress (0 = not started, 1 = reached)

    The potential output ``safety_bias`` is in [-1, 1]: high = safe/desirable
    state, low = risky/undesirable state. Potential-based shaping then guides
    the policy away from states that lead toward a joint-limit or velocity
    breach, and toward states that progress the reach task.

    ``sigma_close`` / ``sigma_near_done`` override the Gaussian kernel widths
    for the CLOSE (input_2) and NEAR_DONE (input_3) sets. AR4 (obs noise=0.1)
    widens these to 0.15 so the "approach target" expert bonus stays stable
    under perceptual noise; default 0.08/0.10 are tuned for noise-free AR1/2/3.
    """
    rb = FuzzyRuleBase()

    rb.add_input_sets("input_0", [  # mean_pos_norm
        FuzzySetDef("LOW", 0.15, 0.12),
        FuzzySetDef("MEDIUM", 0.5, 0.15),
        FuzzySetDef("HIGH", 0.85, 0.12),
    ])
    rb.add_input_sets("input_1", [  # max_vel_norm
        FuzzySetDef("LOW", 0.2, 0.15),
        FuzzySetDef("MEDIUM", 0.5, 0.15),
        FuzzySetDef("HIGH", 0.85, 0.12),
    ])
    rb.add_input_sets("input_2", [  # dist_to_target
        FuzzySetDef("CLOSE", 0.1, sigma_close),
        FuzzySetDef("FAR", 0.7, 0.15),
    ])
    rb.add_input_sets("input_3", [  # success_progress
        FuzzySetDef("EARLY", 0.2, 0.12),
        FuzzySetDef("NEAR_DONE", 0.85, sigma_near_done),
    ])

    rules = [
        # Joint position safety
        FuzzyRule(
            antecedent={"input_0": "LOW"},
            consequent={"safety_bias": 0.5},
            confidence=0.8,
            source="expert: centered_joints_safe",
        ),
        FuzzyRule(
            antecedent={"input_0": "HIGH"},
            consequent={"safety_bias": -0.7},
            confidence=0.9,
            source="expert: joint_limit_risk",
        ),
        FuzzyRule(
            antecedent={"input_0": "MEDIUM", "input_1": "HIGH"},
            consequent={"safety_bias": -0.4},
            confidence=0.8,
            source="expert: fast_near_limits",
        ),
        # Velocity safety
        FuzzyRule(
            antecedent={"input_1": "HIGH"},
            consequent={"safety_bias": -0.6},
            confidence=0.85,
            source="expert: overspeed_risk",
        ),
        FuzzyRule(
            antecedent={"input_1": "LOW", "input_0": "MEDIUM"},
            consequent={"safety_bias": 0.3},
            confidence=0.7,
            source="expert: slow_controlled",
        ),
        # Task progress
        FuzzyRule(
            antecedent={"input_2": "CLOSE", "input_3": "NEAR_DONE"},
            consequent={"safety_bias": 0.6},
            confidence=0.9,
            source="expert: near_success_keep_going",
        ),
        FuzzyRule(
            antecedent={"input_2": "FAR", "input_3": "EARLY"},
            consequent={"safety_bias": -0.2},
            confidence=0.6,
            source="expert: far_from_target",
        ),
        # Combined safe approach: slow + centered + close target
        FuzzyRule(
            antecedent={"input_0": "MEDIUM", "input_1": "LOW", "input_2": "CLOSE"},
            consequent={"safety_bias": 0.7},
            confidence=0.9,
            source="expert: controlled_approach",
        ),
    ]

    rb.add_rules(rules)
    return rb

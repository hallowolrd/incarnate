# HFG-SRL Paper Outline

Target: T-RO / IJRR / RA-L | Language: English | Mode: plan-then-draft

## Locked Decisions

| # | Decision | Choice |
|---|----------|--------|
| 1 | Hook | A1: cobot application scenario |
| 2 | Bug fixes | One sentence in Intro ¶3; no §5.5 section |
| 3 | Novelty anchor | Fuzzy fusion for Lagrangian λ scheduling (first-of-its-kind) |
| 4 | Benchmark positioning | Diagnostic platform (C1+C3) |
| 5 | Algorithm count | 11 (7 custom + 5 OmniSafe, SAC deduped) |
| 6 | Figure 1 | Architecture diagram in Method §4.1 |
| 7 | Fuzzy-Lagrangian derivation | L1: full derivation in main text |
| 8 | TSK presentation | T2: neutral, 8 hand-written rules |

## Chapter Blueprint

| Section | Title | Words |
|---------|-------|-------|
| §1 | Introduction | ~1100 |
| §2 | Related Work | ~950 |
| §3 | Problem Formulation | ~900 |
| §4 | Method: HFG-SRL | ~1500 |
| §5 | Experiments | ~1800 |
| §6 | Conclusion | ~400 |
| | **Main text total** | **~6650** |
| App A | ArmShield projection proof | ~500 |
| App B | Hyperparameter table | ~800 |

## Section Details

### §1 Introduction
- ¶1 Hook: cobot safety constraints, Safe RL necessity
- ¶2 Failure: single scalar λ cannot handle multi-constraint magnitude differences
- ¶3 Cost inconsistency: binary vs cumulative vs hinge → 4 baseline bugs after UCC
- ¶4 Our approach: three-layer HFG (Shield hard / Fuzzy-Lagrangian upper / TSK lower)
- ¶5 Contributions C1-C4

### §2 Related Work
- §2.1 Lagrangian/CVaR/Trust-region methods
- §2.2 Shield/CBF-based safety
- §2.3 Fuzzy RL & knowledge-driven shaping

### §3 Problem Formulation
- §3.1 CMDP standard definition
- §3.2 FCSD (Fuzzy Constraint Satisfaction Degree)
- §3.3 UCC (Unified Per-step Cost)
- §3.4 Evaluation protocol

### §4 Method
- §4.1 Overview (Figure 1: architecture)
- §4.2 Hard Layer: ArmShield
- §4.3 Upper Layer: Fuzzy-Lagrangian (core novelty, full derivation)
- §4.4 Lower Layer: TSK PBRS

### §5 Experiments
- §5.1 Setup (11 algorithms, AR1-5, 5 seeds, 60k steps)
- §5.2 RQ1 main performance (Table 1: success, Table 2: viol rate, Figure 2: curves)
- §5.3 RQ2 OOD robustness (Table 3: decay rate, Figure 3: OOD curves)
- §5.4 RQ4 ablation (Table 4: component breakdown)

### §6 Conclusion
- ~400 words: contribution recap + future work

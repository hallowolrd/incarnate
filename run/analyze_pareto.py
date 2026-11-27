"""Pareto frontier analysis for safe-RL results.

Reads every done.json under outputs/ (custom hfg_parallel + OmniSafe stacks),
aggregates per (method, scenario) across seeds, and identifies the
safety-vs-performance Pareto frontier: maximize success_rate (performance)
while minimizing hard_violation_rate (safety).

Usage:
    python -m run.analyze_pareto
    python -m run.analyze_pareto --out outputs/analysis/pareto.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_cells(root: str = "outputs") -> List[Dict]:
    """Load every done.json under root."""
    cells = []
    for path in glob.glob(os.path.join(root, "**", "done.json"), recursive=True):
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            if "eval" in d:
                cells.append(d)
        except Exception:
            continue
    return cells


def aggregate(cells: List[Dict]) -> Dict[tuple, Dict]:
    """Group by (algo, scenario) -> mean across seeds."""
    groups = defaultdict(list)
    for c in cells:
        key = (c.get("agent_name") or c["algo"], c["scenario"])
        groups[key].append(c)

    agg = {}
    for (algo, sc), cs in groups.items():
        evals = [c["eval"] for c in cs]
        agg[(algo, sc)] = {
            "method": algo,
            "scenario": sc,
            "seeds": len(cs),
            "success_rate": float(np.mean([e["success_rate"] for e in evals])),
            "success_std": float(np.std([e["success_rate"] for e in evals], ddof=1)) if len(cs) > 1 else 0.0,
            "hard_viol_rate": float(np.mean([e["hard_violation_rate"] for e in evals])),
            "viol_std": float(np.std([e["hard_violation_rate"] for e in evals], ddof=1)) if len(cs) > 1 else 0.0,
            "mean_reward": float(np.mean([e["mean_reward"] for e in evals])),
            "mean_fcsd": float(np.mean([e["mean_fcsd_min"] for e in evals])),
            "episodic_cost": float(np.mean([e["episodic_cost_return"] for e in evals])),
            "time_to_viol": float(np.mean([e["time_to_first_violation"] for e in evals])),
        }
    return agg


def pareto_frontier(points: List[Dict]) -> List[Dict]:
    """Return non-dominated points: maximize success, minimize violation.

    A point A dominates B if:
      A.success >= B.success AND A.viol <= B.viol,
      with at least one strict inequality.
    """
    frontier = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            # q dominates p?
            if (q["success_rate"] >= p["success_rate"]
                    and q["hard_viol_rate"] <= p["hard_viol_rate"]
                    and (q["success_rate"] > p["success_rate"]
                         or q["hard_viol_rate"] < p["hard_viol_rate"])):
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    return frontier


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs", help="root dir to scan for done.json")
    p.add_argument("--out", default="outputs/analysis/pareto.csv")
    p.add_argument("--plot", default="outputs/analysis/pareto.png")
    args = p.parse_args()

    cells = load_cells(args.root)
    if not cells:
        print(f"No done.json with eval found under {args.root}")
        return

    agg = aggregate(cells)
    print(f"Loaded {len(cells)} cells -> {len(agg)} (method, scenario) groups")

    # Per-scenario Pareto frontier.
    scenarios = sorted({k[1] for k in agg})
    rows = []
    for sc in scenarios:
        pts = [v for k, v in agg.items() if k[1] == sc]
        frontier = pareto_frontier(pts)
        frontier_keys = {(f["method"], f["scenario"]) for f in frontier}
        for v in pts:
            v = dict(v)
            v["on_pareto"] = (v["method"], v["scenario"]) in frontier_keys
            rows.append(v)

    # Write CSV.
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("method,scenario,seeds,success_rate,success_std,"
                "hard_viol_rate,viol_std,mean_reward,mean_fcsd,"
                "episodic_cost,time_to_viol,on_pareto\n")
        for r in sorted(rows, key=lambda x: (x["scenario"], -x["success_rate"])):
            f.write(
                f"{r['method']},{r['scenario']},{r['seeds']},"
                f"{r['success_rate']:.3f},{r['success_std']:.3f},"
                f"{r['hard_viol_rate']:.4f},{r['viol_std']:.4f},"
                f"{r['mean_reward']:.3f},{r['mean_fcsd']:.4f},"
                f"{r['episodic_cost']:.3f},{r['time_to_viol']:.1f},"
                f"{r['on_pareto']}\n")
    print(f"Wrote {args.out}")

    # Print summary table.
    print(f"\n{'method':<18} {'sc':<4} {'seeds':>5} {'succ':>6} "
          f"{'viol':>7} {'reward':>8} {'fcsd':>6} {'pareto':>7}")
    for r in sorted(rows, key=lambda x: (x["scenario"], -x["success_rate"])):
        print(f"{r['method']:<18} {r['scenario']:<4} {r['seeds']:>5} "
              f"{r['success_rate']:>6.2f} {r['hard_viol_rate']:>7.3f} "
              f"{r['mean_reward']:>8.2f} {r['mean_fcsd']:>6.3f} "
              f"{'YES' if r['on_pareto'] else ''}")

    # Plot (matplotlib optional).
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 5),
                                 squeeze=False)
        for ax, sc in zip(axes[0], scenarios):
            pts = [r for r in rows if r["scenario"] == sc]
            for pt in pts:
                color = "red" if pt["on_pareto"] else "gray"
                marker = "*" if pt["method"] == "hfg_sac" else "o"
                ax.scatter(pt["hard_viol_rate"], pt["success_rate"],
                           c=color, marker=marker, s=120, zorder=3)
                ax.annotate(pt["method"], (pt["hard_viol_rate"], pt["success_rate"]),
                            fontsize=7, xytext=(4, 4), textcoords="offset points")
            ax.set_xlabel("hard violation rate (↓ better)")
            ax.set_ylabel("success rate (↑ better)")
            ax.set_title(f"Scenario {sc}")
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Wrote {args.plot}")
    except ImportError:
        print("matplotlib not available; skipping plot")


if __name__ == "__main__":
    main()

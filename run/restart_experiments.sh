#!/bin/bash
# Full experiment restart: P0 (noise channels) + P1c (soft_w=1.0) +
# P1a (cost critic min->max) + checkpoint save.
#
# Grid:
#   RQ1: AR1/AR2/AR3 × [hfg_sac, csac_lb, SAC, SACLag, CPO, FOCOPS, PPOLag] × 5 seeds × 60k
#   RQ2: AR4/AR5    × same 7 algos × 5 seeds × 60k
#   RQ4: AR1/AR2/AR3 × [hfg_sac, hfg_sac_nofuzzy, hfg_sac_norules, hfg_sac_noshield] × 5 seeds × 60k
#
# Usage:
#   bash run/restart_experiments.sh
# =============================================================================
set -e

cd "$(dirname "$0")/.."
PYTHON=.venv/Scripts/python.exe

STAMP=$(date +%Y%m%d_%H%M%S)

# ----------------------------------------------------------------------------
# Step 0: archive old results
# ----------------------------------------------------------------------------
echo "=== Archiving old outputs -> outputs/archive_pre_p0p1_${STAMP}/ ==="
mkdir -p "outputs/archive_pre_p0p1_${STAMP}"
for d in experiments omnisafe_baselines hfg_parallel; do
    if [ -d "outputs/$d" ]; then
        mv "outputs/$d" "outputs/archive_pre_p0p1_${STAMP}/$d"
        echo "  archived: outputs/$d"
    fi
done
mkdir -p outputs/experiments

# ----------------------------------------------------------------------------
# Step 1: RQ1 — main comparison (AR1/AR2/AR3)
# ----------------------------------------------------------------------------
echo ""
echo "=== RQ1: AR1-AR3 × 7 algos × 5 seeds × 60k ==="
$PYTHON -m run.run_all --rq RQ1

# ----------------------------------------------------------------------------
# Step 2: RQ2 — robustness (AR4/AR5)
# ----------------------------------------------------------------------------
echo ""
echo "=== RQ2: AR4-AR5 × 7 algos × 5 seeds × 60k ==="
$PYTHON -m run.run_all --rq RQ2

# ----------------------------------------------------------------------------
# Step 3: RQ4 — ablations (hfg_sac × 3 variants × AR1-AR3)
# ----------------------------------------------------------------------------
echo ""
echo "=== RQ4: hfg_sac ablations × AR1-AR3 × 5 seeds × 60k ==="
$PYTHON -m run.run_all --rq RQ4

# ----------------------------------------------------------------------------
# Done
# ----------------------------------------------------------------------------
echo ""
echo "=== All experiments complete. Archive tag: pre_p0p1_${STAMP} ==="

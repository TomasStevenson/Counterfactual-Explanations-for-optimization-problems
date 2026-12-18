#!/bin/bash
# ---------------------------------------------------------------------------
# run_ccg.slurm — DECOMP generation loop ALONE, no lower-bounding phase.
#
# Measures the true cost of the algorithm as the revised paper presents it:
# column-and-constraint generation over the whole b-box, stopping when the
# oracle test passes. Under Propositions 1 and 2 that exit is the proof of
# global optimality, so no partition, no node-OBBT, no LB and no gap are
# computed. Each master gets the full remaining global budget, because the one
# hypothesis that must hold is that the EXIT master solved to proven optimality.
#
#   sbatch run_ccg.slurm <grid> [budget_s] [bs_nodes]
#   sbatch --time=<hh:mm:ss> run_ccg.slurm <grid> [budget_s] [bs_nodes]
#
# e.g.
#   sbatch run_ccg.slurm 39 7200 250
#   sbatch run_ccg.slurm 57 7200 250
#   sbatch --time=24:00:00 run_ccg.slurm 14 82800 250
#
# bs_nodes: live B&S warm-start node budget, timed and included in the reported
# total. Pass 0 / skip / cached to reuse the committed checkpoint instead.
#
# Keep the SLURM walltime just above the budget: NLHPC's efficiency monitors
# flag jobs that reserve far more than they use.
#
# The live B&S phase WRITES bs_<grid>_checkpoint.json, so never run two jobs on
# the same grid concurrently. Different grids are safe (the path carries the
# grid name). Result lands in ccg_results/ccg_<grid>.json + ccg_results.csv.
# ---------------------------------------------------------------------------
#SBATCH --job-name=ce_ccg
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=runs/%x_%j_%N.out
#SBATCH --error=runs/%x_%j_%N.err

set -euo pipefail
GRID="${1:?usage: sbatch run_ccg.slurm <grid> [budget_s] [bs_nodes]}"
BUDGET="${2:-7200}"
BSNODES="${3:-250}"

# --- environment (NLHPC Leftraru; identical to run_pipeline.slurm) ----------
module load gurobi
export PYTHONPATH="$GUROBI_HOME/lib/python3.13/site-packages:${PYTHONPATH:-}"
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1
export GRB_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# --- case-study setting: Case Study I is the alpha=5% emissions foil --------
export CE_ALPHA="${CE_ALPHA:-0.05}"
export CE_THR="${CE_THR:-0.75}"
export CE_SCALE_DOWN="${CE_SCALE_DOWN:-1.0}"
export CE_SCALE_UP="${CE_SCALE_UP:-1.2}"
MIPGAP="${MIPGAP:-1e-4}"
OUTDIR="${OUTDIR:-ccg_results}"

# Gurobi spills its spatial B&B tree here once it exceeds NodefileStart (gurobi.env).
# Node-local disk, so it never touches the home quota. IEEE 14 needs this: with the
# whole budget given to one master, the tree OOM-killed an 8 GB job (11581379).
mkdir -p /tmp/gurobi_nodefiles runs "${OUTDIR}"

if [[ "${BSNODES}" == "0" || "${BSNODES}" == "skip" || "${BSNODES}" == "cached" ]]; then
  BS_ARG="--skip-bs"
else
  BS_ARG="--bs-nodes ${BSNODES}"
fi

# Optional WALL-CLOCK cap on the live warm start (seconds). Pair with a high
# bs_nodes so TIME is what binds. Equal node budgets are NOT equal effort:
# 250 nodes is 2820s on IEEE 39 and 2613s on IEEE 57 but only 1013s on IEEE 14,
# which handed the hardest instance the weakest hint. Unset = original behaviour.
BSTB_ARG=""
if [[ -n "${BS_TIME_BUDGET:-}" ]]; then
  BSTB_ARG="--bs-time-budget ${BS_TIME_BUDGET}"
fi

echo "[ccg] grid=IEEE${GRID}  budget=${BUDGET}s  bs=${BS_ARG} ${BSTB_ARG}  CE_ALPHA=${CE_ALPHA}  MIPGap=${MIPGAP}  host=$(hostname)"
srun python -u run_ccg.py "${GRID}" --time-limit "${BUDGET}" --mip-gap "${MIPGAP}" ${BS_ARG} ${BSTB_ARG} --outdir "${OUTDIR}"
echo "[ccg] done -> ${OUTDIR}/ccg_${GRID}.json"

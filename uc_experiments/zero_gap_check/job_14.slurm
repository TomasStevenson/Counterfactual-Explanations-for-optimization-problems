#!/bin/bash
#SBATCH --job-name=r1_v0_14
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH -o /home/tstevensonr/ce_rev1/logs/v0_14_%j.out
#SBATCH -e /home/tstevensonr/ce_rev1/logs/v0_14_%j.err
module purge
module load gurobi
export PYTHONPATH=$GUROBI_HOME/lib/python3.13/site-packages:$HOME/venvs/g2/lib/python3.13/site-packages:$PYTHONPATH
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 CE_NET=pglib CE_ALPHA=0.05
cd /home/tstevensonr/ce_rev1/runs/v0_check/14
python -u verify_zero_gap.py 14 ref.json

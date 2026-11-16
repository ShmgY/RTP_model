#!/usr/bin/env bash
#SBATCH --job-name=dm-figure6
#SBATCH --partition=tue.cpu2.q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=results/dm_figure6/logs/%x-%j.out
#SBATCH --error=results/dm_figure6/logs/%x-%j.err
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p results/dm_figure6/logs
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-dm-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
python runners/run_dm_figure6.py --device cpu

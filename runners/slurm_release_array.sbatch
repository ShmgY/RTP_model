#!/usr/bin/env bash
#SBATCH --output=results/slurm_logs/%x-%A_%a.out
#SBATCH --error=results/slurm_logs/%x-%A_%a.err
set -euo pipefail

: "${MODEL_RELEASE_SESSION:?Set MODEL_RELEASE_SESSION to the init output JSON}"
: "${MODEL_RELEASE_STAGE:?Set MODEL_RELEASE_STAGE to rtp, bptt, projection, or figure7}"
: "${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch --array}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python runners/run_release_task.py task \
  --session "$MODEL_RELEASE_SESSION" \
  --stage "$MODEL_RELEASE_STAGE" \
  --index "$SLURM_ARRAY_TASK_ID"

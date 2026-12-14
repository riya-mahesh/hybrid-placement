#!/usr/bin/env bash
# Submit one job list as a SLURM array.
#   slurm/submit.sh <jobs file> [per_task] [dependency] [max_concurrent]
# Prints the job id (so stages can be chained). Example:
#   slurm/submit.sh jobs/l1_calib.txt 3
#   id=$(slurm/submit.sh jobs/l1_s0.txt 2); slurm/submit.sh jobs/l1_s3a.txt 5 afterany:$id
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/slurm/env.sh"
JOBS=$1; PER_TASK=${2:-1}; DEP=${3:-}; MAXC=${4:-20}
n=$(grep -c . "$JOBS" || true)
[ "$n" -eq 0 ] && { echo "empty job list $JOBS" >&2; exit 1; }
tasks=$(( (n + PER_TASK - 1) / PER_TASK ))
mkdir -p "$REPO/logs/slurm"
args=(--parsable --array=0-$((tasks - 1))%$MAXC --gres="$GPU_GRES" --chdir="$REPO"
      --job-name="hp_$(basename "$JOBS" .txt)"
      --export=ALL,JOBS="$REPO/$JOBS",PER_TASK="$PER_TASK",HP_REPO="$REPO")
[ -n "$DEP" ] && args+=(--dependency="$DEP")
id=$(sbatch "${args[@]}" "$REPO/slurm/array.sbatch")
echo "submitted $JOBS: $n runs in $tasks array tasks (job $id, dep=${DEP:-none})" >&2
echo "$id"

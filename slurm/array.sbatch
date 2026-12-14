#!/usr/bin/env bash
#SBATCH --job-name=hp
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x_%A_%a.out
# GPU is passed by the submit scripts: --gres=$GPU_GRES
#
# Runs PER_TASK lines of $JOBS concurrently on one GPU: array task i runs lines
# i*PER_TASK+1 .. (i+1)*PER_TASK. Level-1 models are small, so several share one A100.
# Each run skips itself if its results.json already exists, so resubmitting is safe.
set -uo pipefail
source "$HP_REPO/slurm/env.sh"
cd "$HP_REPO"
: "${JOBS:?set JOBS to a job list file}"
PER_TASK=${PER_TASK:-1}
start=$(( SLURM_ARRAY_TASK_ID * PER_TASK + 1 ))
end=$(( start + PER_TASK - 1 ))
mkdir -p logs/runs
name=$(basename "$JOBS" .txt)
fail=0
pids=()
for i in $(seq "$start" "$end"); do
  cmd=$(sed -n "${i}p" "$JOBS")
  [ -z "$cmd" ] && continue
  echo "[$(date +%T)] line $i: $cmd"
  if [ -n "${HP_WRAP:-}" ]; then   # e.g. Singularity; see slurm/env.sh
    $HP_WRAP -c "source /ext3/env.sh; cd '$HP_REPO'; $cmd" > "logs/runs/${name}_${i}.log" 2>&1 &
  else
    bash -c "$cmd" > "logs/runs/${name}_${i}.log" 2>&1 &
  fi
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[$(date +%T)] done (fail=$fail)"
exit $fail

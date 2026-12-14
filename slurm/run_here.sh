#!/usr/bin/env bash
# Run lines of a job list inside the CURRENT session (e.g. an interactive GPU session), instead
# of submitting them with sbatch.
#   slurm/run_here.sh <jobs file> <first line> <last line> [concurrent]
# Example: run lines 1-6 of the calibration list, 2 at a time on this GPU:
#   slurm/run_here.sh jobs/l1_calib.txt 1 6 2
# Logs go to logs/runs/. Runs that already have results.json skip themselves.
set -uo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
JOBS=$1; FIRST=$2; LAST=$3; CONC=${4:-1}
mkdir -p logs/runs
name=$(basename "$JOBS" .txt)
running=0
for i in $(seq "$FIRST" "$LAST"); do
  cmd=$(sed -n "${i}p" "$JOBS")
  [ -z "$cmd" ] && continue
  echo "[$(date +%T)] line $i: $cmd"
  if [ -n "${HP_WRAP:-}" ] && [ ! -f /ext3/env.sh ]; then
    $HP_WRAP -c "source /ext3/env.sh; cd '$PWD'; $cmd" > "logs/runs/${name}_${i}.log" 2>&1 &
  else
    bash -c "$cmd" > "logs/runs/${name}_${i}.log" 2>&1 &
  fi
  running=$((running + 1))
  if [ "$running" -ge "$CONC" ]; then wait -n; running=$((running - 1)); fi
done
wait
echo "[$(date +%T)] all done"

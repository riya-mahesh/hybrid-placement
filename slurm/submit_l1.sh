#!/usr/bin/env bash
# Submit the main Level-1 pipeline with dependencies (run calib + tune first, by hand).
#   PER_GPU: how many small L1 runs share one A100 (default 2 for A100 40GB).
#   COMMON:  task/model/gate settings passed to every run (use the values chosen in tune).
set -euo pipefail
cd "$(dirname "$0")/.."
PER_GPU=${PER_GPU:-2}
COMMON=${COMMON:-"--num_kv 64 --seq_len 512 --task mqar"}
python3 -m l1.make_jobs --common "$COMMON" "$@"

s0=$(slurm/submit.sh jobs/l1_s0.txt "$PER_GPU")
s1=$(slurm/submit.sh jobs/l1_s1.txt "$PER_GPU")
s2=$(slurm/submit.sh jobs/l1_s2.txt "$PER_GPU")
s3a=$(slurm/submit.sh jobs/l1_s3a.txt 5 "afterany:$s0")
s3b=$(slurm/submit.sh jobs/l1_s3b.txt "$PER_GPU" "afterany:$s3a")
s3c=$(slurm/submit.sh jobs/l1_s3c.txt "$PER_GPU" "afterany:$s3b:$s2")
echo "chain: s0=$s0 s1=$s1 s2=$s2 s3a=$s3a s3b=$s3b s3c=$s3c"
echo "when done: python -m l1.analyze --root runs/l1"

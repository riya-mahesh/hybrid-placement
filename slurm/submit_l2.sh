#!/usr/bin/env bash
# Submit the Level-2 pipeline with dependencies. Run `python -m l2.run prefetch` on a login node
# first so the model and tokenized data are cached on scratch.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m l2.make_jobs "$@"
a=$(slurm/submit.sh jobs/l2_a.txt 1)
b=$(slurm/submit.sh jobs/l2_b.txt 1 "afterany:$a")
c=$(slurm/submit.sh jobs/l2_c.txt 1 "afterany:$b")
d=$(slurm/submit.sh jobs/l2_d.txt 1 "afterany:$c")
echo "chain: a=$a b=$b c=$c d=$d"
echo "when done: python -m l2.analyze --root runs/l2"

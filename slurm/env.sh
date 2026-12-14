#!/usr/bin/env bash
# Sourced by every job. Defaults are for the NYU HPC Cloud Bursting course allocation (Fall 2026).

# ---- SLURM (sbatch reads these variables) ---------------------------------------------------
export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-csci_ga_3033_025-2026fa}
export SBATCH_PARTITION=${SBATCH_PARTITION:-c12m85-a100-1}     # 1 x A100 40GB
export GPU_GRES=${GPU_GRES:-gpu:1}

# ---- Python environment: Singularity + conda overlay ---------------------------------------
# Every run executes as: $HP_WRAP -c "source /ext3/env.sh; cd $HP_REPO; <command>"
# Set HP_OVERLAY and HP_IMAGE to the files you created/chose during setup (see README).
export HP_OVERLAY=${HP_OVERLAY:-$HOME/hp_env/overlay.ext3}
export HP_IMAGE=${HP_IMAGE:-}
if [ -n "$HP_IMAGE" ]; then
  export HP_WRAP="singularity exec --nv --overlay $HP_OVERLAY:ro $HP_IMAGE /bin/bash"
fi

: "${HP_REPO:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HP_REPO

# ---- caches ----------------------------------------------------------------------------------
BASE_DIR=${SCRATCH:-$HOME}
export HF_HOME=${HF_HOME:-$BASE_DIR/hf_cache}
export HP_DATA_CACHE=${HP_DATA_CACHE:-$BASE_DIR/hp_data_cache}
export TOKENIZERS_PARALLELISM=false

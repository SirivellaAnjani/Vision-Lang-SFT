#!/usr/bin/env bash
# Shared DRAC / Fir compute-node environment, ephemeral venv builder, NVMe staging & Lustre archive.
# Sourced by every Slurm batch script in code-drac/slurm/.
#
# Defaults target Fir (fir.alliancecan.ca, AMD EPYC 9454 GPU nodes <=12 CPUs/GPU, H100-80GB SXM5)
# and work unchanged on Rorqual or Nibi by overriding PROJECT_DIR / CODE_DIR / ACTIVE_ROOT.

set -euo pipefail

# Default paths (override via --export=ALL,PROJECT_DIR=... at sbatch time)
export PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
export CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
export ARCHIVE_DIR="${ARCHIVE_DIR:-${PROJECT_DIR}/archive}"
export ACTIVE_ROOT="${ACTIVE_ROOT:-${SCRATCH}/dlproject}"
export WHEELHOUSE_TRAIN="${WHEELHOUSE_TRAIN:-${PROJECT_DIR}/wheelhouse_train}"
export WHEELHOUSE_SCORE="${WHEELHOUSE_SCORE:-${PROJECT_DIR}/wheelhouse_score}"
export ENVS_DIR="${CODE_DIR}/drac_envs"

# Preserve Slurm CPU count for srun steps
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}"

# Load Alliance StdEnv/2023 + Python 3.11 + CUDA 12.2 (verified DRAC H100 baseline).
# Note: torch==2.8.0+cu126 and torch==2.9.1 bundle their own CUDA 12.x runtime libs;
# loading python/3.11 provides the native cluster Python 3.11 interpreter and virtualenv.
drac_load_modules() {
  module reset
  module load StdEnv/2023 gcc/12.3 python/3.11
}

# Mandatory compute-node offline & cache-hygiene exports (DRAC STUDENT-GUIDE-AGENT.md §4).
# MUST be called before invoking any Python process on a compute node.
drac_export_offline_caches() {
  local tmp="${SLURM_TMPDIR:?SLURM_TMPDIR must be set inside a Slurm job}"
  export TMPDIR="$tmp"
  export HF_HOME="$tmp/hf_home"
  export HF_HUB_CACHE="$HF_HOME/hub"
  export HF_DATASETS_CACHE="$HF_HOME/datasets"
  export HF_MODULES_CACHE="$HF_HOME/modules"
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_EVALUATE_OFFLINE=1
  export HF_HUB_DISABLE_TELEMETRY=1
  export TORCH_EXTENSIONS_DIR="$tmp/torch_extensions"
  export TRITON_CACHE_DIR="$tmp/triton_cache"
  export TORCHINDUCTOR_CACHE_DIR="$tmp/torchinductor_cache"
  export CUDA_CACHE_PATH="$tmp/nv_cache"
  export PIP_CACHE_DIR="$tmp/pip_cache"
  export MPLCONFIGDIR="$tmp/mpl_config"
  export XDG_CACHE_HOME="$tmp/xdg_cache"
  export XDG_DATA_HOME="$tmp/xdg_data"
  export WANDB_MODE=offline
  export WANDB_LOG_MODEL=false
  export WANDB_CONSOLE=off
  export WANDB_CACHE_DIR="$tmp/wandb_cache"
  export WANDB_CONFIG_DIR="$tmp/wandb_config"
  export WANDB_DATA_DIR="$tmp/wandb_data"
  export PYTHONDONTWRITEBYTECODE=1
  export TOKENIZERS_PARALLELISM=false
  export PYTHONUNBUFFERED=1
  export PYTHONFAULTHANDLER=1
  export VLSFT_LOCAL_ROOT="$tmp/dlproject"
  export VLSFT_LOCAL_MODELS="$tmp/models"
  export VLSFT_STANZA_DIR="$tmp/cache/stanza"
  export VLSFT_SERVER_ROOT="$ACTIVE_ROOT"
  # Load vlsft directly from the git clone so REPO = Path(__file__).parents[2] resolves cleanly
  # while keeping /project/.../code-drac 100% read-only.
  export PYTHONPATH="${CODE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

  mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" \
    "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
    "$CUDA_CACHE_PATH" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" \
    "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR" \
    "$VLSFT_LOCAL_ROOT" "$VLSFT_LOCAL_MODELS" "$VLSFT_STANZA_DIR"
}

# Build an ephemeral virtualenv on node-local NVMe ($SLURM_TMPDIR/envs/<kind>).
# Args: <train|score> [target_dir]
drac_build_venv() {
  local kind="$1"
  local target="${2:-${SLURM_TMPDIR}/envs/${kind}}"
  local whl_dir req_file
  if [[ "$kind" == "train" ]]; then
    whl_dir="$WHEELHOUSE_TRAIN"
    req_file="${ENVS_DIR}/requirements-train-offline.txt"
  elif [[ "$kind" == "score" ]]; then
    whl_dir="$WHEELHOUSE_SCORE"
    req_file="${ENVS_DIR}/requirements-score-offline.txt"
  else
    echo "[common_env] ERROR: unknown venv kind '$kind'" >&2
    return 2
  fi
  if [[ ! -d "$whl_dir" ]]; then
    echo "[common_env] ERROR: missing wheelhouse directory: $whl_dir" >&2
    return 2
  fi
  if [[ ! -f "$req_file" ]]; then
    echo "[common_env] ERROR: missing requirements file: $req_file" >&2
    return 2
  fi
  local t0 t1
  t0=$(date +%s)
  virtualenv --no-download "$target" >/dev/null
  # Install every locked package from the pre-built offline wheelhouse (zero internet, zero
  # build isolation, exact uv.lock graph including D-249 spacy>=3.8 override for score).
  "${target}/bin/pip" install -q --no-index --no-deps --only-binary=:all: \
    --find-links="$whl_dir" -r "$req_file"
  t1=$(date +%s)
  echo "[common_env] built ephemeral ${kind} venv at ${target} in $((t1 - t0))s"
}

# Ensure $ACTIVE_ROOT on $SCRATCH has skeleton dirs and links to immutable /project assets.
# Optional: if STAGE_NVME=1, copies read-only Open-i + Qwen (and scorers when STAGE_SCORERS=1)
# onto $SLURM_TMPDIR/staged_inputs and symlinks them into $ACTIVE_ROOT/job_root_<jobid> so
# compute reads hit fast node-local NVMe without modifying shared $ACTIVE_ROOT.
drac_prepare_active_root() {
  mkdir -p "${ACTIVE_ROOT}/runs" "${ACTIVE_ROOT}/analysis" "${ACTIVE_ROOT}/scratch" \
    "${ACTIVE_ROOT}/data" "${ACTIVE_ROOT}/models"
  # Symlink immutable data/models from /project into $ACTIVE_ROOT if not already present.
  if [[ -d "${PROJECT_DIR}/data/open-i-790f3151" && ! -e "${ACTIVE_ROOT}/data/open-i-790f3151" ]]; then
    ln -s "${PROJECT_DIR}/data/open-i-790f3151" "${ACTIVE_ROOT}/data/open-i-790f3151"
  fi
  if [[ -d "${PROJECT_DIR}/data/processed" && ! -e "${ACTIVE_ROOT}/data/processed" ]]; then
    ln -s "${PROJECT_DIR}/data/processed" "${ACTIVE_ROOT}/data/processed"
  fi
  for item in Qwen2.5-VL-3B-Instruct Qwen2.5-VL-3B-Instruct.sha256 \
              GREEN-RadLlama2-7b-832389d5 GREEN-RadLlama2-7b-832389d5.sha256 \
              scorers-v1 scorers-v1.sha256 \
              nltk-punkt_tab-4f15a3d8 nltk-punkt_tab-4f15a3d8.sha256; do
    if [[ -e "${PROJECT_DIR}/models/${item}" && ! -e "${ACTIVE_ROOT}/models/${item}" ]]; then
      ln -s "${PROJECT_DIR}/models/${item}" "${ACTIVE_ROOT}/models/${item}"
    fi
  done
  if [[ -d "${PROJECT_DIR}/cache/stanza" && -d "$VLSFT_STANZA_DIR" ]]; then
    rsync -r --times --whole-file "${PROJECT_DIR}/cache/stanza/" "${VLSFT_STANZA_DIR}/"
  fi
}

# Archive one finished job folder (runs/<id> or analysis/<id>) from $SCRATCH to durable /project.
# Follows DRAC-BUGS-AND-GOTCHAS.md #6:
#   - Uses --no-g --no-p --whole-file (never -a/-g/-p/-z) to avoid /project group quota errors.
#   - Copies payload first and STATUS last so an interrupted copy never looks complete.
#   - Excludes ARCHIVE_SHA256SUMS* when writing integrity hashes.
drac_archive_folder() {
  local src="$1"
  local dst="$2"
  if [[ ! -d "$src" ]]; then
    echo "[common_env] WARN: archive source missing: $src" >&2
    return 1
  fi
  mkdir -p "$dst"
  rsync -rv --times --no-g --no-p --whole-file --exclude='STATUS' "${src}/" "${dst}/"
  if [[ -f "${src}/STATUS" ]]; then
    rsync -v --times --no-g --no-p --whole-file "${src}/STATUS" "${dst}/STATUS"
  fi
  (
    cd "$dst"
    find . -type f ! -name 'ARCHIVE_SHA256SUMS*' -print0 \
      | sort -z | xargs -0 sha256sum > ARCHIVE_SHA256SUMS.tmp
    mv ARCHIVE_SHA256SUMS.tmp ARCHIVE_SHA256SUMS
  )
  echo "[common_env] archived $(basename "$src") -> ${dst}"
}

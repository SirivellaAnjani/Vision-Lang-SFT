#!/bin/bash
#SBATCH --job-name=vlsft_donor_maps
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# CPU job (0 GPU cost): generates D-039 test-set donor maps (vlsft.donor_maps) needed before Stage T.
# Archives the finished donor_maps run folder to /project/def-<pi>/$USER/dlproject/archive/runs/.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

drac_load_modules
drac_export_offline_caches
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"

PY="${SLURM_TMPDIR}/envs/train/bin/python"
export VLSFT_CODE_PIN
VLSFT_CODE_PIN=$(git -C "$CODE_DIR" rev-parse HEAD)

STAMP_FILE="${SLURM_TMPDIR}/dm_start.stamp"
touch "$STAMP_FILE"

"$PY" -m vlsft.donor_maps --server-root "$ACTIVE_ROOT"

# Match ONLY this job's donor-map folder (never glob concurrent main-train-* array folders!)
while IFS= read -r d; do
  [[ -d "$d" ]] || continue
  bn=$(basename "$d")
  drac_archive_folder "$d" "${ARCHIVE_DIR}/runs/${bn}"
done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d -name 'main-prep-*-donormap-*' -newer "$STAMP_FILE" | sort)

echo "=== [05b_donor_maps_cpu] DONE ==="

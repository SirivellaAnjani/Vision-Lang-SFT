#!/usr/bin/env bash
# Push archived finished DRAC runs and analyses from /project to the results repo's `drac-main` branch.
# Run ONLY on the Fir LOGIN node (compute nodes have no internet).
#
# Usage (on Fir login node):
#   PROJECT_DIR=/project/def-glaucia/$USER/dlproject bash code-drac/slurm/06_push_results_login.sh
#
# Optional: pass explicit IDs as arguments instead of scanning all unpushed folders:
#   bash code-drac/slurm/06_push_results_login.sh main-train-A1-s1000-... main-nll-A1-s1000-...

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${PROJECT_DIR}/archive}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results}"
EXPECTED_BRANCH="${EXPECTED_BRANCH:-drac-main}"

[[ -d "${RESULTS_DIR}/.git" ]] || { echo "ERROR: ${RESULTS_DIR} is not a git clone" >&2; exit 2; }
CUR_BRANCH=$(git -C "$RESULTS_DIR" rev-parse --abbrev-ref HEAD)
if [[ "$CUR_BRANCH" != "$EXPECTED_BRANCH" ]]; then
  echo "STOP: ${RESULTS_DIR} is on branch '${CUR_BRANCH}', expected '${EXPECTED_BRANCH}'." >&2
  echo "Run: git -C '${RESULTS_DIR}' checkout -B '${EXPECTED_BRANCH}'" >&2
  exit 2
fi

export DLPROJECT_ROOT="$ARCHIVE_DIR"
export DLPROJECT_RESULTS_DIR="$RESULTS_DIR"

IDS=()
if [[ $# -gt 0 ]]; then
  IDS=("$@")
else
  for kind in runs analysis; do
    [[ -d "${ARCHIVE_DIR}/${kind}" ]] || continue
    for d in "${ARCHIVE_DIR}/${kind}"/*; do
      [[ -d "$d" ]] || continue
      [[ -f "${d}/STATUS" ]] || continue
      st=$(head -c 200 "${d}/STATUS" | tr -d '\r\n')
      [[ "$st" != "running" ]] || continue
      id=$(basename "$d")
      if [[ -d "${RESULTS_DIR}/${kind}/${id}" ]]; then
        continue
      fi
      IDS+=("$id")
    done
  done
fi

if [[ ${#IDS[@]} -eq 0 ]]; then
  echo "Nothing new to push from ${ARCHIVE_DIR} to ${RESULTS_DIR} (${CUR_BRANCH})."
  exit 0
fi

PUSHED=0
FAILED=()
for id in "${IDS[@]}"; do
  echo "=== pushing ${id} ==="
  if bash "${CODE_DIR}/scripts/push_results.sh" "$id"; then
    PUSHED=$((PUSHED + 1))
  else
    echo "WARN: push failed for ${id}" >&2
    FAILED+=("$id")
  fi
done

echo "=== Done: pushed ${PUSHED}/${#IDS[@]} folder(s) on branch ${CUR_BRANCH} ==="
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "Failed IDs: ${FAILED[*]}" >&2
  exit 1
fi

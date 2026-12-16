#!/usr/bin/env bash
# Push ONLY archived finished a15-* runs and analyses from /project to Vision-Lang-SFT-Results
# branch `drac-a15-imgonly`, using an isolated clone `${PROJECT_DIR}/results-a15` so
# `${PROJECT_DIR}/results` (branch `drac-main`) is NEVER modified or switched.
#
# Run ONLY on the Fir LOGIN node (compute nodes have no internet).
#
# Usage (on Fir login node, inside tmux):
#   PROJECT_DIR=/project/def-glaucia/$USER/dlproject bash code-drac-a15/slurm/a15_05_push_results_login.sh
#
# Optional explicit IDs (must start with a15-):
#   bash code-drac-a15/slurm/a15_05_push_results_login.sh a15-train-A15-... a15-analysis-...

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a15}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${PROJECT_DIR}/archive}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results-a15}"
EXPECTED_BRANCH="${EXPECTED_BRANCH:-drac-a15-imgonly}"

[[ -d "${RESULTS_DIR}/.git" ]] || {
  echo "ERROR: ${RESULTS_DIR} is not a git clone." >&2
  echo "Clone it first from Vision-Lang-SFT-Results on branch ${EXPECTED_BRANCH}." >&2
  exit 2
}
CUR_BRANCH=$(git -C "$RESULTS_DIR" rev-parse --abbrev-ref HEAD)
if [[ "$CUR_BRANCH" != "$EXPECTED_BRANCH" ]]; then
  echo "STOP: ${RESULTS_DIR} is on branch '${CUR_BRANCH}', expected '${EXPECTED_BRANCH}'." >&2
  echo "Run: git -C '${RESULTS_DIR}' checkout -B '${EXPECTED_BRANCH}' origin/drac-main" >&2
  exit 2
fi

export DLPROJECT_ROOT="$ARCHIVE_DIR"
export DLPROJECT_RESULTS_DIR="$RESULTS_DIR"

IDS=()
if [[ $# -gt 0 ]]; then
  for id in "$@"; do
    [[ "$id" == a15-* ]] || { echo "STOP: refusing non-a15 ID '${id}'" >&2; exit 2; }
    IDS+=("$id")
  done
else
  for kind in runs analysis; do
    [[ -d "${ARCHIVE_DIR}/${kind}" ]] || continue
    for d in "${ARCHIVE_DIR}/${kind}"/a15-*; do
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
  echo "Nothing new to push matching a15-* from ${ARCHIVE_DIR} to ${RESULTS_DIR} (${CUR_BRANCH})."
  exit 0
fi

# Ensure upstream tracking is configured on the first push of branch drac-a15-imgonly
if ! git -C "$RESULTS_DIR" rev-parse -q --verify '@{u}' >/dev/null 2>&1; then
  git -C "$RESULTS_DIR" push -u origin "$EXPECTED_BRANCH"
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

echo "=== Done: pushed ${PUSHED}/${#IDS[@]} a15-* folder(s) on branch ${CUR_BRANCH} ==="
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "Failed IDs: ${FAILED[*]}" >&2
  exit 1
fi

#!/usr/bin/env bash
# Push archived finished Tier-1 runs and analyses (tier1-* ONLY) from /project to a dedicated
# `drac-tier1-eval` branch of Vision-Lang-SFT-Results (isolated clone: results-tier1).
# Run ONLY on the Fir LOGIN node (compute nodes have no internet).
#
# Usage (on Fir login node, inside tmux):
#   PROJECT_DIR=/project/def-glaucia/$USER/dlproject bash code-drac-tier1/slurm/09c_tier1_push_results_login.sh
#
# Optional: pass explicit tier1-* IDs as arguments instead of scanning all unpushed tier1-* folders:
#   bash code-drac-tier1/slurm/09c_tier1_push_results_login.sh tier1-eval-... tier1-driver-...

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-tier1}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${PROJECT_DIR}/archive-tier1}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results-tier1}"
EXPECTED_BRANCH="${EXPECTED_BRANCH:-drac-tier1-eval}"

[[ -d "${RESULTS_DIR}/.git" ]] || {
  echo "ERROR: ${RESULTS_DIR} is not a git clone." >&2
  echo "Clone once on Fir login node: git clone git@github-vlsft-results:SirivellaAnjani/Vision-Lang-SFT-Results.git '${RESULTS_DIR}' && git -C '${RESULTS_DIR}' checkout -B '${EXPECTED_BRANCH}'" >&2
  exit 2
}
CUR_BRANCH=$(git -C "$RESULTS_DIR" rev-parse --abbrev-ref HEAD)
if [[ "$CUR_BRANCH" != "$EXPECTED_BRANCH" ]]; then
  echo "STOP: ${RESULTS_DIR} is on branch '${CUR_BRANCH}', expected '${EXPECTED_BRANCH}'." >&2
  echo "Run: git -C '${RESULTS_DIR}' checkout -B '${EXPECTED_BRANCH}'" >&2
  exit 2
fi

# Ensure upstream tracking branch is set on first push of a new branch
if ! git -C "$RESULTS_DIR" rev-parse -q --verify '@{u}' >/dev/null 2>&1; then
  git -C "$RESULTS_DIR" push -u origin "$EXPECTED_BRANCH"
fi

export DLPROJECT_ROOT="$ARCHIVE_DIR"
export DLPROJECT_RESULTS_DIR="$RESULTS_DIR"

AUTO_SCAN=0
IDS=()
if [[ $# -gt 0 ]]; then
  for id in "$@"; do
    if [[ "$id" != tier1-* ]]; then
      echo "STOP: 09c_tier1_push_results_login.sh only pushes tier1-* IDs (got '${id}')." >&2
      exit 2
    fi
    IDS+=("$id")
  done
else
  AUTO_SCAN=1
  for kind in runs analysis; do
    [[ -d "${ARCHIVE_DIR}/${kind}" ]] || continue
    for d in "${ARCHIVE_DIR}/${kind}"/tier1-*; do
      [[ -d "$d" ]] || continue
      [[ -f "${d}/STATUS" ]] || continue
      st=$(head -c 200 "${d}/STATUS" | tr -d '\r\n')
      [[ "$st" != "running" ]] || continue
      id=$(basename "$d")
      # Skip only if already present on the upstream branch (allows retrying committed-but-unpushed folders)
      if [[ -n "$(git -C "$RESULTS_DIR" ls-tree -d '@{u}' -- "${kind}/${id}")" ]]; then
        continue
      fi
      IDS+=("$id")
    done
  done
fi

if [[ ${#IDS[@]} -eq 0 ]]; then
  echo "Nothing new to push (tier1-*) from ${ARCHIVE_DIR} to ${RESULTS_DIR} (${CUR_BRANCH})."
  exit 0
fi

PUSHED=0
SKIPPED=0
FAILED=()
for id in "${IDS[@]}"; do
  if (( AUTO_SCAN == 1 )) && [[ -n "$(git -C "$RESULTS_DIR" ls-tree -d '@{u}' -- "runs/${id}" "analysis/${id}")" ]]; then
    echo "=== already on upstream (pushed by earlier commit retry): ${id} ==="
    SKIPPED=$((SKIPPED + 1))
    continue
  fi
  echo "=== pushing ${id} ==="
  if bash "${CODE_DIR}/scripts/push_results.sh" "$id"; then
    PUSHED=$((PUSHED + 1))
  else
    echo "WARN: push failed for ${id}" >&2
    FAILED+=("$id")
  fi
done

echo "=== Done: pushed ${PUSHED}/${#IDS[@]} tier1-* folder(s) (skipped ${SKIPPED} already-synced) on branch ${CUR_BRANCH} ==="
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "Failed IDs: ${FAILED[*]}" >&2
  exit 1
fi

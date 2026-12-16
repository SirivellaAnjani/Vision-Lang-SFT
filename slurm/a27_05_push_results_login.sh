#!/usr/bin/env bash
# Push archived finished Ablation A27 (`a27-*`) runs & analyses from /project to the dedicated
# `drac-a27-twoview` branch of Vision-Lang-SFT-Results (isolated from `drac-main`).
# Run ONLY on the Fir LOGIN node (compute nodes have no internet).
#
# Usage (on Fir login node):
#   bash /project/def-glaucia/$USER/dlproject/code-drac-a27/slurm/a27_05_push_results_login.sh
#
# Optional: pass explicit a27-* IDs as arguments instead of scanning all unpushed a27-* folders:
#   bash code-drac-a27/slurm/a27_05_push_results_login.sh a27-smoke-A27-... a27-analysis-...

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a27}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${PROJECT_DIR}/archive}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results-a27}"
EXPECTED_BRANCH="${EXPECTED_BRANCH:-drac-a27-twoview}"

[[ -d "${RESULTS_DIR}/.git" || -f "${RESULTS_DIR}/.git" ]] || {
  echo "ERROR: ${RESULTS_DIR} is not a git clone/worktree." >&2
  echo "Create it once on Fir login from drac-main (without tracking origin/drac-main), e.g.:" >&2
  echo "  git clone <results-repo-url> '${RESULTS_DIR}' \\" >&2
  echo "    && git -C '${RESULTS_DIR}' checkout --no-track -b '${EXPECTED_BRANCH}' origin/drac-main \\" >&2
  echo "    && git -C '${RESULTS_DIR}' push -u origin '${EXPECTED_BRANCH}'" >&2
  exit 2
}

CUR_BRANCH=$(git -C "$RESULTS_DIR" rev-parse --abbrev-ref HEAD)
if [[ "$CUR_BRANCH" != "$EXPECTED_BRANCH" ]]; then
  echo "STOP: ${RESULTS_DIR} is on branch '${CUR_BRANCH}', expected '${EXPECTED_BRANCH}'." >&2
  echo "Run: git -C '${RESULTS_DIR}' checkout '${EXPECTED_BRANCH}'" >&2
  exit 2
fi

UPSTREAM=$(git -C "$RESULTS_DIR" rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)
if [[ "$UPSTREAM" != "origin/${EXPECTED_BRANCH}" ]]; then
  echo "STOP: ${RESULTS_DIR} upstream is '${UPSTREAM:-<unset>}', expected 'origin/${EXPECTED_BRANCH}'." >&2
  echo "Refusing to push (prevents accidental push to origin/drac-main or push.default refusal)." >&2
  echo "Run once: git -C '${RESULTS_DIR}' push -u origin '${EXPECTED_BRANCH}'" >&2
  exit 2
fi

export DLPROJECT_ROOT="$ARCHIVE_DIR"
export DLPROJECT_RESULTS_DIR="$RESULTS_DIR"

IDS=()
if [[ $# -gt 0 ]]; then
  for id in "$@"; do
    if [[ "$id" != a27-* ]]; then
      echo "STOP: refusing to push non-A27 folder '${id}' via a27_05_push_results_login.sh" >&2
      exit 2
    fi
    IDS+=("$id")
  done
else
  for kind in runs analysis; do
    [[ -d "${ARCHIVE_DIR}/${kind}" ]] || continue
    for d in "${ARCHIVE_DIR}/${kind}"/a27-*; do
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
  echo "Nothing new to push from ${ARCHIVE_DIR} (a27-*) to ${RESULTS_DIR} (${CUR_BRANCH})."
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

echo "=== Done: pushed ${PUSHED}/${#IDS[@]} A27 folder(s) on branch ${CUR_BRANCH} ==="
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "Failed IDs: ${FAILED[*]}" >&2
  exit 1
fi

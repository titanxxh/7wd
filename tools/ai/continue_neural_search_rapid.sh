#!/usr/bin/env bash
set -euo pipefail

DUEL_REPO_ROOT="$(git rev-parse --show-toplevel)"
DUEL_RUN_ROOT="${DUEL_RAPID_RUN_ROOT:-${DUEL_REPO_ROOT}/artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v1}"
DUEL_IMAGE="${DUEL_DGX_IMAGE:-seven-wonders-duel-dgx:25.11-v1}"
DUEL_BUILD_DIR="${DUEL_DGX_BUILD_DIR:-/tmp/seven-wonders-duel-dgx}"

case "${DUEL_RUN_ROOT}" in
  "${DUEL_REPO_ROOT}"/artifacts/ai-training/rapid-da-is-exit-v2/*) ;;
  *)
    echo "rapid run root must be under the frozen artifact namespace" >&2
    exit 1
    ;;
esac

if [ ! -f "${DUEL_RUN_ROOT}/run-manifest.json" ]; then
  echo "rapid run manifest is missing: ${DUEL_RUN_ROOT}" >&2
  exit 1
fi
if [ -n "$(git -C "${DUEL_REPO_ROOT}" status --porcelain)" ]; then
  echo "formal rapid run requires a clean worktree" >&2
  exit 1
fi

DUEL_RELATIVE_RUN_ROOT="${DUEL_RUN_ROOT#${DUEL_REPO_ROOT}/}"
DUEL_CONTAINER_RUN_ROOT="/workspace/7wd/${DUEL_RELATIVE_RUN_ROOT}"

docker run --rm \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" \
  --env HOME=/tmp/duel-home \
  --env PYTHONPATH=/workspace/7wd \
  --mount "type=bind,src=${DUEL_REPO_ROOT},dst=/workspace/7wd" \
  --mount "type=bind,src=${DUEL_BUILD_DIR},dst=/workspace/build,readonly" \
  --workdir /workspace/7wd \
  --entrypoint python \
  "${DUEL_IMAGE}" \
  tools/ai/run_neural_search_rapid.py \
    --run-root "${DUEL_CONTAINER_RUN_ROOT}" \
    --run-manifest "${DUEL_CONTAINER_RUN_ROOT}/run-manifest.json" \
    --runner /workspace/build/duel_evaluation_runner

sha256sum "${DUEL_RUN_ROOT}/rapid-report.json"

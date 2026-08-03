#!/usr/bin/env bash
set -euo pipefail

DUEL_REPO_ROOT="$(git rev-parse --show-toplevel)"
DUEL_RUN_ROOT="${DUEL_RAPID_RUN_ROOT:-${DUEL_REPO_ROOT}/artifacts/ai-training/rapid-da-is-exit-v1/seed-20260803-v1}"
DUEL_IMAGE="${DUEL_DGX_IMAGE:-seven-wonders-duel-dgx:25.11-v1}"
DUEL_BUILD_DIR="${DUEL_DGX_BUILD_DIR:-/tmp/seven-wonders-duel-dgx}"
DUEL_STARTED_AT="$(date --utc --iso-8601=seconds)"
DUEL_STARTED_EPOCH="$(date --utc +%s)"

case "${DUEL_RUN_ROOT}" in
  "${DUEL_REPO_ROOT}"/artifacts/ai-training/rapid-da-is-exit-v1/*) ;;
  *)
    echo "rapid run root must be under the frozen artifact namespace" >&2
    exit 1
    ;;
esac

if [ -e "${DUEL_RUN_ROOT}" ]; then
  echo "rapid run root already exists: ${DUEL_RUN_ROOT}" >&2
  exit 1
fi
if [ -n "$(git -C "${DUEL_REPO_ROOT}" status --porcelain)" ]; then
  echo "formal rapid run requires a clean worktree" >&2
  exit 1
fi

DUEL_RELATIVE_RUN_ROOT="${DUEL_RUN_ROOT#${DUEL_REPO_ROOT}/}"
DUEL_CONTAINER_RUN_ROOT="/workspace/7wd/${DUEL_RELATIVE_RUN_ROOT}"
mkdir -p "${DUEL_RUN_ROOT}"
chmod 700 "${DUEL_RUN_ROOT}"

DUEL_DGX_OUTPUT_DIR="${DUEL_RUN_ROOT}/runtime/preflight" \
DUEL_DGX_BUILD_DIR="${DUEL_BUILD_DIR}" \
DUEL_DGX_IMAGE="${DUEL_IMAGE}" \
  "${DUEL_REPO_ROOT}/tools/ai/run_dgx_spark_preflight.sh"

DUEL_AFTER_PREFLIGHT="$(date --utc +%s)"
if (( DUEL_AFTER_PREFLIGHT - DUEL_STARTED_EPOCH > 1200 )); then
  echo "runtime preflight exceeded its frozen 20-minute window" >&2
  exit 1
fi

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
  --entrypoint bash \
  "${DUEL_IMAGE}" \
  -lc "
    set -euo pipefail
    python tools/ai/prepare_neural_search_bootstrap.py \\
      --output '${DUEL_CONTAINER_RUN_ROOT}/runtime/bootstrap'
    python tools/ai/run_neural_search_precision_gate.py \\
      --output '${DUEL_CONTAINER_RUN_ROOT}/runtime/precision.json'
    python tools/ai/run_neural_search_compile_gate.py \\
      --precision-report '${DUEL_CONTAINER_RUN_ROOT}/runtime/precision.json' \\
      --output '${DUEL_CONTAINER_RUN_ROOT}/runtime/compile.json'
    python tools/ai/run_neural_search_actor_sweep.py \\
      --runner /workspace/build/duel_evaluation_runner \\
      --bundle '${DUEL_CONTAINER_RUN_ROOT}/runtime/bootstrap/bundle' \\
      --minimum-probe-seconds 300 \\
      --output '${DUEL_CONTAINER_RUN_ROOT}/runtime/actor-sweep.json'
    python tools/ai/check_neural_search_generation_resume.py \\
      --runner /workspace/build/duel_evaluation_runner \\
      --bundle '${DUEL_CONTAINER_RUN_ROOT}/runtime/bootstrap/bundle' \\
      --output '${DUEL_CONTAINER_RUN_ROOT}/runtime/resume-smoke.json'
    python tools/ai/prepare_neural_search_run.py \\
      --started-at '${DUEL_STARTED_AT}' \\
      --preflight '${DUEL_CONTAINER_RUN_ROOT}/runtime/preflight/preflight.json' \\
      --precision '${DUEL_CONTAINER_RUN_ROOT}/runtime/precision.json' \\
      --compile '${DUEL_CONTAINER_RUN_ROOT}/runtime/compile.json' \\
      --actor-sweep '${DUEL_CONTAINER_RUN_ROOT}/runtime/actor-sweep.json' \\
      --resume-smoke '${DUEL_CONTAINER_RUN_ROOT}/runtime/resume-smoke.json' \\
      --output '${DUEL_CONTAINER_RUN_ROOT}/run-manifest.json'
  "

sha256sum \
  "${DUEL_RUN_ROOT}/run-manifest.json" \
  "${DUEL_RUN_ROOT}/runtime/preflight/preflight.json" \
  "${DUEL_RUN_ROOT}/runtime/precision.json" \
  "${DUEL_RUN_ROOT}/runtime/compile.json" \
  "${DUEL_RUN_ROOT}/runtime/actor-sweep.json" \
  "${DUEL_RUN_ROOT}/runtime/resume-smoke.json"

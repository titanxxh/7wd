#!/usr/bin/env bash
set -euo pipefail

DUEL_REPO_ROOT="$(git rev-parse --show-toplevel)"
DUEL_SOURCE_COMMIT="$(git -C "${DUEL_REPO_ROOT}" rev-parse HEAD)"
DUEL_IMAGE="${DUEL_DGX_IMAGE:-seven-wonders-duel-dgx:25.11-v1}"
DUEL_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${DUEL_IMAGE}")"
DUEL_BUILD_DIR="${DUEL_DGX_BUILD_DIR:-/tmp/seven-wonders-duel-dgx}"
DUEL_CAPTURE_ROOT="${DUEL_REPLAY_CAPTURE_ROOT:-${DUEL_REPO_ROOT}/training-games/bga}"
DUEL_EVIDENCE_ROOT="${DUEL_REPLAY_EVIDENCE_ROOT:-${DUEL_REPO_ROOT}/artifacts/ai-training/replay-migration-v1}"
DUEL_LEGACY_MANIFEST="${DUEL_REPLAY_LEGACY_MANIFEST:-${DUEL_REPO_ROOT}/artifacts/bga-canonical/corpus/manifest.json}"
DUEL_OUTPUT="${DUEL_REPLAY_AUDIT_OUTPUT:-${DUEL_REPO_ROOT}/artifacts/ai-training/replay-policy-audit-v1}"
DUEL_OUTPUT_PARENT="$(dirname "${DUEL_OUTPUT}")"
DUEL_OUTPUT_NAME="$(basename "${DUEL_OUTPUT}")"
DUEL_WORKERS="${DUEL_REPLAY_AUDIT_WORKERS:-8}"
DUEL_SOURCE_STAGE="$(mktemp -d /tmp/seven-wonders-duel-replay-audit.XXXXXX)"

cleanup() {
  rm -rf -- "${DUEL_SOURCE_STAGE}"
}
trap cleanup EXIT

if [ -e "${DUEL_OUTPUT}" ]; then
  echo "audit output already exists: ${DUEL_OUTPUT}" >&2
  exit 1
fi
mkdir -p "${DUEL_OUTPUT_PARENT}"

git -C "${DUEL_REPO_ROOT}" archive "${DUEL_SOURCE_COMMIT}" \
  | tar -x -C "${DUEL_SOURCE_STAGE}"
install -D -m 0644 /dev/null "${DUEL_SOURCE_STAGE}/tools/__init__.py"
install -D -m 0644 /dev/null "${DUEL_SOURCE_STAGE}/tools/ai/__init__.py"
install -D -m 0644 \
  "${DUEL_REPO_ROOT}/tools/ai/audit_migrated_replays.py" \
  "${DUEL_SOURCE_STAGE}/tools/ai/audit_migrated_replays.py"
install -D -m 0644 \
  "${DUEL_REPO_ROOT}/tools/ai/dgx-spark/runtime.lock.json" \
  "${DUEL_SOURCE_STAGE}/tools/ai/dgx-spark/runtime.lock.json"

docker run --rm \
  --user "$(id -u):$(id -g)" \
  --env HOME=/tmp/duel-home \
  --env PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  --mount "type=bind,src=${DUEL_SOURCE_STAGE},dst=/workspace/7wd,readonly" \
  --mount "type=bind,src=${DUEL_BUILD_DIR},dst=/workspace/build,readonly" \
  --mount "type=bind,src=${DUEL_CAPTURE_ROOT},dst=/data/captures,readonly" \
  --mount "type=bind,src=${DUEL_EVIDENCE_ROOT},dst=/data/evidence,readonly" \
  --mount "type=bind,src=${DUEL_LEGACY_MANIFEST},dst=/data/legacy-manifest.json,readonly" \
  --mount "type=bind,src=${DUEL_OUTPUT_PARENT},dst=/workspace/output" \
  --entrypoint python \
  "${DUEL_IMAGE}" \
    /workspace/7wd/tools/ai/audit_migrated_replays.py \
    --capture-root /data/captures \
    --evidence-manifest /data/evidence/private-freeze-manifest.json \
    --legacy-manifest /data/legacy-manifest.json \
    --summary /data/captures/alltime-elo-top100-1y/summary.json \
    --games /data/captures/alltime-elo-top100-1y/games.csv \
    --targets /data/captures/alltime-elo-top100-1y/capture-targets-elo-gt-1800.txt \
    --salt /data/captures/.corpus-hmac-salt \
    --runtime-lock /workspace/7wd/tools/ai/dgx-spark/runtime.lock.json \
    --source-commit "${DUEL_SOURCE_COMMIT}" \
    --image-id "${DUEL_IMAGE_ID}" \
    --output "/workspace/output/${DUEL_OUTPUT_NAME}" \
    --workers "${DUEL_WORKERS}" \
    "$@"

sha256sum \
  "${DUEL_OUTPUT}/manifest.json" \
  "${DUEL_OUTPUT}/aggregate-summary.json"

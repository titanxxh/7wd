#!/usr/bin/env bash
set -euo pipefail

DUEL_REPO_ROOT="$(git rev-parse --show-toplevel)"
DUEL_IMAGE="${DUEL_DGX_IMAGE:-seven-wonders-duel-dgx:25.11-v1}"
DUEL_CONTEXT="${DUEL_REPO_ROOT}/tools/ai/dgx-spark"
DUEL_LOCK="${DUEL_CONTEXT}/runtime.lock.json"
DUEL_CANDIDATE_IMAGE="${DUEL_IMAGE}-candidate"
DUEL_EXPECTED_IMAGE_ID="$(
  python3 -c \
    'import json, sys; print(json.load(open(sys.argv[1]))["derived_image"]["id"])' \
    "${DUEL_LOCK}"
)"

if [ "${DUEL_DGX_REBUILD:-0}" != "1" ] \
  && DUEL_CURRENT_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${DUEL_IMAGE}" 2>/dev/null)" \
  && [ "${DUEL_CURRENT_IMAGE_ID}" = "${DUEL_EXPECTED_IMAGE_ID}" ]; then
  docker image inspect \
    --format 'image={{index .RepoTags 0}} id={{.Id}} arch={{.Architecture}} size={{.Size}}' \
    "${DUEL_IMAGE}"
  exit 0
fi

docker build \
  --pull=false \
  --tag "${DUEL_CANDIDATE_IMAGE}" \
  "${DUEL_CONTEXT}"

DUEL_CANDIDATE_IMAGE_ID="$(
  docker image inspect --format '{{.Id}}' "${DUEL_CANDIDATE_IMAGE}"
)"
if [ "${DUEL_CANDIDATE_IMAGE_ID}" != "${DUEL_EXPECTED_IMAGE_ID}" ]; then
  echo "candidate image does not match runtime.lock.json" >&2
  echo "expected=${DUEL_EXPECTED_IMAGE_ID}" >&2
  echo "actual=${DUEL_CANDIDATE_IMAGE_ID}" >&2
  exit 1
fi

docker image tag "${DUEL_CANDIDATE_IMAGE}" "${DUEL_IMAGE}"
docker image inspect \
  --format 'image={{index .RepoTags 0}} id={{.Id}} arch={{.Architecture}} size={{.Size}}' \
  "${DUEL_IMAGE}"

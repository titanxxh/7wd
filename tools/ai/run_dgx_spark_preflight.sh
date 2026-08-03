#!/usr/bin/env bash
set -euo pipefail

DUEL_REPO_ROOT="$(git rev-parse --show-toplevel)"
DUEL_SOURCE_COMMIT="$(git -C "${DUEL_REPO_ROOT}" rev-parse HEAD)"
DUEL_IMAGE="${DUEL_DGX_IMAGE:-seven-wonders-duel-dgx:25.11-v1}"
DUEL_BUILD_DIR="${DUEL_DGX_BUILD_DIR:-/tmp/seven-wonders-duel-dgx}"
DUEL_OUTPUT_DIR="${DUEL_DGX_OUTPUT_DIR:-${DUEL_REPO_ROOT}/artifacts/dgx-spark/runtime-v1}"
DUEL_TEST_ARTIFACTS_DIR="${DUEL_OUTPUT_DIR}/test-artifacts"
DUEL_SOURCE_STAGE="$(mktemp -d /tmp/seven-wonders-duel-dgx-source.XXXXXX)"

cleanup() {
  rm -rf -- "${DUEL_SOURCE_STAGE}"
}
trap cleanup EXIT

mkdir -p "${DUEL_BUILD_DIR}" "${DUEL_OUTPUT_DIR}" "${DUEL_TEST_ARTIFACTS_DIR}"
chmod 700 "${DUEL_OUTPUT_DIR}"

git -C "${DUEL_REPO_ROOT}" archive "${DUEL_SOURCE_COMMIT}" \
  | tar -x -C "${DUEL_SOURCE_STAGE}"
mkdir -p "${DUEL_SOURCE_STAGE}/artifacts"
install -D -m 0644 \
  "${DUEL_REPO_ROOT}/tools/ai/dgx_spark_preflight.py" \
  "${DUEL_SOURCE_STAGE}/tools/ai/dgx_spark_preflight.py"
install -D -m 0644 \
  "${DUEL_REPO_ROOT}/tools/ai/dgx-spark/Dockerfile" \
  "${DUEL_SOURCE_STAGE}/tools/ai/dgx-spark/Dockerfile"
install -D -m 0644 \
  "${DUEL_REPO_ROOT}/tools/ai/dgx-spark/requirements.lock" \
  "${DUEL_SOURCE_STAGE}/tools/ai/dgx-spark/requirements.lock"
install -D -m 0644 \
  "${DUEL_REPO_ROOT}/tools/ai/dgx-spark/runtime.lock.json" \
  "${DUEL_SOURCE_STAGE}/tools/ai/dgx-spark/runtime.lock.json"

DUEL_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${DUEL_IMAGE}")"

docker run --rm \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" \
  --env HOME=/tmp/duel-home \
  --env "DUEL_SOURCE_COMMIT=${DUEL_SOURCE_COMMIT}" \
  --env "DUEL_IMAGE=${DUEL_IMAGE}" \
  --env "DUEL_IMAGE_ID=${DUEL_IMAGE_ID}" \
  --mount "type=bind,src=${DUEL_SOURCE_STAGE},dst=/workspace/7wd,readonly" \
  --mount "type=bind,src=${DUEL_TEST_ARTIFACTS_DIR},dst=/workspace/7wd/artifacts" \
  --mount "type=bind,src=${DUEL_BUILD_DIR},dst=/workspace/build" \
  --mount "type=bind,src=${DUEL_OUTPUT_DIR},dst=/workspace/output" \
  --entrypoint bash \
  "${DUEL_IMAGE}" \
  -lc '
    set -euo pipefail
    mkdir -p "${HOME}"
    export CC=clang-17
    export CXX=clang++-17
    export BUILD_TYPE=Release
    cmake \
      -S /workspace/7wd \
      -B /workspace/build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/usr/bin/clang-17 \
      -DCMAKE_CXX_COMPILER=/usr/bin/clang++-17 \
      -DSEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER=ON \
      -DPython3_EXECUTABLE="$(command -v python)"
    cmake --build /workspace/build --parallel 2
    ctest \
      --test-dir /workspace/build \
      -E '^duel_mccfr_subgame_test$' \
      --output-on-failure \
      | tee /workspace/output/ctest.log
    PYTHONPATH=/workspace/build/open_spiel-build/python \
      python /workspace/7wd/cpp/tests/python/test_registration.py
    PYTHONPATH=/workspace/build/open_spiel-build/python \
      python /workspace/7wd/tools/ai/dgx_spark_preflight.py \
        --source-dir /workspace/7wd \
        --build-dir /workspace/build \
        --ctest-log /workspace/output/ctest.log \
        --source-commit "${DUEL_SOURCE_COMMIT}" \
        --image-tag "${DUEL_IMAGE}" \
        --image-id "${DUEL_IMAGE_ID}" \
        --output /workspace/output/preflight.json
  '

sha256sum "${DUEL_OUTPUT_DIR}/preflight.json"

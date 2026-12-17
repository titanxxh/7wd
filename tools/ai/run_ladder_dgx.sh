#!/usr/bin/env bash
# Run the working tree (including uncommitted changes) in the DGX runtime.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
image=seven-wonders-duel-dgx:25.11-v1
build=${DUEL_DGX_BUILD_DIR:-/tmp/seven-wonders-duel-dgx}
output=${DUEL_DGX_OUTPUT_DIR:-"$PWD/artifacts/restart-s0"}
mkdir -p "$build" "$output/test-artifacts" "$PWD/artifacts/restart-s1" "$PWD/artifacts/restart-s2"
mounts=()
cpu_limits=()
if [[ -n ${DUEL_DGX_CPUSET:-} ]]; then
  cpu_limits+=(--cpuset-cpus "$DUEL_DGX_CPUSET")
fi
if [[ -d artifacts/bga-canonical/live-corpus-v2 ]]; then
  mounts+=(-v "$PWD/artifacts/bga-canonical/live-corpus-v2:/corpus:ro")
fi
# Some rule tests need the local Node runtime, which is absent from the image.
if command -v node >/dev/null; then
  mounts+=(-v "$(node -p 'process.execPath'):/usr/local/bin/node:ro")
fi
if [[ ${1:-} == --mode ]]; then
  # DUEL_AI_RUNNER is an executable path. Keep the worker's JSONL stdin open.
  mounts+=(-i --init)
  set -- /workspace/build/duel_evaluation_runner "$@"
elif [[ ${1:-} == build ]]; then
  set -- bash -ec '
    cmake -S . -B /workspace/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/usr/bin/clang-17 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-17 \
      -DSEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER=ON -DPython3_EXECUTABLE="$(command -v python)"
    cmake --build /workspace/build --target pyspiel --parallel 2
    python cpp/tests/python/test_registration.py
    cmake --build /workspace/build --parallel 10
  '
fi
exec docker run --rm "${cpu_limits[@]}" --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" -w /workspace/7wd --entrypoint /usr/bin/env \
  -e HOME=/tmp -e DUEL_LADDER_OUTPUT=/out -e BUILD_TYPE=Release -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -e DUEL_AI_RUNNER=/workspace/build/duel_evaluation_runner \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -v "$PWD:/workspace/7wd:ro" -v "$build:/workspace/build" -v "$output:/out" \
  -v "$PWD/artifacts/restart-s1:/s1" \
  -v "$PWD/artifacts/restart-s2:/s2" \
  -v "$output/test-artifacts:/workspace/7wd/artifacts" "${mounts[@]}" "$image" "$@"

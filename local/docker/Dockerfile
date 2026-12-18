# syntax=docker/dockerfile:1.7
# Local human-vs-AI table: web UI, PHP rules and the C++ AI service.
# Build from the repository root through compose.yaml. The context is limited
# by Dockerfile.dockerignore; no artifacts, weights or BGA captures are copied.
ARG BASE_IMAGE=seven-wonders-duel-dgx:25.11-v1
ARG NODE_IMAGE=node:24-bookworm-slim

FROM ${NODE_IMAGE} AS node

FROM ${BASE_IMAGE} AS runner-build
ARG BUILD_PARALLEL=4
WORKDIR /src
COPY CMakeLists.txt ./
COPY cpp ./cpp
COPY tools/ai/action_schema.json tools/ai/wonder_contracts.json ./tools/ai/
COPY local/docker/sync_tree.py /opt/7wd/sync_tree.py
# The build cache is shared by every checkout, so the sources are mirrored
# into it by content before Ninja looks at file times (see sync_tree.py), and
# it is locked so two builds never use it at the same time.
RUN --mount=type=cache,id=swd-local-play-deps,target=/cache/deps,sharing=locked \
    --mount=type=cache,id=swd-local-play-runner-v2,target=/cache/work,sharing=locked \
    python /opt/7wd/sync_tree.py /src /cache/work/src \
    && cmake -S /cache/work/src -B /cache/work/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/usr/bin/clang-17 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-17 \
      -DFETCHCONTENT_BASE_DIR=/cache/deps \
      -DSEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER=ON \
      -DPython3_EXECUTABLE="$(command -v python)" \
    && cmake --build /cache/work/build --target duel_evaluation_runner --parallel "${BUILD_PARALLEL}" \
    && install -D -m 0755 /cache/work/build/duel_evaluation_runner /opt/7wd/bin/duel_evaluation_runner

FROM ${BASE_IMAGE}
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=runner-build /opt/7wd/bin/duel_evaluation_runner /opt/7wd/bin/duel_evaluation_runner
WORKDIR /app
COPY . /app
ENV HOST=0.0.0.0 \
    PORT=5101 \
    DUEL_AI_RUNNER=/opt/7wd/bin/duel_evaluation_runner \
    LOCAL_PLAY_DATA=/data \
    S2_602_ACTOR=/models/s2-602/actor-00602.ts \
    S2_704_ACTOR=/models/s2-704/actor-00704.ts \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
RUN node --version && php --version | head -1 \
    && /opt/7wd/bin/duel_evaluation_runner --mode serve --policy greedy:v1 </dev/null | grep -q '"type":"ready"'
EXPOSE 5101
USER 1000:1000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
  CMD node -e "fetch('http://127.0.0.1:5101/local/').then(r=>process.exit(r.ok?0:1),()=>process.exit(1))"
ENTRYPOINT ["/usr/bin/env"]
CMD ["node", "local/dev-server.mjs"]

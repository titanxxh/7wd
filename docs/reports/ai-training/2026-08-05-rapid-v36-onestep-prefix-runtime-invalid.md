# Rapid v36 四决策 OneStep 前缀：runtime INVALID

## 结论

Rapid v36 在 source commit
`9b77a4d543141595924b8580b90cf263a1f96bab` 上进入正式 Development，但在任何
terminal teacher 或效果 payload 返回 Python 前因 runtime 与 UMA memory gate 判为
**INVALID**。它不是 Development NO-GO，也不关闭 OneStep 真实状态前缀的监督假设。

第一 root 完成 `48` trajectories，用时 `5.245457228 s`，通过 `<60 s` 首反馈门。
随后 repetition 1 remaining runner 以约 `1916%–1925%` CPU 持续运行：总容器 elapsed
`1,872 s` 时，该 runner elapsed 为约 `1,794 s`，仍未返回 511-root payload。CPU
前缀结束后尝试加载 v6 CUDA TorchScript 又报 `cudaErrorMemoryAllocation`；当时 runner
RSS 约 `1.9 GiB`，其设计仍同时保留全部未终局 C++ state，违反了本机制需要的有界
streaming 实现假设。

由于两次完整 replay 的冻结总门为 `<1800 s`，即使 CUDA load 成功也已不可能在时限
内完成第二次 repetition。正式容器因此在 deadline 后停止，没有放宽门槛或续跑。

## 正式命令与身份

```text
docker run --rm --network none --gpus all --ipc=host \
  --user 1000:1000 \
  -e HOME=/tmp/duel-home \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build:ro \
  -w /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_onestep_terminal_reanalysis.py \
  --output artifacts/ai-training/rapid-v36-onestep-terminal-reanalysis/development-v1 \
  --build-root /workspace/build
```

- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- OneStep policy hash：`770259415840d80e`；
- v6 bundle/model SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- worker threads：`20`，CPU affinity `0-19`；
- source/build/image preflight：clean、Clang 17 runner 无待构建、image exact；
- 首根 progress：`5.245457228 s`；
- 正式 payload：未返回；正式 report：未生成。

## 隔离与清理

runner 未返回，故 Python 未执行 source pair outcome 读取，也未构造 terminal Q、fit
scale、评价 gain、bootstrap 或 gate。没有读取或生成：

- BGA/recovery heldout；
- fresh strength roots 或旧 strength payload；
- Selection `[60000,60511]`；
- Validation `[60512,61535]`；
- Test `[40000,48191]`。

异常退出后
`artifacts/ai-training/rapid-v36-onestep-terminal-reanalysis/development-v1`
及其 `.building-*` 都不存在，源码工作树保持 clean。vLLM PID `394939` 继续监听
`127.0.0.1:8000`，ComfyUI PID `263535` 继续监听 `127.0.0.1:8189`。

## 后续边界

v36 只关闭当前“四个 OneStep decision、全 512 roots、两次完整重放、全部中间 state
同驻留后再进入 GPU”的实现合同。后续若继续该机制，只能基于本次 outcome-free
runtime 证据预注册新的 ticket：必须分块 streaming、对子集选择保持 outcome-free、在
正式运行前设置 runner subprocess 硬 timeout，并在任何 teacher outcome 可见前冻结更
小的前缀与 calibration root 数。不得读取本次未返回的 terminal、按 actor/generation/
age 过滤，或用放宽 deadline/OOM 资源抢占来挽救 v36。

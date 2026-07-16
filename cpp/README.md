# C++ OpenSpiel 构建

依赖由 `cpp/cmake/OpenSpiel.cmake` 固定到 OpenSpiel
`6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` 及其所需的 Abseil、JSON、
pybind11、pybind11_json、pybind11_abseil 和 DDS 提交；下载包同时校验
SHA-256。

Clang 17 Release 构建与注册测试：

```bash
BUILD_TYPE=Release CC=clang-17 CXX=clang++-17 \
  cmake -S . -B /tmp/seven-wonders-duel-clang
cmake --build /tmp/seven-wonders-duel-clang --target pyspiel --parallel
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 -m unittest cpp/tests/python/test_registration.py
```

完整轨迹与性能验收：

```bash
ctest --test-dir /tmp/seven-wonders-duel-clang \
  -R '^duel_trajectory_test$' --output-on-failure
/tmp/seven-wonders-duel-clang/duel_benchmark --smoke
/tmp/seven-wonders-duel-clang/duel_benchmark
```

完整 benchmark 执行五轮，每轮分别测量 30 秒单线程和 30 秒 32 worker。
验收数据见[阶段 1 报告](../docs/reports/ai-training/2026-07-15-stage1-validation.md)。
阶段 2 的 PHP/C++ 差分和阶段 3 的信息集/MCCFR 门禁均已通过；训练仍须遵守阶段 4A/4B 规格及其 checkpoint schema。

`FETCHCONTENT_BASE_DIR` 可复用下载缓存。完全离线时，可给 CMake 传入
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL`、`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_ABSEIL`、
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_JSON`、`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11`、
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11_JSON`、
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11_ABSEIL` 和
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_DDS`，分别指向已解压的固定源码目录。

## 静态材料与动作表

OpenSpiel 的玩家动作空间固定为 4,512：

- ID `0..4505` 是从 41 个 PHP controller action family 生成的动作，使用 `generated::kActionSha256`；
- ID `4506..4511` 是 `Coin/Clay/Wood/Stone/Glass/Papyrus` 六个内部支付选择；
- 序列化和训练 checkpoint 使用覆盖完整 4,512 动作的 `kGameActionRegistrySha256`，训练 manifest 另存 generated hash 以检测 PHP schema 漂移。

内部支付动作只在 Decree 5–8 的最低总价方案会因对手的 Economy 产生不同贸易金币时合法。它们是公开玩家动作，并进入 history、observation 和 information state。

修改 PHP material、controller 或 `tools/ai/action_schema.json` 后重新生成：

```bash
python3 tools/ai/generate.py
python3 tools/ai/generate.py --check
python3 -m unittest tools/ai/tests/test_generation.py
cmake --build /tmp/seven-wonders-duel-clang --target seven_wonders_duel_generated_test
ctest --test-dir /tmp/seven-wonders-duel-clang -R seven_wonders_duel_generated_test --output-on-failure
```

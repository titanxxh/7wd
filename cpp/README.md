# C++ OpenSpiel 构建

依赖由 `cpp/cmake/OpenSpiel.cmake` 固定到 OpenSpiel
`6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` 及其所需的 Abseil、JSON、
pybind11、pybind11_json、pybind11_abseil 和 DDS 提交；下载包同时校验
SHA-256。

Clang 17 Release 构建与注册测试：

```bash
BUILD_TYPE=Release CC=clang CXX=clang++ cmake -S . -B /tmp/seven-wonders-duel-clang
cmake --build /tmp/seven-wonders-duel-clang --target pyspiel --parallel
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 -m unittest cpp/tests/python/test_registration.py
```

GCC 12 Release 构建与注册测试：

```bash
BUILD_TYPE=Release CC=gcc-12 CXX=g++-12 cmake -S . -B /tmp/seven-wonders-duel-gcc
cmake --build /tmp/seven-wonders-duel-gcc --target pyspiel --parallel
PYTHONPATH=/tmp/seven-wonders-duel-gcc/open_spiel-build/python \
  python3 -m unittest cpp/tests/python/test_registration.py
```

`FETCHCONTENT_BASE_DIR` 可复用下载缓存。完全离线时，可给 CMake 传入
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL`、`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_ABSEIL`、
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_JSON`、`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11`、
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11_JSON`、
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11_ABSEIL` 和
`FETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_DDS`，分别指向已解压的固定源码目录。

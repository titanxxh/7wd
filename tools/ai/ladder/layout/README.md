# 实验 C 复核与复现

[规格](../../../../docs/specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md#实验-c-布局研究)
和[运行记录](../../../../docs/reports/ai-training/restart-log.md#实验-c-布局研究)给出入样条件、随机流和解释范围。
这里只用冻结的 602 在新的训练域开局，不需要评测回放或标签。所有命令从仓库根目录执行。

## 复核已有结果

先核对原始证据，再从逐局轨迹重算。同一份实验目录不接受冲突的记录、开局或汇总。
`inputs.sha256` 记录执行前的规格和运行日志，完工后这两份文档已更新。
原方案保存在 `approved-plan.md`，由锁定清单覆盖。

```bash
set -euo pipefail
dgx=tools/ai/run_ladder_dgx.sh
lc=artifacts/restart-s2/experiments/layout-602
export DUEL_DGX_BUILD_DIR=/tmp/seven-wonders-duel-dgx
sha256sum --quiet -c "$lc/evidence.sha256"
sha256sum --quiet -c "$lc/method.sha256"
sha256sum --quiet -c "$lc/report-method.sha256"
grep -v '  docs/' "$lc/inputs.sha256" | sha256sum --quiet -c -
"$dgx" python -B -u -m tools.ai.ladder.layout report
```

`report` 要求两题的重放证明齐全，校验两题清单和每份轨迹，按开局重算配对区间。
它不会重新选样或运行策略。`summary.json` 中的 `total`、`breakdown` 和 `strata`
分别给出总体、单维分组和八个交叉分层。`transitions` 以原策略终局为行，指定选牌终局为列。
`*-paired-deltas.json` 保存每个开局的八个配对差。

## 在独立副本完整复现

使用 DGX 的已构建 Clang 17、pyspiel 和 GB10 环境，副本须有相同的
`artifacts/restart-s2/paused-602/latest.pt`。每次复现使用全新的输出目录。
以下命令会运行完整的 8,192 次离线续局并逐局重放。原实验的时间戳、方法清单和文档摘要
属于那次运行，复现时应比较开局、逐局记录和汇总。无需改动训练入口。

```bash
set -euo pipefail
export DUEL_DGX_BUILD_DIR=/tmp/seven-wonders-duel-dgx
export DUEL_DGX_CPUSET=0-3,5-13,15-19
dgx=tools/ai/run_ladder_dgx.sh
lpkg=tools/ai/ladder/layout
lc=artifacts/restart-s2/experiments/layout-602
lv=/s2/experiments/layout-602
spec=docs/specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md
test ! -e "$lc"
mkdir -p "$lc/checks"
cp "$spec" "$lc/approved-plan.md"
sha256sum "$lc/approved-plan.md" "$spec" docs/reports/ai-training/restart-log.md \
  tools/ai/ladder/{model,perspective,opponents,terminal_heads}.py \
  cpp/evaluation/protocol.h cpp/game/{seven_wonders_duel,duel_rules}.cc \
  cpp/generated/{schema_manifest.json,material_data.cc,action_registry.cc} \
  artifacts/restart-s2/paused-602/latest.pt > "$lc/inputs.sha256"

"$dgx" bash -ec 'clang++-17 -std=c++20 -O2 -shared -fPIC -fvisibility=hidden \
  -I. -I/workspace/build/_deps/open_spiel_json-src/single_include \
  -I/workspace/build/_deps/open_spiel_pybind11-src/include $(python3-config --includes) \
  tools/ai/ladder/layout/protocol.cc -o "$1/_layout_protocol.so"' -- "$lv"
"$dgx" python -B tools/ai/generate.py --check
"$dgx" python -B -m unittest -v tools.ai.tests.test_ladder_layout \
  tools.ai.tests.test_ladder_layout_report tools.ai.tests.test_generation

run_layout_stage() {
  "$dgx" python -B -u -m tools.ai.ladder.layout "$@"
}
run_layout_stage preflight
sha256sum "$lpkg"/*.py "$lpkg/protocol.cc" tools/ai/tests/test_ladder_layout*.py \
  "$lc"/{approved-plan.md,_layout_protocol.so,preflight.json,inputs.sha256} > "$lc/method.sha256"
run_layout_stage screen
run_layout_stage lock
sha256sum "$lc"/{locked.json,method.sha256} > "$lc/checks/before-play.sha256"
for topic in politics science; do
  sha256sum --quiet -c "$lc/checks/before-play.sha256"
  sha256sum --quiet -c "$lc/method.sha256"
  run_layout_stage play "$topic"
  run_layout_stage verify "$topic"
done
sha256sum --quiet -c "$lc/inputs.sha256"
sha256sum --quiet -c "$lc/method.sha256"
run_layout_stage report
```

`screen` 按种子顺序截取每层最早的 32 个合格节点。`lock` 从头复查所有前缀，
再逐个改变第三时代发牌中的一个隐藏选择。只有两题同时达标才写入 `locked.json`。
`play` 调用 C++ 随机协议，`verify` 用 Python 复算随机键并在新引擎实例重放。
后续的 `report` 以同一开局为单位重采样，分母包括首手一致的配对。

# 阶段 4C-R：ISMCTS Memo Key 性能恢复

状态：已执行，未通过完整 4C-P（2026-07-22）

## 背景

首次 4C-P 已按规定完成四档各五个 fresh process。L0–L3 的 median P95
分别为 `340.684851`、`791.955745`、`2242.721246` 和 `10539.224653 ms`；
L3 峰值 RSS 为 `5290360832` bytes。因此没有档位满足 `median P95 <= 80 ms`、
每轮 `P95 <= 100 ms`、RSS `< 4 GiB`，选择器正确以
`no eligible ISMCTS profile` 停止。未运行 Tune，也未读取 Holdout、Validation
或 Test roots。

`perf` 对 L0 的完整 125 状态调用采样表明，`DecideIsmcts()` 约 `69.5%` 的累计
时间位于根战术证明。当前 `ProofMemoKey()` 在每次 frontier 查询时为每个 belief
world 调用完整 `DuelState::Serialize()`，生成并销毁 JSON；最慢样本的各根动作
通常都耗尽 `256` transition 预算。该序列化仅服务单次决策内的 memo 身份，不是
规则、观测或发布协议输出。

## 目标与非目标

目标是在不改变任何策略语义的前提下消除 memo key 的完整状态 JSON 成本，并以
fresh 证据重新执行 4C-P。

本阶段不得：

- 修改 L0–L3 的 simulations、choice depth 或 proof transition 数值；
- 修改性能、战术、Tune 或 Holdout 门限；
- 修改 policy canonical bytes、contract SHA256 或 policy ID；
- 增加运行时 profile/config 开关；
- 在重新产生 `selection.json` 前运行 Tune、读取 Holdout/Validation/Test；
- 顺带优化 UCT、belief、规则序列化或启用并行搜索。

## 决策

只替换 `ProofMemoKey()` 的状态身份表示。

每次 `ProveRootAction()` 都创建独立 `ProofContext`。进入该 context 时，每个初始
belief world 获得 context 内唯一的根序号，并记录其 `FullHistory()` 长度。派生
状态的精确身份由以下字段组成：

1. 根 world 序号；
2. `opponent_control_started`；
3. 根历史之后的完整 `PlayerAction` 后缀，包括每项的 player 与 action。

frontier key 仍包含 `prove_win` 和 root player，并继续在编码前排序 world 记录，
因此不依赖 frontier 顺序。整数使用固定宽度二进制编码，向量和记录显式编码元素
数量；不使用概率哈希，不存在 hash collision。原 `Serialize()` 已包含完整历史；
对同一固定根状态，游戏转移由完整动作序列确定，所以新 key 与原完整序列化 key
区分相同的派生状态。memo 命中行为、transition 计数和证明结果必须保持一致。

若历史长度缩短、根序号超出初始 root table 或派生状态不满足上述身份条件，决策
立即失败，不得回退到 JSON key 或无 memo 搜索。同一根 world 经 chance 分叉后
可产生多个共享根序号、但动作后缀不同的派生状态。

## TDD 与验收

公共反馈 seam 保持为：

```bash
taskset -c 0-23 /tmp/seven-wonders-duel-clang/duel_benchmark \
  --ismcts-profile l0 |
  jq -e '.p95_ms <= 100'
```

该命令当前稳定为 RED。实现前保留既有 4C-0B canonical 摘要和 L0 checksum
`fb025151546165c0`；canonical JSON 对象 SHA256 为
`ee97c614cbe126d6f6293040496d1431cd688e8279586e3757cbade29def419d`，文件字节
SHA256 为 `aa66a1f85aabbf4b090c1731872312025b237baeb2c3cb51d6d133d9dad6f579`。
实现后必须满足：

- Clang 17 构建及全部 `duel_bot_test` 通过；
- L0 `StepVerbose()` checksum、合法性和有限性与恢复前完全相同；
- 对原 observation corpus 连续运行两次 4C-0B，二者及恢复前摘要字节一致；
- 无残留诊断日志或临时接口；
- 在机器空闲时废弃首次性能数字，重新运行四档各五个 fresh process；
- 仍由既有选择器执行 median P95 `<= 80 ms`、任一轮 P95 `<= 100 ms`、
  peak RSS `< 4 GiB` 的原门限，不手工挑选 profile。

若仅此修改仍不能产生合格档位，4C-R 与阶段 4C 再次停止；不得在本 PRD 下叠加
第二项性能优化。

## 执行结果

`5ce29aa` 仅替换 proof memo identity。单轮 L0 P95 从 RED 的
`341.547808 ms` 降至 `94.591447 ms`，checksum、合法性及有限性不变；两次完整
4C-0B 与恢复前文件字节一致。Clang 17 全量构建及 30 个启用 C++ 测试通过。

机器空闲后重新运行四档各五个 fresh process，得到：

| Profile | Median P95 | Max P95 | Peak RSS | 不合格原因 |
| --- | ---: | ---: | ---: | --- |
| L0 | `94.300416 ms` | `97.000037 ms` | `35389440` | median P95 |
| L1 | `339.003654 ms` | `342.055362 ms` | `90562560` | median/max P95 |
| L2 | `1675.459106 ms` | `1699.393924 ms` | `1573380096` | median/max P95 |
| L3 | `7586.674744 ms` | `7800.987569 ms` | `5215436800` | median/max P95、RSS |

selection input canonical SHA256 为
`5fbd0e4fc5a7dc729575fd48d99b90becee4c175873ff318c21780eaf4d15440`。
既有 selector 以 `no eligible ISMCTS profile` 退出且没有生成 `selection.json`。
因此未运行 Tune，也未读取 Holdout、Validation 或 Test roots；阶段按本 PRD 停止。

## 交付边界

本 PRD 转换为一个串行本地 issue，代码范围仅为 `cpp/bots/duel_bots.cc` 和已有
相关测试。该 issue 独立提交。通过后恢复原 Issue 08；首次 4C-P 文件仅保留为
诊断证据，不得进入新的 selection input。

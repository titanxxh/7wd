# 阶段 4C-R14：500ms 性能门槛下继续验收

状态：Holdout 未通过，已停止（2026-07-23）

## Problem Statement

R11 的 `ismcts:v9` 只有 L1 同时通过 Development 强度门槛：total/seat 0/seat 1
为 `0.57421875/0.578125/0.5703125`。其五轮 P95 为 `80.335758`、
`85.110803`、`83.601049`、`87.962143`、`86.716562 ms`，原 median `80 ms`
门槛导致停止。用户现明确接受 `500 ms` 以内的单动作性能，不再要求 `80 ms`。

R12 的持久执行器和 R13 的紧凑 world identity 都只为旧门槛服务；前者试验已删除，
后者未实现。V9 策略、R11 Development 结果、policy bytes/hash/ID 和固定随机流均
保持不变。

## Fixed Acceptance Contract

- 五个 fresh 125-state 单进程轮次的 median P95 必须 `<=500 ms`；
- 每一轮 P95 都必须 `<=500 ms`；
- peak RSS 仍必须 `<4 GiB`，checksum 五轮一致，illegal/non-finite 均为零；
- selector 的 `median_p95_ms` 与 `max_p95_ms` 使用同一 `500.0` 上限，恰好
  `500.0` 合格，`500.0` 以上不合格；
- `0.01` Tune 等价带内仍以较低 median P95、再以较低 policy ID 决胜；
- 强度、信息集、规则、差分、确定性和 Test 隔离门槛全部不变。

唯一候选仍是 `ismcts:v9` L1，policy contract SHA256 为
`56d1a42734c6438d64a418fc74905d4cfb5c0cec7f451b34214a3c31207a9182`，policy ID
为 `0x56D1A42734C6438D`。不得借门槛变化修改搜索参数或重新选择 V9 的其他档位。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 复用 R11 的固定 go/no-go 证据 |
| Sealed V1-R13 | `[20064,21407]` | 永久拒绝，不得改作 R14 数据 |
| Tune V9 R14 | `[21408,21471]` | 全部门禁通过后仅 L1 一次 |
| Holdout V9 R14 | `[21472,21535]` | selector 机械选中 L1 后一次 |
| Validation | `[30000,30255]` | final V9 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V9 R14、Holdout V9 R14。Holdout 通过后
才能注册唯一 final `ismcts:v9`，且 final token 只接受 Validation。

## TDD and Acceptance

1. RED：selector 在 median P95 `500.01` 或任一 P95 `500.01` 时拒绝，在
   `500.0` 时接受；root protocol 拒绝所有旧 calibration 域。
2. GREEN：selection、protocol、runner contract 和 18 项 Python evaluation
   聚焦测试全绿，V9 policy canonical bytes/hash/ID 不变。
3. 空闲机器上为 L1 运行五个 fresh benchmark process，按本规格机械判定性能。
4. 串行运行两次完整 4C-0B，要求 canonical JSON 逐字节一致、512 局、全部
   W01-W16、10 个 cross-wonder contract、五类终局、全扩展流程且零反例。
5. 使用 Clang 17 Release 重建并运行全部 enabled CTest；上游 OpenSpiel disabled
   tests 不作为缺失依赖或失败。
6. 仅 L1 在 Tune V9 R14 运行一次，selector 机械选中后在 Holdout V9 R14 运行
   一次；Holdout 要求 total `>=0.55` 且两个 seat 均 `>0.50`，失败不回退。
7. Holdout 通过后冻结 final V9，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
8. 最后对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座
   Validation 并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、
   双座 `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路；性能证据只在其他重 CPU
任务空闲时采集。所有随机场景使用固定 seed，base + Pantheon + Agora 始终启用。

## Execution Evidence

`176b014` 按 RED→GREEN 将 selector 的 median/max P95 上限统一为 `500.0 ms`，
并将 Tune/Holdout 根域固定为 `[21408,21471]`/`[21472,21535]`。Python
evaluation 18/18、C++ protocol/runner contract 2/2 通过；边界测试证明 `500.0`
合格、`500.01` 拒绝，且 R11-R13 旧根域全部拒绝。

空闲机器上五个 fresh L1 轮次的 P95 为 `101.699232`、`82.422253`、
`87.104548`、`83.434175`、`86.952584 ms`；median 为 `86.952584 ms`，max
为 `101.699232 ms`，peak RSS 为 `70,938,624 B`。五轮 checksum 均为
`0a420b81fa26401f`，illegal/non-finite 均为零，policy SHA/ID 保持
`56d1a42734c6438d64a418fc74905d4cfb5c0cec7f451b34214a3c31207a9182`/
`0x56D1A42734C6438D`。

两次完整 4C-0B 用时 `13:11.98` 和 `13:06.43`，canonical JSON 逐字节一致，
SHA256 均为
`68e056bda1a4d3a4377129ea70f463411a34307a2cc134d98dc1c3e2384354ef`。每份覆盖
512 局、59,036 个决策根、944,583 个反事实对、两个 viewer/seat、41 类动作、
W01-W16、10 个 cross-wonder contract 和全部扩展流程，双层 counterexample
均为空。

Clang 17 Release 全量构建成功；31/31 个 enabled CTest 通过，总计
`2785.20 s`，其中 `duel_mccfr_subgame_test` 为 `2392.31 s`，283 个上游
OpenSpiel 测试按配置保持 Disabled。runner SHA256 为
`02909625edc3d7cac62342c6af06e6b44dab9f35e6d9ea1179d6d462a463d8b2`，配置后的
`pyspiel` 导入成功。至此未读取 Tune、Holdout、Validation 或 Test roots。

L1 随后在 Tune `[21408,21471]` 唯一运行一次，完成 64 对、128 局，W/D/L
为 `73/0/55`，total/seat 0/seat 1 为
`0.5703125/0.59375/0.546875`，民事/军事/科学/政治/平局终局为
`65/17/35/11/0`。canonical result SHA256 为
`f432c36aa3703ad2cf6a20214d0761e5ce683538e0cd815faeb8df6e7558921e`，报告文件
SHA256 为 `3a5571ec70645ddcf77914cfa1cc474751515641c612465d9487bfe34f7aabdc`，
用时 `6:39.16`。

selector 输入只为 Development 合格的 L1 提供五轮 benchmark 和 Tune 报告；
L0/L2/L3 明确为 Development 不合格且没有 calibration 数据。机械选择结果为
L1，selection input canonical SHA256 为
`2d51fab3c4a0be3933df4b82d22f033f6e8e412d363528dfe8b6a646831c97a0`，closure
canonical SHA256 为
`cf7a6b82a23407d28b3dbff17afa5bd4f786feee84192ed2a379082c9eb3bdc6`，Tune
runner contract SHA256 为
`ca392d662e1e27d3560fe49b7aea1de2b43220ffb2161411e8e9eee27bddb9df`，selection
文件 SHA256 为 `938fe6f2eab3ac2c04c24877e1e949b58fca0d44d88e25e3e41bc25406526c67`。
至此未读取 Holdout、Validation 或 Test roots。

机械选中的 L1 随后在 Holdout `[21472,21535]` 唯一运行一次，完成 64 对、
128 局，W/D/L 为 `61/0/67`，total/seat 0/seat 1 为
`0.4765625/0.578125/0.375`，民事/军事/科学/政治/平局终局为
`68/9/35/16/0`。canonical result SHA256 为
`a53c34c33524571bc0521969df92098d89c17ffa4961090cb95120489961204c`，报告文件
SHA256 为 `db00ec7ccdcf5c9c279a9217f6ddca699bf7955517b736401aa58ceee3843312`，
用时 `6:41.02`，runner SHA256 与 Tune 一致。

该结果不满足 total `>=0.55` 且两个 seat 均 `>0.50` 的冻结门槛，R14 因此停止。
没有回退到其他 profile、没有注册 final token，也没有读取 Validation 或 Test
roots；后续恢复必须预注册新策略版本和新 calibration 根域。

## Recovery Boundaries

- 五轮性能、两次 4C-0B 和全量 CTest 通过前不读取 Tune；selector 前不读取
  Holdout；Holdout 与完整门禁通过前不读取 Validation。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册新恢复；不得复用
  旧 calibration roots、改变策略或从 Validation 调参。
- Test roots 始终禁止读取，Validation 结果不得改变策略。

## Completion Evidence

最终报告必须记录需求变更、实现/证据 commit、Clang/runner hash、policy
bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、五类终局、
五轮 latency/RSS、4C-0B hash/count、差分/local/stress、失败与静态限制，并提供
完整 requirement-to-evidence checklist。原始报告只保留在 ignored `artifacts/`。

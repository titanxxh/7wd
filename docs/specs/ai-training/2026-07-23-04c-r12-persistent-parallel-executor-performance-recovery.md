# 阶段 4C-R12：持久并行执行器性能恢复

状态：已停止，初筛性能门禁未通过（2026-07-23）

## Problem Statement

R11 的 `ismcts:v9` 仅有 L1 通过 Development：total/seat 0/seat 1 为
`0.57421875/0.578125/0.5703125`。L1 五轮 125-state P95 为 `80.335758`、
`85.110803`、`83.601049`、`87.962143`、`86.716562 ms`，median
`85.110803 ms` 超过 `80 ms` 门槛；checksum 均为 `0a420b81fa26401f`，其余性能
合同通过。因此 R11 未读取 Tune、Holdout、Validation 或 Test。

公开 L1 诊断显示，125 次决策执行 `10681` 次 `clone3` 和 `39891` 次 `futex`；
两类系统调用累计 `4.200207 s`。当前每个 root-guidance 批次及每个 Greedy head
都重新创建、回收线程，这是策略无关的主要剩余固定成本。

## Fixed Execution Contract

保持 `ismcts:v9` 的规则、搜索和 policy canonical bytes 完全不变。只将既有
`RunParallelTasks` 改为进程内惰性创建的持久执行器：

1. 固定最多 22 个后台 worker；root proof caller、guidance coordinator 与 worker
   同时活跃时总计最多 24 个执行线程；
2. 每个批次由 caller 执行索引 0，其余索引进入有界 FIFO，worker 只读取该批次；
3. 批次互斥且必须完全 drain 后返回，不允许 nested parallel batch；既有 worker
   上下文继续显式关闭嵌套并行；
4. 结果继续按索引写入和聚合，Action ID tie-break 不变；异常按最低任务索引在
   drain 后重抛；
5. 执行器不保存游戏、belief、搜索树、动作或评分，不引入跨决策策略状态；进程
   退出时停止并 join 全部 worker；
6. 小于两个任务时直接由 caller 执行，不唤醒 worker；不新增依赖、运行时开关或
   测试专用接口。

L0-L3 policy contract SHA256 和 policy ID 必须逐字节保持 R11 值；尤其 L1 仍为
SHA256 `56d1a42734c6438d64a418fc74905d4cfb5c0cec7f451b34214a3c31207a9182`、
ID `0x56D1A42734C6438D`。固定 125-state checksum 必须仍为
`0a420b81fa26401f`，Development gameplay canonical SHA256 必须仍为
`a3aeedfe3d83609fe9f532079b902966da07795a6ea7714ecca48834d98b2481`。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 仅验证 L1 输出与 R11 相同 |
| Sealed V1-V9 R11 | `[20064,21151]` | 永久拒绝，不得改作 R12 数据 |
| Tune V9 R12 | `[21152,21215]` | 性能与正确性门禁通过后仅 L1 一次 |
| Holdout V9 R12 | `[21216,21279]` | selector 机械选中 L1 后一次 |
| Validation | `[30000,30255]` | final V9 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V9 R12、Holdout V9 R12。Holdout 通过后
才能注册唯一 final `ismcts:v9`，且 final token 只接受 Validation。

## TDD and Acceptance

继续使用已确认的公开 `IsmctsBot::StepVerbose`、runner policy description、
evaluation root-domain protocol 和 125-state benchmark seam，不增加 private seam。

- RED：R11 五轮 median P95 为 `85.110803 ms`；公开 strace 诊断记录
  `10681 clone3`，证明短命 worker 路径仍存在。
- GREEN：聚焦 bot、runner contract、protocol 和 18 项 Python evaluation 测试
  全绿；固定 worked example 的 action、完整 verbose、精确 search mean、head
  计数、policy hash/ID 均不变。
- 一个 fresh L1 125-state 初筛必须 P95 `<=80 ms`、RSS `<4 GiB`、checksum
  不变且 zero invalid；失败立即停止 R12。
- 初筛通过后，L1 在 Development `[20000,20063]` 重跑 64 roots 双座；W/D/L、
  total、双座、五类终局及 gameplay canonical SHA256 必须与 R11 完全相同。
- L1 随后运行五个 fresh 125-state process；要求 median P95 `<=80 ms`、每轮 P95
  `<=100 ms`、RSS `<4 GiB`、checksum 一致、zero invalid。
- 只有上述廉价门禁全部通过，才串行跑两次完整 4C-0B 并要求逐字节一致，再跑
  Clang 17 Release 全量 enabled CTest。
- 仅 L1 运行一次 Tune V9 R12；selector 输入中 L0/L2/L3 保持 Development
  不合格且没有 benchmark/Tune 数据。唯一选中 L1 后运行一次 Holdout V9 R12，
  要求 total `>=0.55` 且两个 seat `>0.50`；失败不回退、不调参。
- Holdout 通过后冻结唯一 V9，重跑信息、规则、生成器、Python AI、512/512
  PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
- 最后对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座
  Validation 并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、
  双座 `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路；性能证据只在其他重 CPU
任务空闲时采集。所有随机场景使用固定 seed，base + Pantheon + Agora 始终启用。

## Recovery Boundaries

- 性能与 Development 等价证明前不读取 Tune；selector 前不读取 Holdout；
  Holdout 与完整门禁通过前不读取 Validation。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册 R13；不得放宽
  门槛、复用 R11 calibration roots、改变策略或从 Validation 调参。
- Test roots 始终禁止读取，Validation 结果不得改变策略。

## Execution Evidence

根域测试先分别复现 C++ `check failed` 与 Python `tune root domain mismatch`，
实现后转绿。持久执行器试验通过 `duel_evaluation_protocol_test`、
`duel_bot_test`、`duel_evaluation_runner_contract_test` 3/3，以及 Python
evaluation 18/18；policy contract SHA256、ID、worked example 和 verbose 合同
均未改变。

但唯一允许的 fresh L1 初筛为 P50 `32.439897 ms`、P95 `85.226437 ms`、max
`161.356782 ms`、peak RSS `63311872 B`、checksum `0a420b81fa26401f`，非法动作
和非有限值均为零。P95 超过 `80 ms`，R12 因而在 Development 前按预注册规则
停止。

停止后的公开 strace 诊断确认 `clone3` 从 `10681` 降到 `144`，但 `futex` 从
`39891` 增到 `69773`，两类系统调用累计时间从 `4.200207 s` 增到
`11.818900 s`。线程创建不是本轮尾延迟瓶颈，持久队列引入了更多同步争用；因此
试验代码和临时根域修改全部删除，未保留无性能收益的复杂度。

R12 未运行 Development、五轮正式性能、4C-0B、全量 CTest、Tune、Holdout、
Validation 或 Test，未注册 final policy。R12 规格中的 calibration roots 仍永久
封存；后续恢复必须预注册 R13 和新根域。

## Out of Scope

- PHP/C++ 规则、奇迹、Pantheon/Agora、information/belief 语义；
- Greedy、OneStep、DuelHeuristic、root proof、Top-K、UCT、head 数量、搜索预算、
  depth、leaf、随机 stream、policy canonical bytes/hash/ID；
- 跨决策搜索缓存、线程数配置项、无界任务队列、通用公共线程池 API、新依赖；
- 浏览器 UI、生成 registry、PPO checkpoint 或 Test 数据。

## Completion Evidence

最终报告必须记录实现/证据 commit、Clang/runner hash、四档 policy SHA/ID、
线程 churn 前后诊断、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、五轮 latency/RSS、4C-0B hash/count、差分/local/stress、失败与静态
限制，并提供完整 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。

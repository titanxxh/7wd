# 阶段 4C-R2：ISMCTS Belief 验证性能恢复

状态：已执行，未通过 4C-P（2026-07-22）

## Problem Statement

4C-R 已保持策略输出不变并将 L0 单轮 P95 从约 `342 ms` 降至约
`95 ms`，但新的五轮 median P95 为 `94.300416 ms`，仍高于 4C-P 的
`80 ms` 门限。既有 selector 因无合格 profile 正确停止，Tune、Holdout、
Validation 与 Test roots 均未读取。

当前固定 L0 seam 在 6 秒内以 checksum `fb025151546165c0` 稳定复现 RED。
针对当前二进制的 DWARF profile 显示，根战术证明累计占 `51.34%`；同时
`Serialize()` 与 `DeserializeState()` 分别累计占 `18.85%` 和 `11.85%`。
belief world 在构造时已经执行完整 `ValidateData()`，sampler 随后又检查 acting
player、合法动作与信息张量；bot 热路径仍对每个 world 做 JSON 序列化、反序列化
和再次序列化。这项重复 round-trip 验证序列化兼容性，但不提供新的状态有效性
证明，并使正确但不合格的搜索无法进入 4C-P。

## Solution

把 sampled belief world 的字节级序列化 round-trip 从每次 ISMCTS 决策的热路径
移到固定 C++ 回归测试。生产路径继续通过构造器执行完整数据验证，并保留
world 数量、非空状态、有限正权重、acting player、信息状态、合法动作、world ID
唯一且有序、权重和等于一的全部合同检查。sampler 为生成 world ID 所需的
序列化保持不变。

本恢复只删除重复验证，不改变 belief、根战术证明、UCT、固定 profile、策略合同
或动作输出。先用 L0 五个 fresh process 做 go/no-go；L0 通过原门限后才重跑
其余三档，机械生成四档性能资格摘要。至少一档合格后解除原 Issue 08 阻塞；
Tune、selector、一次 Holdout 和最终策略冻结仍全部属于 Issue 08。

## User Stories

1. 作为本地玩家，我希望 AI 单步响应满足既定延迟门限，从而可以实际进行完整扩展对局。
2. 作为规则维护者，我希望 sampled world 在进入搜索前仍经过完整状态验证，从而不以性能换取规则正确性。
3. 作为信息集实现维护者，我希望 acting player 的信息状态和合法动作合同保持运行时 fail-fast。
4. 作为序列化格式维护者，我希望 sampled world 的字节级 round-trip 仍有固定回归覆盖。
5. 作为 AI 维护者，我希望优化前后每个固定 observation 的动作和 verbose trace 完全一致。
6. 作为评测维护者，我希望所有性能进程使用固定样本、固定策略和固定 CPU affinity，从而结果可复现。
7. 作为阶段 4C 审核者，我希望 profile 的性能资格只由预注册门限机械决定。
8. 作为实验维护者，我希望性能失败时立即停止，从而不会用 Tune 或 Holdout 结果反向调整实现。
9. 作为发布维护者，我希望 policy canonical bytes、SHA256 和 64 位 policy ID 不因内部验证位置变化。
10. 作为测试维护者，我希望复用现有 belief 与 benchmark seam，而不维护新的私有 hook 或专用 target。
11. 作为仓库维护者，我希望改动保持为一个可独立审核和回滚的串行 issue。
12. 作为阶段五评测者，我希望本工作始终不读取 Test roots，也不把性能恢复误称为 AI 强度提升。

## Implementation Decisions

- 只修改 ISMCTS belief 合同检查层和既有 belief 回归测试；不修改规则引擎、
  belief sampler、根战术证明或 UCT。
- 删除 bot 热路径中的 sampled world JSON round-trip；不新增缓存、抽样验证、
  编译开关、运行时 profile 参数或第三方依赖。
- sampled world 构造器继续执行完整 `ValidateData()`；sampler 继续验证 acting
  player、合法动作、信息张量并生成稳定 world ID。
- bot 继续验证 world 数量、状态指针、权重、acting player、规范信息状态、合法
  动作、world ID 唯一性与升序、总权重。
- 序列化 round-trip 通过公开的 `Serialize()` 与 `DeserializeState()` seam 在测试
  中验证；不调用私有状态或测试专用 backdoor。
- L0–L3 的 simulations、最大策略选择深度和 proof transition 上限保持冻结；
  policy canonical bytes、contract SHA256 与 policy ID 不变。
- Pantheon 与 Agora 始终启用；所有随机场景继续使用固定 seed。
- 性能命令固定使用 `taskset -c 0-23`，单线程决策，不用并发吞吐掩盖延迟。
- 若 L0 五轮不能同时满足 median P95 `<= 80 ms`、每轮 P95 `<= 100 ms`、
  peak RSS `< 4 GiB`，本 PRD 停止，不在同一规格下叠加第二项优化。
- L0 通过后，四档各运行五个 fresh process，重新生成性能资格摘要；至少一档
  `eligibility_reasons` 为空后，原阶段 4C Issue 08 才能继续 Tune。
- Issue 08 只对性能合格档运行 Tune，随后构造完整 selection input 并调用既有
  selector；R2 不生成 `selection.json`，也不读取 Tune 报告。
- 任何性能资格失败都保留 ignored artifact 和结构化原因，但不得读取 Tune、
  Holdout、Validation 或 Test roots。

## Testing Decisions

- 正确性 seam 是 sampled world 的公开序列化 round-trip。复用既有条件反事实
  belief fixtures，覆盖未揭示建筑、对手私有阴谋、私有神祇候选、未来神祇牌堆
  和未揭示法令；每个 world 必须 round-trip 后字节完全一致。
- 性能 seam 是既有 125 状态 `duel_benchmark` L0 单决策输出。先以
  `p95_ms <= 80` 复现 RED；实现后同一命令必须 GREEN，checksum、非法动作数与
  非有限数必须不变。
- round-trip 测试先作为当前行为的 characterization gate 落地；性能 benchmark
  是本 issue 的 RED→GREEN 主循环。测试只观察公开输出，不断言函数调用次数或
  源码形状。
- 聚焦验证依次运行 belief test、bot test、L0 benchmark。随后两次运行完整
  4C-0B；两次结果及 4C-R 前基线必须字节一致。
- 聚焦门禁通过后运行 Clang 17 全量 enabled CTest，并确认 base、W01–W16、
  Pantheon、Agora、阴谋、法令、五种终局和全扩展流程仍通过。
- 机器空闲时运行 L0 五轮 go/no-go。通过后才运行 L1–L3 各五轮并用既有
  eligibility predicate 生成性能资格摘要；不得手工挑选 profile。
- 正式性能证据记录五轮 median/max P95、peak RSS、checksum、policy contract、
  资格结果及命令。raw profiler 数据只作为本地诊断，不提交。

## Out of Scope

- 优化根战术证明、信息状态编码、状态 Clone、UCT 或规则引擎；
- 修改任何搜索预算、门限、随机域、tie-break、leaf value 或 belief 分布；
- 增加跨决策缓存、并行搜索、采样式运行时验证或新的序列化格式；
- 运行 Tune、Holdout、Validation 或 Test，除非既有阶段 4C 顺序门禁随后明确允许；
- 修改 GreedyBot、OneStepBot、PPO、浏览器 UI、BGA PHP 规则或生成注册表；
- 声称性能恢复本身提高 AI 强度。

## 执行结果

公开 belief 回归现已对每个既有条件反事实 sampled world 执行
`Serialize()` → `DeserializeState()` → `Serialize()` 字节级 round-trip；bot 热路径
只删除了同一项重复检查。Clang 17 聚焦构建通过，`duel_belief_test`、
`duel_bot_test` 和 `duel_benchmark_samples_test` 共 3/3 通过。

固定 125 状态 L0 seam 的 checksum 仍为 `fb025151546165c0`，policy contract
SHA256 仍为 `3003b9906cec0a9e93641a11d833ac70e050045a75ff00128d16d1550732495f`，
policy ID 仍为 `3459812968704510622`，125 次决策的非法动作与非有限值均为零。
机器空闲时运行五个 fresh process，得到 median P95 `82.230856 ms`、max P95
`82.567770 ms`、median P50 `28.292422 ms`、peak RSS `35655680` bytes。

唯一不合格原因是 median P95 仍高于 `80 ms`。因此按预注册顺序停止 R2：未运行
L1–L3、4C-0B、全量 CTest、Tune、selector、Holdout、Validation 或 Test roots，
原 Issue 08 继续阻塞。ignored 原始结果保存在
`artifacts/ismcts/calibration/benchmarks/`，后续以独立恢复 PRD 继续；整个阶段 4C
尚未完成。

## Further Notes

本 PRD 的输入基线为 4C-R 后的四档 fresh 性能报告，L0 五轮 median P95
`94.300416 ms`、max P95 `97.000037 ms`、peak RSS `35389440` bytes；selection
input canonical SHA256 为
`5fbd0e4fc5a7dc729575fd48d99b90becee4c175873ff318c21780eaf4d15440`。
4C-0B canonical JSON 对象 SHA256 为
`ee97c614cbe126d6f6293040496d1431cd688e8279586e3757cbade29def419d`，文件字节
SHA256 为 `aa66a1f85aabbf4b090c1731872312025b237baeb2c3cb51d6d133d9dad6f579`；
两者语义不同，不得互换。

本 PRD 转换为一个串行本地 ticket。ticket 独立提交；通过后恢复原阶段 4C
Issue 08。若该 ticket 仍不能产生合格 L0，仅结束本 PRD 的单项优化并立即进入
下一份性能恢复 PRD；整个阶段 4C 仍未完成，不能以失败报告结束最终目标。

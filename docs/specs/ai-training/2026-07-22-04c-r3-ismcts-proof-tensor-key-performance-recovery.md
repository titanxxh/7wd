# 阶段 4C-R3：ISMCTS Proof Tensor Key 性能恢复

状态：已执行，通过 4C-P（2026-07-22）

## Problem Statement

4C-R2 保持策略身份和 125 状态 checksum 不变，并把 L0 五轮 median P95 从
`94.300416 ms` 降到 `82.230856 ms`，但仍未满足 4C-P 的 `80 ms` 门限。
R2 按预注册顺序停止，未运行 L1–L3、Tune、Holdout、Validation 或 Test roots。

R2 后的固定 L0 DWARF profile 含 4590 个样本且无丢失样本：
`ProveFrontier()` 累计占 `63.53%`，`InformationStateString()` 累计占
`37.69%`，`InformationStateHashTensor()` 累计占 `0.65%`。战术证明当前为每个
frontier world 构造无损 string，只用于按信息集分组。引擎已经提供同一版本化
schema 的无损 `InformationStateTensor()`，阶段 3 已验证固定审计集合上 string 与
tensor 双向区分一致。

## Solution

只把 `ProveFrontier()` 的局部分组 key 从
`std::pair<Player, std::string>` 改为
`std::pair<Player, std::vector<float>>`。key 使用引擎已有的
`InformationStateHashTensor()`：它与公开固定 tensor 使用同一 writer，只省略
可见历史之后必为零的 padding。先把这个已有方法公开并锁定“完整 tensor 的有效
前缀 + 省略全零后缀”合同，不引入新 schema。UCT 的 `SearchNodeKey`、belief、
memo key、根战术证明顺序和全部预算保持不变。

这不是概率 hash：完整 tensor 参与 `std::map` 的精确字典序比较。先用既有
counterfactual fixtures 锁定 string/tensor 等价，再用固定 L0 seam 完成
RED→GREEN。L0 五轮通过后才运行 L1–L3，并生成四档性能资格摘要；R3 不运行
Tune、selector、Holdout、Validation 或 Test。

## User Stories

1. 作为本地玩家，我希望完整扩展 AI 的单步延迟满足 4C-P。
2. 作为信息集维护者，我希望证明分组仍使用无损表示，不引入 hash collision。
3. 作为规则维护者，我希望 Pantheon、Agora、奇迹及五种终局证据不回归。
4. 作为评测维护者，我希望固定 seed、CPU affinity、策略身份和 checksum 不变。
5. 作为阶段 4C 审核者，我希望性能失败时不读取后续保留集。

## Implementation Decisions

- 仅修改 proof frontier 的局部 map key；不修改 UCT `SearchNodeKey`。
- 公开并复用已有 `InformationStateHashTensor()`；不新增缓存、schema 或依赖。
- compact tensor 必须等于固定 tensor 的完整有效前缀，省略部分必须全部为零。
- tensor 全量比较，不 hash、不量化。
- 保持 L0–L3 simulations、choice depth、proof transition、tie-break、随机域、
  policy canonical bytes、SHA256 和 policy ID 不变。
- 所有性能命令使用 `taskset -c 0-23`，构建最多 24 路并行。
- L0 五轮必须满足 median P95 `<= 80 ms`、每轮 P95 `<= 100 ms`、peak RSS
  `< 4 GiB`；失败则保留证据并进入下一份恢复 PRD。
- 至少一个 profile 性能合格后才解除原 Issue 08 阻塞。

## Testing Decisions

- RED：固定 125 状态 L0 seam 必须保持 checksum `fb025151546165c0`、125 次
  决策、零非法动作、零非有限值，并复现 P95 `> 80 ms`。
- characterization：既有 conditioned counterfactual pair 的 acting player
  information string 相同时，完整公开 tensor 必须逐元素相同；compact tensor
  必须等于完整 tensor 的有效前缀，且剩余 padding 全为零。
- GREEN：同一 seam 的 checksum、policy contract SHA256
  `3003b9906cec0a9e93641a11d833ac70e050045a75ff00128d16d1550732495f` 和
  policy ID `3459812968704510622` 不变，P95 `<= 80 ms`。
- 连续两次完整 4C-0B 必须与恢复前文件 SHA256
  `aa66a1f85aabbf4b090c1731872312025b237baeb2c3cb51d6d133d9dad6f579` 字节一致。
- 聚焦测试通过后运行 Clang 17 全量 enabled CTest；随后在空闲机器上运行各档
  五个 fresh process，机械生成资格摘要。

## 执行结果

compact-prefix characterization 与三个聚焦测试通过；同一固定 L0 seam 的单轮
P95 为 `68.356243 ms`，checksum `fb025151546165c0`、policy contract SHA256
`3003b9906cec0a9e93641a11d833ac70e050045a75ff00128d16d1550732495f`、policy ID
`3459812968704510622`、125 次决策和零错误计数均保持不变。

两次完整 4C-0B 与恢复前基线逐字节一致，文件 SHA256 均为
`aa66a1f85aabbf4b090c1731872312025b237baeb2c3cb51d6d133d9dad6f579`，canonical
object SHA256 为 `ee97c614cbe126d6f6293040496d1431cd688e8279586e3757cbade29def419d`。
Clang 17 全量构建通过；CTest 注册 313 项，其中 30/30 enabled tests 通过、283 项
上游测试按配置 Disabled。`duel_mccfr_subgame_test` 用时 `2383.47 s`。

空闲机器上四档各运行五个 fresh process，得到：

| Profile | Median P95 | Max P95 | Peak RSS | 资格 |
| --- | ---: | ---: | ---: | --- |
| L0 | `68.358557 ms` | `69.063733 ms` | `35831808` | 合格 |
| L1 | `305.529589 ms` | `313.616330 ms` | `116826112` | median/max P95 |
| L2 | `1420.934303 ms` | `1526.040933 ms` | `1514815488` | median/max P95 |
| L3 | `7865.164512 ms` | `8041.773401 ms` | `5213818880` | median/max P95、RSS |

因此 R3 恢复了 4C-P，唯一性能合格档为 L0。R3 未运行 Tune、selector、Holdout、
Validation 或 Test roots；原 Issue 08 已解除阻塞，后续只允许 L0 进入 Tune。

## Out of Scope

- 修改规则、belief sampler、proof memo identity、状态 clone 或序列化；
- 修改搜索预算、策略语义、UCT、GreedyBot、OneStepBot 或 PPO；
- 增加并行搜索、跨决策缓存或新运行时开关；
- 在性能资格产生前运行 Tune、selector、Holdout、Validation 或 Test roots；
- 声称该性能恢复本身提升 AI 强度。

## Further Notes

输入基线为 R2 ignored artifact：L0 median P95 `82.230856 ms`、max P95
`82.567770 ms`、median P50 `28.292422 ms`、peak RSS `35655680` bytes。
profile 原始数据仅保存在 `/tmp/4c-r3-l0.perf`，不提交。R3 转换为一个串行本地
ticket，并独立提交；若仍失败，整个阶段 4C 保持未完成并立即进入下一份恢复 PRD。

首次实现直接把固定长度公开 tensor 作为 map key，策略身份与 checksum 不变，但
单轮 P95 为 `90.694925 ms`、peak RSS 为 `38653952` bytes。原因是每个 key 都
分配、清零并比较约 18K floats；该尝试在正式性能门禁前废弃。改用已有 compact
tensor 属于同一精确 key 方案，不叠加第二类优化。

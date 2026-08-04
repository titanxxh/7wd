# Rapid v14：神经先验与规则叶值搜索

状态：正式运行完成，`NO-GO`（2026-08-05）。验收证据见
[Rapid v14 结果报告](../../reports/ai-training/2026-08-05-rapid-v14-neural-prior-heuristic-leaf.md)。

## 决策

Rapid v6 用现有 BGA demonstration 与 g1-g4 self-play 数据训练出的
`balanced-g1-g4-signed-kl2`，在首次 32-root confirmation 对 g0 达到
`0.609375`，两个座位为 `0.625/0.59375`；但 Rapid v7 的独立 64-root
replication 只有 `0.5234375`，两个座位为 `0.53125/0.515625`。它没有达到
direct 发布门，却保留了跨座位同向的策略先验。

现行 `release-search-v1` 在每个新节点和最大深度叶节点使用模型 actor value。
v6 的 value head 与 g0 相同且冻结为全零状态：

`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

因此当前 256-simulation PUCT 实际只有神经 policy prior，没有非终局叶值信号。
Rapid v14 只检验一个新变量：完整保留 v6 神经 policy prior，用固定规则启发式
叶值替代冻结零值：

```text
terminal: game return in {-1, 0, +1}
non-terminal: tanh((heuristic(player 0) - heuristic(player 1)) / 8192)
```

`8192` 不是从 Rapid roots 选择：它精确继承 ISMCTS R23 的 final V19 叶值合同。
R23 在 256-root OneStep Validation 的总分 `0.5546875` 和 95% CI 下界
`0.513671875` 均过门，但 seat 1 为 `0.48828125`；R24-R27 证明继续调整搜索预算
或叶值尺度不能修复该 OneStep-root-guidance 座位失衡。v14 与该路线的关键区别是：

- 不调用 OneStep，也不以 OneStep 排序或截断 Top-2 根动作；
- 根和内部节点的全部 PUCT prior 来自 v6 神经策略；
- 保留所有未被现有即时胜负证明排除的根动作；
- 仅复用 R23 已验证的局面叶值公式，不复用旧 ISMCTS 的 UCT、Greedy expansion
  head、paired root allocation、margin 或 calibration roots。

本轮不得再比较 leaf scale、PUCT 常数、深度、simulation 数、worker 数、Top-K、
模型版本或残差系数。若失败，结论是该固定 neural-prior/heuristic-leaf 组合无效，
不得在 v14 roots 上继续调参。

## 冻结输入与候选合同

### v6 源模型

- g0 opponent bundle：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`；
- source bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- TorchScript file：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- model state：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- logical checkpoint：
  `0774aed8df7870355bc48da4abd43a0f9cdb59a9d2b919507342ce7980340e5b`；
- training mix：
  `453a841b75734cf91e93ad671ef5d27f46a2a49887bf4531e55e31d8e3d3a4d6`；
- Rapid v6 terminal GO report：
  `85e9399623a5e25a945951bf075a911645ddd33af37981c8773bb6197dee908f`；
- Rapid v7 independent replication NO-GO report：
  `5f2d93f7be6993278aae39912514228a2bf963a5f0ce179c29b43f910d904b08`。

候选必须逐字节复制 v6 `policy.ts`，不得重新导出、训练、量化、修改 state dict
或读取 optimizer。派生 bundle 继续引用同一 generation、checkpoint 和 training
mix；bundle identity 只因下面的新 search contract 改变。

### 搜索合同

唯一 search contract ID：
`release-search-neural-prior-heuristic-leaf-v1`。

| 字段 | 固定值 |
| --- | --- |
| belief worlds | 16 |
| simulations | 256 |
| maximum choice depth | 8 |
| PUCT `c` | 1.5 |
| root proof transitions/action | 256 |
| retained root actions | all non-proven-loss, or all proven-win |
| priors | v6 masked policy softmax at every expanded node |
| non-terminal leaf | `player-zero-tanh-difference-v1`, scale 8192 |
| neural actor value | disabled for search backup |
| workers | 16 fixed-stride deterministic workers |
| selection | maximum visits, lowest Action ID tie-break |

旧 `release-search-v1` bundle 必须继续按原合同加载并使用 neural actor value；只有
新合同可走 heuristic leaf。trace 必须公开 search contract、leaf evaluator、
leaf scale、heuristic/terminal leaf 计数，且新合同的 neural leaf 计数恒为零。

实现后从源 bundle 构造两次得到完全一致的派生身份：

- candidate bundle：
  `f32e12c370e0161dd596ff3c7a5773d85926cefa48d816806268e5a475365854`；
- candidate policy ID：`17522963830766835229`；
- candidate model file 仍为：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`。

任何实现或环境不能复现上述身份时必须 `INVALID`，不得读取 strength root。

## 无 strength-root 资格门

v14 是同一已训练模型的搜索派生，不用 v10 audit 选择模型，也不得按 BGA/teacher
audit 调搜索。读取 strength root 前必须全部满足：

1. 源 bundle/model/checkpoint/training-mix/v6/v7 report identity 精确匹配；
2. 候选 `policy.ts` 与 v6 源文件 SHA256 相同，model state 与 frozen value hash
   相同；
3. 新旧两种 search contract 的 Python/C++ validator 均通过，未知字段、未知
   contract、错误 scale 必须拒绝；
4. 新合同 sequential-training 与 parallel-release 在固定真实 fixture 上 action、
   root targets 和 trace 逐字节相同；
5. 固定 fixture 的 256 visits、合法动作、即时胜负 proof、最大深度和 transition
   guard 全部成立；
6. 新合同 trace 证明至少一个非终局 heuristic leaf 被使用、neural leaf 为零、
   所有叶值有限且位于 `[-1,1]`；
7. 同一候选重开两次决策结果完全相同，构造两次 bundle identity 完全相同。

任一项失败为 `INVALID`，不得读取 screen root。

## Fresh-root 强度门

所有 root 均双座运行；约 `56.024%` 的先手胜率只说明必须做 seat control，不能
代替任一分座位门。

### Screen

- domain：`learner-neural-prior-heuristic-leaf-v1-screen=[53376,53392)`；
- 16 roots/32 games，只比较 v14 vs g0；
- overall `>=0.50`，两个 candidate seat 均 `>=0.375` 才能 armed confirmation。

### Confirmation

- domain：
  `learner-neural-prior-heuristic-leaf-v1-confirmation=[53504,53536)`；
- 32 roots/64 games each；
- 固定顺序 v14-vs-g0、g0-vs-OneStep、v14-vs-OneStep；
- direct：overall `>=0.515625`，两个座位均 `>=0.46875`；
- OneStep paired delta：overall `>=0`，两个座位均 `>=-0.03125`；
- 双方 decision P95 `<=500 ms`，peak RSS `<4 GiB`；
- 非法动作、NaN、assert、crash、identity/read-once/domain/resource 违约均为
  `INVALID`。

有效 `GO` 必须同时通过无-root资格、screen、direct、OneStep delta、性能和资源
门。GO 只授权在全新 64-root domain 对完全相同 bundle 做一次独立 replication；
不授权 correctness、Selection、Validation、Test 或发布。

## 顺序、资源与停止条件

1. 提交本规格；
2. 实现双 search contract validator、heuristic leaf、trace、派生 bundle builder、
   新 root protocol、正式编排器与测试；
3. 在 pinned DGX image 运行 generator、focused Python、Clang 17 protocol/
   route parity 测试与真实输入 smoke；
4. 写回并提交派生 bundle/policy identity；
5. 从 clean source commit 重建两次、完成全部无-root资格门并写 candidate lock；
6. 资格门通过才 armed screen；screen 通过才按固定顺序运行 confirmation；
7. 65 分钟仍无 terminal report 即 `INVALID` 并停止。

正式运行禁止重抓 replay、重标 sidecar、生成新逻辑对局、重新训练/导出 v6、读取
历史单局 payload、复用任何旧 strength/calibration roots、读取 BGA supervised
heldout、Selection、Validation 或 Test。正式运行后不得追加 root 或修改合同。

## Required Evidence

- source commit、clean worktree、image、runner 与所有源 identity；
- R23-R27 与 v6/v7 的只读汇总证据及“不重复旧搜索轴”的合同检查；
- 源/派生 model bytes、state、value、checkpoint、training mix 与 bundle identity；
- 双合同 validator、route parity、确定性、proof/leaf/visit/finite trace 证据；
- candidate lock、screen/confirmation armed 顺序与 read-once 证明；
- W-D-L、overall、双座、OneStep paired delta、P95、RSS、报告 hash；
- 总耗时、exit status、OOM/invalid 数、terminal 裁决与所有禁止域未读证明。

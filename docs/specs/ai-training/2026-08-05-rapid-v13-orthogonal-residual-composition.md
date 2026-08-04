# Rapid v13：Outcome 与 OneStep 的正交残差组合

状态：正式运行完成，`NO-GO`（2026-08-05）。验收证据见
[Rapid v13 结果报告](../../reports/ai-training/2026-08-05-rapid-v13-orthogonal-residual-composition.md)。

## 决策

Rapid v7 证明 v6 四代 outcome/KL candidate 在独立 64-root 域对 g0 的 direct
点估计为 `0.5234375`，两个座位为 `0.53125/0.515625`；它没有达到 v7 的
`0.55` 总体门，但仍保留小幅、双座同向的 direct 信号。Rapid v11 的 OneStep
半步 candidate 在固定 audit 和两个 fresh strength 域持续改善 OneStep，却没有
稳定通过 direct。Rapid v12 又证明按座位路由不能稳定复现 v11 的 seat 1 优势。

本轮只检验一个新变量：以 v6 outcome/KL 模型为主体，叠加 v11 已冻结的
OneStep 半步相对 g0 的完整参数残差：

```text
theta_v13 = theta_v6 + (theta_v11 - theta_g0)
```

所有 floating tensor 逐元素执行上述公式；所有 non-floating tensor 必须在三个
输入中逐位相同，并复制 v6 值。不得再乘系数、裁剪残差、按层选择、插值、挑
checkpoint 或依赖 strength root 改公式。value head 在三个输入中均为同一冻结
零值状态，因此组合后仍必须保持：

`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

三份 TorchScript state dict 在固定 DGX image 上具有相同 key/dtype/shape。以
float32 计算的参数几何为：

- v6 outcome residual L2：`4.076146125793457`；
- v11 teacher residual L2：`0.10935764014720917`；
- dot product：`0.062347039580345154`；
- cosine：`0.13986754417419434`；
- floating dimensions：`13,706,657`。

teacher residual 范数约为 outcome residual 的 `2.683%`，方向弱正相关而非
抵消。本实验因此检验“在已观察到的 direct 主体上增加小的独立教师信号”，
不是对两个失败候选投票，也不是重新使用 v12 路由。

## 冻结输入与候选身份

### g0 基点

- bundle：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`；
- model state：
  `585ca3ce7cba634bffc3683cf8a50133ce263d822c8cbb5c1b073bbd9669a569`。

### v6 outcome/KL 主体

- bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- model state：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- logical checkpoint：
  `0774aed8df7870355bc48da4abd43a0f9cdb59a9d2b919507342ce7980340e5b`；
- v6 v2 terminal GO report：
  `85e9399623a5e25a945951bf075a911645ddd33af37981c8773bb6197dee908f`；
- v7 independent replication terminal NO-GO report：
  `5f2d93f7be6993278aae39912514228a2bf963a5f0ce179c29b43f910d904b08`。

### v11 OneStep 半步残差

- bundle：
  `379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec`；
- model state：
  `bdaa8a45a2f48e10d91eb103c8b6464c967a4dcb5958922bbb576ec82e6b0a72`；
- candidate lock：
  `41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4`；
- audit report：
  `5f5069c95010da94ea514a675dd18c39aae01c2a6355b6c054bf94b4018c8675`；
- terminal report：
  `a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6`。

### v13 派生身份

上述唯一公式生成的 model state SHA256 必须为：

`6fa87c2c98500f4eb3b585d1aca58e773a2d7ff3f294a5464f67955acae12708`。

派生 training mix、logical checkpoint 与可发布 bundle 身份分别冻结为：

- training mix：
  `793c7f1cf339050f2d5cc00d8986d8eb27fa332e39d0035444cc6fec5ac912cc`；
- logical checkpoint：
  `61b8d102488f4f26d63fc39df7463b9e35c88305ad9b096e61cd434637de03ae`；
- TorchScript model file：
  `6c8ece8e8e8ce5567ebf4ef046a698ebb2663b4bd1be966c304cb28a436d727e`；
- bundle：
  `6b5313a04c2422c86fcf0b747b480f4c352f474d86316d33dfae19d3f10a9368`；
- policy ID：`7733546564318405320`。

实现必须从三个自包含 bundle 分别加载 state dict，不能从内存中的历史训练对象、
优化器或 checkpoint 恢复。候选构造两次且 identity 完全一致后，写入 candidate
lock；lock 后才能读取资格 audit。最终 bundle/model/checkpoint/training-mix hash
在 fresh strength root 前写回本规格并提交冻结。

## 固定资格 audit

候选公式在任何 audit 数值出现前已经由本规格固定。audit 使用 Rapid v10 已冻结
的 crossfit `audit` partitions：64 个 BGA groups/4096 samples 与 16 个 teacher
pairs/3900 decisions。该域曾用于 v11 资格判断，故这里只称固定历史资格门，不称
新的泛化证据，也不得用于改公式。

对 g0 baseline 与 v13 candidate 独立计算两次，两个完整结果必须相同。沿用已冻结
的 v11 audit gates：

- teacher NLL 至少下降 `0.02`；
- teacher accuracy 至少上升 `0.01`；
- BGA NLL 最多增加 `0.005`；
- BGA accuracy 最多下降 `0.0025`；
- teacher/BGA `KL(g0 || candidate)` 各不超过 `0.02`；
- teacher argmax changed 位于 `[0.01, 0.10]`；
- value state 保持冻结 hash。

任一门失败立即为有效 `NO-GO`，不发布 bundle、不读取 strength root。

## Fresh-root 强度门

全部 root 双座运行；已有 BGA 对局约 `56.024%` 的先手胜率不能替代分座位门。

### Screen

- domain：`learner-residual-composition-v1-screen=[53120,53136)`；
- 16 roots/32 games，只比较 v13 vs g0；
- overall `>=0.50`，两个 candidate seat 均 `>=0.375` 才能 armed confirmation。

### Confirmation

- domain：`learner-residual-composition-v1-confirmation=[53248,53280)`；
- 32 roots/64 games each；
- 固定顺序 v13-vs-g0、g0-vs-OneStep、v13-vs-OneStep；
- direct：overall `>=0.515625`，两个座位均 `>=0.46875`；
- OneStep paired delta：overall `>=0`，两个座位均 `>=-0.03125`；
- 双方 decision P95 `<=500 ms`，peak RSS `<4 GiB`；
- 非法动作、NaN、assert、crash、identity/read-once/domain/resource 违约均为
  `INVALID`。

有效 `GO` 必须同时通过 double construction、固定 audit、screen、direct、
OneStep delta、性能和资源门。GO 只授权在新的 64-root domain 独立复现同一
bundle；不授权 correctness、Selection、Validation、Test 或发布。合同完整但
任一资格或强度门失败为 `NO-GO`。

## 顺序、资源与停止条件

1. 提交本规格；
2. 实现三 bundle validator、唯一残差公式、双次构造、固定 audit、新 root
   protocol、正式编排器与测试；
3. 在 pinned DGX image 运行 generator、focused Python、Clang 17 protocol
   CTest 与真实输入 smoke；
4. 写回并提交派生 bundle/checkpoint/training-mix identity；
5. 从 clean source commit 构造两次、写 candidate lock，再执行两次 audit；
6. audit 通过才发布 bundle并 armed screen；screen 通过才按固定顺序运行
   confirmation；
7. 65 分钟仍无 terminal report 即 `INVALID` 并停止。

本轮禁止重抓 replay、重标 sidecar、生成新逻辑对局、重新训练三个输入、读取
v6/v7/v11/v12 逐局 payload、复用其 roots、按层/按座位改公式、读取 BGA
supervised heldout、Selection、Validation 或 Test。正式运行后不得追加 root、
改变门槛或再组合其它历史 candidate。

## Required Evidence

- source commit、clean-worktree、image、runner 与所有 source report/bundle/model
  identities；
- 三个 state dict 的 key/dtype/shape/non-floating 等价、参数几何、两次构造与
  预注册 candidate hash；
- candidate lock、两次 fixed audit 的完整 metric/gates/hash；
- bundle、checkpoint、training-mix、model/value identity；
- screen/confirmation armed 顺序与 read-once 证明；
- W-D-L、overall、双座、OneStep paired delta、P95、RSS 与报告 hash；
- 总耗时、exit status、OOM/invalid 数、terminal 裁决与所有禁止域未读证明。

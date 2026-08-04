# Rapid v7：四代均衡候选独立复现

状态：已冻结，等待实现与新源提交上的正式运行。

## 目的与边界

Rapid v6 v2 的 `balanced-g1-g4-signed-kl2` 在首次完整的 32-root 双座
confirmation 上对 g0 为 60.9375%，两座为 62.5% / 59.375%；相对同
root、同座位的 g0→OneStep 基线，总体提升 6.25pp，两座提升
9.375pp / 3.125pp，得到有效 `GO`。

Rapid v7 不训练、不修改 bundle，也不重新抓取或生成任何数据。它只在
全新 64-root 双座域复现 direct 与 OneStep 增量，检验 v6 的 32-root
快速票是否稳定。

`GO` 只授权进入 #33 单一路径的 correctness 与后续 scale 证据门；它不
直接授权 Selection、Validation、Test 或发布。`NO-GO` 停止当前
multigeneration outcome/KL 配方。

## 冻结输入

- Rapid v6 v2 terminal report / run manifest SHA256：
  `85e9399623a5e25a945951bf075a911645ddd33af37981c8773bb6197dee908f` /
  `4574d6e9a8f7bbebcbb0aae20c74926f4c8837fcdcb807650a4052657c6f8378`；
  必须是 direct true、OneStep true 的有效 `GO`；
- v6 v2 armed SHA256：
  `30268d0df9eb6ac99644f766d395eb415887a417997ad6124d9ad58e05e42f2d`；
- candidate / g0 bundle SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`；
- v6 v2 direct、g0-vs-OneStep、candidate-vs-OneStep report SHA256：
  `54ecae775f49e2f981f2aa6e3001c935f6519e20142031a791739900833dbe6c`、
  `899a554cee85c5379d7e0489dddd0e514edf1ce84c2e1ed7c1ef716b096a8abb`、
  `f9cf18999b01ee4ca8d32de3e0eb5f1fd547f30704f7f6bc87e504ef4ef2e14a`。

v7 只从 v6 terminal report 引用三个 evaluation report 身份，不读取 v6
比赛 payload。固定完整 base + Pantheon + Agora、`release-search-v1`、
belief、RNG、schema、action registry、pinned DGX image 和 Clang 17。

正式输出只写：

`artifacts/ai-training/rapid-v7-multigeneration-replication/seed-20260803-v1`

## 全新根域与对阵

Python/C++ protocol 同时登记：

`learner-multigeneration-replication-v1 = [51712,51776)`。

固定 3 workers、root batch size 1，按以下顺序完成，每项 64 roots、
每根交换座位，共 128 局：

1. candidate vs g0；
2. g0 vs `one_step:v1`；
3. candidate vs `one_step:v1`。

三项使用完全相同的 root 与座位。必须先写 sealed run manifest 和
read-once armed marker；中断后不得续跑或复用该域。正式进程由 detached
user systemd transient service 承载。

## 预注册裁决

`GO` 必须全部满足：

- direct paired mean `>=0.55`；
- direct 两个座位 point estimate 都严格 `>0.50`；
- 同 root/seat OneStep paired delta overall `>=0`；
- 两个座位 OneStep delta 均 `>=-0.03125`；
- 三项双方 decision P95 均 `<=500 ms`，peak RSS 均 `<4 GiB`；
- 64-root 双座 cardinality、bundle/runner/protocol hash、有限数值与
  read-once 合同全部通过。

合同完整但任一强度门失败为 `NO-GO`。输入、身份、根域、顺序、P95、
RSS、read-once 或 65 分钟硬截止违约为 `INVALID`。不得看中途胜负、提前
停止、追加 root、放宽座位门或更换 bundle。

每个 root 都交换座位，且 OneStep 按同 root/座位配对，因此约 56.024%
的实战先手胜率不能制造候选增益。

## 隔离与运行前门

- 不重新抓 replay、不训练、不生成 self-play；
- 不读 Rapid v6 比赛 payload、replay heldout、Selection、Validation、
  Test；
- 运行前通过生成材料检查、聚焦 Python 测试、Clang 17 runner 构建和
  protocol CTest；
- 确认工作树干净、正式输出根不存在、没有并发 CPU benchmark。

# Rapid v4：Demo-heavy 独立强度复现

状态：已完成；正式复现为有效 `NO-GO`。

正式结果见
[Rapid v4 Demo-heavy 独立强度复现报告](../../reports/ai-training/2026-08-04-rapid-v4-demo-heavy-replication.md)。
`demo-heavy` 对 g0 仅为 52.34375%，两座为 54.6875% / 50.0000%；
对 OneStep 的同根同座配对增量为 -8.59375pp，两座为
-10.9375pp / -6.2500pp。75/25 权重配方因此停止，不授权新的
流式自博弈。

## 目的与执行边界

Rapid v3 的 `demo-heavy` profile 在首次未读的 32-root confirmation 上对
g0 得到 59.375%，两个座位为 56.250% / 62.500%，但相对 OneStep 的
配对增量为 -6.250pp，两个座位为 +3.125pp / -15.625pp。每座只有 32 局，
这个结果既不能授权新的自博弈，也不足以证明后手退化是稳定机制。

Rapid v4 不训练、不修改 bundle、不重新抓取或转换任何 replay。它只复用
已经密封的 `demo-heavy` bundle，在一个实现前未登记、未读取的 64-root
双座域独立复现 direct 与 OneStep 增量，在约一小时内给出 `GO`、`NO-GO`
或 `INVALID`。

`GO` 只授权以 75% demonstration / 25% self-play policy weight、保留完整
value loss 的配方，从同一 g0 开始设计一轮新的流式自博弈 Rapid。它不等于
#29 rapid seed Go，不授权 #33 的跨 seed、Selection、Validation、Test 或
发布。

## 冻结输入

- Rapid v3 terminal report canonical SHA256：
  `0d23797127c05c301476a84ab686cceb69fdb5a5a22c0a402ef51a4ae607577a`；
  必须为有效 `NO-GO`，并记录 `selected_profile=demo-heavy`、direct gate
  `true`、OneStep gate `false`。
- Rapid v3 run manifest SHA256：
  `23118f9adaf4cdd9cccef6bd6a9274c1889f927b188f402eed2800cbb8eeb8e9`。
- Rapid v3 screen SHA256：
  `1b37bc70b18b6842685ffb4961116562250d46562a9ded941ed600bb78e75422`。
- `demo-heavy` bundle SHA256：
  `3ad732c8cf99d34b718767719be15c86987c67f9e97e364a6fe8b694d88098e6`。
- g0 bundle SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`。
- Rapid v3 direct、g0-vs-OneStep、selected-vs-OneStep report SHA256：
  `48c6a775026ac8a780b3f667849e0e44d9b56e30077a61440a4f8acce7f759b2`、
  `6aa1ade4b973734fe8b61d64bcdddecf6f3fee269159e551a7d2cb834047243d`、
  `bf13e99418f0685f47e6995feae20ae1a1ecb4ea90e2af865eea7221a9b0f648`；
  v4 只在 run manifest 中引用这些密封身份，不读取 v3 的比赛 payload。
- 固定完整 base game + Pantheon + Agora、`release-search-v1`、belief、RNG、
  schema、action registry、模型字节和 pinned DGX image；只有源码提交和因
  新根域重编的 evaluation runner hash 可以变化。

正式输出只写：

`artifacts/ai-training/rapid-v4-demo-heavy-replication/seed-20260803-v1`

## 全新根域与对阵

Python 和 C++ protocol 同时登记：

`learner-replication-v1 = [50800, 50864)`。

固定按以下顺序完成，每项 64 roots、每根交换座位，共 128 局：

1. `demo-heavy` vs g0；
2. g0 vs `one_step:v1`；
3. `demo-heavy` vs `one_step:v1`。

三项使用完全相同的 root 和座位。必须先写 sealed run manifest 和
read-once armed marker；一旦任一 root 被读取，中断后不得续跑或复用该域。
不得读取 Rapid v2/v3 比赛 payload、replay heldout、Selection、Validation
或 Test roots。

## 预注册裁决

先在相同 root/seat 上计算 `demo-heavy - g0` 的 OneStep 配对差分。

`GO` 必须全部满足：

- direct paired mean `>=0.55`；
- direct 两个座位 point estimate 都严格 `>0.50`；
- OneStep overall paired delta `>=0`；
- 两个座位 OneStep delta 均 `>=-0.03125`；
- 三项双方 decision P95 均 `<=500 ms`，peak RSS 均 `<4 GiB`；
- 64-root 双座 cardinality、策略/bundle/runner/protocol hash、有限数值与
  read-once 合同全部通过。

合同完整但任一强度门失败为 `NO-GO`。输入、身份、根域、顺序、hash、
read-once、P95、RSS 或 65 分钟硬截止违约为 `INVALID`。不得因 direct 或
OneStep 中途结果提前停止，也不得事后追加 root、放宽座位门或换 bundle。

## 时间与资源

- 唯一执行进程使用 3 个 evaluation workers、root batch size 1；
- 运行前重编 Clang 17 `duel_evaluation_runner` 并通过协议 CTest；
- 预计 direct 约 28 分钟，两个 OneStep 对照合计约 25 分钟；
- 从 run manifest 创建到 terminal report 的硬截止为 65 分钟；
- 训练进程和其他 CPU benchmark 不得并发运行。

## 需求到证据

| 需求 | 代码证据 | 正式证据 |
| --- | --- | --- |
| 父结果与两个 bundle 精确绑定 | replication module/CLI | run manifest 与 bundle hash |
| 全新 64-root Python/C++ 域一致 | evaluation registry/protocol | Python domain test + CTest |
| 三项同根双座且不可续读 | replication orchestrator | armed marker + sealed reports |
| 机械 direct/OneStep 裁决 | replication verdict tests | terminal report |
| P95/RSS/65 分钟与 Test 隔离 | orchestrator | resource fields + isolation flags |

正式运行前必须在新提交上通过生成材料检查、聚焦 Python 测试、Clang 17
runner 构建和对应协议 CTest，并确认工作树干净、输出根不存在。

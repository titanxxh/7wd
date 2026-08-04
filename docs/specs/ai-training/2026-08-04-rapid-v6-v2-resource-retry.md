# Rapid v6 v2：资源中断重试

状态：已冻结，等待实现与新源提交上的正式运行。

## 唯一目的

Rapid v6 v1 已在提交 `e65f9c23996bac763c6c1a2281f65e4dff534e74`
上完成四代均衡训练，但外部执行会话在第一项 confirmation 完成前终止。
没有任何 evaluation report 被密封，v1 因资源中断有效标记为 `INVALID`，
不是模型强度 `NO-GO`。

v2 只复用 v1 已密封的候选 bundle，不重新训练、不读取或续跑 v1 的
partial scratch，并在全新 root 上原样重试三项 confirmation。唯一变化是
执行进程改由 detached user systemd transient service 承载，避免交互会话
再次终止它。

## 冻结输入

- v1 terminal report / run manifest SHA256：
  `f01fad06470dba2c102bf00adad08354d1411f7373fff67bcc24c3d44091ff6b` /
  `59824feb31ac1913036ca1e32b82b039fe96f00b19508ea14f536f237fa91777`；
- v1 training report / candidate bundle SHA256：
  `f181b16137b7c3069dce3befe0916866cca34ed8ecb0d087c2a5b6b5b3b48c5e` /
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- v1 confirmation armed SHA256：
  `5bcb733135e802053fc5e9731a521152ce255baba1b70ba331960db00b01997a`；
- g0 bundle 仍为
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`；
- v1 的 partial evaluation payload、Rapid v5 比赛 payload、replay heldout、
  Selection、Validation 和 Test 均不得读取。

正式输出只写：

`artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v2`

## 新根域与裁决

Python/C++ protocol 同时登记：

`learner-multigeneration-v2-confirmation = [51584,51616)`。

固定 2 workers、root batch size 1，按以下顺序执行相同 root 的双座互换：

1. candidate vs g0；
2. g0 vs `one_step:v1`；
3. candidate vs `one_step:v1`。

强度和资源门槛与 v1 完全相同：direct overall `>=0.515625` 且两座
均 `>=0.46875`；同根同座 OneStep delta overall `>=0` 且两座均
`>=-0.03125`；所有双方 decision P95 `<=500 ms`，peak RSS `<4 GiB`。

每个 root 都交换座位，不能用约 56.024% 的先手基线制造模型增益。
完整但强度门失败为 `NO-GO`，身份、资源、顺序或 65 分钟截止违约为
`INVALID`。`GO` 仍只授权全新 64-root 独立复现。

## 执行隔离

- 不重新抓 replay、不重新训练、不生成 self-play；
- 只读取 v1 terminal、run manifest、training report、bundle manifest/policy
  和 armed marker，明确拒绝 v1 `evaluations/`；
- 正式进程通过 detached user systemd transient service 启动；
- 运行前必须通过生成材料检查、聚焦 Python 测试、Clang 17 runner 构建和
  protocol CTest，并确认 v2 输出根不存在。

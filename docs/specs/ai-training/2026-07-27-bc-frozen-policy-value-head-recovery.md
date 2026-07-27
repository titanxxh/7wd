# BC 冻结 Policy 表征的 Value 恢复

状态：训练内诊断 No-Go（2026-07-27）

## 问题

联合 Policy+Value BC 已在同一份 v1 `bc_train` 内部诊断域完成 32、128、all
规模与 `1e-4` L2 四条单变量路线。最大规模仍得到 held-out Value MSE
`1.1371288340106005`，差于 train-mean 常数基线
`1.004687655716917`；Policy-only 则在固定第 2 轮通过策略诊断。

本恢复只检验一个新假设：Policy 学到的 256 维表征可泛化，但让 Value 反向修改
全部共享参数会过拟合。先固定 Policy，再只训练同一网络的 257 参数 Value 头。

## 冻结合同

- 输入仅为 `bc-train-diagnostic-v3.json`，manifest SHA256 为
  `bca463f8ae6b825dfa73c5f8fadde91160b4240d1e4ad334b7cbb6212dc7c584`。
- 训练域为 216 局、120 组、25,390 决策；内部 held-out 为 26 局、18 组、
  3,069 决策，全部来自 v1 `bc_train`。
- Policy 阶段沿用 Policy-only 合同：seed `20260714`、Adam `3e-4`、
  batch 1024、gradient clip `0.5`、固定 2 轮，随后将 Value 头清零。
- Value 阶段冻结两个 hidden layer 和 Policy head，只训练 Value head 的
  256 个权重与 1 个 bias；优化器与 batch、clip、seed 不变。
- Value 最多训练 50 轮，以内部 held-out Value MSE 最低者为选中轮；
  相等时取最早轮，连续 5 轮未改善即停止。
- 完整 Policy→Value 过程独立运行两次；history、全部权重和选中轮必须精确相同。
- Value 阶段前后的 hidden 与 Policy head 权重必须逐 tensor 精确相同，
  illegal probability mass 必须为零。

## Go / No-Go

Go 要求选中模型的内部 held-out Value MSE 严格小于用训练集平均回报预测得到的
常数基线，同时满足全部确定性与冻结合同。探针只写 ignored 聚合报告，不产生
候选 checkpoint。

No-Go 时停止，不冻结 v3、不读取新的 replay held-out、不运行 OneStep、PPO、
Validation 或 Test。Go 后另行冻结固定 Value 轮数与 v3 fresh held-out，再做
一次正式 Policy+Value BC；正式 held-out 只允许在两次 train-only 权重锁定后
读取一次。

## Stop Evidence

聚焦 BC 测试 5/5 通过，探针完整独立运行两次且 history、选中轮与全部权重精确
一致。Value 阶段只开放 257 个参数，hidden 与 Policy head 逐 tensor 未改变，
illegal probability mass 为零。

内部 held-out 的最佳结果出现在第 2 轮：Value MSE
`1.0074756153440119`，仍高于常数基线 `1.004687655716917`，超出
`0.0027879596270949947`。训练到第 7 轮触发 patience；训练 MSE 持续下降，
held-out 未越过基线，符合残余泛化误差而非训练失败。

ignored 报告 logical SHA256 为
`6e042378d89eb7e95074e3884e83ac0cd2552b2e4e3361f0f9981e0a706b09c9`，
文件 SHA256 为
`931d76525b391cf8d61d2ce68b4209918645e3ce8210b0005280118a38ec1c0d`，
权限为 `0600`。未创建 checkpoint，未冻结 v3，也未读取 fresh held-out、
OneStep、PPO、Validation 或 Test。

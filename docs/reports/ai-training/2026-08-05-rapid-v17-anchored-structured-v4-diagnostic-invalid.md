# Rapid v17 anchored structured v4：pretrain 诊断 INVALID

状态：`INVALID`；按 v3 同一行为门停止于 residual 前，但本次完整保留了实际
pretrain control，仍没有候选指标。

- source commit：`dacc4173df06de25ddc96f67a11cf9a749dcede9`；invocation：
  `e2afe54314d84dec98405f97e812f482`；
- elapsed：`92.03899539199483` 秒；
- failure SHA256：
  `dc4102216312425d90900b95180c2470a53cd19a435e685022159ed090436c80`；
- private artifact：
  `artifacts/ai-training/rapid-v17-anchored-structured-prototype/seed-20260805-v4/failure.json`。

相对 v2 reference，实际偏差为：

- BGA accuracy：完全相同 `0.4541015625`；NLL 差 `-8.6724758e-6`；
- teacher pairwise loss 差约 `-3.87773e-5`；weighted accuracy 差约
  `+1.78921e-5`；
- teacher top-1 从 `0.23388671875` 到 `0.2333984375`，精确相差一个
  control sample（`1/2048`）。

这排除了实质配方漂移：最大连续偏差低于 `1e-4`，唯一离散变化是一个边界样本。
v5 在任何 residual 证据出现前，将 representation 等价合同固定为连续指标
绝对差 `<=1e-4`、BGA/top-1 accuracy 差 `<=1/2048`；同一 anchored 执行内两次
完整 state hash/metric 仍必须逐 bit 相同。候选训练与选择门不变。

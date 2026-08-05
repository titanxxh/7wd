# Rapid v17 anchored structured v3：pretrain 行为门 INVALID

状态：`INVALID`；representation pretrain 与 control evaluation 完成后、parent 与
residual 构造前被行为等价门停止，没有候选指标。

- source commit：`6bc9c5d469c2ef8ae2955819a20580b4f13970b1`；
- invocation：`e555ad261f624f029b3517b4bfe3aa75`；
- elapsed：`99.43596242299827` 秒；
- failure SHA256：
  `e5c29e82cd51b2b898534b28a297617f0cf100dd61aae030dc21f237f4101ee9`；
- failure：`anchored pretrain behavior differs`；
- private artifact：
  `artifacts/ai-training/rapid-v17-anchored-structured-prototype/seed-20260805-v3/failure.json`。

v3 正确证明差异超过预注册 `1e-5` 容差，但失败载荷只写了原因，没有写实际
control 数值，无法判断差异规模或离散 accuracy 是否漂移。不得据此放宽门。
v4 只把实际 pretrain control 序列化进同一异常/failure artifact；模型、训练、
门、容差、时限与所有输入不变，从新 clean commit/output root 精确重放。

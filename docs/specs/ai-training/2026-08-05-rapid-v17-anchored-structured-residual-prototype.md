# Rapid v17：基线锚定的结构化 logit residual 原型

状态：v1 为启动 import `INVALID`；v2 在 residual 前被不可移植的跨脚本逐 bit
pretrain hash 门判 `INVALID`；v3 的 pretrain 行为门失败且遗漏实际数值；v4
证明差异仅为连续指标 `<3.9e-5` 与一个 top-1 样本。四次均没有候选指标。v5
按预注册容差完成两次逐字段精确复现，64-update endpoint 已通过全部 teacher、
accuracy、KL 与改动率门，但 BGA NLL 增量 `0.0024301` 超过冻结上限 `0.002`，
因此为 `NO-GO`。不授权 audit payload、新强度 root 或正式候选。证据见
`docs/reports/ai-training/2026-08-05-rapid-v17-anchored-structured-v1-import-invalid.md`
与
`docs/reports/ai-training/2026-08-05-rapid-v17-anchored-structured-v2-pretrain-invalid.md`、
`docs/reports/ai-training/2026-08-05-rapid-v17-anchored-structured-v3-behavior-invalid.md`、
`docs/reports/ai-training/2026-08-05-rapid-v17-anchored-structured-v4-diagnostic-invalid.md`
与
`docs/reports/ai-training/2026-08-05-rapid-v17-anchored-structured-v5-no-go.md`。

## 决策

Structured v2 用 65,536 个 expert labels 冷启动后，BGA control 只有 NLL
1.44518 / accuracy 45.41%，但 64 个 preference updates 把 OneStep pairwise loss
降低约 28%、accuracy 提高约 13.5pp。失败边界很明确：表示能学习动作关系，但
不应重新学习已有 Rapid v6 的完整行为；50/50 preference 又会遗忘 BGA。

本原型保持 Rapid v6 policy 完全冻结，只学习一个结构化 logit residual：

```text
candidate_logits = v6_logits + 0.25 * tanh(raw_scale) * structured_logits
```

非法动作的 structured logit 在相加前置零，最终 legal mask 再 fail-closed。
`raw_scale=0` 时 eager 与发布用 TorchScript 的 candidate/v6 logits/value 必须
逐位相同；compiled 训练指标始终相对另行加载的 parent 计算，不拿编译融合的舍入
误差冒充 residual。它与 Rapid v13 的
同构 dense 参数公式 `theta_v6 + (theta_v11-theta_g0)` 不同：这里 parent 永不
修改，新增模块按当前 state、action family/argument/material 动态产生函数空间
residual，并可作为同一 forward seam 内的深模块独立验证。

## 冻结身份与表示预训练

- parent Rapid v6 bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- parent model state：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- wrapper architecture：`anchored-structured-residual-v1`；
- structured architecture：`structured-action-policy-v2`；
- action descriptor：
  `55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`；
- maximum residual scale：`0.25`。

每次 repetition 都从 seed `20260805` 重做 Structured v2 的 256-update、batch
256 BGA pretrain，不读取或复用 v2 权重文件。v2 的跨脚本 state hash
`2efbef2a…688bf2` 只作来源记录，不作不同 `torch.compile` call graph 间的逐 bit
合同。每次必须复算并匹配 v2 冻结 control 行为：BGA NLL/accuracy
`1.4451769590 / 0.4541015625`，teacher pairwise loss/accuracy/top-1
`0.8482882383 / 0.4701795278 / 0.23388671875`；连续指标绝对差 `<=1e-4`，
BGA/top-1 accuracy 差 `<=1/2048`。anchored 脚本内两次 repetition 的 pretrain
state hash 与 metric 仍必须彼此逐 bit 相同。

随后装入 frozen v6 parent 并将 `raw_scale` 置零。Parent 所有参数
`requires_grad=false`；第一 residual step 只打开 scale gradient，scale 非零后
structured 参数才收到梯度。TorchScript 必须与 eager 精确一致。

## 冻结历史输入与 baseline

只读已经消费过的 development 输入：

- demonstration：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- BGA split：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- v15 preference update/control：
  `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34`。

固定 2,048 BGA + 2,048 preference control 上，v6 baseline 已只读复核为：

- BGA NLL `1.0447920635342598`，accuracy `0.63818359375`；
- teacher pairwise loss `1.0159804155772054`，pairwise accuracy
  `0.48966374503730353`，top-1 `0.22705078125`；
- candidate reference KL/argmax changed 在 scale 0 时均为零。

只允许读取 BGA/preference `update/control` payload 与全 partition 的冻结身份/计数
元数据。Audit payload、recovery supervised heldout、strength payload/root、
Selection、Validation、Test 必须未读；不重抓 replay、不生成新逻辑对局、不读取
终局 target。

## 冻结 residual 训练

两次 repetition 完全重做，除时间/peak memory 外逐字段与 state hash 必须一致：

1. 表示预训练：256 updates、batch 256、AdamW `3e-4`、betas `0.9/0.95`、
   weight decay `1e-4`、gradient clip `1.0`；
2. residual：fresh AdamW，64 updates；每步 128 BGA expert + 128 preference，
   structured 参数 LR `1e-4`、raw scale LR `0.05`（无 weight decay）；
3. objective 固定为
   `0.5*expert_CE + 0.5*pairwise_preference + 4*KL(v6||candidate)`；
4. endpoint 固定为 `1/2/4/8/16/32/64`；CUDA FP32/TF32、deterministic
   algorithms、`torch.compile(fullgraph=True)`。

反馈时限：第一 repetition 的 pretrain 64 必须在 45 秒内、整个第一 repetition
必须在 180 秒内、双重复总计必须在 480 秒内；脚本任一超时自动 `INVALID`。

## 机械门

每个 endpoint 相对上述 v6 baseline 必须同时满足：

- teacher pairwise loss 至少降低 2%；
- teacher pairwise accuracy 至少提高 0.5pp，top-1 不下降；
- BGA NLL 增量 `<=0.002`，accuracy 下降不超过 0.25pp；
- BGA 与 teacher `KL(v6||candidate)` 各 `<=0.02`；
- teacher argmax changed 位于 `[0.01,0.10]`。

合格 endpoint 按更低 teacher loss、更高 pairwise accuracy、更小 update 机械选定。
两次 repetition 精确一致且至少一个 endpoint 合格才为 `GO`，否则 `NO-GO`。

原型 `GO` 只授权另写正式 Rapid 票：冻结 selected endpoint、组合 TorchScript/
bundle validator、C++ parity、资源门和全新 screen/confirmation/replication 根域。
Prototype 权重不得复用，不能直接进入 strength 或 #33 后半链。

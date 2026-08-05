# Rapid v17：结构化状态与动作条件策略原型

状态：v1 执行因反馈时延门失败而 `INVALID`；没有产生模型指标，不构成
`GO/NO-GO`。详见
`docs/reports/ai-training/2026-08-05-rapid-v17-structured-action-prototype-v1-latency-invalid.md`。
不授权任何新 audit 或强度 root。

## 决策

Rapid v8–v15 都继续使用 `dense-resmlp-v1`：把 `18,134` 个包含 categorical ID、
183 个 material placement 与最多 1,207 个可见事件的字段直接送入 dense linear，
再以一个独立 4,512-way linear head 输出动作。残局价值原型证明 OneStep oracle
本身具有强终局信号，但同一 dense 表示无法跨 game/generation/actor 蒸馏；v15
也只把全动作 preference accuracy 提高约 1.2pp，随后双座强度失败。

本原型只检验表示假设，不生成正式候选：保持现有部署 seam
`(information_state, legal_mask) -> (logits, actor_value)` 不变，在模块内部：

- 分离 138-wide header、183×6 placement 与 1,207×14 visible event；
- 对 material slot、zone、owner、flags、event kind/actor/action/material 使用字段
  embedding，并把事件按固定 16 个时间 bin 聚合；
- 从规范 action schema 生成 42 个 family、最多四个 argument 与 material link；
- action argument 保留有符号原值，以 padding `0`、value offset `16`、
  vocabulary `128` 编码；
- 由共享 action embedding 与 state context 点积产生 4,512 个 logits，并把动作
  指向的当前 material placement 作为额外 interaction；
- 继续用 legal mask fail-closed；本原型 value 恒为零。

模型 architecture 固定为 `structured-action-policy-v1`，action descriptor SHA256
固定为
`55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`。
Dense 与 structured 是同一既有 seam 的两个 adapter；C++ runner、搜索、UI 和
评测协议在本原型中都不修改。

## 冻结历史输入

只读 Rapid v15 已消费的 development 分区，不取得任何新证据域：

- demonstration corpus：1,375 games / 457 groups / 165,297 decisions，manifest
  SHA256
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- BGA historical split：329 update / 64 control / 64 audit groups，manifest SHA256
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- v15 preference update/control：102,588 rows / 1,013,249 preference entries，
  manifest SHA256
  `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34`。

只允许读取 BGA `update/control` 与 preference `update/control` 的 payload。
既有 split/index manifest 含全部 partition 的身份与计数元数据，因此会读取该
冻结元数据；BGA/preference `audit` 样本 payload、recovery supervised heldout、
任何 strength payload/root、Selection、Validation 和 Test 必须保持未读。本原型
不重抓 replay、不生成新逻辑对局，也不读取终局 payload 作为 value target。

## 冻结训练

两次完整 repetition 都用 seed `20260805` 从同一初始化开始：

1. expert warm-start：1,024 updates、batch 512、AdamW `3e-4`、betas
   `0.9/0.95`、weight decay `1e-4`、gradient clip `1.0`；
2. preference phase：fresh AdamW `1e-4`，256 updates；每步 256 个 BGA expert
   与 256 个按 generation 等分的 v15 preference rows；loss 为
   `0.5 * expert CE + 0.5 * pairwise preference`；
3. 固定 endpoint 为 16/32/64/128/256；control 使用固定 4,096 BGA samples 与
   4,096 preference rows；
4. CUDA FP32/TF32 与 deterministic algorithms，forward 使用
   `torch.compile(fullgraph=True)`；两次 repetition 除时间/peak memory 外必须
   逐字段、model-state hash 精确一致。

## 机械门

Expert warm-start 必须同时满足 historical BGA control NLL `<=1.15`、accuracy
`>=0.60`。每个 preference endpoint 相对 warm-start 必须同时满足：

- teacher pairwise loss 至少降低 5%；
- teacher pairwise accuracy 至少提高 2pp；
- teacher top-1 accuracy不下降；
- BGA NLL 增量 `<=0.01`；
- BGA accuracy 下降不超过 0.5pp。

合格 endpoint 依次按更低 teacher pairwise loss、更高 pairwise accuracy、较小
update 机械选出。两次完整 repetition 精确一致且至少一个 endpoint 合格才为原型
`GO`；否则为 `NO-GO`。

原型 `GO` 只授权撰写一张新的正式 Rapid v17 票：冻结唯一训练 recipe、bundle
architecture/validator、TorchScript/C++ parity 和全新的 screen/confirmation/
replication 根域。它不允许复用本原型权重、读取 audit 或直接进入强度评测。

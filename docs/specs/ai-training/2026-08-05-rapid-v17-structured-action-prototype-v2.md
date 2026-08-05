# Rapid v17：结构化状态与动作条件策略原型 v2

状态：已执行并机械判定 `NO-GO`；不授权任何新 audit 或强度 root。新鲜证据见
`docs/reports/ai-training/2026-08-05-rapid-v17-structured-action-prototype-v2-no-go.md`。

## v1 后的唯一变更理由

v1 在 clean commit 上连续计算 510 秒仍未到首个 256-update 打点，因快速反馈时延
门被机械停止并判 `INVALID`；没有看到任何训练/control 指标。新鲜分段测量证明
取样和搬运分别只占 0.070/0.237 秒（八个 batch 512），而完整前反向稳定耗时
3.479 秒/update。v2 只依据这个运行时证据缩短探针，并不依据模型效果调参。

## 冻结模型

部署 seam 继续是
`(information_state, legal_mask) -> (logits, actor_value)`；模型 architecture
固定为 `structured-action-policy-v2`：

- 完整读取 138-wide header 与全部 183×6 projected placement；材料关系按
  placement 的 material ID 匹配，绝不把排序后的行号当材料 ID；
- 对全部最多 1,207 条可见事件计算 signed-log mean/max、event-kind/action-family
  frequency 与 log event count，保留完整历史的低成本摘要；
- 对最近 256 条可见事件做 material/zone/owner/flags/kind/actor/action embedding，
  以前置 padding 对齐为 16×16 个时间 bin；
- 规范 action schema 生成 42 个 family、最多四个 argument 与 material link；
  有符号 argument 使用 padding `0`、value offset `16`、vocabulary `128`；
- 共享 action embedding 与 state context 点积输出全部 4,512 logits，当前 material
  placement 提供按 argument role 的动态 interaction；
- legal mask fail-closed，prototype value 恒为零。

Action descriptor SHA256 固定为
`55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`。
模型参数量固定为 953,606。Dense 与 structured 仍只是同一外部 seam 的两个
adapter；C++ runner、搜索、UI 与评测协议不修改。

## 冻结历史输入与隔离

只读取已经消费过的 development 数据：

- demonstration manifest：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- BGA split：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- v15 preference update/control index：
  `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34`。

允许读取 split/index 全 partition 的身份/计数元数据，但 payload 只允许 BGA 与
preference 的 `update/control`。Audit payload、recovery supervised heldout、
strength payload/root、Selection、Validation、Test 全部保持未读；不重抓 replay、
不生成新逻辑对局、不使用终局 payload 作 value target、不复用 v1 权重。

## 冻结训练与反馈时延

两次完整 repetition 均从 seed `20260805` 的相同初始化开始：

1. expert warm-start：256 updates、batch 256、AdamW `3e-4`、betas
   `0.9/0.95`、weight decay `1e-4`、gradient clip `1.0`；
2. preference phase：fresh AdamW `1e-4`、64 updates；每步 128 BGA expert +
   128 preference rows，loss=`0.5*expert CE + 0.5*pairwise preference`；
3. endpoint 固定为 8/16/32/64；control 固定 2,048 BGA + 2,048 preference，
   chunk 256；所有 compiled shape 因而统一为 batch 256；
4. CUDA FP32/TF32、deterministic algorithms、
   `torch.compile(fullgraph=True)`；两次 repetition 除时间/peak memory 外逐字段及
   model-state hash 必须完全相同；
5. 第一 repetition 的 64-update 进度必须在启动后 45 秒内出现，warm-start control
   必须在 180 秒内出现，总运行必须在 8 分钟内结束；任一超时立即停止并判
   `INVALID`，不等待成长训练。

只测时延的资格检查（真实 update batch、未计算 control/选择指标）得到：compile+
首步 `8.279312054997717` 秒，随后 7 步 `2.3313553129992215` 秒（约
0.3331 秒/update），peak CUDA allocation `568,843,264` bytes。因此上述反馈门在
DGX Spark 上有可执行余量；该基准不是模型效果证据。

## 机械效果门

Warm-start 必须同时满足 historical BGA control NLL `<=1.15`、accuracy
`>=0.60`。每个 preference endpoint 相对 warm-start 必须同时满足：

- teacher pairwise loss 至少降低 5%；
- teacher pairwise accuracy 至少提高 2pp；
- teacher top-1 accuracy 不下降；
- BGA NLL 增量 `<=0.01`；
- BGA accuracy 下降不超过 0.5pp。

合格 endpoint 按更低 pairwise loss、更高 pairwise accuracy、更小 update 机械
选择。两次 repetition 精确一致且至少一个 endpoint 合格才为 `GO`，否则
`NO-GO`。`GO` 只授权撰写正式 Rapid v17 票并冻结唯一新训练 recipe、bundle
validator、TorchScript/C++ parity 与全新 screen/confirmation/replication 根域；
不得复用 prototype 权重或直接进入强度评测。

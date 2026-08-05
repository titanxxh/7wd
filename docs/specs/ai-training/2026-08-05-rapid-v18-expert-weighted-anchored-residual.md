# Rapid v18：expert-weighted anchored structured residual

状态：实现和 20 项相关合同测试通过；正式 v1 双 repetition 逐字段精确复现，
update 32/64 均通过全部机械门并按冻结排序选择 update 64，故原型为 `GO`。
Strength、Selection、Validation、Test 仍未读；只授权下一张 bundle 与正式 strength
预注册票。证据见
`docs/reports/ai-training/2026-08-05-rapid-v18-expert-weighted-anchored-go.md`。

## 决策依据

Rapid v17 v5 的两次 repetition 精确一致。64-update endpoint 相对 frozen Rapid
v6 将 teacher pairwise loss 降低 `6.2062%`、weighted accuracy 提高
`1.4802pp`、top-1 提高 `0.78125pp`，BGA accuracy 也提高 `0.5371pp`；唯一失败
是 BGA NLL 增量 `0.0024301`，比冻结上限 `0.002` 多 `0.0004301`。

这不是动作排序或表示能力失败，而是专家概率校准近失。v18 只把 residual objective
中的 expert/preference mixture 从 `0.5/0.5` 改为 `0.625/0.375`：把总单位权重
的 `1/8` 从 preference 移到 expert，使两项梯度比从 `1:1` 变为 `5:3`。选择该值
仅依据 v17 在 teacher loss 门上仍有 `4.2062pp` 改善余量；不做 coefficient sweep，
也不读取 control 后重选权重。

## 冻结身份与唯一变量

以下与 Rapid v17 v5 完全相同：

- parent bundle `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- parent state `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- wrapper `anchored-structured-residual-v1`、structured model
  `structured-action-policy-v2`、maximum scale `0.25`；
- action descriptor `55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`；
- demonstration/BGA split/preference hashes 分别为 `d60bb46b…daed1`、
  `dcea2713…25dd`、`ef063cb6…26b34`；
- seed `20260805`、CUDA FP32/TF32 deterministic algorithms、
  `torch.compile(fullgraph=True)`；
- 每次 repetition 从同一初始化重做 256-update、batch 256 structured BGA
  pretrain；行为容差与同一 run 双重复逐 bit 合同不变；
- residual 64 updates，每步 128 BGA + 128 preference，structured LR `1e-4`、
  raw scale LR `0.05`、AdamW betas `0.9/0.95`、weight decay `1e-4`、clip `1.0`；
- endpoint `1/2/4/8/16/32/64`，双 repetition，总时限 `480` 秒。

唯一训练变量是：

```text
v17 = 0.500 * expert_CE + 0.500 * pairwise_preference + 4 * KL(v6 || candidate)
v18 = 0.625 * expert_CE + 0.375 * pairwise_preference + 4 * KL(v6 || candidate)
```

Batch composition 不变，防止把样本量与 loss coefficient 混成两个变量。新 contract
固定为 `rapid-v18-expert-weighted-anchored-prototype-v1`，teacher sampler stream
固定为 `rapid-v18-expert-weighted-anchored:teacher-update`。不得暴露 coefficient CLI。

## 输入隔离

只允许读取既有 BGA/preference `update` 与 `control` payload 及全部 partition 的身份/
计数元数据。Audit payload、recovery heldout、strength payload/root、Selection、
Validation、Test 不得读取；不得重抓 replay、生成新逻辑对局或读取终局 target。

输出使用新的私有目录：
`artifacts/ai-training/rapid-v18-expert-weighted-anchored-prototype/seed-20260805-v1/`。
必须从 clean implementation commit 启动，失败目录不得覆盖或复用。

## 不变机械门

每个 endpoint 仍相对独立加载的 frozen v6 baseline 同时满足：

- teacher pairwise loss 至少降低 `2%`；
- teacher pairwise accuracy 至少提高 `0.5pp`，top-1 不下降；
- BGA NLL 增量 `<=0.002`，accuracy 下降不超过 `0.25pp`；
- BGA 与 teacher `KL(v6||candidate)` 各 `<=0.02`；
- teacher argmax changed 位于 `[0.01,0.10]`。

两次 repetition 排除时间/显存后必须逐字段与 state hash 一致。合格 endpoint 仍按
teacher loss 更低、pairwise accuracy 更高、update 更小机械选择；至少一个 endpoint
合格才为 `GO`。阈值、排序和 endpoint 不因 v17 近失而变化。

## 决策边界

- `GO`：只授权冻结 selected endpoint，新增 bundle/TorchScript validator 与正式
  Rapid strength 预注册；prototype 权重不得直接进入 strength 或 #33 放大链。
- `NO-GO`：关闭本次 expert-mixture 单变量，不重跑其他 coefficient，不以 control
  最优 endpoint 作后处理缩放。
- `INVALID`：仅当代码、环境、时限或复现合同失败时允许原合同从头重跑；不得保留
  已训练 state。

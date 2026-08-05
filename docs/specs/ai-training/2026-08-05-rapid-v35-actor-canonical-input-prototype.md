# Rapid v35：行动玩家规范输入原型

状态：**CLOSED / DEVELOPMENT NO-GO**。

正式结果见
[`docs/reports/ai-training/2026-08-05-rapid-v35-actor-canonical-input-no-go.md`](../../reports/ai-training/2026-08-05-rapid-v35-actor-canonical-input-no-go.md)。
source `aabdb499c9ceb694e7e83f25dd0ede35e961ebca` 上两次 raw/canonical 训练与
control 评价逐 bit 一致；canonical accuracy 仅提高约 `0.105pp`，同时 overall 与
两个 actor 的 NLL 都变差，机械判定 NO-GO。audit、recovery heldout、fresh strength、
Selection、Validation、Test 保持未读；本表示不得产生训练票、candidate 或 Rapid Seed。

## 问题与边界

Rapid v1–v34 反复出现 seat/actor 不稳定，但已消费 BGA control 上的 g0 专家动作
accuracy 对 actor 0/1 近似相同，因此绝对玩家编码不是已确认 bug。v35 只检验一个新的
表示假设：让同一 dense policy 以 self/opponent 语义共享两个行动玩家的样本，能否在
完全相同训练预算下提高未参与 update 的历史 BGA policy 泛化。

本原型不生成完整游戏强度结论、teacher、bundle、candidate 或 Rapid Seed。监督 GO
只授权另写一张 actor-canonical multigeneration 训练票并使用新的 strength root；
NO-GO 则关闭该表示，不得按 actor、先后手或 age 过滤数据挽救。

## 行动玩家规范输入合同

官方 `InformationStateString/Tensor`、C++ state、schema version、action registry、
legal action ID/mask 和评测座位全部保持原样。模型内部 adapter 从 tensor header
`player+1` 识别 viewer：player 0 输入逐元素不变；player 1 输入只交换下列绝对
玩家字段，使 viewer 成为 self/player 0：

- header：viewer `1<->2`，current/pending-node actor `5<->6`，game/age-start、
  terminal winner 与 pending-turn actor `4<->5`；
- header 的 p0/p1 coins、Astarte coins、六格 senate influence、senate reserve
  成对交换；
- 183 个 placement 的 owner `2<->3`；
- 1,207 个 visible event 的 actor `4<->5`、owner `2<->3`。

padding、invalid/chance/no-owner code 及其他字段必须保持不变。conflict position 以
game-start player 为轴，随 game-start code 一起重解释而不反号。adapter 必须确定、
幂等、保 dtype/device、TorchScriptable；eager/TorchScript 必须逐 bit 一致，真实
Inductor compiled legal logits 相对 eager 的最大绝对误差不得超过 `1e-5`，且 argmax、
actor value 与全部 illegal masked logits 必须逐 bit 一致；
不得读取隐藏状态或训练/对局 outcome。

architecture 仅用于原型，固定为 `actor-canonical-dense-resmlp-v1`，其 backbone 与
`dense-resmlp-v1` 参数和外部 seam
`(information_state, legal_mask) -> (logits, actor_value)` 完全相同。
规范输入合同 SHA256 固定为
`1e09338517a17af0f9e7ded4edb058eac819e7f4ca979567ad9d8859e51bfef4`。

### 正式运行前的机械资格修正

在未完成任何训练 update、未比较 raw/canonical 效果、未写正式 artifact 时，真实
Inductor 资格检查发现三项纯运行时事实：PyTorch 2.9 的 Inductor 仍读取旧
`allow_tf32`，与新 `fp32_precision` setter 混用会在编译期报错；compiled joint graph
会给虽不参与 loss 的 value head materialize 零梯度；同一 initial model 的 compiled
legal logits 与 eager 最大绝对误差为 `8.344650268554688e-7`，同时 TorchScript、
argmax、value 与 illegal mask 都逐 bit 相同。

因此正式实现只使用旧 API 将 TF32 设为 false；compiled training 通过不执行 value
head 的 policy-only adapter，并继续由既有 guard 证明 value 参数没有 gradient；parity
门冻结为上文的 `1e-5`。这些修正不改变 tensor 变换、模型参数、样本、optimizer、
效果阈值或 control-before-audit 边界。

同一资格阶段随后以正式 batch 2,048 完成 raw 前 32 updates：首进度
`17.9586429080 s`、资格进程总计 `18.0306368520 s`、peak CUDA
`650,852,864 B`，未执行 control evaluation。它只证明 `<60 s` 首反馈和
`<1200 s` 总预算有容量，不构成表示效果证据。

## 冻结历史输入与隔离

只允许读取已消费 development 数据，不重抓 replay：

- demonstration corpus：1,375 games / 457 groups / 165,297 decisions，semantic/file
  SHA256 `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53`；
- BGA split：329 update / 64 control / 64 audit groups，118,347 / 27,686 /
  19,264 decisions，semantic/file SHA256
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd` /
  `1d26da4c5a2987296a4dd2e9d781c75b79f7d27a4c4e081173c2ed94d176dd31`。

split/index manifest 的全 partition 身份与计数元数据可读；训练只读 update payload，
control 只用于冻结门。只有 control 全过后才允许一次读取 audit payload，且不得据此
改参数或门。

recovery supervised heldout、任何旧/新 strength payload/root、self-play outcome、
Selection `[60000,60511]`、Validation `[60512,61535]`、Test `[40000,48191]` 均保持
未读。不停止或修改 vLLM、ComfyUI。

## 冻结双臂训练

固定 image `seven-wonders-duel-dgx:25.11-v1`，image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`，
run seed `20260805`，CUDA FP32、TF32 disabled、deterministic algorithms、
`torch.compile(fullgraph=True)`。

两次完整 repetition 各自运行 raw 与 canonical 两臂：

1. 两臂从相同 `dense-resmlp-v1` 参数字节开始，value head 固定为零；
2. 两臂逐 step 消费同一组 update references，sampler stream
   `rapid-v35-actor-canonical:update`；
3. 训练固定 256 updates、batch 2,048、AdamW `3e-4`、betas `0.9/0.95`、weight
   decay `1e-4`、gradient clip `1.0`，只优化 expert action CE；
4. raw 直接读取官方 tensor；canonical 只通过上述 adapter；不做 augmentation、
   重采样、actor reweight、先后手 reweight、early stop 或 endpoint 选择；
5. 每个 repetition 都重建 sampler、两臂模型、optimizer、compiled graph 和统计；
   除时延/资源外，两次 repetition 的 references、endpoint 参数 hash、全部 metric 与
   gates 必须逐 bit 一致。

训练启动后 60 秒内必须输出首个 32-update progress，总时限 1,200 秒；超时为
`INVALID`，不得缩短训练后解释为 NO-GO。

## 冻结评价与机械门

每个 arm endpoint 对 control/audit 的全部 decision 逐条评价 expert action NLL 与
top-1 accuracy，等权汇总 overall、actor 0/1 及有支持的
`actor × (game_start_player == actor)` cell。迁移语料把先手规范为 engine player 0，
因此冻结支持为 control `actor0/先手=14,157`、`actor1/后手=13,529`，audit 分别为
`9,683/9,581`；`actor0/后手`、`actor1/先手` 必须精确为结构零，不得伪造样本或从中
计算指标。合法 mask 在 adapter 前后必须逐元素一致。

一个 partition 只有同时满足下列条件才通过：

- canonical overall NLL 至少比 raw 低 `0.010`；
- canonical overall accuracy 至少比 raw 高 `0.005`；
- actor 0 与 actor 1 各自 NLL 至少低 `0.005`，accuracy 均不低于 raw；
- 两个有支持的 actor/先后手 cell 的 NLL 均不比 raw 高 `0.002`，accuracy 下降均不超过
  `0.0025`；
- canonical 的 actor accuracy gap 不超过 raw gap 加 `0.0025`；
- 样本覆盖、有限数值、zero value、illegal mask 和 tensor/input identity 全部通过。

先机械判 control；失败即 `NO-GO` 并保持 audit payload 未读。control 通过后只打开
一次 audit，并原样应用同一门。两次 repetition 逐 bit 一致、control 与 audit 都通过
才为 `GO`；合同/身份/重复性/资源错误为 `INVALID`。

正式输出固定为
`artifacts/ai-training/rapid-v35-actor-canonical-input/development-v1/report.json`，
目录/文件 mode `0700/0600`，不得保留权重或训练 payload。报告必须记录 source/image、
输入 semantic/file hash、两个 repetition、分区是否读取、CUDA/RSS/cgroup peak、首反馈
与总时延、隔离状态、semantic/file SHA 和机械 verdict。

## 需求到证据

| 需求 | 代码证据 | 新鲜验证 |
| --- | --- | --- |
| 字段交换精确且幂等 | `actor_canonical.py` | synthetic 全字段、padding/invalid、real pyspiel states |
| 官方 tensor/action/mask 不变 | adapter 为 model-internal clone | 原 tensor/string 前后 hash、mask exact |
| eager/TS/compile 一致 | canonical model adapter | 聚焦 parity + 正式 CUDA compiled run |
| 同初始化/样本/预算双臂 | v35 probe report identity | 两次 model/reference hash 与 256-step count |
| control-before-audit 隔离 | lazy partition loader | 报告 read partitions 与门控测试 |
| 不产生强度结论或候选 | report schema/exit contract | `candidate_use=forbidden`、fresh roots false |

正式运行前必须在干净提交上通过 v35 聚焦测试与全部 `test_neural_search_*.py`；报告只由
该提交上的空输出新运行生成。

### 第一次正式尝试的 INVALID 修正

source `3b7c233` 的第一次正式尝试完成 repetition 1 两臂训练后，在输出任何
raw/canonical 效果指标前因四格中存在空 cell 而 fail-closed；building 目录已清空，
audit 未读。随后只读取官方 tensor header 统计身份，确认 update/control/audit 的
`actor0/后手` 与 `actor1/先手` 均为 0，另外两格计数分别为
`59,552/58,795`、`14,157/13,529`、`9,683/9,581`。本修正只把结构零改为身份门并
保留两个 actor 的原效果门；不读取或修改模型效果、训练、阈值或隔离边界。修正提交后
必须继续从空 output root 重跑完整双重复。

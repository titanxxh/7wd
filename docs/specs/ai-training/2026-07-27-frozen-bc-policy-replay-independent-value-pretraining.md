# 冻结 BC Policy 的 replay 独立 Value 预训练

状态：v5 实测 No-Go（2026-07-27）

## 问题

联合 replay Policy+Value、冻结 Policy 表征只训练 257 参数 Value head，以及
独立 Value encoder 的 256/1024 局 self-play 训练均未通过泛化门禁。尚未检验
的单一组合是：让独立 Value encoder 先从专家 replay 的状态与终局结果学习，
再零样本迁移到冻结 Policy 自己的 fresh self-play 分布。

本诊断只回答 replay train 标签能否为独立 Value 表征提供可迁移初始化；不做
self-play fine-tune，不读取 replay held-out，也不按结果选择 epoch。

## 冻结输入

- parent BC checkpoint ID:
  `4435173fd0fa1eb5c3c2d325e711cbf831a89830d25b6e11de0ca103ff6728ba`
- parent manifest file SHA256:
  `04381caad2269a2d9963dc167526dd887ccf19ab5ab7f0d53ea618a65fcf51b1`
- parent weights logical SHA256:
  `1e7b32107dbdd56b8606af1b65b714fbfafa3e0425f7fb85252016c7dde694f1`
- rollout Policy ID: `4914860131201195701`
- canonical corpus manifest logical SHA256:
  `8d89bf908046e2f27d1b354ff35a93a09ea76ed65e78b0c220103fa624c624ad`
- canonical corpus manifest file SHA256:
  `fb1d10b99b5209d99a9057971808579909747f82d51c393cf368444113e34473`
- canonical dataset SHA256:
  `48d6b38ece229eefa346b1995e896b7e9e9871e7f939e1faecfae17feb491c48`
- replay train：242 局、138 matchup groups、28,459 decisions
- fresh self-play eval：update `900005`、game indices `0–255`、256 局
- master seed：`20260714`

updates `900001`–`900004` 已消费且禁止复用；`900005` 在本合同冻结前未读取。
只加载 manifest 指定的 `bc_train` game files；`bc_holdout` 仅允许读取已公开的
manifest 元数据，内容加载次数必须为零。

## 固定模型与训练

Policy 使用 parent 的 `signed_log1p → 256 → 256 → 4512` 路径，全部权重位级
冻结。Value 使用独立的 `signed_log1p → 256 → 256 → 1 → tanh` 路径：
两个 hidden layer 从 parent 精确复制，末端 Value head 保持 parent 的全零
初始化，只训练该路径的 4,708,609 个参数。

replay 每条真实专家决策使用 actor 视角的 `target_return ∈ {-1, 0, 1}`。复用
`PpoLearner.update(..., value_only=True)` 的 Adam `3e-4`、batch 1024、
固定 4 optimizer epochs、value coefficient `0.5` 与 gradient clip `0.5`；
预期 112 optimizer steps。不改变宽度、正则、学习率、batch 或 epochs。

fresh self-play 的两个座位使用同一冻结 Policy，记录全部玩家决策，不使用
history opponent；Value 输出不参与动作采样。

## Go / No-Go

replay train 与 fresh self-play eval 各自按座位从本 split 估计最优常数预测。
eval 常数只用于最终指标，不选择权重或 epoch。训练后的 Value 必须在两个 split
上分别同时满足：

- decision-micro MSE 严格低于 split-local seat-constant baseline；
- game-macro MSE 严格低于 baseline；
- seat 0 decision-micro MSE 严格低于 baseline；
- seat 1 decision-micro MSE 严格低于 baseline。

八项全通过才为 Go，否则为 No-Go。

## 复现与边界

完整“加载 parent 与 replay train、构造独立 Value、固定训练、采集并评估
fresh self-play”独立运行两次。两次训练 history、eval rollout manifest、
指标与最终权重必须精确相同；Policy 权重必须逐 tensor 不变，illegal
probability mass 必须为零。

只写 ignored、`0600` 的匿名聚合报告
`artifacts/ppo/bc-replay-independent-value-pretrain-v1.json`，不产生
checkpoint。本阶段不读取 replay held-out、OneStep、Validation 或 Test，
不运行 PPO，也不做 self-play Value fine-tune。只有 Go 后才另行冻结正式
replay-pretrain → self-play-finetune checkpoint 合同。

## 新鲜证据

正式命令：

```text
systemd-run --user --scope --quiet --property=MemoryMax=40G \
  taskset -c 0-23 env \
  PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  .venv/bin/python -m tools.ai.train_ppo \
  --build-dir /tmp/seven-wonders-duel-clang \
  --output artifacts/ppo/bc-replay-independent-value-pretrain-v1.json \
  --self-play-value-probe-from-bc artifacts/ppo/bc-policy-only-recovery-v1 \
  --replay-independent-value-pretrain \
  --torch-threads 16
```

两次完整运行精确一致。replay train 为 242 局、28,459 decisions；fresh
self-play eval 为 256 局、31,625 decisions。Policy ID
`4914860131201195701` 与所有 Policy tensor 保持不变，只训练 4,708,609 个
Value 参数；4 epochs 共 112 optimizer steps，illegal probability mass 为
`0.0`，replay held-out content loads 为 `0`。

| split / metric | Value MSE | split-local seat constant MSE | gate |
|---|---:|---:|---|
| replay train decision-micro | 0.5991499380617328 | 0.9797346983463198 | pass |
| replay train game-macro | 0.6234715253753830 | 0.9783082805866165 | pass |
| replay train seat 0 | 0.6057679029984760 | 0.9698057162032526 | pass |
| replay train seat 1 | 0.5923781216722441 | 0.9898945049711715 | pass |
| eval decision-micro | 1.2720452429572222 | 0.9892577636535557 | fail |
| eval game-macro | 1.2730674206656611 | 0.9912060683991754 | fail |
| eval seat 0 | 1.2475346256854618 | 0.9912879432367484 | fail |
| eval seat 1 | 1.2964923892943430 | 0.9872328412776458 | fail |

replay train 四项全过但 fresh self-play 四项全败，因此为 No-Go。独立 Value
能拟合专家 replay 的终局标签，但该表征不能零样本迁移到冻结 Policy 的轨迹
分布；不创建 checkpoint，也不追加 self-play fine-tune。

- 相关测试：81/81 通过（109.460 秒）
- report canonical SHA256:
  `d78535e17f4427b1d0178ec087a36d98404550557761da06bd3a54b40bda83de`
- report file SHA256:
  `840164245bc001987129f555b4d7ef7671e355a1e68e980fc874599efd4111b8`
- final Value weights logical SHA256:
  `b9611949f5056c467d9751c5b7f2123c670c378ec23876444f04e94d750e3a8d`
- eval rollout manifest SHA256:
  `01c6f986788c74afd0fa626920e604f35b1eb05c775cc8c9a7f7ad2ecf25fb68`

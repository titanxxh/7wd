# 冻结 BC Policy 独立 Value 的四倍自博弈训练规模

状态：v4 实测 No-Go（2026-07-27）

## 问题

独立 Value encoder 在 256 局 train 上四项全部胜过 seat-constant baseline，
但在 256 局 fresh eval 上四项全部失败，表现为明确过拟合。本诊断只把冻结
Policy 的自博弈 train 轨迹扩大四倍，检验更多 on-policy 终局标签能否改善泛化。

## 冻结输入

- parent BC checkpoint ID:
  `4435173fd0fa1eb5c3c2d325e711cbf831a89830d25b6e11de0ca103ff6728ba`
- parent manifest file SHA256:
  `04381caad2269a2d9963dc167526dd887ccf19ab5ab7f0d53ea618a65fcf51b1`
- parent weights logical SHA256:
  `1e7b32107dbdd56b8606af1b65b714fbfafa3e0425f7fb85252016c7dde694f1`
- rollout policy ID: `4914860131201195701`
- master seed: `20260714`
- train rollout namespace: update `900000`，game indices `0–1023`，1024 局
- eval rollout namespace: update `900004`，game indices `0–255`，256 局

train 的前 256 局与 v3 精确同源，新增 indices `256–1023`；不得删选或重采样。
eval updates `900001`、`900002`、`900003` 均已消费且禁止复用；update `900004`
在本合同冻结前未读取。双方使用同一冻结 Policy，记录全部玩家决策，不使用
history opponent。

## 固定架构与训练

Policy 路径及权重保持位级不变。独立 Value encoder 继续使用 v3 的
`signed_log1p → 256 → 256 → 1 → tanh`，从 parent hidden trunk 精确复制
初始化，末端 Value head 全零；只训练 4,708,609 个 Value 参数。

复用 `PpoLearner.update(..., value_only=True)` 的 Adam `3e-4`、batch 1024、
固定 4 optimizer epochs、value coefficient `0.5` 和 gradient clip `0.5`。
每条 train 样本仍经历四个 epochs；optimizer steps 随四倍样本数自然增加。
不得改变网络宽度、正则、学习率、batch 或 epochs。

## Go / No-Go

由 1024 局 train trajectories 分别估计 seat 0 与 seat 1 constant baseline。
更新后的 Value 必须在 train 与 fresh eval 上分别同时满足：

- decision-micro MSE 严格低于 baseline；
- game-macro MSE 严格低于 baseline；
- seat 0 decision-micro MSE 严格低于 baseline；
- seat 1 decision-micro MSE 严格低于 baseline。

八项全通过才为 Go，否则为 No-Go。

## 复现与边界

完整“加载 parent、采集 1024-train/256-eval、训练、评估”独立运行两次。
两次 rollout manifests、指标和最终权重必须精确相同；Policy 权重必须逐 tensor
不变，illegal probability mass 必须为零。

只写 ignored、`0600` 的匿名聚合报告
`artifacts/ppo/bc-self-play-independent-value-train-scale-v1.json`，不产生
checkpoint。本阶段不读取 replay held-out、OneStep、Validation 或 Test，也不
运行 PPO。只有 Go 后才另行冻结正式模型/checkpoint contract 与 fresh self-play
验收 namespace。

## 新鲜证据

正式命令：

```text
systemd-run --user --scope --quiet --property=MemoryMax=40G \
  taskset -c 0-23 env \
  PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  .venv/bin/python -m tools.ai.train_ppo \
  --build-dir /tmp/seven-wonders-duel-clang \
  --output artifacts/ppo/bc-self-play-independent-value-train-scale-v1.json \
  --self-play-value-probe-from-bc artifacts/ppo/bc-policy-only-recovery-v1 \
  --self-play-independent-value-train-scale \
  --torch-threads 16
```

两次完整运行精确一致；train 为 1024 局、126,993 decisions，eval 为 256 局、
32,064 decisions。Policy ID `4914860131201195701` 与所有 Policy tensor 保持
不变，只训练 4,708,609 个 Value 参数；4 epochs 共 500 optimizer steps，
illegal probability mass 为 `0.0`。

| split / metric | Value MSE | seat-constant MSE | gate |
|---|---:|---:|---|
| train decision-micro | 0.7558231993128043 | 0.9879811931788881 | pass |
| train game-macro | 0.7610741244132438 | 0.9877060030221273 | pass |
| train seat 0 | 0.7293291082935260 | 0.9890353346751309 | pass |
| train seat 1 | 0.7827526955338951 | 0.9869097278691740 | pass |
| eval decision-micro | 1.1671466897741334 | 0.9986614809895626 | fail |
| eval game-macro | 1.1646955630263236 | 0.9985349317384891 | fail |
| eval seat 0 | 1.1597293069308383 | 1.0006951692968489 | fail |
| eval seat 1 | 1.1747438879590841 | 0.9965784911475545 | fail |

train 四项全过但 fresh eval 四项全败，因此结论为 No-Go；扩大同分布自博弈
train 数量不能解决独立 Value encoder 的泛化问题，不创建 checkpoint。

- report canonical SHA256:
  `c653e8064b38fc07cba8233f7b309c35dcc9d4d9d6a995826646aeba124a636a`
- report file SHA256:
  `b9df5c857172908e3d1ff4450ff403823a5d64211f711abc2b3995d4caa9849d`
- final Value weights logical SHA256:
  `b5d4b4a52c646f984f6478af454d142d27542092027022a0c4ea1ee9de892065`
- train rollout manifest SHA256:
  `a0a4b15020e317487c1e9c671cf65c7796bb0b48e054bd5bbb97b89a9531ca5f`
- eval rollout manifest SHA256:
  `76aea36a44b33494c856372538bb7cad0d109b5b68e8e5841514cb5975d083d8`

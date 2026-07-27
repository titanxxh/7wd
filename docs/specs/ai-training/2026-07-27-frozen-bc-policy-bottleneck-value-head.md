# 冻结 BC Policy 的 bottleneck Value head

状态：v6 已执行，No-Go（2026-07-27）

## 问题

冻结 BC encoder 的线性 Value head 只有 257 个参数，无法在 self-play train 上
稳定胜过常数基线；4,708,609 参数的独立 Value encoder 则能拟合 train，但在
256 与 1024 局规模下都严重过拟合 fresh eval。本诊断只测试两者之间尚未覆盖的
容量：保留冻结的 BC 表征，使用一个固定的小型非线性 Value head。

## 冻结输入

- parent BC checkpoint ID:
  `4435173fd0fa1eb5c3c2d325e711cbf831a89830d25b6e11de0ca103ff6728ba`
- parent manifest file SHA256:
  `04381caad2269a2d9963dc167526dd887ccf19ab5ab7f0d53ea618a65fcf51b1`
- parent weights logical SHA256:
  `1e7b32107dbdd56b8606af1b65b714fbfafa3e0425f7fb85252016c7dde694f1`
- rollout Policy ID: `4914860131201195701`
- master seed: `20260714`
- train rollout namespace: update `900000`，game indices `0–1023`，1024 局
- eval rollout namespace: update `900006`，game indices `0–255`，256 局

train 与 v4 的 1024 局确定性轨迹精确同源。eval updates `900001`–`900005`
均已消费且禁止复用；update `900006` 在本合同冻结前未读取。

## 固定模型与训练

Policy 路径与两个 BC hidden layers 全部位级冻结。Value 从第二个 BC hidden
layer 的 256 维输出读取特征，固定为 `256 → 64 → ReLU → 1 → tanh`，共
16,513 个可训练参数。64 维层使用 PyTorch Linear 的标准初始化，但在隔离的
RNG scope 内固定 seed `20260714`；输出层权重与 bias 全零，因此初始 Value
严格为零且不改变全局 RNG。

复用 `PpoLearner.update(..., value_only=True)` 的 Adam `3e-4`、batch 1024、
固定 4 optimizer epochs、value coefficient `0.5` 与 gradient clip `0.5`；
按 126,993 条 train decisions 预期共 500 optimizer steps。不得改变 head
宽度、正则、学习率、batch、epochs 或训练局数。

两个座位使用同一冻结 Policy，记录全部玩家决策，不使用 history opponent；
Value 输出不参与动作采样。

## Go / No-Go

train 与 fresh eval 各自按座位从本 split 估计最优常数预测；eval 常数只计算
最终指标，不选择权重或 epoch。训练后的 Value 必须在两个 split 上分别同时满足：

- decision-micro MSE 严格低于 split-local seat-constant baseline；
- game-macro MSE 严格低于 baseline；
- seat 0 decision-micro MSE 严格低于 baseline；
- seat 1 decision-micro MSE 严格低于 baseline。

八项全通过才为 Go，否则为 No-Go。

## 复现与边界

完整“加载 parent、采集 1024-train/256-eval、构造并训练 bottleneck head、
评估”独立运行两次。两次 rollout manifests、指标与最终权重必须精确相同；
BC encoder 与 Policy 权重必须逐 tensor 不变，illegal probability mass 必须
为零。

只写 ignored、`0600` 的匿名聚合报告
`artifacts/ppo/bc-self-play-bottleneck-value-head-v1.json`，不产生
checkpoint。本阶段不读取 replay held-out、OneStep、Validation 或 Test，也不
运行 PPO。只有 Go 后才另行冻结正式 checkpoint 与 fresh self-play 验收合同。

## 执行证据

正式命令：

```text
systemd-run --user --scope --quiet --property=MemoryMax=40G \
  taskset -c 0-23 env \
  PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  .venv/bin/python -m tools.ai.train_ppo \
  --build-dir /tmp/seven-wonders-duel-clang \
  --output artifacts/ppo/bc-self-play-bottleneck-value-head-v1.json \
  --self-play-value-probe-from-bc \
  artifacts/ppo/bc-policy-only-recovery-v1 \
  --self-play-bottleneck-value-head \
  --torch-threads 16
```

相关 Python 回归为 82/82 通过，耗时 119.272 秒。正式双复跑精确一致；
Policy 权重未改变，Value head 已改变，illegal probability mass 为 0，
共执行 500 optimizer steps。train 为 1024 局、126,993 decisions，fresh
eval 为 256 局、31,435 decisions。

| split | 指标 | Value MSE | seat 常数 MSE | 差值 | 结果 |
|---|---|---:|---:|---:|---|
| train | decision micro | 0.9969234002 | 0.9879811932 | +0.0089422070 | 失败 |
| train | game macro | 0.9969642023 | 0.9877060030 | +0.0092581993 | 失败 |
| train | seat 0 | 0.9982743420 | 0.9890353347 | +0.0092390074 | 失败 |
| train | seat 1 | 0.9955502569 | 0.9869097279 | +0.0086405291 | 失败 |
| eval | decision micro | 0.9999917860 | 0.9916287966 | +0.0083629894 | 失败 |
| eval | game macro | 0.9999952124 | 0.9940321735 | +0.0059630388 | 失败 |
| eval | seat 0 | 1.0012688171 | 0.9927938575 | +0.0084749596 | 失败 |
| eval | seat 1 | 0.9986920489 | 0.9904430206 | +0.0082490283 | 失败 |

结果为 0/8，判定 No-Go，不创建 checkpoint，不进入候选验收。

- canonical report SHA256:
  `0c92667ea3ddc3fc5b60c9b032971bfc23b890e8bf09b34b956eb5d310eb3206`
- report file SHA256:
  `02970340635445783bd23332d5dac421a0320503082a8573428c60f0ab21ab13`
- train rollout manifest SHA256:
  `a0a4b15020e317487c1e9c671cf65c7796bb0b48e054bd5bbb97b89a9531ca5f`
- eval rollout manifest SHA256:
  `ea50764150753d2dadc95c790aafdcf0239865c2496e08c702127ef4ffe21085`

报告权限为 `0600` 且被 Git 忽略。执行与独立核验均未读取 replay held-out、
OneStep、Validation 或 Test，也未运行 PPO。

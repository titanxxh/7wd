# 冻结 BC Policy 的自博弈 Value 评估

状态：v1 合同 Go，正式晋级阻塞（2026-07-27）

## 问题

专家 replay 的单条终局结果是高方差、off-policy 的 Value 标签。联合 BC、数据扩容、
L2 与冻结表征 Value-head 均未在 v1 `bc_train` 内部诊断域胜过常数基线。已通过
正式 held-out 的 Policy 不需要重训；Value 应拟合该冻结 Policy 自己的完整游戏
回报。

## 冻结输入

- parent BC checkpoint ID:
  `4435173fd0fa1eb5c3c2d325e711cbf831a89830d25b6e11de0ca103ff6728ba`
- parent manifest file SHA256:
  `04381caad2269a2d9963dc167526dd887ccf19ab5ab7f0d53ea618a65fcf51b1`
- parent weights logical SHA256:
  `1e7b32107dbdd56b8606af1b65b714fbfafa3e0425f7fb85252016c7dde694f1`
- rollout policy ID: `4914860131201195701`
- master seed: `20260714`
- train rollout namespace: update `900000`，256 局
- eval rollout namespace: update `900001`，256 局

两个座位都使用同一份冻结 Policy 并记录全部玩家决策；不使用 history opponent。
train 与 eval 的 task/game ID 必须不相交。规则集固定为基础游戏、Pantheon 与
Agora。

## 训练合同

复用 `PpoLearner.update(..., value_only=True)` 的既有 Adam `3e-4`、batch
1024、4 个 optimizer epochs 和 gradient clip `0.5`。临时冻结两个 hidden
layer 与 Policy head，只允许 Value head 的 257 个参数产生梯度；update 完成或
失败后恢复参数状态，既有原子回滚不变。

完整“加载 parent、采集 train/eval、Value update、eval”独立运行两次。两次
rollout manifest、指标、选中权重必须精确相同；Value 阶段前后 hidden 与 Policy
head 必须逐 tensor 相同，illegal probability mass 必须为零。

## Go / No-Go

从 train trajectories 分别计算 seat 0 与 seat 1 的平均回报，作为 seat-constant
baseline。更新后的 Value 必须在独立 eval 上同时满足：

- decision-micro MSE 严格低于 seat-constant baseline；
- game-macro MSE 严格低于 seat-constant baseline；
- seat 0 与 seat 1 的 decision-micro MSE 各自严格低于对应 baseline。

探针只写 ignored、`0600` 的匿名聚合报告，不产生 checkpoint。No-Go 时停止，
不调学习率或预算，不读取 replay held-out、OneStep、Validation 或 Test。

Go 后另行冻结 fresh self-play eval namespace 与正式 checkpoint 合同。由于
Policy 权重位级不变，正式 Policy 门禁继承 parent 证据，不消费新的 replay
held-out。

## Diagnostic Evidence

两次完整 256-train/256-eval 流程精确一致；train/eval 分别产生 31,563 与
31,453 个决策。Policy 权重逐 tensor 不变，只训练 257 个 Value 参数，
illegal probability mass 为零。

v1 预注册的四个 eval 门禁全部通过：

| Metric | Value MSE | Seat-constant MSE |
| --- | ---: | ---: |
| Decision micro | `0.9971772223560831` | `1.0029745012056273` |
| Game macro | `0.9973595280788288` | `1.0032685355030957` |
| Seat 0 | `0.9980657252447425` | `1.0082306304867232` |
| Seat 1 | `0.9962800331452535` | `0.9976669861238917` |

报告 logical SHA256 为
`4356dc981fa614d782e5337c227a81e271edd2adb9c1857dcf4adcf6b4050486`，
文件 SHA256 为
`c3e975cf5d775c0ab936d966c285987424e517e6bcbf21e734a22a1d8e39b25d`，
权限为 `0600`。

## Promotion Blocker

v1 合同只要求 eval 优于由 train 估计的 seat constants。结果显示更新后 train
decision-micro MSE 为 `0.9978978472613064`，反而差于 train baseline
`0.9837466694320783`；game macro 与两个座位也分别差
`0.015587171034967429`、`0.013904672171860644` 和
`0.014402271178223458`。

因此 v1 的 Go 可能来自 train/eval 座位胜率漂移下接近零预测优于迁移常数，
不能证明 Value 学到状态信号。未创建 checkpoint、未读取 replay held-out、
OneStep、Validation 或 Test。正式晋级前必须另行预注册只改变 optimizer
epochs 的预算门禁，并要求 train 与 eval 同时在 micro、game macro 和两个座位
胜过各自 seat-constant baseline。

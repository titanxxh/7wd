# Rapid v3：冻结自博弈 shard 的 Learner 快速消融

状态：v1 正式运行因资源计量污染为 `INVALID`；v2 隔离修正版已在提交
`ad83b92eaf32db8c080176a6e653113f77429d82` 上完成，正式裁决为
**`NO-GO`**。`demo-heavy` 通过 direct 门，但 OneStep overall/后手配对
增量为 `-6.25pp / -15.625pp`，不授权新的流式自博弈。

## v1 失败记录与 v2 冻结修正

v1 在源提交
`231245235df1665d9278d04d04f717338bffbf35` 上完成四档训练和 `current`
的 16-root screen 后，于 445.32 秒产生 `INVALID`：

- terminal report SHA256：
  `2bc9f82769824ca8526e606c1c0b0ba01118597319cd60dd2c74bb1a4f1639ad`；
- 只读取了 `learner-ablation-v1-screen` 的 `[50256, 50272)`，没有读取其余
  三档 screen 或任何 confirmation root；
- 四档训练进程的最终 peak RSS 是 `5,177,492 KiB`；随后 16 个独立 runner
  shard 逐个报告完全相同的 `5,177,492 KiB`。这证明 runner 的
  `ru_maxrss` 继承了同一编排进程的训练高水位，不能解释为评估自身内存。

v2 不改动数据、profile、loss、sample 顺序、门限或时间预算，只冻结以下
执行修正：

- 每档训练在一个全新子进程内完成并退出；低水位主进程不得加载训练模型，
  只负责启动 evaluation runner；
- v2 只读取上述密封 `INVALID` terminal report，不读取 v1 的比赛 payload；
- 输出根改为
  `artifacts/ai-training/rapid-v3-learner-ablation/seed-20260803-v2`；
- screen 改用 `learner-ablation-v2-screen` 的 `[50512, 50528)`；
- confirmation 改用 `learner-ablation-v2-confirmation` 的
  `[50640, 50672)`。

v1 的已读根永久停用。v2 的 runner RSS 必须来自不带训练高水位历史的评估
进程；其他原冻结合同继续适用，文中后续 v1 名称只保留为首次尝试的历史定义。

## 问题与目标

Rapid v2 在合同完整的 5 小时 10 分运行中得到 `NO-GO`：learner total
loss 从 generation 1 的 `1.94648` 降到 generation 4 的 `1.77164`，但
OneStep 趋势为 `43.75% → 31.25% → 42.19%`，g4 对 g0 的 64-root
confirmation 只有 `44.53%`。继续增加 generation 不能回答更新方向为什么
错误。

Rapid v3 不再生成新自博弈。它复用 v2 已冻结的 g0、demonstration train
split 和 generation-1 self-play shard，对两个 learner 因子做一次 2×2
消融，并在全新 Development 根上给出约一小时内的 `GO`、`NO-GO` 或
`INVALID`。它只判断“哪种一次更新配方不会破坏 BC 起点”，不是模型发布门。

## 冻结输入与隔离

- parent Rapid v2 report canonical SHA256：
  `6e4c23ae6b8001358069e5feabffc563ebbabb06718359aec654c2301927e757`；
  只有该报告为有效 `NO-GO` 才可运行。
- parent run manifest SHA256：
  `22d1c40224f0ba8fbeba50e31c391ba776ab9662a34fd4c996b93158fa5972ee`。
- g0 bundle SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`。
- warm-start run manifest SHA256：
  `7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f`；
  它必须回指上述 parent run manifest 和 demonstration corpus。
- generation-1 self-play manifest SHA256：
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`。
- demonstration corpus SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
  split SHA256：
  `6018139d9dbd2dca9359db5f2f34f439563b6439ec955da9d1a66c6d271daeda`。
- 固定 base game + Pantheon + Agora、模型、search、belief、RNG、target、
  action/state schema 和 pinned DGX image，不重新抓取、不重划语料。
- 不读取 replay heldout、Rapid v2 的 trend/confirmation payload、Selection、
  Validation 或 Test roots。只复用 v2 的**训练 shard**和密封聚合结论。
- 新运行只写
  `artifacts/ai-training/rapid-v3-learner-ablation/seed-20260803-v1`。

## 共同训练合同

四个 profile 都从同一 g0 warm-start checkpoint 位级加载，并新建 AdamW：

- 64 updates，batch 2,048；每批固定 512 demonstration + 1,536 self-play；
- 相同 sample counters、相同 generation-1 window、相同 batch 顺序；
- learning rate `1e-4`、betas `(0.9, 0.95)`、weight decay `1e-4`、
  global gradient clip `1.0`；
- `float32_tf32`、eager、单 GPU owner；
- policy target 仍为完整 root visit distribution，value target 仍为完整
  terminal return；本票只改变 loss 系数，不改变数据或 target。

损失定义为：

```text
demo_weight * demonstration_policy_loss
+ self_play_weight * self_play_policy_loss
+ value_weight * terminal_value_mse
```

## 2×2 profiles

| Profile | Demo weight | Self-play weight | Value weight | 解释 |
| --- | ---: | ---: | ---: | --- |
| `current` | 0.25 | 0.75 | 1.0 | v2 原配方，位级复现控制 |
| `no-value` | 0.25 | 0.75 | 0.0 | 只移除 shared-trunk value 梯度 |
| `demo-heavy` | 0.75 | 0.25 | 1.0 | 只降低自举 policy 目标支配度 |
| `demo-heavy-no-value` | 0.75 | 0.25 | 0.0 | 同时应用两个保守因素 |

profile ID、顺序和系数均冻结，不根据 loss 或比赛中途结果增加第五档。
`current` 的 model state、checkpoint 和 bundle 必须精确复现 v2 g1 bundle
`d0f721e015987b391f15ada23ad92e680e94ce073c5c07b81c26ca84d2156426`；
否则整个消融为 `INVALID`，不得读取任何筛选根。

## 全新根域

Python 和 C++ protocol 同时登记两个互不重叠的专用域：

| 名称 | 根域 | 用途 |
| --- | --- | --- |
| `learner-ablation-v1-screen` | `[50256, 50272)` | 四档共同 16 roots、每根换座，候选 vs g0 |
| `learner-ablation-v1-confirmation` | `[50384, 50416)` | 唯一入选档 32 roots、每根换座的 direct 与 OneStep 对照 |

这些根在实现前未登记、未读取。screen 的共同根用于低方差 profile 对比；
confirmation 只有 screen 完整密封并机械选出唯一档位后才可 armed，一旦中断
不能续读。

## Screen 与机械选择

四档按表中顺序分别在 screen 上对 g0。每档必须满足双方 decision P95
`<=500 ms`、peak RSS `<4 GiB` 和完整 hash/双座合同，否则 `INVALID`。

入围要求：

- paired mean 严格高于 `current`；
- paired mean `>=0.50`；
- 两个座位均 `>=0.4375`。

在入围档中按以下 tuple 降序选择唯一档位：

1. paired mean；
2. 两个座位胜率的较小值；
3. 两个座位胜率之和；
4. 固定优先级
   `demo-heavy-no-value > no-value > demo-heavy`。

没有入围档立即为有效 `NO-GO`，不读取 confirmation。

## Confirmation 与裁决

入选档在 confirmation 上运行：

1. selected vs g0；
2. g0 vs OneStep；
3. selected vs OneStep。

三项都使用同一 32-root 双座域。最终 `GO` 必须同时满足：

- direct paired mean `>=0.515625`，两个座位均 `>=0.46875`；
- selected 相对 g0 的 OneStep paired delta `>=0`；
- 两个座位 OneStep delta 均 `>=-0.03125`；
- 双方 P95/RSS 门继续通过。

合同完整但任一强度门失败为 `NO-GO`；输入、复现、根域、read-once、hash、
P95 或 RSS 违约为 `INVALID`。`GO` 只授权用该 learner 配方重新做一轮新的
流式自博弈 Rapid，不授权 Selection、Validation、Test 或发布。

## 时间预算

learner 四档合计预计小于 1 分钟。按 Rapid v2 的 3-worker 实测：四档
16-root direct screen 约 28 分钟；唯一档 32-root direct 约 14 分钟，两个
OneStep 对照合计约 12 分钟。目标总时长不超过 65 分钟；超过硬截止只能
生成 `INVALID` 报告。

## 需求到证据

| 需求 | 代码证据 | 新鲜验证 |
| --- | --- | --- |
| 冻结 profile、loss 系数与 current 位级复现 | 新 ablation module/CLI | 聚焦 learner tests + current bundle SHA |
| 新根域 Python/C++ 一致 | `tools/ai/ppo/evaluation.py`、`cpp/evaluation/protocol.h` | Python domain test + C++ protocol test |
| screen 机械选择与 confirmation read-once | ablation orchestrator | 状态机单元测试 |
| Test/heldout 关闭 | ablation manifest/report | 测试中不出现对应 evaluation set |
| P95/RSS 与 65 分钟硬截止 | ablation orchestrator | 失败路径单元测试 |

正式运行前必须在新源提交上通过生成材料检查、聚焦 Python 测试、Clang 17
evaluation protocol/runner 构建和对应 CTest。正式结果只能由该提交上的
clean-root 运行生成。

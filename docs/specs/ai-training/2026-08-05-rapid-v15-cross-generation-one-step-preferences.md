# Rapid v15：跨代 OneStep 全动作偏好蒸馏

状态：15A 正式通过；15B 在冻结 screen 的 seat 1 门失败，整票有效 `NO-GO`。

15A 结果与独立复核见
[Rapid v15 离线资格 GO 报告](../../reports/ai-training/2026-08-05-rapid-v15-one-step-preference-offline-go.md)。
15B 结果与独立复核见
[Rapid v15 强度 NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v15-one-step-preference-strength-no-go.md)。

## 决策

Rapid v9/v10 只在 generation 1 的两个互斥 64-pair 子集上分别重标了
`16,191` 和 `15,844` 个决策；private index 只保存 OneStep 最终
`teacher_action`，而规格明确禁止把 verbose breakdown 转为软分数或 margin。
Rapid v11 的固定半步和 Rapid v13 的参数残差因此仍只携带 hard top-1 信号。

现有 g1–g4 self-play 已冻结 1,024 局、126,133 个完整决策。OneStep 在选择
best action 前本来就同时计算每个合法动作的 tactical rank、heuristic breakdown
和 opponent response，旧 sidecar 只是丢弃了非最佳动作。本票只改变这个信息
瓶颈：保留全部合法动作的确定性偏好序，并以尺度无关的 pairwise objective 从
Rapid v6 outcome/KL 候选继续训练。它不改变 OneStep 策略、搜索预算、启发式、
规则、状态/动作 schema 或发布搜索合同。

Rapid v15 分成两个不可逆检查点：

1. **15A 离线资格**：重标、训练、control 选点、锁定唯一候选，再读取 audit；
2. **15B 强度资格**：15A 通过后才可读取新的 screen/confirmation roots。

15A 未通过时必须在不读取任何 strength root 的情况下快速 `NO-GO`。

## 冻结输入

### Parent

- Rapid v6 bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- model state：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- logical checkpoint：
  `0774aed8df7870355bc48da4abd43a0f9cdb59a9d2b919507342ce7980340e5b`；
- frozen zero value state：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- source search contract：`release-search-v1`。

Rapid v6 的 v2 confirmation 曾对 g0 达到 `0.609375`，但 Rapid v7 的独立
64-root replication 未复现 direct 门，因此它只是 parent，不是已发布 champion。

### g1–g4 完整状态窗口

| generation | games | decisions | self-play manifest SHA256 |
|---:|---:|---:|---|
| 1 | 256 | 32,035 | `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb` |
| 2 | 256 | 31,140 | `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694` |
| 3 | 256 | 31,461 | `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e` |
| 4 | 256 | 31,497 | `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e` |

全部输入来自
`artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/`，不得重抓 BGA、
生成新 self-play、改变 source action 或读取 terminal return 作为 v15 target。

### Demonstration anchor

继续只用冻结的 457 train groups / 1,375 games / 165,297 policy decisions。
Rapid v15 不读取 BGA supervised heldout。以
`SHA256("one-step-preference-v1:bga:" + group_id)` 排序，前 329 groups 只用于
update，接着 64 groups 只用于 control，最后 64 groups 只用于 audit。这里的
BGA control/audit 只是 parent-anchor retention 证据，不宣称为新的专家泛化集。

## 全动作 teacher 合同

teacher 仍固定为 `one_step:v1`，policy hash `770259415840d80e`。新增
`one-step-preference-sidecar-v1`；每个 source decision 必须记录：

- source decision、actor、information-state/合法动作身份的可重放绑定；
- 与旧 `StepVerbose()` 完全相同的唯一 `teacher_action_id`；
- 按 action ID 排序且与全部合法动作一一对应的 `action_preferences`；
- 每个动作的 `action_id`、`tactical_rank`、固定 ordinal、完整 finite breakdown、
  `total` 和 nullable `opponent_response`；
- `belief_hash`、`knowledge_hash`、teacher policy hash 和 canonical trace hash。

tactical ordinal 固定为
`terminal_loss=0, allows_forced_win=1, safe=2, blocks_forced_win=3,
immediate_win=4`。任意动作 `a` 优于 `b` 当且仅当：ordinal 更高；同 ordinal
时 total 更高（容差 `1e-12`）；仍相等时 action ID 更小。这必须逐决策重放出与
OneStep best action 相同的 argmax。旧 `StepVerbose()` 的 canonical bytes 和
policy hash 必须保持不变。

private `one-step-preference-index-v1` 保存 information state、legal mask、best
action，以及每个合法动作的 ordinal/total 和 ragged offsets；不保存 source
search visits、terminal payload、winner 或 return。sidecar/index 均为 mode
`0600`，完整 manifest/hash 后才原子公开目录。

## Teacher split

每个 generation 的 128 个 pair 独立按
`SHA256("one-step-preference-v1:" + generation + ":" + root_seed)` 排序：

- 前 80 pairs：update；四代共 320 pairs / 640 games；
- 接着 24 pairs：control；四代共 96 pairs / 192 games；
- 最后 24 pairs：audit；四代共 96 pairs / 192 games。

一个 pair 的两个 seat-swap games 不得拆分。audit sidecar 可以在同一冻结作业中
生成和封存，但 candidate lock 前训练进程不得 map、汇总或读取 audit index。

## 尺度无关的偏好目标

对一个状态的每对合法动作按 teacher 顺序形成一次 pairwise 比较。候选 logit
差使用 `softplus(-(logit_better-logit_worse))`：

- 不同 tactical rank 的权重为 `1`；
- 同 rank 时，以该状态全部同-rank pair 的最大 absolute total difference 归一化，
  权重为 `max(0.1, abs(delta)/max_delta)`；
- 所有 total 在 `1e-12` 内相同的 action-ID tie-break 权重为 `0.1`；
- 每个状态先对其 pair 权重归一，再在 batch 内等权平均，不能让高 branching
  状态按 pair 数获得额外样本权重。

训练从 Rapid v6 parent 开始，新建 AdamW optimizer，固定 64 updates、batch
2,048（1,024 BGA + 1,024 teacher）、learning rate `1e-4`、betas
`0.9/0.95`、weight decay `1e-4`、gradient clip `1.0`。总 loss 固定为：

`0.5 * BGA_CE + 0.5 * normalized_pairwise + 4 * KL(v6 || candidate)`。

value head 必须逐字节冻结。teacher sampler 必须先 generation 等权，再
pair → seat game → decision；BGA sampler 保持 group → game → decision。

## Endpoint-control 与唯一候选

只在 updates `1,2,4,8,16,32,64` 保存方向状态。对每个方向只构造固定
`alpha in {0.125,0.25,0.5,1.0}` 的 parent→direction 参数插值；非 floating
state 必须相等。28 个 endpoint 只在 control partitions 评估，eligible 必须：

1. teacher weighted pairwise loss 相对 parent 至少改善 `2%`；
2. teacher weighted pairwise ordering accuracy 至少提高 `0.5pp`；
3. teacher top-1 accuracy 不下降；
4. BGA NLL 增量 `<=0.002`，accuracy 下降 `<=0.25pp`；
5. `KL(v6 || endpoint) <=0.02`；
6. teacher argmax changed 位于 `[0.005,0.08]`；
7. value state 精确等于冻结 hash，所有数值 finite。

eligible endpoint 依次按 teacher pairwise loss、较高 pairwise accuracy、较低 BGA
NLL、较小 update、较小 alpha 机械选择唯一候选。无人 eligible 即 15A
`NO-GO`。训练与选点必须从相同 parent 完整重复两次并得到完全相同的 endpoint、
model/optimizer hash 和逐项 metric。

写入 candidate lock 后才允许读取 audit partitions。audit 完整重复两次且必须：

1. teacher pairwise loss 相对 parent改善至少 `2%`；
2. pairwise accuracy 提高至少 `0.5pp`，top-1 accuracy 提高至少 `0.25pp`；
3. BGA NLL 增量 `<=0.005`，accuracy 下降 `<=0.25pp`；
4. `KL(v6 || candidate) <=0.025`；
5. teacher argmax changed 位于 `[0.005,0.10]`；
6. value frozen、两次 metric/hash 完全相同。

audit 失败为 15A `NO-GO`，不得导出部署 bundle 或打开 strength root。15A 从
首个 relabel 开始最多 55 分钟；超时、OOM、非确定或 source mismatch 为
`INVALID`，只允许原合同从全新 output root 重跑。

## 15B fresh-root 强度门

audit 通过后，唯一 candidate 以旧 `release-search-v1` 导出 bundle；不得修改
训练、alpha、搜索、PUCT、depth、simulation、worker 或 Top-K。

### Screen

- domain：`learner-one-step-preference-v1-screen=[53632,53648)`；
- 16 roots / 32 games，candidate vs Rapid v6 parent，双座位；
- overall `>=0.5625`、两个座位均 `>=0.5` 才继续。

### Confirmation

- domain：`learner-one-step-preference-v1-confirmation=[53760,53792)`；
- 32 roots / 64 games；同域运行 candidate-vs-parent、parent-vs-OneStep 和
  candidate-vs-OneStep；
- direct 要求 candidate-vs-parent overall `>=0.515625`，两个座位均
  `>=0.46875`；
- OneStep paired delta 要求 overall `>=0`，两个 candidate seat 均
  `>=-0.03125`；
- 双方 decision P95 `<=500 ms`、peak RSS `<4 GiB`，零非法、NaN、crash、OOM。

15B 最多 45 分钟。全部门通过只授权对完全相同 bundle 运行一次独立 64-root
replication：
`learner-one-step-preference-v1-replication=[53888,53952)`。replication
继续使用 direct 和 OneStep paired delta 的同一门槛；失败时本票关闭，不追加
root、不改配方。

64-root replication 通过仍不直接授权发布；随后才按 #33 单向执行完整
correctness、Selection、fresh Validation、candidate binding、sealed Test、UI
和不可变 release。

## 隔离与 Required Evidence

- generator、Python 单元测试、Clang 17 focused CTest；
- 旧/new OneStep verbose best-action、policy hash 和确定性 parity；
- 四代 source manifest、1,024 局/126,133 决策、320/96/96 pair split 复算；
- 两次 relabel parity，所有 legal action 一一覆盖、rank/total finite、argmax 等价；
- private index 文件 hash/shape/ragged offset 和 audit-before-lock 拒绝；
- 两次训练/28-endpoint control、唯一 selection、candidate lock、两次 audit；
- value frozen、BGA/teacher metrics、pairwise loss/accuracy、top-1、KL、argmax changed；
- 15A terminal report 和 wall time；只有 GO 才存在 deployment bundle；
- 15B 的 armed seals、root domain/count、W/D/L、paired CI/seat、P95/RSS 和报告 hash；
- 枚举确认未读取 BGA supervised heldout、Selection、Validation 或 Test。

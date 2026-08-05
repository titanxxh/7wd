# Rapid v18：正式 bundle、audit 与 fresh-root 强度资格

状态：已实现；21 项相关 Python tests、Python/C++ bundle contract 通过。正式 v1
在第一 repetition pretrain 行为门前 `INVALID`；同 source v2 完成双重复且
update 32/64 均 GO，但在 candidate lock 前的 prototype exact 门 `INVALID`，原
failure 未定位 state/metric 差异。两次均未写 candidate lock，audit/strength 均
未读。v3 诊断证明 formal 内两轮逐 bit 一致，离散 endpoint 行为完全相同，连续
指标最大差 `<5e-6`、scale 最大差 `<1.72e-5`；只有跨 Inductor 进程参数 bytes
不同。v4 又在 candidate 前因 pretrain weighted pairwise accuracy 被错误按 loss
使用 `1e-4` 而 `INVALID`。已在任何 candidate lock/audit 前冻结 v5：formal 的
pretrain pairwise accuracy 与其他 accuracy 一样用 `1/2048`；prototype 历史合同、
训练、候选阈值和隔离不变。v5 双重复和 selected 均一致，但未选中的 update 8
weighted pairwise accuracy 跨进程差 `1.25e-5`，又被行为等价门误按 loss 类连续量
判 `INVALID`。v6 在任何 candidate/audit 前把 endpoint weighted pairwise accuracy
同样按 accuracy 使用 `1/2048`；其他字段不变。v6 随后双重复、audit、bundle、
8,192-state TorchScript parity 与三个 C++ runner 门全部通过，18A 正式 `GO`；
strength roots 尚未读。证据见
`docs/reports/ai-training/2026-08-05-rapid-v18-formal-offline-go.md`。
首次 18B v1 在任何 root game 启动前因 C++ runner 漏注册三组 anchored
evaluation set 而 `INVALID`；scratch root shard 数为 `0`，confirmation/replication
未 arm。修复提交 `5401b53` 同时新增真实 runner CLI 回归，runner SHA256 变为
`e7c36344…d7ee8c`。由于 v6 offline report 已封存旧 runner，不能只替换二进制；
恢复必须从 clean commit 在全新 `seed-20260805-v7` output 完整重做 18A，并在
formal report 内新增三组 C++ root-domain 证据。recipe、数据、seed、candidate/audit/
bundle 门和 strength roots/阈值均不变。证据见
`docs/reports/ai-training/2026-08-05-rapid-v18-strength-v1-runner-invalid.md`。
恢复 v7 随后在 source `c961ed5` 完整重做并 `GO`：两次训练 state 相同，fresh
audit、8,192-state parity、三个 bundle runner gate 与三组 zero-count root-domain
CLI gate 全过；新 report/bundle SHA256 分别为 `840e5d11…bd926` 与
`575b9328…e583b1`。root-domain gate 只验证 parser/domain 且固定 `root-count=0`，
全部 strength root 仍未消费。Strength v2 只能使用该 v7 bundle 与 runner
`e7c36344…d7ee8c`。证据见
`docs/reports/ai-training/2026-08-05-rapid-v18-formal-v7-runner-recovery-go.md`。
Strength v2 完成全部 16 个 Screen roots/32 局后，outcome 门实际通过（overall
`59.375%`，两个 seat `56.25%/62.5%`），但 candidate decision P95 为
`2,028.779 ms`，超过 `500 ms`。通用 report validator 因此在写 Screen report 前
终止并标记基础设施 `INVALID`；sealed shards 可无重跑重建出唯一 report
`7b8bf465…70a3f8`。由于性能是发布硬门且 roots 已消费，最终工程结论为 Rapid v18
strength `NO-GO`，不得 arm Confirmation 或复用 roots。归因是 scripted structured
module 每次 forward 重算固定 action-key 子图；`torch.jit.freeze` 在 8,192 状态
bit-exact，并在 256 个真实 BGA 单状态把 forward P95 从 `15.216 ms` 降到
`2.928 ms`。后续只允许进入另立的 Rapid v19 bit-exact frozen-export 路线。证据见
`docs/reports/ai-training/2026-08-05-rapid-v18-strength-v2-performance-no-go.md`。
证据见
`docs/reports/ai-training/2026-08-05-rapid-v18-formal-v1-v2-invalid.md` 与
`docs/reports/ai-training/2026-08-05-rapid-v18-formal-v3-diagnostic-invalid.md`、
`docs/reports/ai-training/2026-08-05-rapid-v18-formal-v4-pretrain-invalid.md`、
`docs/reports/ai-training/2026-08-05-rapid-v18-formal-v5-behavior-invalid.md`。

## 目的与模块 seam

Rapid v18 prototype 已在历史 update/control 上双重复 `GO`，selected update 64
state 为 `2814504b…4ce55`。本票不再改训练配方，只证明同一模型可以作为诚实标注、
Python/C++ 共同验证的部署 bundle，并在全新同 root 双座位强度门上复现增益。

Frozen bundle 的外部 seam 继续只有：

```text
(information_state[18134], legal_mask[4512]) ->
    (masked_policy_logits[4512], actor_value)
```

Dense 与 anchored structured 是这个 seam 的两个 adapter。Manifest 的
`model.architecture` 必须允许 `dense-resmlp-v1` 与
`anchored-structured-residual-v1`，Python/C++ validator 都拒绝其他值；旧 bundle
逐字兼容，不增加 candidate kind、fallback 或新 runner 路径。复杂的 parent+
structured composition 留在 TorchScript module 内，调用方不感知内部模型图。

## 18A：正式重训与 candidate lock

从 clean implementation commit 在 pinned image
`seven-wonders-duel-dgx:25.11-v1` 完整重做两次，不复用 prototype state：

- 所有 input/model/action hash、seed `20260805`、256-update pretrain、64-update
  residual、batch、optimizer、LR、KL、endpoint 与时限完全继承 v18 prototype；
- 唯一 objective 固定为
  `0.625*expert_CE + 0.375*pairwise_preference + 4*KL(v6||candidate)`；
- teacher stream 固定为
  `rapid-v18-expert-weighted-anchored:teacher-update`；
- 两次 run 除时间/peak memory 外逐字段相同，selected 都必须是 update 64，
  且同一 formal run 内 state SHA256 必须精确相同；
- 相对 prototype report `f7c6fc4b…51e3f`，所有 endpoint/update/gates/selected
  update 与 BGA accuracy、top-1、argmax changed、sample count 必须完全相同；
  NLL/pairwise loss/KL 的绝对差各 `<=1e-5`，weighted pairwise accuracy
  `<=1/2048`，residual scale 绝对差 `<=2e-5`；
- pretrain NLL/loss 继续使用 `<=1e-4`；BGA、weighted pairwise 与 top-1
  accuracy 均用 `<=1/2048`。跨独立 `torch.compile` 进程不再要求参数 bytes
  等于 prototype；
  v4 的两次 formal run 自身仍要求逐 bit，并在 candidate lock 中冻结实际 state。

Candidate lock 写入并封存上述身份、recipe、input/prototype report hashes 后，才允许
首次 map 现有 BGA/preference `audit` partition。Audit 对两个独立 run 分别评估，
metrics 与 state hash 必须完全相同；相对各自 frozen v6 audit baseline 同时满足：

- preference audit manifest 固定为
  `91c6bb5576fd5d41f4ca1a84db23083eceb0d7c8b6193099f43fa3c45ae6dc5c`；
- BGA audit 用 stream `rapid-v18-formal:bga-audit` 固定抽取 `2,048` decisions；
- preference audit 对四代等额各抽 `512` 个 branching states，共 `2,048`，stream
  `rapid-v18-formal:teacher-audit`；chunk size `256`；

- teacher pairwise loss 至少降低 `2%`；
- pairwise accuracy 至少提高 `0.5pp`，top-1 至少提高 `0.25pp`；
- BGA NLL 增量 `<=0.005`，accuracy 下降不超过 `0.25pp`；
- BGA/teacher `KL(v6||candidate)` 各 `<=0.025`；
- teacher argmax changed 位于 `[0.005,0.10]`，所有指标 finite。

Audit 失败为 18A `NO-GO`，不得导出 bundle 或打开 strength root。

## Bundle 与 runner 验证

Audit GO 后才从第二次 run 的 eager model 导出 CPU FP32 TorchScript：

- manifest schema 仍为 v2，candidate kind 仍为
  `neural_search_deterministic`，search 仍为 `release-search-v1`；
- `model.architecture=anchored-structured-residual-v1`；
- logical checkpoint 绑定 parent/structured/candidate state、selected update、recipe、
  input/prototype/audit/source hashes；training mix 绑定全部样本与 objective 合同；
- export 目录先私有 building，再原子 rename；manifest/model/load identity 全部验签；
- 在 control 的 2,048 BGA + 2,048 preference 与上述 audit 的相同 4,096 个状态，
  合计 8,192 个冻结评测状态上，CPU eager/TorchScript legal logits 与 value 必须
  逐元素相同，非法 logits 均为 `-1e9`，argmax 完全一致；
- Clang 17 runner 必须由同一 source commit 构建；Python round-trip、C++
  `check-frozen-policy-bundle`、一次真实 decision 与旧 Dense bundle 回归全部通过；
- runner SHA256、bundle SHA256、policy SHA256、candidate lock/audit/report hashes 在
  打开首个 strength root 前写入 sealed offline report。

18A 输出：
`artifacts/ai-training/rapid-v18-formal/seed-20260805-v1/`。总时限 `600` 秒；
超时、OOM、非确定、prototype identity 漂移、bundle/parity/runner 失败为 `INVALID`，
只允许原合同从全新 output root 重跑。

## 18B：fresh-root 双座位强度门

先在 root registry 注册以下此前未消费域，并由 focused test 证明互不重叠：

| 阶段 | evaluation set | root domain | games |
|---|---|---:|---:|
| Screen | `learner-anchored-structured-v1-screen` | `[54400,54416)` | 32 |
| Confirmation | `learner-anchored-structured-v1-confirmation` | `[54528,54560)` | 每组 64 |
| Replication | `learner-anchored-structured-v1-replication` | `[54656,54720)` | 每组 128 |

每个 root 交换双方座位，worker `2`、root batch `1`。约 `56.024%` 的历史先手
优势不能替代任何分座位门。

### Screen read-once

Candidate vs frozen Rapid v6 parent：overall `>=0.5625`、两个座位均 `>=0.5`。
失败立即 `NO-GO`，不得读取 confirmation/replication。

### Confirmation read-once

按固定顺序运行 candidate-vs-parent、parent-vs-OneStep、candidate-vs-OneStep：

- direct overall `>=0.515625`，两个座位均 `>=0.46875`；
- 相对 OneStep paired delta overall `>=0`，两个 candidate seat 均 `>=-0.03125`；
- 双方 decision P95 `<=500 ms`，peak RSS `<4 GiB`；
- 零非法动作、NaN、crash、OOM、fallback、bundle/contract mismatch。

Confirmation 全过才授权一次 replication。Replication 在 64 个全新 roots 上使用
相同三组、相同 direct/OneStep delta/资源门；结果与 root/game count 独立验签。
不得追加 root、调阈值、改 search 或以总体分数覆盖单座位失败。

18B（不含 replication）最多 `45` 分钟；replication 最多 `90` 分钟。

## 出口

- 18A/18B/replication 全部 GO：该 immutable bundle 才成为正式 Rapid v18 seed
  GO，授权进入 #33 的两个独立训练 seed 复现；Test 仍未读。
- 任一有效门失败：Rapid v18 strength `NO-GO`，不得进入 #33、Selection、
  Validation 或 Test。
- 基础设施 `INVALID`：只按同一 source/runner/bundle/roots 从新输出目录重跑当前步。

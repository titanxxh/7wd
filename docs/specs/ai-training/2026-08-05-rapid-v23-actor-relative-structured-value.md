# Rapid v23：行动者相对结构化真人终局 value 探针预注册

## 状态与问题

状态：**正式运行完成 / NO-GO（2026-08-05）**。control decision-micro 全部门通过，
但独立 group 等权 macro 的 MSE、AUC、actor 1 MSE 门失败；audit/strength 未读。
验收证据见
[`2026-08-05-rapid-v23-actor-relative-structured-value-no-go.md`](../../reports/ai-training/2026-08-05-rapid-v23-actor-relative-structured-value-no-go.md)。

Rapid v22 已有效 NO-GO：冻结的 512 维 dense hidden 无法从真人终局监督中学到超过
先手/age 简单基线的 control 信号。此前残局原型也已关闭在原始 `18,134` 维 dense
information state 上继续改 loss、scale、窗口、容量或训练步数的路线。

本轮改变的是信息表示本身。它把 observation 的公开 header 和 material placement
投影为固定、低容量、当前行动者相对的结构特征，再用唯一一个闭式 ridge value
拟合现有高分真人终局。实验不改变 policy，不读取 event history，也不运行搜索。

离线 NO-GO 立即关闭该表示；离线 GO 只允许另行预注册 export/parity/strength，
不构成 #33 Rapid seed GO。

## 冻结输入与隔离

- source 必须是包含本预注册的 clean commit；实现必须在后续 clean commit 上运行；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- BGA policy memmap semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- outcome sidecar：
  `artifacts/ai-training/rapid-v22-human-outcome-value-index-v1`；
- outcome semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- `target_return.i8` SHA256：
  `467db7ad42425b9e541aeed3e7c2ba1b1b2a0ca3f4d88ccb8efa4e7c9ed7f196`；
- `actor.i8` SHA256：
  `27169a141298d05465d2d0d8201035cc85582a3fca35114ef690ec2808bc764e`；
- `age.i8` SHA256：
  `2059bb338a700ea41588232d3141a0c322bfe807745468a97ee2863adcd04167`；
- observation schema SHA256：
  `9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef`；
- material SHA256：
  `dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d`。

固定分区为 update `329 groups / 984 games / 118,347 rows`，control
`64 / 226 / 27,686`，audit `64 / 165 / 19,264`。三者 group 互斥；不重新抓取、
不补样、不删局、不按胜负或局长重采样。

endpoint 冻结前允许验证 audit sidecar 的文件 hash、形状、标签合同与计数，但不得把
audit observation 输入特征投影器、不得产生 audit 模型输出。control 未通过时 audit
observation 始终未读。

## 固定 1,335 维表示

输入只读 information state 的 observation 前缀：138 维 header 加 183 个六元
placement，共 `1,236` 维。后续 `16,898` 维 visible event history 完全丢弃。
每行必须验证 viewer、current actor、sidecar actor 和 sidecar age 一致；terminal
reason/winner 字段不得进入特征。

所有 owner、starter、conflict、coins、senate 字段都转为当前 actor 的 self/opponent
视角；不得保留绝对 engine seat 或 viewer ID。固定拼接顺序如下：

| 特征块 | 维度 |
|---|---:|
| age one-hot | 4 |
| current node kind one-hot | 49 |
| current actor relation（none/self/opponent） | 3 |
| current source class（none、8 material kinds、military token） | 10 |
| game starter 与 age starter relation | 4 |
| actor-relative conflict/minerva | 4 |
| self/opponent/difference coins 与 Astarte coins | 6 |
| 4 个 military token 的三态 one-hot | 12 |
| 6 个 chamber 的 self/opponent/difference influence | 18 |
| self/opponent/difference senate reserve | 3 |
| pending present/actor/extra/building type/trigger/count | 16 |
| 11 zones × unowned/self/opponent placement count | 33 |
| 同上 placement position sum | 33 |
| 8 material kinds × 11 zones × 3 relative owners count | 264 |
| 8 material kinds × 3 relative owners × 6 public flag count | 144 |
| 183 material identities × self/opponent ownership | 366 |
| 183 identities × self/opponent active flag | 366 |
| **合计** | **1,335** |

`active` 固定为 `Constructed | Prepared | Triggered` 任一 bit。未知 material ID 只能
贡献 zone/owner count 与 position sum，不得猜测其 identity/kind。已知 material ID
必须按冻结 offset `[0,16,107,122,138,154,170,180,183]` 映射 8 类。placement
zone 必须为 1..11，owner 解码后必须为 `-1/0/1`，flags 不得含 schema 外 bit。

本轮禁止：raw 18,134 维输入、event history、learned embedding、material metadata
效果字段、OneStep/heuristic/self-play value、policy logits、legal mask、expert action、
decision index、game ID/group ID 特征、绝对 seat、随机投影、MLP 或特征选择。

## Group 等权与固定闭式拟合

update 使用全部 118,347 行。每个 row 的 sample weight 固定为
`1 / (329 * rows_in_group)`，因此每个独立 group 总权重相同且全部权重之和为 1。
control/audit 分别以相同规则在各自 64 groups 内构造 macro view；另报告未加权 micro
view。group ID 只用于权重，绝不进入特征。

只用 update macro weight 计算每个 feature 的 float64 weighted mean/std；std 小于
`1e-6` 时 scale 固定为 1，其余取实际 std。标准化后逐元素 clip 到 `[-8,8]`。
target 也只用 update macro weight 求 mean 并中心化。

唯一模型为带不惩罚 bias 的线性 ridge：

```text
argmin_w sum_i sample_weight_i * (centered_target_i - z_i @ w)^2
         + 0.1 * ||w||^2
raw_value = update_target_mean + z @ w
deploy_value = clip(raw_value, -1, 1)
```

不得改变 `lambda=0.1`，不得增加 class/actor/age/starter weight，不得扫描 feature、
lambda、clip、target scale、sample count 或 solver。固定顺序累计 sufficient statistics，
用对称正定 Cholesky 求唯一解；solve 与最终 deploy 参数必须 finite。最终 mean、
inverse scale、weight、bias 转为 canonical little-endian float32 后计算所有指标。

完整拟合从原 memmap 独立运行两次；不得在 repetition 间复用 feature tensor、统计量、
factorization 或参数。两次 float32 参数 bytes、control prediction bytes、指标与
feature-contract SHA256 必须 bit-exact。第一轮必须在 60 秒内输出第一条 feature
progress，完整两轮加可能的一次 audit 必须在 360 秒内完成。

## 包含先手优势的 simple baselines

baseline 参数只从 update macro weight 拟合，再原样应用到 control/audit：

1. global constant；
2. absolute actor；
3. age × absolute actor；
4. 当前 actor 是否为 game starter；
5. age × starter relation；
现有 capture 的 game starter 全部规范化为 engine seat 0，因此 absolute actor 与
starter relation 在本 corpus 上等价，`age × actor` 与 `age × starter relation` 也
等价；不得构造必然含空 cell 的三阶交互 baseline。每个 view 的
`best_simple_mse` 取上述五者最低 MSE，`best_simple_auc` 取五者最高 AUC。这使候选
不能只利用约 56% 的真人先手优势通过。任一实际需要的 baseline cell 缺失、模型只
输出 starter 常量或任一 AUC 子组缺正负标签均为 Invalid。

## Control GO gate

macro 与 micro control 必须同时满足：

1. candidate MSE `<= best_simple_mse - 0.005`；
2. candidate global AUC `>= best_simple_auc + 0.015`；
3. actor 0/1 各自 AUC 均 `>=0.52`；
4. starter self/opponent 各自 AUC 均 `>=0.52`；
5. age 2/3 各自 AUC 均 `>=0.53`；
6. actor 0/1 各自 MSE 均至少比该 actor 最佳 simple baseline 低 `0.001`；
7. starter self/opponent 各自 MSE 均至少比对应最佳 simple baseline 低 `0.001`；
8. prediction standard deviation位于 `[0.03,0.65]`；
9. 所有输入、统计量、参数、预测与指标 finite，且两次 repetition bit-exact。

control 任一失败即离线 NO-GO，`selected=null`，audit observation/model outputs 保持
未读，不写候选参数，不读取任何 strength root。

## 一次性 audit confirmation

只有 control 全部通过且两轮 bit-exact 后，才允许 repetition 1 的冻结参数读取完整
audit observation。audit macro 与 micro 必须同时满足：

1. candidate MSE `<= best_simple_mse - 0.0025`；
2. candidate AUC `>= best_simple_auc + 0.0075`；
3. actor 0/1、starter self/opponent、age 2/3 AUC 均 `>=0.51`；
4. actor 与 starter 各子组 MSE 均不差于对应最佳 simple baseline；
5. prediction standard deviation位于 `[0.03,0.65]`；
6. 参数 hash 与 control 冻结时完全相同。

任一失败为离线 NO-GO，不追加特征、lambda 或 endpoint。

## 输出、判定与后续边界

固定输出根：

`artifacts/ai-training/rapid-v23-actor-relative-structured-value/seed-20260805-v1/`

始终只写一个 private `report.json`，记录 source/runtime/image/input hashes、feature
contract、分区/权重、两轮统计与参数 hash、baseline、macro/micro/subgroup 指标、
audit 读取状态、elapsed、peak CUDA/RSS 和机械 verdict。

- `GO`：两轮 bit-exact，control 与一次性 audit 全部通过；另写 canonical float32
  `feature_mean.f32`、`feature_inverse_scale.f32`、`value_weight.f32`、
  `value_bias.f32`，只授权另行预注册 formal export/parity/strength；
- `NO-GO`：运行有效但 control 或 audit gate 失败；关闭本次固定 actor-relative
  structured ridge 表示；
- `INVALID`：输入/hash/schema/隔离/求解/确定性/时限/atomicity 任一失败；只允许修复
  基础设施后以相同合同从头重跑。

本轮不创建 bundle、不修改 C++ runner、不运行 screen、confirmation、replication、
Selection、Validation 或 Test。若离线 GO，后续 formal 暂保留全新 roots：screen
`[56256,56272)`、confirmation `[56384,56416)`、replication `[56512,56576)`；
本轮严禁读取，既有任何 root 都不得复用。

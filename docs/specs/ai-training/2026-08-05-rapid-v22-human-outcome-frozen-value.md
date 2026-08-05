# Rapid v22：真人终局 frozen-policy value-head 离线探针预注册

## 状态与问题

状态：**PRE-REGISTERED / NOT RUN**。

Rapid v21 已有效 NO-GO。此前残局 value 原型还证明：g1–g4 自博弈 terminal
return 或 OneStep 残局分数，在现有 dense information state 上不能稳定跨 generation、
跨 actor 泛化。因此本轮不是继续调整旧 value loss，而是检查一个尚未使用的新监督域：
现有高分真人对局的真实终局，是否已经被同域 BGA policy parent 的冻结 hidden
representation 编码到足以学习一个线性 value head。

本轮只允许无 strength root 的快速离线可行性判断。离线 NO-GO 立即关闭路线；
离线 GO 只允许另行预注册 formal export/parity/strength，不构成 #33 Rapid seed GO。

## 唯一变量与禁止项

相对 Rapid v6 冻结 parent，唯一可训练变量为 `DenseResMlp.value`：

- `value.weight`：512 个 float32 参数；
- `value.bias`：1 个 float32 参数；
- 合计恰好 513 个参数。

encoder、四个 residual blocks、final normalization、policy head 全部冻结；policy
logits 必须 bit-exact。不得训练新 trunk、加入 MLP value representation、混入 g1–g4
self-play terminal return、OneStep value、heuristic leaf value、policy loss、KL loss、
curriculum、winner filter、残局裁剪或按结果重采样。不得扫描 learning rate、epoch、
loss、sample count、baseline margin 或 value scale。

本轮与已关闭残局原型的唯一监督差异是：`target_return` 来自已审计高分真人 BGA
capture，并与训练 policy corpus 完全同域、同 state row 对齐。若这仍不能泛化，则同一
dense representation 上的 terminal-value 路线关闭。

## 冻结输入

### Parent

- bundle：
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- bundle manifest file SHA256：
  `3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61`；
- `policy.ts` SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- eager state semantic SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero value state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

### Policy corpus 与 outcome sidecar

- BGA policy memmap semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- outcome sidecar：
  `artifacts/ai-training/rapid-v22-human-outcome-value-index-v1`；
- outcome sidecar semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- `target_return.i8` SHA256：
  `467db7ad42425b9e541aeed3e7c2ba1b1b2a0ca3f4d88ccb8efa4e7c9ed7f196`；
- `actor.i8` SHA256：
  `27169a141298d05465d2d0d8201035cc85582a3fca35114ef690ec2808bc764e`；
- `age.i8` SHA256：
  `2059bb338a700ea41588232d3141a0c322bfe807745468a97ee2863adcd04167`；
- partition：update `329 groups / 984 games / 118,347 rows`，control
  `64 / 226 / 27,686`，audit `64 / 165 / 19,264`；
- target：当前 engine actor 视角，胜 `+1`、负 `-1`，无 draw。

原 policy payload 不含 value/winner 字段且不被修改。sidecar 已两次从 raw frozen
capture 独立构建为 bit-exact；不重新抓取任何对局。

## 数据读取边界

固定 seed `20260803`，使用现有 `DemonstrationSampler` 的 group → game → decision
counter sampler：

| 用途 | Stream | Rows | 读取时机 |
|---|---|---:|---|
| update | `rapid-v22-human-outcome:update` | 65,536 | 训练前 |
| control balanced | `rapid-v22-human-outcome:control` | 16,384 | 训练前 |
| control micro | 全部 control rows | 27,686 | 训练前 |
| audit balanced | `rapid-v22-human-outcome:audit` | 16,384 | endpoint 冻结后 |
| audit micro | 全部 audit rows | 19,264 | endpoint 冻结后 |

抽样允许固定 counter sampler 自然产生重复，不去重、不补样。update/control/audit
group 互斥。构建 sidecar 时已读取 audit 的标签分布，但在 endpoint 选定前不得把 audit
information state 输入 parent、不得产生任何 audit 模型输出；报告必须分别记录
`audit_labels_indexed=true` 与 `audit_model_outputs_read_before_selection=false`。

## 固定训练合同

1. 从 TorchScript state 恢复 `DenseResMlp`，验证上述所有 parent hash；
2. 手工执行 parent 的 encoder → 4 blocks → final normalization，提取 frozen
   512-d hidden；测试必须证明该 hidden 经原 value head 得到的值与 parent forward
   bit-exact；
3. update/control hidden 分批提取，batch `512`，不得在训练中更新或重算 trunk；
4. 仅解冻 zero-init `value.weight/bias`；
5. objective 为 `binary_cross_entropy_with_logits(raw_value, (target+1)/2)`；部署值仍为
   `tanh(raw_value)`；不得增加 class/actor/age 权重；
6. AdamW，learning rate `3e-3`、betas `(0.9,0.95)`、weight decay `1e-3`；
7. minibatch `2,048`，每 epoch 用 CPU generator seed `20260803 + epoch - 1`
   生成唯一固定 permutation；gradient clip `1.0`；
8. 共 8 epochs，只在 `1,2,4,8` 评估 endpoint；
9. 从 zero head 完整运行两次。两次 endpoint 指标、选中 epoch、value state bytes 必须
   bit-exact；若不一致为 Invalid，不调整 deterministic 设置后续跑；
10. repetition 之间不得复用 optimizer、model、hidden GPU tensor 或编译 state。

第一轮必须在 `60 s` 内输出 epoch 1 control，完整两轮与单次 audit 必须在 `360 s`
内完成。超时为 Invalid，不放宽样本或门槛。

## Baseline

所有 baseline 参数只从固定 update sample 拟合，再原样应用到 control/audit：

1. `constant`：一个全局 mean return；
2. `actor`：actor 0/1 各自 mean return；
3. `age_actor`：四个 age × 两个 actor 的 mean return。

每个 evaluation view 分别计算三者的 MSE、sign accuracy 和 ROC AUC；
`best_simple_mse` 取最小 MSE，`best_simple_auc` 取最大 AUC。不得用 control/audit
重拟合 baseline。已知 control 先手胜局 `142/226 = 62.832%`，因此零输出 MSE `<1`
不是有效证据。

ROC AUC 使用固定 Mann–Whitney 定义，tie 取平均 rank；若子组缺少正/负标签则
Invalid，不跳过。

## Control GO gate 与机械选择

每个 endpoint 同时在 balanced 与 micro control 上计算。只有以下全部成立才 eligible：

1. candidate value MSE `<= best_simple_mse - 0.010`；
2. candidate global AUC `>= best_simple_auc + 0.020`；
3. actor 0 与 actor 1 各自 AUC 均 `>=0.52`；
4. age 2 与 age 3 各自 AUC 均 `>=0.53`；
5. actor 0 与 actor 1 各自 MSE 均至少比该 actor 最佳 simple baseline 低 `0.002`；
6. prediction standard deviation 位于 `[0.03,0.50]`；
7. 所有值、loss、gradient finite，target/actor/age 合同精确；
8. 513 个 value 参数发生变化；所有非 value state semantic hash 与 parent 完全相同；
9. 固定 2,048-row control policy probe 的 masked logits 与 parent `torch.equal`；
10. 两次独立运行 bit-exact。

eligible endpoint 按 `(balanced control MSE, micro control MSE, epoch)` 最小值机械选择。
无 eligible endpoint 即离线 NO-GO，audit 模型输出保持未读。

## 一次性 audit confirmation

只有两次 repetition 已证明选中 state bit-exact 后，才从 repetition 1 对选中 epoch
读取 audit balanced 与 audit micro。两个 view 均须满足：

1. candidate MSE `<= best_simple_mse - 0.005`；
2. candidate global AUC `>= best_simple_auc + 0.010`；
3. actor 0/1 各自 AUC 均 `>=0.51`；
4. age 2/3 各自 AUC 均 `>=0.51`；
5. 两个 actor 各自 MSE 不差于对应最佳 simple baseline；
6. prediction standard deviation位于 `[0.03,0.50]`；
7. policy/state 完整性门继续成立。

任一失败为离线 NO-GO，不读取 strength root、不追加 endpoint、不换 loss/scale。

## 输出与判定边界

输出根固定：

`artifacts/ai-training/rapid-v22-human-outcome-frozen-value/seed-20260805-v1/`

写出一个不可变 `report.json`，包括源码 commit、pinned image ID、runtime snapshot、
所有输入 hash、固定 references semantic hash、baseline、两次 endpoint、policy/value
state hash、audit 读取状态、耗时和 peak CUDA bytes。离线 GO 时额外写出 canonical
little-endian float32 `value_weight.f32` 与 `value_bias.f32` 供下一张 formal spec 绑定；
NO-GO 不写模型文件。

最终 verdict：

- `GO`：存在唯一机械选中 endpoint、两次训练 bit-exact、control 与一次性 audit
  全部通过；只允许进入另行预注册的 formal export/parity/strength；
- `NO-GO`：运行有效但无 eligible endpoint或 audit 未通过；关闭真人 terminal value
  在当前 frozen dense representation 上的路线；
- `INVALID`：输入/hash/runtime/隔离/确定性/时限/finite/atomicity 任一合同失败；只允许
  修复基础设施后以同一合同从头重跑。

本轮不创建 release bundle，不修改 C++ runner，不运行 formal、screen、confirmation、
replication、Selection、Validation 或 Test。为可能的后续 formal 暂保留
`[55936,55952)`、`[56064,56096)`、`[56192,56256)`，本轮严禁读取；已关闭 v21 的
`[55552,55872)` 也不得复用。

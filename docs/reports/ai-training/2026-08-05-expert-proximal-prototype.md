# Expert-proximal 原型 NO-GO

## 结论

Rapid v8 之后的 expert-only 原型没有找到可授权正式强度评测的更新方式。
不受约束地继续训练会明显记忆训练 group、损害独立诊断 group；加入
`KL(g0 || candidate)` 或只训练 policy head 虽然把策略偏移压到很小，仍没有
同时保持诊断 NLL 和 accuracy。因此本原型机械裁决为 `NO-GO`，不生成正式
candidate，不读取任何 strength、Selection、Validation 或 Test root，也不继续
调整 KL 权重。

这不是 replay 数据不可用的结论。结果只否定“从当前 g0 出发，继续用相同专家
动作做固定 256 次更新”这一更新方向。g0 已经在同一批训练 group 上完成
524,288 个样本的 warm-start；继续优化同一监督目标主要增加 group 记忆，并不
提供新的动作改进方向。

## 输入与隔离

- parent checkpoint：
  `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/warm-start/checkpoint-000256`；
- parent checkpoint SHA256：
  `9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286`；
- demonstration corpus：165,297 decisions、1,375 games、457 train groups；
- corpus manifest SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- runtime：冻结镜像 `seven-wonders-duel-dgx:25.11-v1`、CUDA、确定性算法；
- 不打开冻结的 64-group supervised heldout；只在既有 457 train groups 内按
  `SHA256("expert-only-internal-group-v1:" + group_id)` 固定划出 64 个内部
  diagnostic groups，其余 393 个 group 用于原型更新；
- 每个比较使用独立 counter-sampler stream 和固定 4,096-sample probe；
- 所有原型只在进程内运行，不写 checkpoint 或训练 artifact。

## 无约束继续训练

从 g0 的完整 model/optimizer 状态继续用全部 457 groups 训练时，监督 probe 随
更新次数持续改善，但这不能区分泛化和记忆：

| 总 step | NLL | accuracy | `KL(g0 || candidate)` | argmax changed |
| ---: | ---: | ---: | ---: | ---: |
| 256（g0） | 1.089138 | 60.400% | 0 | 0 |
| 512 | 0.890560 | 68.726% | 0.133606 | 25.732% |
| 1,024 | 0.615170 | 79.932% | 0.409484 | 31.079% |
| 2,048 | 0.361125 | 88.037% | 1.056290 | 35.938% |

固定 393/64 group 边界后，只在 393 groups 上追加 256 updates 得到：

| partition | g0 NLL / accuracy | 更新后 NLL / accuracy | KL | argmax changed |
| --- | ---: | ---: | ---: | ---: |
| prototype train | 1.063865 / 61.499% | 0.800152 / 73.706% | 0.155350 | 24.170% |
| internal diagnostic | 1.101117 / 58.911% | 1.247716 / 53.613% | 0.116898 | 25.220% |

训练组提升的同时诊断组 NLL 增加 0.146599、accuracy 下降 5.298pp，因此无约束
继续训练被否定，没有进入 strength screen。

## 近端约束比较

三档均从相同 g0 重新开始，使用 fresh AdamW、learning rate `1e-4`、batch
2,048、256 updates，并冻结 value head：

- `full-kl2`：全部 policy 路径参数，expert CE + `2 * KL(g0 || candidate)`；
- `full-kl4`：全部 policy 路径参数，expert CE + `4 * KL(g0 || candidate)`；
- `policy-head-kl2`：只更新最后的 policy linear head，expert CE +
  `2 * KL(g0 || candidate)`。

同一 `expert-proximal-diagnostic-v1` stream 上的精确 g0 基线为 NLL
1.098814、accuracy 60.327%。结果为：

| profile | diagnostic NLL | delta | accuracy | delta | KL | argmax changed | train NLL / accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g0 | 1.098814 | — | 60.327% | — | 0 | 0 | — |
| full-kl2 | 1.108305 | +0.009491 | 60.010% | -0.317pp | 0.015718 | 8.569% | 0.962939 / 67.090% |
| full-kl4 | 1.103810 | +0.004996 | 60.254% | -0.073pp | 0.008534 | 6.104% | 0.990049 / 65.723% |
| policy-head-kl2 | 1.102313 | +0.003499 | 60.010% | -0.317pp | 0.005537 | 4.712% | 1.038187 / 63.037% |

三档 value head 都与 g0 完全一致。最接近的 `full-kl4` 仍同时损害 diagnostic
NLL 和 accuracy；没有档位满足“训练改善且诊断不退化”的事前机械选择原则。

## 裁决与下一信号

本原型不注册 evaluation candidate，也不分配 fresh strength roots。后续不得：

- 在这三档之间用比赛结果挑选；
- 微调 learning rate、KL 权重、update 数或 internal group 划分；
- 把 train-only 改善描述成训练有效性；
- 打开 replay supervised heldout、Selection、Validation 或 Test。

下一条可检验路线必须引入新的、合法且可审计的动作改进信号，同时继续以 BGA
专家 corpus 锚定策略。优先验证的是在 g0 到达状态上采集冻结 `one_step:v1`
动作的 DAgger-style teacher 数据：先用内部 game split 证明 teacher-label
泛化改善且 BGA diagnostic 不退化，再决定是否分配 fresh strength roots。纯粹
复用弱 value、终局 winner 或继续拟合相同 expert label 均不再作为下一票。

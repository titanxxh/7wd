# Rapid v25 对局组中心化动作先验：development 选路

## 结论

本轮只把 Rapid v24 已经用过的 control partition 降级为 development，比较新的
去混杂估计与上下文化方式；没有读取 v24 audit observation/model outputs，也没有
读取任何 strength root。结果支持冻结一条新机制：

1. outcome target 先在每个 `group × absolute actor` 内中心化，消除对阵固有胜率和
   先手座位差异；
2. 只按公开 age 拟合四组 action-family 自然梯度；
3. 部署时逐 state 缩放 family correction，给 parent top action 保留固定
   `1e-6` cross-family logit 边界，因此精确 top action 不变，但完整 softmax prior
   可以变化。

最终 development 视图的 group-macro outcome gain 为 `0.000997637`，10,000 次
group bootstrap 95% CI 为 `[0.000405976, 0.001652145]`；actor 0/1、age 2/3
全部为正，parent/candidate top-family changed count 精确为 `0`。它只授权在从未看过
模型输出的 audit partition 上做一次预注册确认，不是离线 GO 或实战强度结论。

## 身份与隔离

- source commit：`b0dbbac1dffe577cf088fa0e657b6022ef1ec673`，clean worktree；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- parent bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- demonstration semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- outcome semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- action descriptor SHA256：
  `55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`；
- development：原 v24 control，`64` groups、`226` games、`27,686` rows；
- update：`329` groups、`984` games、`118,347` rows；
- audit model outputs、self-play、OneStep、search visits、strength、Selection、
  Validation、Test 均未读；没有重新抓取 replay 或写 candidate。

三个 read-only diagnostic 都在 pinned 容器内从原 memmap 重新执行 parent inference，
分别耗时 `18.222 / 22.908 / 9.283 s`；运行时 vLLM 与 ComfyUI 保持在线。

## 上下文边界

固定 age×actor residual 下，所有 raw correction 都在 update macro KL `0.002` 求
唯一 scale：

| Context | Development macro gain | 95% CI | Accuracy delta | Actor 0/1 | Age 2 | 判读 |
|---|---:|---:|---:|---:|---:|---|
| constant | `0.000916` | `[-0.000273,0.002131]` | `-0.414pp` | `+ / +` | `+0.000234` | v24 复现 |
| actor | `0.000553` | `[-0.000637,0.001775]` | `-0.304pp` | `+ / +` | `-0.000250` | 更差 |
| age | `0.001090` | `[-0.000113,0.002318]` | `-0.358pp` | `+ / +` | `-0.000081` | CI/age 2/accuracy 仍失败 |
| age×actor | `0.000914` | `[-0.000195,0.002049]` | `-0.387pp` | `+ / +` | `-0.000178` | 更差 |

因此单纯给 v24 增加 seat/age 参数没有形成独立 group 证据，也没有解决准确率回退。

## 对局组去混杂

对每个 partition 独立计算 `group × actor` 的 row-weighted terminal-return mean，再以
`target - mean[group,actor]` 作为 outcome residual。该 baseline 不进入部署模型，
不使用 action、policy logits、终局类型或 group 之外的玩家身份；它把估计量改为
同一对阵、同一绝对座位内的胜负协方差。

| Residual / context | Development macro gain | 95% CI | Actor 0/1 | Age 2/3 |
|---|---:|---:|---:|---:|
| group×actor / constant | `0.000979` | `[0.000396,0.001599]` | `+ / +` | `+ / +` |
| group×actor / age | `0.001042` | `[0.000421,0.001734]` | `+ / +` | `+ / +` |
| additive group×actor + age×actor / age | `0.001046` | `[0.000423,0.001739]` | `+ / +` | `+ / +` |

additive two-way baseline 没有相对更简单的 group×actor baseline 提供实质增益，因此
不进入正式票。选择 age context 是因为公开阶段改变动作族含义，且在去混杂后 age 2/3
方向都为正；不选择 actor 或 age×actor 参数。

## Parent-argmax 保留机制

group×actor / age raw delta 的 update scale 为 `6.918633143856271`，canonical
float32 delta SHA256 为
`e8ad313eab2f9c16ed75efe57a0d7f9d41e9fb5c9e550c5662fd3ba051babc37`。
对每行固定：

```text
raw_bias[action] = delta[public_age, family(action)]
alpha = min(1, min_over_higher_bias_competitors(
    max(0, parent_top_logit - competitor_logit - 1e-6)
    / (competitor_bias - top_bias)))
candidate_logit[action] = parent_logit[action] + alpha * raw_bias[action]
```

同 family 内添加相同 bias，排序不变；跨 family competitor 被保留边界约束。最终
development 结果：

| 指标 | Update | Development control |
|---|---:|---:|
| group-macro outcome gain | `0.000677869` | `0.000997637` |
| group bootstrap 95% CI | — | `[0.000405976,0.001652145]` |
| actor 0 / 1 gain | `0.000723 / 0.000632` | `0.000741 / 0.001261` |
| age 2 / 3 gain | `0.001027 / 0.000887` | `0.001173 / 0.001826` |
| effective KL | `0.001922018` | `0.001975889` |
| NLL delta | `+0.000716851` | `+0.000307326` |
| macro alpha mean | `0.988964` | `0.989616` |
| capped fraction | `2.1970%` | `2.0830%` |
| top-family changed | `0 / 118,347` | `0 / 27,686` |

development control 的 64 groups 已参与机制选择，后续不得再把它当确认集、扫描
margin/KL/ridge/context 或修改 gate。唯一下一步是先冻结正式合同，再从 update 独立
复算两次；只有 delta bytes 一致后才能第一次读取 audit model outputs。

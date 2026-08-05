# Rapid v17 anchored structured v5：可复现 NO-GO

状态：`NO-GO`。两次 repetition 的 pretrain、全部七个 endpoint、模型 state hash
和候选指标逐字段一致；64-update endpoint 已改善 teacher preference 与 BGA
accuracy，但唯一未通过的 BGA NLL 保持门超限 `0.0004300739`。不得把近失写成
GO，也不授权 strength root、正式候选或 #33 放大链。

- source commit：`f1773d7be31c5041383f393b45b1146b21786ba8`，clean worktree；
- systemd invocation：`1f5a8788a6aa4e749f845ef426d73902`，退出状态 `0`；
- report SHA256：
  `77c6fb2928f0db02ab2b1976ed7c8ac5e4dcc815f23003a45c57c0248927a6a6`；
- private artifact：
  `artifacts/ai-training/rapid-v17-anchored-structured-prototype/seed-20260805-v5/report.json`；
- 总耗时 `238.42890359600278` 秒；repetition 1/2 分别为
  `126.25105120499938` / `110.49916767700051` 秒；
- peak CUDA allocation：`874,891,264` / `874,594,304` bytes；process peak
  RSS `5,769,776 KiB`；cgroup peak `3,368,361,984` bytes。

## 输入、隔离与复现

只读取冻结的 BGA/preference `update` 与 `control`：demonstration
`d60bb46…daed1`、BGA split `dcea2713…25dd`、preference
`ef063cb6…26b34`。Parent bundle 为 `a5432019…95b31`，parent state 为
`ec1b0a5e…0b9f6`，action descriptor 为 `55cf7841…bb2f5`。

Audit payload、strength/Selection/Validation/Test root 均未读；没有重新抓取 replay、
生成逻辑对局或读取终局 target。两次 pretrain state 均为
`2efbef2a75637e9e0b2a4fd48065a8bed7e6a42040eabd6cdd2e2cb740688bf2`，
control 指标与冻结 Structured v2 行为容差匹配。排除时间与显存字段后，两次 run
视图完全相同。另从 artifact 移除 `report_sha256` 后独立重算 semantic SHA，结果与
报告内 hash 相同。

## 候选结果

| Update | Scale | BGA NLL 增量 | BGA accuracy | Teacher loss 改善 | Pair accuracy 增量 | Top-1 增量 | 未通过门 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | -0.012490 | +0.000260 | 63.818% | 0.39% | -0.012pp | +0.049pp | 改动率下限、loss、pair accuracy |
| 2 | -0.023274 | +0.000574 | 63.965% | 0.77% | +0.003pp | 0.000pp | 改动率下限、loss、pair accuracy |
| 4 | -0.045427 | +0.001504 | 64.014% | 1.71% | +0.107pp | -0.244pp | loss、pair accuracy、top-1 |
| 8 | -0.078658 | +0.003623 | 64.258% | 3.38% | +0.539pp | +0.244pp | BGA NLL |
| 16 | -0.080048 | +0.002555 | 64.111% | 3.38% | +0.685pp | +0.391pp | BGA NLL |
| 32 | -0.107819 | +0.002363 | 64.307% | 4.61% | +1.113pp | +0.586pp | BGA NLL |
| 64 | -0.173959 | +0.002430 | 64.355% | 6.21% | +1.480pp | +0.781pp | BGA NLL |

冻结 v6 baseline 为 BGA NLL `1.0447920635342598` / accuracy
`0.63818359375`，teacher pairwise loss `1.0159804155772054` / weighted
accuracy `0.48966374503730353` / top-1 `0.22705078125`。64-update endpoint
的 BGA accuracy 不仅未退化，反而提高 `0.537109375pp`；teacher argmax changed
`3.955078125%`，BGA/teacher reference KL `0.0028749 / 0.0030408`，其余机械门
全部通过。BGA NLL 实际为 `1.0472221374511719`，允许最大值
`1.0467920635342597`，故正式判定仍是 `NO-GO`。

## 结论与边界

结构化 residual 已经证明可以在冻结 Dense parent 上产生可复现的 preference
增益；失败不再是表示能力、反馈延迟、灾难性遗忘或离散动作退化。当前边界是概率
校准：候选改变了少量非 argmax logit，虽提升 BGA top-1，却使专家标签 NLL 略高。

下一实验若继续，只能在不修改输入、parent、architecture、endpoint、候选门和
root 隔离的前提下，预注册一个针对 BGA 校准的训练单变量。不得事后缩放 endpoint、
在 control 上搜索超参或把 NLL 上限放宽为本次结果。

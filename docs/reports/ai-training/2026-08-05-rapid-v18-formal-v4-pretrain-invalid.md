# Rapid v18 formal v4：pretrain accuracy 分类 INVALID

状态：`INVALID`，停止于第一 repetition residual/candidate 前；candidate lock、
audit、bundle、strength 均未读。

- source commit：`9df85787dadb687c3c59f38b218d7ee6d76203e8`；
- invocation：`1a3f60f150674b7bbc7b5fb4f0979162`；
- elapsed：`102.60426725699654` 秒；
- failure SHA256：
  `05faddb219e8c4174c50f3d318a6a114dbd90689e3708652eb1d6d8b7e9bfa89`；
- artifact：`artifacts/ai-training/rapid-v18-formal/seed-20260805-v4/failure.json`。

实际 BGA NLL/accuracy `1.4451815188 / 0.4541015625`，teacher pairwise
loss/accuracy/top-1 `0.8482746904 / 0.4704552022 / 0.2333984375`。NLL/loss
均在 `1e-4` 内，BGA accuracy 完全相同，top-1 只差 `1/2048`；只有 weighted
pairwise accuracy 漂移约 `0.0002757`，因代码把它按连续 loss 使用 `1e-4` 而失败。

Weighted pairwise accuracy 是 accuracy 指标，且 v1/v4 的跨 Inductor 进程漂移
都小于一个 control sample 比例。v5 在任何候选/audit 前只把 formal recipe 的该
pretrain 容差冻结为 `1/2048`，与 BGA/top-1 accuracy 对齐；prototype 历史 recipe
仍为 `1e-4`，所有 endpoint/audit/strength 门不变。

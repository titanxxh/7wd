# Rapid v18 expert-weighted anchored residual：可复现 GO

状态：`GO`。预注册的唯一变量 `expert/preference=0.625/0.375` 将 Rapid v17
的 BGA NLL 近失修复为 `+0.0010056`，同时保留 teacher preference 的明确改善。
两次 repetition 的可复现视图与所有 model state hash 完全一致；update 32/64
均通过，冻结排序机械选择 teacher loss 更低的 update 64。

- source commit：`afe595f3ed9c29754d019d433cfc8cae2b496c15`，clean worktree；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- systemd invocation：`80358e1f071e4b5ea3f1814c2c36d01e`，退出状态 `0`；
- report SHA256：
  `f7c6fc4bf8599338539c056c08a7bd60a13c1ea0f79dcea2bdbae349c2d51e3f`；
- private artifact：
  `artifacts/ai-training/rapid-v18-expert-weighted-anchored-prototype/seed-20260805-v1/report.json`；
- 总耗时 `300.11783303200355` 秒；repetition 1/2 分别为
  `161.57509002699953` / `136.78445205599564` 秒，均满足 `180` 秒第一 run
  与 `480` 秒总时限；
- peak CUDA allocation：`874,891,264` / `874,594,304` bytes；process peak
  RSS `5,513,396 KiB`；cgroup peak `5,491,724,288` bytes。

## 实现与验证

训练脚本只暴露 `--output`；loss coefficient 固定在不可变 recipe 中。原 v17
`0.5/0.5` recipe 同时保留为回归合同。Pinned container 中相关 Python tests
`20/20` 通过，另在 GB10 上真实完成
`torch.compile(fullgraph=True)` forward/backward，确认 frozen parent 无梯度、
scale gradient 打开且 objective 有限。

运行前工作树 clean、输出目录不存在、没有其他 Docker 训练任务。容器禁用网络，
只挂载现有仓库与 ignored artifact 输出。Audit payload、recovery heldout、strength、
Selection、Validation、Test 均未读；没有重抓 replay 或生成新逻辑对局。

两次 pretrain state 均为
`2efbef2a75637e9e0b2a4fd48065a8bed7e6a42040eabd6cdd2e2cb740688bf2`，
parent state 均为 `ec1b0a5e…0b9f6`。排除 repetition/time/peak memory 后，两次
run 逐字段相同。另移除 report 内 hash 后独立重算 semantic SHA，与记录值一致。

## 机械结果

冻结 v6 baseline：BGA NLL `1.0447920635342598` / accuracy
`0.63818359375`；teacher pairwise loss `1.0159804155772054` / weighted
accuracy `0.48966374503730353` / top-1 `0.22705078125`。

| Endpoint | BGA NLL / 增量 | BGA accuracy / 增量 | Teacher loss / 改善 | Pair accuracy / 增量 | Top-1 / 增量 | 结果 |
|---:|---:|---:|---:|---:|---:|---|
| 32 | 1.0463402 / +0.0015481 | 64.160% / +0.342pp | 0.9814555 / 3.40% | 49.787% / +0.820pp | 23.096% / +0.391pp | GO |
| 64 | 1.0457976 / +0.0010056 | 64.307% / +0.488pp | 0.9693249 / 4.59% | 49.891% / +0.925pp | 23.242% / +0.537pp | GO / selected |

Selected update 64 的 residual scale 为 `-0.13170377910137177`，model state
SHA256 为 `2814504b04c029f0ba7eaa3bb1eba37b5e34d40cf95239d6f5a44e0e57d4ce55`。
Teacher argmax changed `3.0762%`；BGA/teacher reference KL 分别为
`0.0017197891 / 0.0018287870`。全部九个冻结 gate 为 true。

## 决策边界

这个 `GO` 证明 fixed expert weighting 能在历史数据上形成可复现且保持 BGA 的
结构化 residual；它还不是 OneStep 实战强度结论。Prototype 没有保存可复用权重，
也未消费任何新 root。

下一步只授权：在新 clean commit 上按完全相同 seed/recipe 重做 selected update 64，
保存并验证组合 TorchScript/bundle，随后按单独预注册的全新同 root 双座位
screen/confirmation/replication 判定强度。不得把本报告直接当作 #33 rapid seed GO。

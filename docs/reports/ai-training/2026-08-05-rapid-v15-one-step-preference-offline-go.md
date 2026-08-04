# Rapid v15：全动作偏好离线资格 GO

规格：[Rapid v15：跨代 OneStep 全动作偏好蒸馏](../../specs/ai-training/2026-08-05-rapid-v15-cross-generation-one-step-preferences.md)

## 结论

Rapid v15 的 15A 离线资格得到有效 `GO`。正式作业在冻结的 g1–g4
1,024 局、126,133 个决策上生成 1,243,034 个全动作偏好项，从 Rapid v6
parent 重复训练两次，机械评估 28 个 endpoint，锁定 update 16、alpha 0.5，
随后才读取 audit partition。两次 audit 完全一致，全部资格门通过。

正式作业耗时 `2,391.388017 s`，低于 `3,300 s` 上限。终态明确记录
`strength_roots_read=false`；15A 没有读取 screen、confirmation、replication、
Selection、Validation 或 Test。本报告只授权按预注册合同执行 15B，不构成强度
GO 或发布授权。

## 正式身份

- source commit：`1c24dd38dd8d27d6e59fe38ffff51a7898cf4d05`；
- clean worktree：`true`；
- image：`seven-wonders-duel-dgx:25.11-v1`；
- evaluation runner SHA256：
  `d57f03f5ac4dc409091e28fe7f5ed4f604efb8a2e87fa7a62fa0937f5c491110`；
- run manifest SHA256：
  `58b2768ffa8efbe834c0410dc4e8fee508d7b04109cd002009c9f646a5945e1c`；
- terminal report SHA256：
  `ad1e9deba013d1d4cefc81c9c6e77b8df46ed30240a9ccaa371e86a4b2345fb0`；
- candidate bundle SHA256：
  `0024b0229845f73fc968d31d7dc375c7a2b9943d56a62be1fabd9b5509f0149d`；
- candidate checkpoint SHA256：
  `cf855e6adb3e38949a798000c39abb4b9d29e548a055518e600b5defc203af6f`；
- candidate model-state SHA256：
  `3b7b38abb4d22915aa9bb7e7e8081724df08a79d1acc125e45c837c5506745d1`；
- frozen value-state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

## 数据与隔离

Teacher pair split 独立复算为每代 80/24/24 pairs，四代合计
320 update / 96 control / 96 audit pairs。BGA group split 为
329 update / 64 control / 64 audit groups。

| 项目 | 数量 |
|---|---:|
| source pairs / games | 512 / 1,024 |
| source decisions / labels | 126,133 / 126,133 |
| preference entries | 1,243,034 |
| maximum legal actions | 90 |
| update/control index rows | 78,814 / 23,774 |
| audit index rows | 23,545 |

Sidecar set SHA256 为
`0852116956030aead250727f80e4d5502bebc83431992610893d7d667effaebd`；
update/control index SHA256 为
`ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34`；
audit index SHA256 为
`91c6bb5576fd5d41f4ca1a84db23083eceb0d7c8b6193099f43fa3c45ae6dc5c`。
独立验证逐个重算了 1,024 个 sidecar 及全部 private index 文件的 byte count、
SHA256 和 mode `0600`。两个 index 均明确记录不含 terminal payload 或 source
search visits。

Run manifest 的隔离位全部保持为未读/未用：没有重新抓 replay、生成新 self-play、
改变 source action、把 terminal payload 或 source visits 用作 target，也没有提前
map audit、读取 BGA supervised heldout、Selection、Validation 或 Test。

## 训练与 control 选点

两次 64-update CUDA 训练的 metric、model/optimizer hash 和七个方向快照完全一致。
单次正式训练记录 `131,072` samples、`8.170462 s`、`16,042.177 samples/s`；
value state 前后 hash 完全一致。

28 个冻结 endpoint 中 9 个通过 control gates。机械排序选择 update 16、
alpha 0.5：

| control metric | parent | candidate | 结果 |
|---|---:|---:|---|
| teacher pairwise loss | 1.0379247361 | 0.9749083130 | 改善 6.07% |
| teacher pairwise accuracy | 0.4893906332 | 0.5017935342 | +1.2403 pp |
| teacher top-1 accuracy | 0.2355093800 | 0.2432909902 | +0.7782 pp |
| BGA NLL | 1.0677419379 | 1.0696132481 | +0.0018713 |
| BGA accuracy | 0.6271972656 | 0.6291503906 | +0.1953 pp |
| teacher argmax changed | 0 | 0.0339446454 | 合格 |
| teacher reference KL | 0 | 0.0018652925 | 合格 |

Selection report SHA256 为
`135f965afe71d19f1032c887b902882001606276be34b4537961ab7079f40623`；
candidate lock SHA256 为
`40c661621ef848143e5f8419d3cfab4f819694cfb5ffc66da526aee6c41228a4`。

## Fresh audit

Candidate lock 写入后，audit 重复两次且逐项完全一致：

| audit metric | parent | candidate | 结果 |
|---|---:|---:|---|
| teacher pairwise loss | 1.0424570648 | 0.9793061095 | 改善 6.06% |
| teacher pairwise accuracy | 0.4868022384 | 0.4984728680 | +1.1671 pp |
| teacher top-1 accuracy | 0.2405606286 | 0.2473985984 | +0.6838 pp |
| BGA NLL | 1.0016212761 | 1.0043201521 | +0.0026989 |
| BGA accuracy | 0.6481933594 | 0.6496582031 | +0.1465 pp |
| teacher argmax changed | 0 | 0.0341473774 | 合格 |
| teacher reference KL | 0 | 0.0018929048 | 合格 |

Audit report SHA256 为
`61f6cd90520e5139ac41b74076f8952ddbba0c70a9d906ea4e96732332fa1b27`。

## 执行与独立复核

正式作业由 user systemd transient unit 在固定容器中执行：

```text
python tools/ai/run_neural_search_preference_distillation.py \
  --runner /workspace/build/duel_evaluation_runner \
  --output /workspace/7wd/artifacts/ai-training/rapid-v15-one-step-preference/seed-20260803-v1 \
  --relabel-workers 4
```

终态为 `Result=success`、`ExecMainStatus=0`。独立只读复核没有调用训练脚本的 gate
函数，而是重新计算所有 sealed JSON 语义 hash、bundle/model hash、split 数量、
全部 sidecar/index 文件 hash、28 个 control endpoint gates 与机械排序、audit
gates、value 冻结和跨报告引用。复核终态为 `VERIFIED-GO`，与正式 terminal report
完全一致。

下一步只能使用已冻结的相同 bundle 读取
`learner-one-step-preference-v1-screen=[53632,53648)`。Screen 通过前不得 armed
confirmation；15B 通过前不得读取 64-root replication。

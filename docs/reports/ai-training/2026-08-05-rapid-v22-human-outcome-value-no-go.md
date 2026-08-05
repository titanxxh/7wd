# Rapid v22 真人终局 frozen value：NO-GO

## 结论

Rapid v22 是有效的离线 **NO-GO**。两次独立训练 bit-exact，513 个 value-head
参数正常变化，parent policy logits、hidden pipeline 和全部 non-value state 均保持
bit-exact；但没有任何预注册 endpoint 同时通过 balanced 与 micro control。

最佳 endpoint 为 epoch 1。其 balanced control MSE `1.052105`，明显差于只从 update
拟合的 simple baseline `0.933299`；global AUC `0.564969`，也低于 age×actor
baseline `0.678586`。后续 epoch 的 MSE 单调恶化，说明 frozen v6 hidden 可以继续拟合
update BCE，却不能把高分真人终局泛化到独立 player-pair groups。

因此不读取 audit 模型输出，不创建 candidate head，不读取任何 strength root。本结果与
此前 self-play 残局 value 结论共同关闭：在当前 dense representation 上只更换 terminal
return 来源、value loss、训练时长或 scale 的路线。

## 冻结身份

- source commit：`cde9152354f7c378285859f865212acbdcbbac9b`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- parent bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- parent eager state semantic SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- policy corpus semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- outcome sidecar semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- report semantic SHA256：
  `983af4276a13c9e3187ed006802bf723bc482b7eb7565bc8ccb5f3b75e47a7fd`；
- report file SHA256：
  `a295806dff0e17da76c995bfb9252df4bee09020c951d4a511841ab714534b03`。

固定 reference semantic SHA256：

| View | SHA256 |
|---|---|
| update 65,536 | `b531d993372f4284d1b9ec0c3c4ef6d60ad030d6af50966bd768316cb62f60f5` |
| control balanced 16,384 | `428f01281bebcfb9e945875645a0cb6fc99737f8eff6aadc28a70c4fe98f4776` |
| control micro 27,686 | `585c4d6983cf26b4d353af678acfcdd30bee864d0c1ed99598d1e92c762fdc97` |
| audit balanced 16,384（未产生模型输出） | `96382b10785618443e05cf7cea68c7a2ff11567b40e2091a08b0dd806de25df7` |
| audit micro 19,264（未产生模型输出） | `5e7657ec7c7f1970417ae82cc23ced206865f20e2d7eb25c698943727b688eea` |

## Control 结果

两次 repetition 的所有 endpoint 指标和 value state hash 完全相同：

| Epoch | Balanced MSE | Balanced AUC | Micro MSE | Micro AUC | 结果 |
|---:|---:|---:|---:|---:|---|
| 1 | 1.052105 | 0.564969 | 1.067346 | 0.547291 | NO-GO |
| 2 | 1.092087 | 0.559963 | 1.107979 | 0.542758 | NO-GO |
| 4 | 1.127312 | 0.560641 | 1.147140 | 0.541711 | NO-GO |
| 8 | 1.154307 | 0.559400 | 1.169566 | 0.543920 | NO-GO |

Baseline：

| View | Best simple MSE | Best simple AUC |
|---|---:|---:|
| balanced | 0.933299 | 0.678586 |
| micro | 0.958070 | 0.622595 |

epoch 1 的进一步失败证据：

- balanced actor 0/1 AUC：`0.524034 / 0.515939`；
- micro actor 0/1 AUC：`0.551954 / 0.510492`；
- balanced age 2/3 AUC：`0.582143 / 0.526457`；
- micro age 2/3 AUC：`0.553465 / 0.515891`；
- balanced 两个 actor MSE 都差于对应 simple baseline；
- micro 两个 actor MSE 同样都差于对应 simple baseline。

模型对 age 0 和先手方向有部分信号，但这正是已知先手偏差；它没有形成跨 actor、
尤其 age 3 的稳定 position value。继续训练只提高 update fit，并放大 control value
幅度和误差。

## 完整性、性能与隔离

- `reproducible=true`；
- 两轮选中 endpoint 均为 `null`；
- trainable parameters 恰好 `513`；
- `hidden_pipeline_bit_exact=true`；
- `policy_logits_bit_exact=true`；
- `nonvalue_state_unchanged=true`；
- `value_state_changed=true`；
- 总 wall time `15.243988 s`；
- repetition 1/2 分别 `4.446438 s / 2.376663 s`；
- peak CUDA allocated `401,404,416 bytes`；
- process peak RSS `4,876,496 KiB`，主要来自已验证的 6.8 GB policy memmap 页面；
- audit labels 已建索引，但 selection 前后均未产生 audit 模型输出；
- 未重新抓取 replay，未修改 policy payload，未读取 self-play terminal、OneStep
  value、strength、Selection、Validation 或 Test。

命令：

```bash
docker run --rm --gpus all --ipc=host --user 1000:1000 \
  --env HOME=/tmp/duel-home --env PYTHONPATH=/workspace/7wd \
  --mount type=bind,src=$PWD,dst=/workspace/7wd \
  --workdir /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 \
  tools/ai/probe_human_outcome_frozen_value.py \
  --output artifacts/ai-training/rapid-v22-human-outcome-frozen-value/seed-20260805-v1
```

实现前 focused verification：7 tests OK；真实 32-row GPU 回归证明 frozen hidden
可用于 value-head backward 且 pipeline bit-exact。

## 出口

Rapid v22 关闭。不得扫描 learning rate、epoch、sample count、class weighting、
terminal scale、残局窗口或 value MLP；不得运行暂保留的 `[55936,56256)` strength
域。下一条路线必须改变 information representation、直接搜索 target/机制，或提供
terminal return 之外的新可泛化监督；仅在当前 dense hidden 上继续训练 value 没有依据。

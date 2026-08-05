# Rapid v31 Elo 差技能偏好策略：development NO-GO

## 结论

Rapid v31 是有效、快速且可复现的 development **NO-GO**。1,375 局 private Elo
sidecar 从冻结输入独立构建两次，manifest 与 gap payload 逐字节一致；两次完整
policy scan 的 sampler rows、逐 update/endpoint metric 与 model/optimizer/value
state 也逐字段一致。首份 sidecar `109.248 s` 出 progress，两次构建分别
`109.242 / 106.586 s`，两次 GPU scan 分别 `11.336 / 7.077 s`，总计
`240.949 s`，满足冻结的 `<120 / <360 s` 时限。

但是没有 endpoint 同时通过冻结门。最接近的 32-update endpoint 在 control/audit
的 canonical macro skill gain 都为正，分别为 `0.000160667 / 0.000526353`，但等权
mean 只有 `0.000343510`，低于 `0.0005`。其 control decision-micro skill gain 为
`-0.000096983`，control actor 1 为 `-0.000450044`，合并 age 3 为
`-0.000176063`；control/audit outcome gain 的等权 mean 也为微弱负值
`-0.000000912`。因此这不是足以进入 fresh-root strength 的一致技能更新。

这排除了当前固定 `0.25 expert CE + 0.75 Elo-skill PG + 2 parent KL`、32 updates
以内，把整局开局 Elo 差广播到真人动作的配方。Elo 与胜率在对局级确有关系，但该
全局玩家技能标签无法稳定识别哪些具体动作比同组其他动作更好；不得把 32-update
endpoint 的局部正 macro 改称 GO，也不得继续扫描本票权重、lr 或 endpoint。

## 冻结身份与运行

- preregistration commit：`d0e693b`；
- initial implementation commit：`fadd710`；
- valid source commit：`d6fa647882606dc5b16b4e13b44b251b2374c9b9`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- demonstration/outcome semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- evidence/games CSV file SHA256：
  `4e29be3f6c7db8f9bc7b4e8355ea3df84e55dea4daf7a823e27c52b43c5d209c` /
  `5747c8527c0a6e486208df634bacd37c621ef3e091883addeb092cb716b53cac`；
- selected capture identity SHA256：
  `483b6bdc702780e8214840aa11b865988291560df0fe979e9c0bfd15379d9ab1`；
- artifact：
  `artifacts/ai-training/rapid-v31-elo-gap-policy/development-v1/report.json`；
- report semantic/file SHA256：
  `0b50811d1f4ed8c03106830b0ef777f65460499b7ac197b6b789198070a2dc45` /
  `f11ddc6a572cb33a4f853e184938f223327a6c6c323056af79a07378c8d50f70`。

正式命令：

```bash
docker run --rm --network none --user 1000:1000 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_elo_gap_policy.py \
  --output artifacts/ai-training/rapid-v31-elo-gap-policy/development-v1
```

首个 implementation `fadd710` 的第一次尝试在 `135.696 s` 才完成首份索引，按
冻结 `<120 s` 门判为 `INVALID`，且在任何 model scan 前停止。失败证据保留在 ignored
`artifacts/ai-training/rapid-v31-elo-gap-policy/invalid-first-progress-fadd710/`。
随后只并行化相同 file/semantic hash 校验并把无关 demonstration hash 移到 sidecar
之后；没有改变数据、label、训练配方或门槛。修正通过完整回归后由全新固定根重跑，
产生本报告的有效 NO-GO。

## Sidecar 与技能身份

- 两次 sidecar semantic SHA256：
  `a79a237fa6e5183fd6ba586a65829c2a5f5c08bec7a6902f42a5f8f6e4a67536`；
- manifest file / gap payload SHA256：
  `fafeb60d13f1b8faab695390067f86447f43c34b0a9cf1f384da5f54e59a980e` /
  `9f6f0d6f650d61753b15ca82db03326998b1968c5e54ad4ad8dd79857e870901`；
- counts：`1,375 games / 165,297 rows`，全部 game gap 非零；
- update canonical raw RMS：`0.252442610`；
- update/control/audit skill identity SHA256：
  `4233e1e5a4e7d51d0e0e42f75a0f1ce652ee48339026b651880b2f99517ce7d0`、
  `d7de5975cb30fd6a643a7d09b3a03adc79334210e5f29204fc229a7e1f587e26`、
  `b4d5d31d16cea2aed98530a33de4dd6b21cfb3302df8a9f019798cfee220eabc`。

Sidecar 只含 seat 0 Elo 差、匿名 game/group identity 与 row span；绝对 Elo、source
player ID、table ID 均未保存。目录/文件 mode 为 `0700/0600`。

## Endpoint 证据

下表是第一轮，第二轮逐字段相同。`skill mean` 是 control/audit canonical macro 的
等权均值。

| updates | control skill | audit skill | skill mean | 主要失败 |
|---:|---:|---:|---:|---|
| 1 | `0.000016411` | `0.000028102` | `0.000022256` | effect、micro、actor 0、age 2/3、changed |
| 2 | `-0.000039738` | `-0.000020906` | `-0.000030322` | macro/micro、两 actor、age 2/3 |
| 4 | `-0.000070537` | `-0.000176808` | `-0.000123672` | macro/micro、两 actor、age 2/3 |
| 8 | `-0.000143834` | `-0.000304849` | `-0.000224342` | macro/micro、两 actor、age 2/3、outcome |
| 16 | `0.000131302` | `-0.000271473` | `-0.000070086` | audit macro、micro、两 actor、age 2/3、outcome |
| 32 | `0.000160667` | `0.000526353` | `0.000343510` | effect、micro、actor 1、age 3、outcome direction |

32 updates 的 NLL、accuracy、KL、argmax-changed、parent unchanged、value frozen、
sidecar/privacy 门均通过，说明 NO-GO 不是因为更新过大或运行损坏。反例来自标签方向
本身：control micro 和 actor 1 为负，age 3 跨 partition 为负，终局 residual 的合并
方向也没有转正。

## 测试、隔离与出口

- focused v31 tests：`5/5`；
- 完整 `test_neural_search*.py`：优化前 `200/200`、`32.998 s`，优化后
  `200/200`、`33.906 s`；
- 两轮 sampled global rows SHA256 都为
  `741160ef97cdb6ba00db4ad15e8be937e5ffa187ab241a2d81fcc773571b5c5d`；
- 两轮峰值 CUDA allocation 都为 `411,026,432 B`；
- report semantic hash 已独立复算一致，artifact 权限为 `0600`；
- 没有重新抓 replay，没有读取 recovery heldout、历史 strength payload、Selection、
  Validation 或 Test；
- 预留 Screen `[62800,62816)`、Confirmation `[62928,62960)`、Replication
  `[63056,63120)` 完全未读、未注册；
- 现有 vLLM/ComfyUI 未被停止或修改。

本配方关闭，不实现 formal bundle，也不消耗 v31 fresh roots。下一路线必须产生局内、
动作级或搜索级的可辨识监督，而不能继续把玩家级 Elo 或同局终局结果广播到全部动作。

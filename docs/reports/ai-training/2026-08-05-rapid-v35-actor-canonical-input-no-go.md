# Rapid v35 行动玩家规范输入：development NO-GO

## 结论

Rapid v35 在 source commit
`aabdb499c9ceb694e7e83f25dd0ede35e961ebca` 上完成两次 raw 与
actor-canonical dense policy 的固定 BGA update 训练。四个 arm 都从相同参数字节开始，
逐 step 使用相同 524,288 个 references；两次 endpoint state、loss、gradient、control
预测、metrics 与 gates 逐 bit 一致，正式 verdict 为 **NO-GO**。

canonical control accuracy 从 `0.4501553132` 提高到 `0.4512027740`，增量只有
`0.0010474608`（约 `0.105pp`），低于冻结的 `0.005`。NLL 从 `1.5192314274`
变为 `1.5208815401`，反而恶化 `0.0016501127`，而不是至少改善 `0.010`。actor 0/1
accuracy 都小幅上升且 gap 没有扩大，但两个 actor 的 NLL 分别恶化
`0.0020220887 / 0.0012608700`。因此失败不是被单个座位平均掉，而是 self/opponent
规范化没有在相同训练预算下产生足够或同向的监督泛化收益。

control 未过后 audit payload 按合同保持未读。没有保留模型、生成训练票、bundle、
candidate 或 Rapid Seed，也没有读取 recovery heldout、任何 strength root、Selection、
Validation 或 Test。后续不得增加 canonical arm updates、按 actor/先后手重加权或打开
audit 挽救本路线。

## INVALID 修正与正式命令

第一次正式尝试在 source `3b7c233` 上完成 repetition 1 两臂训练后、且尚未输出任何
raw/canonical 效果指标时，因预注册的四个 actor/先手 cell 含空格而 fail-closed；临时
目录自动清空，audit 未读。只读取官方 tensor header 的身份统计证明迁移语料固定
player 0 为先手，故 update/control/audit 只有 actor0/先手与 actor1/后手，另外两格结构
为零。修正提交 `aabdb49` 只把结构零变成必须为零的身份门，保留两个 actor 的原效果门，
随后从空 output root 重跑全部四个 arm。

正式命令：

```text
docker run --rm --network none --gpus all --ipc=host \
  --user 1000:1000 \
  -e HOME=/tmp/duel-home \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build:ro \
  -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_actor_canonical_input.py \
  --output artifacts/ai-training/rapid-v35-actor-canonical-input/development-v1
```

## 冻结输入、训练与复现

- demonstration semantic/file SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53`；
- BGA split semantic/file SHA256：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd` /
  `1d26da4c5a2987296a4dd2e9d781c75b79f7d27a4c4e081173c2ed94d176dd31`；
- canonicalization contract SHA256：
  `1e09338517a17af0f9e7ded4edb058eac819e7f4ca979567ad9d8859e51bfef4`；
- update/control/audit：329/64/64 groups，118,347/27,686/19,264 decisions；
- control 支持 actor0/先手 `14,157`、actor1/后手 `13,529`；两个结构零格均为 0；
- model initialization state SHA256：
  `9d3776b851e75e9dc345ae4dbf04b6c3e4fe1b3251ae6b792599fed1b119facd`；
- 两臂 reference SHA256 均为
  `11253fd562a82a89247eda08e8736080918f46c9d228d5b03dd2e6301e496253`；
- raw endpoint SHA256：
  `d55b4be3d6edca5551d3417f6521d08db7dddf85816181f9a3bcb7d42b4f7e4f`；
- canonical endpoint SHA256：
  `2fa55c47c6c95c47ec7a5ccf9ad9775c3536c9eb44058c4af16ace826a4c314e`。

每个 arm 固定 256 updates、batch 2,048、AdamW `3e-4`、betas `0.9/0.95`、weight
decay `1e-4`、gradient clip `1.0`、CUDA FP32、TF32 disabled。raw/canonical 的最终
训练 loss 为 `0.9730255604 / 0.9768747091`，两次重复完全相同；该 loss 只作复现
证据，不参与 verdict。

## Control 指标与门禁

| View | Raw NLL | Canonical NLL | NLL 变化 | Raw accuracy | Canonical accuracy | Accuracy 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | `1.5192314274` | `1.5208815401` | `+0.0016501127` | `45.0155%` | `45.1203%` | `+0.1047pp` |
| Actor 0 / 先手 | `1.5144364143` | `1.5164585031` | `+0.0020220887` | `44.7906%` | `44.8965%` | `+0.1060pp` |
| Actor 1 / 后手 | `1.5242490193` | `1.5255098893` | `+0.0012608700` | `45.2509%` | `45.3544%` | `+0.1035pp` |

失败门：

1. overall NLL 未改善 `0.010`，而是恶化；
2. overall accuracy 未提高 `0.005`，只提高 `0.001047`；
3. actor 0/1 NLL 都没有各自改善 `0.005`；
4. actor0/先手 cell NLL 超过 raw 加 `0.002` 的保护线约 `0.0000221`。

通过门包括：两个 actor accuracy 不退化、actor accuracy gap 不扩大、actor1/后手 cell
保护、样本/输入 hash、结构零、有限数值、zero value、legal/illegal mask 与 canonical
幂等身份。raw/canonical actor accuracy gap 分别为 `0.0046037945 / 0.0045790621`。

## 运行时、artifact 与隔离

- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- device/runtime：NVIDIA GB10，PyTorch `2.10.0a0+b558c986e8.nv25.11`，CUDA FP32，
  TF32 false，deterministic algorithms true；
- first progress：`10.0871704900 s`，门为 `<60 s`；
- total：`86.4425477200 s`，门为 `<1200 s`；
- arm wall time（rep1 raw/canonical、rep2 raw/canonical）：
  `20.3790 / 19.8053 / 13.6943 / 15.1023 s`；
- peak CUDA：`1,158,985,728 B`；process peak RSS：`6,674,428 KiB`；cgroup peak：
  `3,846,873,088 B`；
- TorchScript logits/value 逐 bit 等于 eager；compiled legal logit max abs
  `4.2915344238e-6 < 1e-5`，argmax/value/illegal mask 逐 bit 相同；
- report semantic/file SHA256：
  `500d290f7641cb83bf1a846de12d0069e0af176bbecd2f5349c08bb9b1b0a442` /
  `99b3eb8eace5dc9f7bae2eca171d2a4cd677464e1211c8412424b66d0a8092f4`；
- output/report mode：`0700/0600`，output root 只有 `report.json`；
- `clean_worktree=true`、`selected=null`、`candidate_use=forbidden`、
  `audit_payload_read=false`、`fresh_strength_roots_read=false`、
  `recovery_heldout_read=false`、`selection_validation_test_read=false`、
  `forbidden_inputs_read=[]`。

聚焦门禁为 17/17；全部 `test_neural_search_*.py` 为 236/236。正式运行后 vLLM PID
`394939` 继续监听 `127.0.0.1:8000`，ComfyUI PID `263535` 继续监听
`127.0.0.1:8189`；没有停止、重启或修改服务。

v35 关闭“只做行动玩家规范输入 + 相同 dense BC 训练”的路线。它不否认未来模型可以在
别的结构中使用相对语义，但本结果不授权仅凭 canonical adapter 扩大训练或打开新强度根。

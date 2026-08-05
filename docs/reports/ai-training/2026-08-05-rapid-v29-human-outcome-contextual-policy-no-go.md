# Rapid v29 真人终局优势上下文策略：development NO-GO

## 结论

Rapid v29 是有效且可复现的 development **NO-GO**。固定配方的两次完整 scan 在
sampler rows、逐 update metric、六个 endpoint、model/optimizer/value state 和全部
派生 hash 上逐字段一致；首个 progress `5.577 s`，总计 `19.352 s`。

但完整 `dense-resmlp-v1` 更新没有把 update 的 group×actor 真人终局优势泛化到两个
consumed protection partition。update 1/2 的 control macro 尚为正，audit 已为负；
update 8/16 时两者同时为负。六个 endpoint 都失败 effect-size、partition direction
和至少一个 actor gate，因此没有 selected endpoint、formal candidate、bundle 或
strength 运行。

这说明本配方主要继续改善人类动作 imitation NLL，却没有学到跨 replay group 稳定
的 outcome-directed policy：所有 endpoint 的 control/audit macro NLL delta 都为负，
但 outcome gain 方向不稳定。不能把 NLL 改善替代外部结果信号。

## 冻结身份与运行

- preregistration commit：`ce77b56`；
- implementation/source commit：
  `ee815bde82647b7dd2b312d03df2d0cfc02e7658`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- parent bundle/model-state SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- demonstration/outcome semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- artifact：
  `artifacts/ai-training/rapid-v29-human-outcome-contextual-policy/development-v1/report.json`；
- report semantic/file SHA256：
  `4a5509cfeac8d8cace824309673cf42ffc0df058fdde9b1af28f9a6e45678678` /
  `420bf6ada9566016681134e5e8edb0cd39d9d3f07d7f30514e5420d45605e7a3`。

正式命令：

```bash
docker run --rm --network none --user 1000:1000 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_human_outcome_contextual_policy.py \
  --output artifacts/ai-training/rapid-v29-human-outcome-contextual-policy/development-v1
```

两次 repetition 分别耗时 `9.317 / 6.940 s`，各采样 `16,384` rows；共同 sampled
rows SHA256 为
`34a2567f3f0f118b3812067a1e761516f7742c9e06c619c205a941271d336ed6`。
峰值 CUDA allocation `411,026,432 B`，process peak RSS `4,629,732 KiB`，cgroup
memory peak `1,656,061,952 B`。现有 vLLM/ComfyUI 未被停止或修改。

## Endpoint 证据

下表为第一轮；第二轮逐字段相同。gain 是各 partition 的 group-macro
`A * delta(log pi(expert))`，NLL delta 与 KL 同为 macro，changed 为 decision-micro。

| updates | control gain | audit gain | control/audit NLL delta | control/audit KL | changed control/audit |
|---:|---:|---:|---:|---:|---:|
| 1 | `+0.000026040` | `-0.000028379` | `-0.000083625 / -0.000397196` | `0.000049230 / 0.000047003` | `0.690% / 0.664%` |
| 2 | `+0.000039553` | `-0.000052396` | `-0.000186306 / -0.000607060` | `0.000114822 / 0.000108603` | `1.040% / 0.976%` |
| 4 | `+0.000015348` | `-0.000116026` | `-0.000580989 / -0.001120686` | `0.000229501 / 0.000223392` | `1.430% / 1.272%` |
| 8 | `-0.000064392` | `-0.000163970` | `-0.001299768 / -0.001928840` | `0.000473458 / 0.000472390` | `2.091% / 1.796%` |
| 16 | `-0.000102624` | `-0.000095514` | `-0.001809315 / -0.002253178` | `0.000765051 / 0.000739315` | `2.467% / 2.185%` |
| 32 | `-0.000173298` | `+0.000008035` | `-0.002433650 / -0.002385740` | `0.000768085 / 0.000764243` | `2.463% / 2.383%` |

最接近的 update 1/2 仍同时失败：audit macro/micro 为负、control/audit actor 1 为负，
且两 partition 等权 macro effect 远低于 `0.0005`。update 4 后开始出现更多 actor/age
方向反转。所有 endpoint 的 value state 都保持冻结，NLL/accuracy/KL 等保护门除
预注册 changed 下界外没有发现基础设施问题；这是算法 NO-GO，不是 INVALID。

## 测试、隔离与出口

- focused contextual tests：`5/5`；
- 完整 `test_neural_search*.py`：`188/188`，`33.636 s`；
- update/control/audit identity 分别为
  `1fb32a934ba73a66656e49b4f9f51223c4412b40eaae89cd3aff28f160f45448`、
  `f5d595d613efe8082cc4475214a3ece9f4f432b7e7c13c4e74ae5c6f3393837a`、
  `d8ccc594b48fc6b956f57e622a6d5b584f8128caa4921bb367e3e2187499416f`；
- 没有重新抓 replay，没有读取 recovery heldout 或历史 strength payload；
- 预留 `[62000,62320)` strength 域完全未读，也没有注册到 runner；
- Selection、Validation、Test 保持未读。

本配方关闭。不得扫描 learning rate、loss weight、endpoint、sampler 或把 NLL 改善
改称 outcome GO；下一路线必须改变监督信号或信用分配机制，而不是复跑同一
group-centered chosen-action gradient。


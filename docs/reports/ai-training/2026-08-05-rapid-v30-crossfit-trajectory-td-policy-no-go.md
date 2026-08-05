# Rapid v30 跨折轨迹势能 TD 策略：development NO-GO

## 结论

Rapid v30 是有效、快速且可复现的 development **NO-GO**。固定配方的两次完整运行在
structured feature、五个 fold 的 sampler/update/model/optimizer state、OOF/control/
audit prediction 与全部派生 metric 上逐字段一致。首个 progress `6.891 s`，两轮分别
`11.675 / 9.336 s`，总计 `24.068 s`，满足 `<60 / <600 s` 反馈门。

但深度 state potential 没有学到跨 replay group 可泛化的真人终局 residual：update
OOF correlation 仅 `0.005820`，MSE 比 zero potential **差** `0.000382`；control 与
audit correlation 虽为微弱正值，MSE 也分别比 zero 差 `0.000214 / 0.000043`。
update/control/audit prediction std 只有 `0.018398 / 0.006754 / 0.006879`，均低于
冻结下限 `0.05`。因此 value prerequisite 失败，程序按预注册合同没有计算 TD、没有
训练 policy、没有选择 endpoint，也没有导出或运行 strength candidate。

这排除了当前 `1,335 -> 256`、128-update、纯公开单状态特征学习 group-held-out 真人
胜负残差的配方。训练结果接近常数，并非 trajectory TD 本身被 strength 否定；信用
生成的前置 potential 已无效，继续向 policy 传播只会制造无证据信号。

## 冻结身份与运行

- preregistration commit：`c0282f8`；
- implementation/source commit：
  `d57ce2f448f49901568d07ed1cae2d81968cb8bc`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- parent bundle/model-state SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- demonstration/outcome semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- actor-relative feature contract SHA256：
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- artifact：
  `artifacts/ai-training/rapid-v30-crossfit-trajectory-td-policy/development-v1/report.json`；
- report semantic/file SHA256：
  `884b5ce4504fbe1dce8e7ef2e388fc528306766cdf188804a01732eded0e830e` /
  `bb79a30de2778ba40b8f591e66ebccddcbe92391d9dd79fb8f5246100609f8ff`。

正式命令：

```bash
docker run --rm --network none --user 1000:1000 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_crossfit_trajectory_td_policy.py \
  --output artifacts/ai-training/rapid-v30-crossfit-trajectory-td-policy/development-v1
```

两轮共同 update/control/audit feature SHA256：
`d00c9807049dc50b4f74b93bdc3e9f8141ac31450b709300660da3636c628fd0`、
`17d08c20e4a46075e9f3d253c4bfade3e1a19f02327c6b8a0748474b654d221f`、
`105c849c988c25892c79d963bc311e7acd7113d34753bec2c45eb7f21a9b26dd`。
峰值 CUDA allocation `100,572,160 B`，process peak RSS `8,304,368 KiB`；现有
vLLM/ComfyUI 未被停止或修改。

## Value prerequisite 证据

下表为第一轮；第二轮逐字段相同。MSE improvement 是
`zero_mse - candidate_mse`，负值表示比零预测更差。

| partition | correlation | MSE improvement | prediction std | gate |
|---|---:|---:|---:|---|
| update OOF | `0.005820448` | `-0.000382369` | `0.018397747` | FAIL |
| control full-fit | `0.025801609` | `-0.000214232` | `0.006754348` | FAIL |
| audit full-fit | `0.023932647` | `-0.000042607` | `0.006878586` | FAIL |

control+audit actor 0/1 correlation 为 `0.029817 / 0.019768`，方向门通过；五折 group
排除、每行 OOF ownership、finite/clip/hash 完整性也通过。但这不能覆盖三个 partition
全部 MSE improvement 失败、update correlation 失败以及 std 下限失败。所有 fold
严格按冻结 counts `65/59/64/63/78` groups、`175/277/179/201/152` games、
`21417/33389/21616/23932/17993` rows 运行，没有重分折或删零 residual 局。

## 测试、隔离与出口

- focused v30 tests：`7/7`；
- v30、v29 与 structured feature 依赖回归：`18/18`；
- 完整 `test_neural_search*.py`：`195/195`，`33.166 s`；
- update/control/audit partition identity 分别为
  `0c63ff5e08cb36be39fc6da6132963024bfa90e975ab79f3c2830e97e0ae6532`、
  `57a17135d3ee878a3737d63be18c36ddfa17cc433791688621c5cb49f11b2773`、
  `498cea4ad1133faa7cf04c0abb2410334697647706f033cdda88c586fa12059e`；
- artifact 权限 `0600`，semantic report hash 已独立复算一致；
- 没有重新抓 replay，没有读取 recovery heldout 或历史 strength payload；
- 预留 Screen `[62400,62416)`、Confirmation `[62528,62560)`、Replication
  `[62656,62720)` 完全未读、未注册；Selection、Validation、Test 保持未读。

本配方关闭。不得扫描本票冻结的 width/depth/lr/update/fold 或绕过 value
prerequisite 训练 policy。下一路线必须改变可识别的监督单位或引入预注册的序列信息，
不能把近常数 prediction 的微弱正 correlation 改称 GO。

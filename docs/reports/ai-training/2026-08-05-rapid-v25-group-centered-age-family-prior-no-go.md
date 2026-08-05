# Rapid v25 对局组中心化 age-family margin prior：NO-GO

## 结论

Rapid v25 是有效的离线 **NO-GO**。两次 update parent inference、group×actor
中心化、四个 age Cholesky solve 与 scale 逐 bit 一致。候选锁定后首次读取的
confirmation 显示 outcome signal 在 64 个独立 groups 上统计稳定：95% group
bootstrap CI 严格高于 0，两个座位和 age 2/3 都为正，同时 19,264 行的 parent top
action 精确不变。

但预注册要求 group-macro outcome gain 至少 `0.0005`，实际只有
`0.000412079`。这是唯一失败的实质 gate，不能因接近门槛而升级。没有写
`age_family_delta.f32`，没有创建 bundle，也没有读取任何 strength、Selection、
Validation 或 Test root。

## 冻结身份与运行

- development/preregistration commit：`f2f5a24`；
- implementation/source commit：
  `d1361bffc50afde4bcb459498a7f67eee9739215`；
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
- update：`329` groups、`984` games、`118,347` rows；
- confirmation：`64` groups、`165` games、`19,264` rows；
- artifact：
  `artifacts/ai-training/rapid-v25-group-centered-age-family-prior/seed-20260805-v1/report.json`；
- report semantic SHA256：
  `761845b942d49f78314f54ae318b8720610563f9082e19a088cb5d331eaa489b`；
- report file SHA256：
  `cf3b11e3ce5300fe83dc6d844d12694beded353bca539549e08cd22de8b30645`。

正式命令：

```bash
docker run --rm --network none --user 1000:1000 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_group_centered_age_family_prior.py \
  --output artifacts/ai-training/rapid-v25-group-centered-age-family-prior/seed-20260805-v1
```

首个 update progress 在 `3.855 s` 输出；两次 update 分别为
`5.385 / 4.756 s`，锁定后 confirmation inference/evaluation 为 `0.850 s`，总计
`14.249 s`，均低于 `60/360 s` 时限。峰值 CUDA allocation `177,461,248 B`，
process peak RSS `6,332,796 KiB`，cgroup memory peak `1,554,628,608 B`。既有
vLLM 与 ComfyUI 全程在线。

## 候选身份与确定性

每个 update `group×actor` residual weighted mean 的最大绝对值为 `2.00e-15`。
四个 age direction 的组合 SHA256 为
`16382126826b03eb10cd16fe135cdd7fc17c3f829dcb0c62de15e887255a0fa5`；
固定全局 scale `6.918633143856271`，canonical float32 raw update KL
`0.00200000001046`。`4×42` delta：

- SHA256：
  `a6f914a94b383dbf389154b6f0dd4f215fcda7b37716fb6856a9fd14c1edeeaa`；
- range：`[-0.284562320, 0.141628459]`；
- payment-only family 41 全零；
- 两次 delta bytes、statistics、group means、gradient/Fisher/direction、update
  metrics 与 parent/value state 全部一致；
- `reproducible=true`、`delta_bytes_match=true`。

update margin transform 后 effective macro/micro KL 为
`0.001922022 / 0.001995226`，macro/micro outcome gain 为
`0.000677869 / 0.001772782`。118,347 行 top-family changed count 为 `0`，
macro/micro accuracy delta 都精确为 `0`。

## Confirmation 结果

| 指标 | group-macro | decision-micro | 预注册要求 | Gate |
|---|---:|---:|---:|---|
| outcome gain | `+0.000412079` | `+0.000701848` | macro `>=0.0005`；micro `>0` | **macro FAIL** |
| group bootstrap 95% CI | `[0.000138986,0.000727373]` | — | 下界 `>0` | PASS |
| expert NLL delta | `+0.001046870` | `+0.001926485` | `<=+0.003` | PASS |
| effective KL | `0.001930491` | `0.001962062` | `[0.0005,0.004]` | PASS |
| action accuracy delta | `0` | `0` | 精确为 `0` | PASS |
| top-family changed | `0 / 19,264` | `0 / 19,264` | count `0` | PASS |
| alpha mean | `0.988959` | `0.988967` | report-only | — |
| capped fraction | `2.2637%` | `2.2166%` | report-only | — |

macro actor 0/1 gain 为 `+0.000538049 / +0.000285833`，age 2/3 为
`+0.000327208 / +0.001082007`，全部通过方向门。confirmation group-centered
residual 最大绝对 cell mean 为 `1.11e-15`，parent/value identity、finite、资源与
隔离门均通过。

机械 gate 中只有 `macro_gain=false`；`passed=false` 是其汇总结果，不是第二个独立
失败。结果因此是有效 NO-GO，而不是 INVALID。

## 隔离与出口

- `candidate_files=null`，输出目录只有 private mode `0600` 的 `report.json`；
- confirmation labels 在候选锁定前只做索引，observation/model outputs 在两次 delta
  bit-exact 后才读取一次；
- 正式运行未读取已经降级为 development 的旧 control model outputs；
- 没有重新抓取 replay，没有读取 self-play、OneStep、search visits；
- 没有创建/读取预留的 `[56896,57216)` strength roots；
- Selection、Validation、Test 均未读取。

不得把正 CI 覆盖 effect-size gate，不得把 `0.0005` 降到 `0.0004`，也不得扫描
reserve、KL、ridge、scale 或 age/actor context。本次 group-centered age-family
margin prior 关闭。下一路线可以保留 group×actor 中心化作为经 confirmation 支持的
统计控制变量，但必须更换动作表示或决策机制，以增加独立 group effect size；不能
直接折叠本 delta、创建 bundle 或读取 strength roots。

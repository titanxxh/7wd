# Rapid v24 真人终局动作族自然梯度先验：NO-GO

## 结论

Rapid v24 是有效的离线 **NO-GO**。从高分真人 action/outcome 提取的 41 维常量
action-family 自然梯度，在 control decision-micro、actor 0/1 和 age 2/3 上都得到
正 outcome gain；但独立 group 等权 macro gain 略低于预注册门槛，按 group
bootstrap 的置信区间跨 0，并且 macro expert-action accuracy 回退超过上限。

两次从 parent inference、sufficient statistics 到 Cholesky solve 都独立执行，最终
direction、canonical float32 delta、update/control statistics 和指标逐 bit 一致。
control 未全过，所以 audit model outputs 未读，没有写 candidate delta，也没有读取
任何 strength、Selection、Validation 或 Test root。

## 冻结身份与运行

- 预注册提交：`dfa442b`；
- 实现/source commit：`125224ed97929ca97d4b0af60c3b79444501db4a`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- parent bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- demonstration semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- outcome semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- action descriptor SHA256：
  `55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`；
- update/control/audit：`329/64/64` 个互斥 groups，分别
  `118,347 / 27,686 / 19,264` rows；
- artifact：
  `artifacts/ai-training/rapid-v24-human-outcome-family-natural-gradient/seed-20260805-v1/report.json`；
- report semantic SHA256：
  `6d1d580e6a02bf09d4468f4c865b1fd49c072c7caa452e830db02193dff49dc9`；
- report file SHA256：
  `e63b045ebd9201b4837c3bc51bdd73f66ba3b44394670e746dc5130a60750a3e`。

正式命令：

```bash
docker run --rm --user 1000:1000 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  seven-wonders-duel-dgx:25.11-v1 \
  python tools/ai/probe_human_outcome_family_prior.py \
  --output artifacts/ai-training/rapid-v24-human-outcome-family-natural-gradient/seed-20260805-v1
```

首条 progress 在 `6.526 s` 输出；两轮及报告共 `13.562 s`，低于 `60/360 s`
截止。repetition 1/2 分别为 `4.245 / 3.389 s`。峰值 CUDA allocation
`177,461,248 B`，process peak RSS `6,786,372 KiB`，cgroup memory peak
`2,277,068,800 B`。

## 固定更新与确定性

update 上 8 个 `age × actor` weighted residual mean 的最大绝对值为
`2.89e-16`。固定 ridge `0.01` 的 41 维 Fisher solve 得到：

- gradient SHA256：
  `97580e3f20ddd16c5ebb852f30d87a668d47cbc821f0fcce367feec068e76040`；
- Fisher SHA256：
  `dea0c54dd658c3e23917b7b89f3a1f83130b2b34ced78bef102dfb308a2a6768`；
- direction SHA256：
  `d72ba6dde739d7d07abde5a8b3b62145b2fadceabfdcf26493bdad39a9135d99`；
- scale：`2.604325843217417`；canonical float32 update KL：
  `0.0019999999867`；
- delta range：`[-0.186211914, 0.100922018]`；family 41 精确为 0；
- canonical delta SHA256：
  `1d22ee80a43b19414d5eac955a9576ee1b9b590e61865e3fa6a87ce1a58551ac`；
- `reproducible=true`、`delta_bytes_match=true`，parent/value state 未变。

## Control 结果

| 指标 | group-macro | decision-micro | 预注册要求 | Gate |
|---|---:|---:|---:|---|
| outcome gain | `+0.000915684` | `+0.001669574` | macro `>=0.001`；micro `>0` | **macro FAIL** |
| group bootstrap 95% CI | `[-0.000273126, 0.002130937]` | — | 下界 `>0` | **FAIL** |
| expert NLL delta | `+0.000489694` | `+0.001684714` | `<=+0.003` | PASS |
| action accuracy delta | `-0.41424pp` | `-0.12281pp` | `>=-0.25pp` | **macro FAIL** |
| parent→candidate KL | `0.002009028` | `0.002042271` | `<=0.004` | PASS |
| argmax family changed | `2.15015%` | `2.25023%` | macro `[0.5%,10%]` | PASS |

macro outcome gain 在 actor 0/1 分别为 `+0.001119386 / +0.000706257`，age 2/3
分别为 `+0.000233803 / +0.002838514`，均通过方向门。update macro gain 为
`+0.001838507`，control micro gain 也为正，说明信号不是求解错误或单一座位的假象；
但 64 个独立 control groups 无法排除总体 gain 为 0，且动作族常量偏置牺牲了过多
真人动作准确率。

失败 gate 精确为 `macro_gain=false`、`macro_ci=false`、
`macro_accuracy=false`；其余 control 与 integrity gate 全部为 true。因此结果是
有效 NO-GO，而不是 INVALID。

## 隔离与出口

- `selected=null`、`audit=null`、`candidate_files=null`；
- audit sidecar 只做标签/输入合同索引，audit observation/model outputs 未读；
- 没有重新抓取或修改真人对局，没有读取 self-play、search visits 或 OneStep；
- 没有创建/读取暂保留的 screen `[56576,56592)`、confirmation
  `[56704,56736)`、replication `[56832,56896)`；
- Selection、Validation、Test 均未读取。

本次常量 action-family bias 机制关闭。不得扫描 KL target、ridge 或 scale，不得放宽
macro/accuracy gate，也不得把 micro PASS 直接折叠进 bundle 或进入 strength。下一张
恢复票必须改变表示和决策机制；若继续利用这条真人 outcome signal，应采用能区分
state/action context、同时保留 parent 精确动作排序的机制，并重新预注册独立 group
泛化证据后才能分配全新 strength roots。

# Rapid v34 information-set terminal reanalysis：development NO-GO

## 结论

Rapid v34 在 source commit
`90185f817b464b3c7f0c277bd3973028917e5705` 上完成两次从 raw game、空 replay state、
重新加载 TorchScript 与空 statistics 开始的 512-root terminal reanalysis。两次
semantic fields 逐 bit 一致，正式 verdict 为 **NO-GO**。

四个 compatible hidden worlds 上的 action-specific terminal teacher 有明显平均信号：
control/audit 等权 combined macro gain 为 `0.0070761249`，10,000 次 pair bootstrap
95% 区间为 `[0.0002370844,0.0144307903]`，相对同-row v33 baseline 改善
`0.0072260610`。但该方向只在 `40/88 = 45.45%` discordant roots 上为正，低于冻结的
`58%`；control actor 1 gain 为 `-0.0008620230`，control g4 gain 为
`-0.0121400096`，也分别违反 actor 与 generation protection 门。

因此信号来自少数较大收益，而不是跨 actor、generation 和 root 的稳定方向。不得事后
删除 control actor 1/g4、只保留 audit/特定 age、增加 quantile 或 chance lane、扫描
target KL，亦不得把正的 combined 均值直接转成 teacher ticket。没有生成 direction、
模型、bundle 或 candidate，也没有读取 recovery heldout、fresh strength、Selection、
Validation 或 Test。

## INVALID 修正与正式命令

第一次正式尝试在 outcome-free teacher 汇总、且尚未读取 source outcome 时，以
`terminal Q lattice differs` 退出并清空临时目录。四个等权 `{-1,0,+1}` terminal
return 的均值实际是四分之一步长，原规格和校验器误列为半步。修复只把精确格点改为
`{-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1}`，没有改变输入、root、quantile、
rollout、scale、效果门或隔离边界；新增回归后从空 output root 重跑原合同。

```text
docker run --rm --network none --gpus all --ipc=host \
  --user 1000:1000 \
  -e HOME=/tmp/duel-home \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build:ro \
  -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_information_set_terminal_reanalysis.py \
  --output artifacts/ai-training/rapid-v34-information-set-terminal-reanalysis/development-v1 \
  --build-root /workspace/build
```

- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- device/runtime：NVIDIA GB10，CUDA FP32，TF32 disabled，deterministic；
- `pyspiel` SHA256：
  `00fefb874d11ef8fe0a6983b7c5f27b00cc428c7ff752558dea1a66a2f8743c0`；
- runner SHA256：
  `608ebb4dc48c25b12eb7dcf5b70dd1424c19863869c46bf13b0b5b068b712ce5`；
- first progress：`3.875976 s`，门为 `<60 s`；
- repetition 1/2：`105.168903 / 102.952799 s`；total：`208.243442 s`，门为
  `<1200 s`；
- peak CUDA：`139,333,120 B`；process peak RSS：`1,763,120 KiB`；cgroup peak：
  `1,715,728,384 B`；
- report semantic/file SHA256：
  `ba477afceefb2cdead2cda7db9c629c995a16ec6553b43635536a05f9f81a45b` /
  `f786fe66b2bb7c9b8ab26a48aec7ddfc3b5a4e2e150212268a35ae38a5ea8c66`；
- output/report mode：`0700` / `0600`，output root 只有 `report.json`；
- `clean_worktree=true`、`selected=null`、`candidate_use=forbidden`、
  `forbidden_inputs_read=[]`、`fresh_strength_roots_read=false`、
  `selection_validation_test_read=false`。

## 冻结输入与 rollout 完整性

| Input | Semantic SHA256 | File SHA256 |
| --- | --- | --- |
| pair split | `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` | `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f` |
| v33 report | `dd82e916f2f0b1594ac0340096d39e814d52382800a1f71a9650ac2084438de8` | `f8592cc43c2587fe8f117c41fdf0d5327045b678fabb0ce5fd4af0c6417e461c` |
| parent bundle | `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` | manifest `3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61` |
| parent model | `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071` | — |

g1–g4 self-play semantic SHA256 依次为：

- `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`；
- `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`；
- `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`。

两次重复各自完成：

- update/control/audit roots：`320/96/96`，总计 `512`；
- root actions：`5,018`；四 quantile trajectories：`20,072`；
- policy decisions：`1,242,552`；chance actions：`139,997`；maximum history：
  `170`；
- 每个 root 都得到 `4` 个 unique worlds，合计 `2,048`，无重复 quantile；
- fixed batch `256`、illegal mask exact、policy parity exact，actor value 未读取；
- information boundary、source actual world exclusion、root selector outcome isolation、
  teacher outcome isolation 与 scale-before-outcome freeze 全部为真；
- terminal return、Q、scale、prediction、gain、bootstrap、root identity 与全部 gates
  在两次重复间逐 bit 一致。

terminal reason 覆盖 civilian `16,169`、military `3,711`、political `166`、science
`10`、draw `16` 条 trajectory；source pair terminal 覆盖 civilian `352`、military
`105`、political `52`、science `3` 个 root。

## 正式指标与门禁

唯一 update fit 使用 64 次 float64 bisection，scale 为 `0.3576569471`，
`KL(b||q)=0.0019999999999999996`，与 target `0.002` 的误差低于 `1e-8`。

| View | Macro gain | KL | Q support positive | Argmax changed | Positive discordant |
| --- | ---: | ---: | ---: | ---: | ---: |
| update | `0.0029359150` | `0.0020000000` | `64.375%` | `1.8750%` | `73/165 = 44.24%` |
| control | `0.0017062114` | `0.0034099404` | `64.583%` | `5.2083%` | `17/39 = 43.59%` |
| audit | `0.0124460384` | `0.0029764655` | `64.583%` | `4.1667%` | `23/49 = 46.94%` |
| control/audit combined | `0.0070761249` | — | — | `4.6875%` | `40/88 = 45.45%` |

combined v33 baseline 为 `-0.0001499361`，因此 improvement 为 `0.0072260610`；
bootstrap 下界严格大于 0，concordant roots 的 maximum absolute gain 为 `0`。所有
partition 的 teacher argmax family 最大占比不超过 `33.125%`。

失败的三个预注册 gate 为：

1. `actor_cells_positive=false`：control actor 1 为 `-0.0008620230`；control actor 0
   及 audit 两个 actor 均为正；
2. `generation_cells_protected=false`：control g4 为 `-0.0121400096 < -0.001`；八个
   control/audit generation cells 有七个为正，因此 positive-count 门仍通过；
3. `positive_discordant_fraction=false`：`40/88 = 45.45% < 58%`。

其余 combined gain、bootstrap、v33 improvement、control/audit mean、update/control/
audit KL、argmax、Q support、family diversity、concordant-zero、root count、重复性、
信息边界、首根和总时限门全部通过。正式失败是预注册效果稳定性不足，不是输入污染、
实现错误、数值失败或资源超时。

## 测试、服务隔离与出口

当前源码和 pinned image 上的聚焦门禁为：

- `test_neural_search_information_set_terminal_reanalysis.py`：`9/9`；
- 全部 `test_neural_search_*.py`：`219/219`，`33.210 s`；
- `duel_evaluation_protocol_test`：通过；
- `check_runner_policy_contracts.py`：通过；
- current Clang 17 build 的 `pyspiel` 与 `duel_evaluation_runner` 重建成功。

正式运行后 vLLM PID `394939` 继续监听 `127.0.0.1:8000`，ComfyUI PID `263535`
继续监听 `127.0.0.1:8189`；没有停止、重启或修改服务。

v34 关闭“frozen v6 direct continuation + four deterministic belief quantiles + terminal
return tilt”路线，不授权 terminal teacher ticket、fresh strength 或 Rapid Seed。后续若
继续快速有效性路线，必须使用未被本结果事后筛选的新监督机制和新预注册合同；不得在
已消费 g1–g4 root 上按 actor/generation/age 过滤或扩张本 teacher。

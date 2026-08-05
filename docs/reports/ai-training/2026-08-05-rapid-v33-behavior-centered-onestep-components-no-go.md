# Rapid v33 behavior-centered OneStep components：development NO-GO

## 结论

Rapid v33 在 source commit
`5875edb980b1f51b1eeb30963806e5b408372bba` 上完成两次从 sealed 输入重新解析、拟合与
评估的 bit-exact development，正式 verdict 为 **NO-GO**。

13 维 behavior-centered OneStep component natural gradient 在 update 上产生正向拟合，
control/audit macro gain 也都为正；但两分区等权 combined macro gain 只有
`0.0002817735`，低于预注册的 `0.0005`，10,000 次 pair bootstrap 95% 区间
`[-0.0001005898, 0.0006697439]` 跨过 0。combined early 为
`-0.0004318791`，control/audit 的 g3 又分别为 `-0.0003425062` 与
`-0.0007913801`，同时触发 generation protection 失败。

结果说明现有 action-conditional component 在 late、age 2/3 有小幅信号，但不稳定、
幅度不足且在 early/g3 反转。不得事后只保留 late/age 2/3、删除 g3，或扫描
target KL、ridge、feature 子集与门槛。没有写 direction payload、模型、bundle 或
runner candidate，也没有读取 strength、recovery heldout、Selection、Validation 或
Test roots。

## 正式命令、身份与输出

```text
docker run --rm --network none --user 1000:1000 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_behavior_centered_onestep_components.py \
  --output artifacts/ai-training/rapid-v33-behavior-centered-onestep-components/development-v1
```

- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- numeric runtime：CPU float64；run seed `20260805`；
- first progress：`2.525302 s`，门为 `<60 s`；
- total：`25.940500 s`，门为 `<360 s`；
- process peak RSS：`5,218,844 KiB`；记录时 cgroup memory peak：
  `580,513,792 B`；
- report semantic/file SHA256：
  `dd82e916f2f0b1594ac0340096d39e814d52382800a1f71a9650ac2084438de8` /
  `f8592cc43c2587fe8f117c41fdf0d5327045b678fabb0ce5fd4af0c6417e461c`；
- output/report mode：`0700` / `0600`，output root 只有 `report.json`；
- `clean_worktree=true`、`selected=null`、`candidate_use=forbidden`、
  `forbidden_inputs_read=[]`、`fresh_strength_roots_read=false`。

## 冻结输入与完整性

正式运行逐 file 验证 pair split、sidecar manifest、update/control index、audit index 和
四代 self-play identity：

| Input | Semantic SHA256 | File SHA256 |
| --- | --- | --- |
| pair split | `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` | `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f` |
| sidecar manifest | `0852116956030aead250727f80e4d5502bebc83431992610893d7d667effaebd` | `8a8ced5c4c66764c5284558b475da5de65417826066331013ab93a3653b791bc` |
| update/control index | `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34` | `59e2be4a19550d952d796a2ff36677240d4304a2efdd6cdef707eeb85b4767b3` |
| audit index | `91c6bb5576fd5d41f4ca1a84db23083eceb0d7c8b6193099f43fa3c45ae6dc5c` | `ee455c2edc5b6fe83e0a9afa62462f20da6d0f7bae80bbaf4cb9ad274118b230` |

g1–g4 self-play semantic SHA256 依次为：

- `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`；
- `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`；
- `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`。

OneStep teacher 为 `one_step:v1`，hash `770259415840d80e`。三个 partition 的完整
支持统计为：

| Partition | Source rows | Branching rows | Positive entries | Zero-support entries | Discordant roots | Parsed identity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| update | 78,814 | 78,189 | 299,590 | 475,524 | 165 | `33e6468658560f12871f4b93b00e2d36fb8009e417642d539bb11741e02aa8ad` |
| control | 23,774 | 23,587 | 89,835 | 147,488 | 39 | `dad45e584898939ca811279012e0cc244200e60d85a7ad11213c8468c325bf99` |
| audit | 23,545 | 23,369 | 88,639 | 140,970 | 49 | `cb9d74dd47f50026b4821704418c85e310869b999727fcc774eb8526171d7a06` |

## 拟合与重复性

唯一冻结 fit 使用 ridge `0.01`、update target `KL(b||q)=0.002` 和 64 次
bisection：

- normalized covariance/Fisher rank：`13/13`，minimum eigenvalue
  `0.13366831498`；
- `g @ direction = 0.0001183996425`；scale `5.9062060548`；
- direction SHA256：
  `4584099c4fd538f40e00663a92acdd2a464b87a4b30a4facfa94fe4d08a92363`；
- parameter payload SHA256：
  `71ad3cc79d59f75d1d18c3f31e6354f49f2b8ddc58e33c455251448a5aa99e36`；
- sigma SHA256：
  `a09c80276fff1cc19e7ff03d16d28b9a8a21a796f54c43d090070aa7a11e59d9`；
- 两次运行的 parsed arrays、statistics、direction、scale、partition predictions、
  gain、bootstrap 与 gates 全部逐 bit 一致；`fit_integrity=true`、
  `reproducible=true`。

## 正式 development 指标

| View | Macro gain | Micro gain | KL | Argmax changed | Positive discordant roots |
| --- | ---: | ---: | ---: | ---: | ---: |
| update | `0.0008315260` | `0.0007487662` | `0.0020000000` | `3.0429%` | `107/165 = 64.85%` |
| control | `0.0003152806` | `0.0002427521` | `0.0017003226` | `2.9754%` | `22/39 = 56.41%` |
| audit | `0.0002482664` | `0.0002106963` | `0.0018820608` | `2.8874%` | `27/49 = 55.10%` |
| control/audit combined | `0.0002817735` | — | — | `2.9314%` | `49/88 = 55.68%` |

control/audit 的 actor 0 gain 分别为 `0.0000626695 / 0.0002885055`，actor 1 为
`0.0005778931 / 0.0002064577`，均为正。combined age 2/3 为
`0.0004875857 / 0.0008259737`，但 age 0/1 为
`-0.0003453466 / -0.0001858053`。

| Cell | g1 | g2 | g3 | g4 |
| --- | ---: | ---: | ---: | ---: |
| control | `0.0000078432` | `0.0013857329` | **`-0.0003425062`** | `0.0002100526` |
| audit | `0.0008491977` | `0.0000418564` | **`-0.0007913801`** | `0.0008933915` |

八格有六格为正，满足数量门，但两格 g3 都低于 `-0.00025` 保护线。temperature
视图进一步显示 control/audit early 为 `-0.0000704084 / -0.0007895583`，late 为
`0.0004112349 / 0.0005098902`；combined early/late 为
`-0.0004318791 / 0.0004604974`。

失败的四个预注册 gate 为：

1. `combined_macro_gain=false`：`0.0002817735 < 0.0005`；
2. `pair_bootstrap=false`：95% CI 下界 `-0.0001005898 <= 0`；
3. `combined_early_gain=false`：`-0.0004318791 <= 0`；
4. `generation_cells_protected=false`：control/audit g3 均越过保护线。

其余输入、fit、重复性、KL、argmax、actor、micro、late、age 2/3、positive-pair 与
generation-positive-count gates 全部通过。正式失败是预注册效果不足，不是输入污染、
实现错误、数值失败或超时。

## 测试、服务隔离与出口

source commit 上最终实现运行：

```text
docker run --rm --network none --user 1000:1000 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 \
  -m unittest discover -s tools/ai/tests -p 'test_neural_search_*.py' -q
```

结果为 `210/210` tests passed，耗时 `33.288 s`。正式运行后 vLLM PID `394939`
继续监听 `127.0.0.1:8000`，ComfyUI PID `263535` 继续监听
`127.0.0.1:8189`；没有停止、重启或修改服务。

v33 不授权 current-parent collection、neural correction、fresh strength 或 Rapid Seed。
后续机制必须改变监督信息或反事实生成方式；复用同一 g1–g4 outcome 对已有 component
做 late/age/generation 过滤、超参数扫描或容量扩张，均属于对正式结果的事后挽救。

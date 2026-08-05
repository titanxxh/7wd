# Rapid v41 workload-capped 倒数第三分支 full-OneStep：NO-GO

结论：**DEVELOPMENT NO-GO**。12-root、16-world、全部合法动作的 full-OneStep terminal
teacher 完成两次独立重建，semantic exact、integrity 与 `<60/<600 s` 时限全部通过；
但 `0/12` roots 相对 root OneStep action 有严格正 improvement。两个 actor mean、median、
mean 和四代 positive count 均为 `0`，不授权训练或 fresh strength。

## 正式身份

- 预注册提交：`f9ca480`；clean 实现 source：
  `19ce067008861085fba7c2a83f4f5db7d6a106ea`；
- image：`seven-wonders-duel-dgx:25.11-v1`，ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `1f5a419e8c2e1a1e54eeb8a9c5c6c54a9be62aebae0dae77d7c9c837bd3aa35e`；
- pyspiel / CMake cache SHA256：
  `00fefb874d11ef8fe0a6983b7c5f27b00cc428c7ff752558dea1a66a2f8743c0` /
  `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458`；
- root identity SHA256：
  `b0f3b27aee5c345d6083388fa23d530948a1b95b49efd32fb3c30f8321a55da5`；
- private semantic report SHA256：
  `72f2e7791d4282460688095d3e4b3505e7d8e9d5d3cdf57baeebaf9ae6d5b60b`；
- private report file SHA256：
  `0f34485762f7497ca2308efcc8ef3af208bee5785c9431b2feca4344351533be`。

Artifact：
`artifacts/ai-training/rapid-v41-third-last-full-onestep/qualification-v1/report.json`。
report mode `0600`、两个 parent mode `0700`，目录内只有 report，无 scratch 或残留
runner process。独立移除 `report_sha256` 后重算 semantic hash 完全相同；两次
`reproducible_view` 独立比较相等。

## 快速反馈、完整性与规模

- repetition 1 首个便宜 root：`8.637490 s <60 s`；
- 双 repetition 总计：`51.599611 s <600 s`；
- 每次：12 roots、actor `0/1=6/6`、192 条 unique-world boundaries、992 条
  action×world terminal trajectories；双跑共 1,984 条；
- runner 单 root 最大 `4.651528 s`，每次 runner elapsed 总和分别为
  `14.741211 / 13.950059 s`；
- 两次 raw prefix、worlds、root OneStep action/trace、terminal returns/reasons、Q、
  best action、improvement、aggregate trace 逐字段一致；
- `reproducible=true`、`integrity=true`、全部 runner `cuda_used=false`、
  `actor_value_read=false`；
- runner peak RSS `1,042,836 KiB`，cgroup memory peak `1,181,769,728 bytes`；
- 12/12 root OneStep action/verbose 在各自 16 worlds 内信息集不变；没有 privileged
  actual world、source outcome、behavior target 或 visit count 输入。

固定 execution order 从 proxy `4` 的 `control-g4/p64` 开始，正式结果精确匹配预注册
顺序。992 trajectories、root identity records、actor schedule、第三倒数 decision、
actions/remaining/proxy 也全部与预注册一致。

## 机械 gates

| Gate | 要求 | 实测 | 结果 |
|---|---:|---:|---|
| non-tied roots | `>=8/12` | `2/12` | FAIL |
| positive improvement roots | `>=7/12` | `0/12` | FAIL |
| strong roots | `>=4/12` at `>=2/16` | `0/12` | FAIL |
| mean improvement | `>=1/16` | `0` | FAIL |
| median improvement | `>0` | `0` | FAIL |
| actor means | both `>0` | actor 0 `0`；actor 1 `0` | FAIL |
| generation coverage | each generation positive | g1–g4 均 `0` | FAIL |
| best action differs | `>=4/12` | `4/12` | PASS |
| nonnegative roots | all | `12/12` | PASS |

`best action differs=4` 不能解释成四个改进：update g3、control g2、audit g3、audit g4
的所有合法动作 Q 分别全为 `+1` 或全为 `-1`，机械最低 Action ID 与 OneStep tie-break
不同，improvement 仍为 `0`。

只有两个 non-tied roots：

- update g1 / pair 31 / actor 1：Q range `0.125`，OneStep 已选择唯一最高 Q 动作；
- control g3 / pair 7 / actor 0：两个动作 Q 为 `-1/+1`，OneStep 已选择 `+1`。

其余十个 roots 的全部合法动作在 full-OneStep continuation 下得到相同终局价值；所有
12 roots 的 root OneStep action 都达到最高 Q。该结果说明前移一个 branching boundary
仍没有形成可用于 policy correction 的反事实 improvement，不是 teacher runtime、动作
覆盖或 actor imbalance 问题。

## 回归与隔离

- fixed-image neural-search 全套：`295` tests PASS、`1` 个既有 skip，`36.695 s`；
- unchanged Clang 17 runner 的 focused protocol CTest 在固定容器路径：`1/1 PASS`；
- formal report 证明 `source_visit_counts_mapped=false`、source terminal
  read/hash/map 均为 false；`forbidden_inputs_read=[]`；
- 未读取 BGA/recovery heldout、旧 strength payload、fresh strength、Selection、
  Validation 或 Test，也没有重新抓 replay；
- 正式运行没有请求 GPU、网络、RPC 或服务修改。

宿主直接调用该旧 CMake build 的首次 CTest 只得到 `Not Run`：CTest 注册的 executable
路径是容器内 `/workspace/build`。随后在固定 image、同一路径和同一 build 中重跑得到
上述 `1/1 PASS`；前者不是代码执行失败，也不作为通过证据。

正式命令为：

```bash
docker run --rm --network none \
  --user "$(id -u):$(id -g)" \
  --env HOME=/tmp/duel-home \
  --env PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  --mount type=bind,src="$PWD",dst=/workspace/7wd \
  --mount type=bind,src=/tmp/seven-wonders-duel-dgx-v6-retry,dst=/workspace/build,readonly \
  --workdir /workspace/7wd \
  --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 \
  -m tools.ai.probe_third_last_full_onestep --build-root /workspace/build
```

程序以预期 exit `2` 写出有效 `NO-GO` report；不是 process failure。

## 裁决与出口

v41 不产生 teacher ticket、model、direction、bundle、candidate 或 Rapid Seed。不得换
root、只保留两个 non-tied roots、按 action count/Q saturation 筛选、增加 chance lanes、
降低 world support 或放宽门槛。

结合 v40 的 second-last 与 v41 的 third-last 结果，late full-OneStep terminal
policy-improvement family 到此关闭。后续快速有效性工作必须改变监督/学习机制并使用全新
预注册输入；不再通过 v42/v43 继续向前平移同一 terminal operator。更合适的下一步是
回到有真实 learner update 的小规模 self-play 票，在 60–90 分钟内用全新 development
roots 直接判定外部强度，而不是继续增加无训练的末段 teacher 探针。

Selection `[60000,60511]`、Validation `[60512,61535]` 与 Test `[40000,48191]` 均保持
未读。

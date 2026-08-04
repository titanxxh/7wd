# Rapid v12：绝对座位路由 NO-GO

## 结论

Rapid v12 在预注册的全新 16-root screen 与 32-root confirmation 上于
`2275.020592` 秒（约 37 分 55 秒）内完成，正式裁决为有效 `NO-GO`。

router identity/equivalence、screen、OneStep paired delta、P95 和 RSS 均通过；
但 direct confirmation 的 seat 1 仅为 `0.4375`，低于预注册的 `0.46875`
门槛。虽然 direct overall 为 `0.5625`、seat 0 为 `0.6875`，不得用总体或
先手结果覆盖后手失败。因此不打开 64-root replication，不进入 correctness、
Selection、Validation、Test 或发布。

终局报告：

- semantic SHA256：
  `96c9bdecdc44f4600449e70162526cd0929b261d7baa8c6b2aa6106f87ccf602`；
- verdict：`NO-GO`；
- reason：`valid absolute-seat router failed a confirmation gate`；
- systemd invocation：`15bdc4f5502048c8840f8326a16c40bf`；
- service/docker exit：`0`，`Result=success`；
- OOM、crash、非法动作、NaN、assert 与合同错误：`0`。

## 冻结身份与运行边界

- source commit：`01c630f31122df140f21a22e56bc850bdcadfee8`；
- clean worktree：`true`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `23a69bfd70041b93aa2857e526eb156b1c0429abf2d6e119c06f5f375872fb78`；
- run manifest SHA256：
  `f92e3b5f8a655bc0669baf5e29f04ab401b183fbd5c6ad2a9a4724cd51737058`；
- g0 child bundle：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`；
- v11 child bundle：
  `379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec`；
- v11 candidate lock：
  `41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4`；
- v11 audit report：
  `5f5069c95010da94ea514a675dd18c39aae01c2a6355b6c054bf94b4018c8675`；
- v11 terminal report：
  `a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6`；
- router bundle：
  `e5fb8e711029520f0492be1b2d6c0843b4031f57cb1229053a1d04b27d14e761`；
- router policy ID：`16571995870093464079`；
- router lock：
  `c0f15f647eb7ab2bed111bde635296ab70c973f826b942b78e5fa6088b90869c`。

run manifest 明确记录：没有重抓 replay、重标 sidecar、生成新逻辑对局、改写
child、读取 v11 逐局 payload 或复用 v11 roots；BGA supervised heldout、
Selection、Validation 与 `test-v1` 均未读取。

## Router 等价合同

自包含 artifact 的 outer manifest、policy ID、两个 child manifest/model、regular
non-symlink 与 path containment 全部通过。两次独立 runner open/begin/end 周期的
报告逐字段相同：

- first/second report SHA256 均为
  `ffed816954974cee00f5b0a2d8163c72ba8c7341b44742ad62632082c38974b0`；
- equivalence summary SHA256：
  `a6d5105524b5371a369acab40c3ce0b43b01618cf636308dbbb17d558d53a131`；
- fixture：`age_three_hidden_building`，root seed `20260805`，decision `0`；
- seat 0：router 与直接 g0 child action 均为 `106`，targets SHA256
  `5b44a75bc751131f1b48752fd79c500182a37140b34c134f8f0c4ef0f7b6a21c`，
  verbose trace SHA256
  `b98bcf5874b9fd5ed010f35597e5ed56d58e5f3ea4778d9a6ff979012a99b4fe`；
- seat 1：router 与直接 v11 child action 均为 `106`，targets SHA256
  `adb1a1416faf90d0e32efe0610858e5c1d5c1a5b69bcf6bf2fdd1a37eaa4b466`，
  verbose trace SHA256
  `a859ae09d2803d8c81fb537132512489baf2d53f2e1a2e3eeffee1346701b03e`；
- `-1` 与 `2` seat 均被拒绝；两个周期 action、targets 和完整 verbose trace
  hash 完全相同。

## Fresh screen

domain：`learner-seat-router-v1-screen=[52864,52880)`，16 roots/32 games。

| 指标 | 结果 | 门槛 | 裁决 |
|---|---:|---:|---|
| W-D-L | `17-0-15` | — | — |
| overall | `0.53125` | `>=0.50` | 通过 |
| seat 0 | `0.50000` | `>=0.375` | 通过 |
| seat 1 | `0.56250` | `>=0.375` | 通过 |
| candidate decision P95 | `297.625 ms` | `<=500 ms` | 通过 |
| opponent decision P95 | `284.623 ms` | `<=500 ms` | 通过 |
| peak RSS | `687384 KiB` | `<4194304 KiB` | 通过 |

screen report SHA256：
`c1d381ed2006e1536e32709b34fe73e4872f881198474e700d64604689f4e78e`。

## Fresh confirmation

domain：`learner-seat-router-v1-confirmation=[52992,53024)`，每项 32 roots/64
games，执行顺序与预注册一致。

### Router vs g0

| 指标 | 结果 | 门槛 | 裁决 |
|---|---:|---:|---|
| W-D-L | `36-0-28` | — | — |
| overall | `0.56250` | `>=0.515625` | 通过 |
| seat 0 | `0.68750` (`22-0-10`) | `>=0.46875` | 通过 |
| seat 1 | `0.43750` (`14-0-18`) | `>=0.46875` | **失败** |
| candidate decision P95 | `288.903 ms` | `<=500 ms` | 通过 |
| opponent decision P95 | `294.093 ms` | `<=500 ms` | 通过 |
| peak RSS | `683416 KiB` | `<4194304 KiB` | 通过 |

report SHA256：
`f1a78ac20d6025db438ae21e5ffeea7242ea1cf79b01cc42bf05c0b6a49b88d9`。

### OneStep paired delta

| 比较 | W-D-L | overall | seat 0 | seat 1 |
|---|---:|---:|---:|---:|
| g0 vs OneStep | `28-0-36` | `0.43750` | `0.59375` | `0.28125` |
| router vs OneStep | `29-0-35` | `0.453125` | `0.59375` | `0.31250` |
| paired delta | — | `+0.015625` | `0.00000` | `+0.03125` |

paired delta 的 overall `>=0`，两个座位均 `>=-0.03125`，因此 OneStep 门通过。
两项 candidate P95 分别为 `266.677 ms` 和 `269.287 ms`；peak RSS 分别为
`597668 KiB` 和 `636084 KiB`，均通过。

- g0-vs-OneStep report SHA256：
  `9e85b5aea422c908227a9042617feafa83b2961b1d30deb0b0974039dac252d5`；
- router-vs-OneStep report SHA256：
  `07a0138c4aa79880aa1fcc071ef63ea2f148f8a652e12dcd5140b080e7acde04`。

## 验证命令与独立验签

实现前置门：

```bash
python3 tools/ai/generate.py --check
python3 -m unittest tools/ai/tests/test_generation.py
docker run --rm --gpus all --ipc=host \
  -v /home/xxh/7wd:/workspace/7wd:ro -w /workspace/7wd \
  seven-wonders-duel-dgx:25.11-v1 \
  python -m unittest \
    tools.ai.tests.test_neural_search_seat_router \
    tools.ai.tests.test_neural_search_bundle \
    tools.ai.tests.test_neural_search_halfstep_distillation \
    tools.ai.tests.test_neural_search_rapid \
    tools.ai.tests.test_neural_search_recovery \
    tools.ai.tests.test_neural_search_success_conditioning \
    tools.ai.tests.test_ppo_evaluation
docker run --rm --gpus all --ipc=host \
  -v /home/xxh/7wd:/workspace/7wd:ro \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd seven-wonders-duel-dgx:25.11-v1 \
  ctest --test-dir /workspace/build \
    -R '^duel_evaluation_protocol_test$' --output-on-failure
```

结果为 generator 6/6、相关 Python 42/42、CTest 1/1；Clang 17 的
`duel_evaluation_runner` 与 `duel_evaluation_protocol_test` 均重新编译成功。
另以真实 g0/v11 artifact 构造临时 router，`seat-router-contract` 和
`--describe-policies` 均通过。

正式运行结束后独立重新计算 10 个 semantic seal、outer canonical identity、
两次 equivalence 完整相等、四份 fresh strength report 的 domain/cardinality、
P95/RSS、screen、direct 与 paired delta。重算结果与 terminal report 完全一致。

## 解释与停止条件

v11 在旧 confirmation 上观察到的 seat 1 改善没有在 v12 的全新 roots 上稳定
复现：新域中 v11 child 作为绝对 seat 1 对 g0 只得到 `0.4375`。路由本身没有
实现错误；它精确保留了两个 child，并且对 OneStep 仍有轻微正向 paired delta。
失败来自预注册的 direct 后手稳健性门。

这说明单一 32-root 域上的座位互补不足以支持部署级组合。按停止条件，Rapid v12
到此关闭，不追加 root、不交换 child、不降低 seat 1 门槛，也不把 screen 或总体
胜率解释为 GO。

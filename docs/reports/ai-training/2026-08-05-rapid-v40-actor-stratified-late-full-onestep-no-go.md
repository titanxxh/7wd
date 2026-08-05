# Rapid v40 actor-stratified 末段 full-OneStep：NO-GO

结论：**DEVELOPMENT NO-GO**。12-root、16-world、全部合法动作的 full-OneStep terminal
teacher 完成两次独立重建，semantic exact、integrity 与 `<60/<600 s` 时限全部通过。
teacher 的 Q 在若干 roots 上明显区分动作，但 OneStep 自己在 `10/12` roots 已处于
同一 continuation 下的最优值；只有 `2/12` roots 有严格正 policy improvement，且两个
都属于 actor 1。该信号不够广、不跨座位，也不能授权训练或 fresh strength。

## 正式身份

- clean source：`17e8ca6`；
- image：`seven-wonders-duel-dgx:25.11-v1`，ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `1f5a419e8c2e1a1e54eeb8a9c5c6c54a9be62aebae0dae77d7c9c837bd3aa35e`；
- pyspiel / CMake cache SHA256：
  `00fefb874d11ef8fe0a6983b7c5f27b00cc428c7ff752558dea1a66a2f8743c0` /
  `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458`；
- root identity SHA256：
  `9acdd3027041869a2fb03f3ad9ef78436ecc09311a53615235df60c0744e8001`；
- private report SHA256：
  `89ba0528a199c86e0840e7eec970e91460e16b668d1659692770020c8a36f0f2`，
  独立去除 `report_sha256` 后重算一致；
- report：mode `0600`、100,775 bytes；output parents mode `0700`，无 scratch 或残留
  process。

ComfyUI benchmark matrix 在正式期间继续运行；v40 runner 不初始化 CUDA，未停止、重启
或修改 ComfyUI/vLLM。首反馈和总时限都留有明显余量，因此结果不是资源 INVALID。

## 时限、完整性与规模

- repetition 1 首 root：`12.623261539 s <60 s`；
- 双 repetition：`340.390950291 s <600 s`；
- 每次：12 roots、actor `0/1=6/6`、192 条 unique-world boundaries、1,424 条
  action×world terminal trajectories；
- 两次 raw prefix、worlds、root OneStep action/trace、terminal returns/reasons、Q、best
  action、improvement、aggregate trace 逐字段一致；
- `reproducible=true`、`integrity=true`、全部 runner `cuda_used=false`、
  `actor_value_read=false`；
- 12/12 root OneStep action/verbose 在各自 16 worlds 内信息集不变；没有 privileged
  actual world、source outcome 或 behavior target 输入。

最慢单 root 为 audit g3：12 actions、192 trajectories、`57.125 s`；仍低于首反馈门的
单 root 量级。正式首 root为 update g1：10 actions、160 trajectories，runner 自身
`2.065 s`；`12.623 s` 包含全部 source/root/world preflight。

## 机械 gates

| Gate | 要求 | 实测 | 结果 |
|---|---:|---:|---|
| non-tied roots | `>=8/12` | `7/12` | FAIL |
| positive improvement roots | `>=7/12` | `2/12` | FAIL |
| strong roots | `>=4/12` at `>=2/16` | `2/12` | FAIL |
| mean improvement | `>=1/16` | `0.0729167` | PASS |
| median improvement | `>0` | `0` | FAIL |
| actor means | both `>0` | actor 0 `0`；actor 1 `0.1458333` | FAIL |
| generation coverage | each generation positive | only g2/g3 positive | FAIL |
| best action differs | `>=4/12` | `7/12` | PASS |
| nonnegative roots | all | `12/12` | PASS |

`best action differs=7` 不能解释成七个改进：其中五个是 Q 精确并列时，机械最低 Action
ID 与 OneStep tie-break 不同，但 improvement 仍为 `0`。两个严格正 roots 为：

- update g3 / pair 99 / actor 1：improvement `0.125`，Q range `0.25`；
- control g2 / pair 101 / actor 1：improvement `0.75`，Q range `1.125`。

其余 10 roots improvement 全为 `0`。这证明当前失败不是 teacher 没有动作分辨率：7
个 roots 的 Q range 至少 `1/16`，若干达到 `2.0`；失败原因是 target OneStep 在末段对
自身 continuation 基本已是 policy fixed point，且例外不跨 actor。

## 回归与隔离

- v39/v40 focused Python：19 tests PASS；
- neural-search 全套：`286` tests PASS、`1` 个既有 skip，`36.172 s`；
- Clang 17 runner/protocol build PASS；focused protocol CTest `1/1` PASS；
- report 证明 `source_visit_counts_mapped=false`、source terminal
  read/hash/map 均为 false；未读取 BGA/recovery heldout、旧 strength payload、Selection、
  Validation 或 Test，也没有重新抓 replay。

## 出口

v40 不产生 model、direction、bundle、candidate 或 Rapid Seed。不得换 root、只保留两个
positive actor-1 roots、增加 chance lanes、按 Q range/action count 筛选、降低 world
support 或放宽门槛。

下一条机制若仍用 OneStep terminal policy-improvement，必须在**更早、独立的 public
boundary**产生新的因果作用范围，同时以 outcome-free workload contract 保住一分钟首
反馈；它不能把 v40 的逐 root terminal/Q 当作 selector 或 target。Selection
`[60000,60511]`、Validation `[60512,61535]` 与 Test `[40000,48191]` 均保持未读。


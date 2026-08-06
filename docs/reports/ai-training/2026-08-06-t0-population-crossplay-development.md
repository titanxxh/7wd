# T0 population cross-play Development：VALID，进入评审检查点

结论：**VALID DEVELOPMENT / CONFIRMATION PLANNED / HELD-OUT UNREAD**。固定
Development 域 `[57216,57280)` 上的 raw 与 bundle 两张完整 population cross-play
matrix 均已封存：`54/54` comparisons、每项 64 roots 双座位、共 `6,912` games，缺失与
invalid 均为 `0`。没有发现 raw 或 bundle suspected simple cycle；sealed Confirmation
plan 非空，只包含 3 个预注册复核任务。

Development 只支持在评审后运行这 3 个固定 Confirmation 任务。它不授权训练、
payoff-aware opponent sampler、PSRO/league、Selection、Validation、Test 或发布。raw
network 对 Greedy 和 OneStep 都显著偏弱，bundle 也没有任何一个候选被证明强于 Greedy；
因此当前结果不是强度通过证据。

## 正式身份与规模

- source commit：`87e74a694fafd06a980c0c2a14d8a88fd1edaba4`；
- image：`seven-wonders-duel-dgx:25.11-v1`，ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `7a079167a59a6f94531b7a0379fe60c68210a536eeab25f66f805f17d6330110`；
- protocol test SHA256：
  `d009a9e487ddbefb798b7fae2c379da2cc6f520bd194a2545e57db2048ac9493`；
- CMake cache SHA256：
  `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458`；
- policy inventory SHA256：
  `f910bc1ca19baae45dc2b880bfdfd6ccf2d54df851d48d1814a8e9087e41263d`；
- runner descriptions SHA256 在运行前后均为
  `acec57fb89f7dee949f283786b4831b296b7ca42cfdabef5cb5b712b7341edc4`，
  `identity_checks.unchanged=true`；
- Development canonical report SHA256：
  `8f9c7984ef922249cc802438f9f8fea9aaac657032c20aab7230871d39ffa970`；
- run-manifest canonical SHA256：
  `bbca766fc79836887b3d779a766845eec975bedc9b94c7a40ff02409e4adc1aa`；
- 54-cell evidence SHA256：
  `8a757a54c2991bf55f7d94c801b7a255083d1de89b0f1ac4b7b15d0b376184bc`；
- started `2026-08-06T01:10:57.482652+00:00`，finished
  `2026-08-06T10:53:53.787833+00:00`，elapsed `34,976.305181 s`
  （约 9 小时 42 分 56 秒）。

正式 artifact 为
`artifacts/ai-training/population-crossplay-v1/development/report.json`。Development
完成树严格为 57 个 JSON：54 个 cell reports 加 `run-manifest.json`、aggregate report 与
sealed plan；目录模式 `0700`、JSON 模式 `0600`，无 symlink 或特殊文件。

固定协议为 version `2`，其 hashes 为：

- action registry：
  `9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3`；
- chance registry：
  `ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0`；
- material：
  `dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d`；
- observation/state：
  `9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef`；
- wonder contract：
  `ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52`。

## 完整 payoff matrices

策略顺序固定为 `g0, g1, g2, g3, g4, frozen-v6`；每格是行策略对列策略的 paired mean
score，对角固定为 `.5`。

raw（masked logits，temperature `1` sampling）：

| candidate \\ opponent | g0 | g1 | g2 | g3 | g4 | frozen-v6 |
|---|---:|---:|---:|---:|---:|---:|
| g0 | .500000 | .468750 | .460938 | .460938 | .429688 | .507812 |
| g1 | .531250 | .500000 | .476562 | .554688 | .476562 | .636719 |
| g2 | .539062 | .523438 | .500000 | .515625 | .476562 | .507812 |
| g3 | .539062 | .445312 | .484375 | .500000 | .460938 | .507812 |
| g4 | .570312 | .523438 | .523438 | .539062 | .500000 | .539062 |
| frozen-v6 | .492188 | .363281 | .492188 | .492188 | .460938 | .500000 |

bundle（deterministic `release-search-v1`）：

| candidate \\ opponent | g0 | g1 | g2 | g3 | g4 | frozen-v6 |
|---|---:|---:|---:|---:|---:|---:|
| g0 | .500000 | .406250 | .421875 | .531250 | .492188 | .437500 |
| g1 | .593750 | .500000 | .539062 | .492188 | .554688 | .421875 |
| g2 | .578125 | .460938 | .500000 | .507812 | .425781 | .460938 |
| g3 | .468750 | .507812 | .492188 | .500000 | .476562 | .406250 |
| g4 | .507812 | .445312 | .574219 | .523438 | .500000 | .578125 |
| frozen-v6 | .562500 | .578125 | .539062 | .593750 | .421875 | .500000 |

raw suspected edges 是 `g4 -> g0`（`.570312`，两座 `.609375/.531250`）、
`g1 -> g3`（`.554688`，`.578125/.531250`）与 `g1 -> frozen-v6`
（`.636719`，`.718750/.554688`）。bundle suspected edges 是：

- `g1 -> g0`：`.593750`，两座 `.562500/.625000`；
- `g2 -> g0`：`.578125`，两座 `.531250/.625000`；
- `frozen-v6 -> g0`：`.562500`，两座 `.531250/.593750`；
- `frozen-v6 -> g1`：`.578125`，两座 `.578125/.578125`；
- `g4 -> g2`：`.574219`，两座 `.640625/.507812`；
- `frozen-v6 -> g3`：`.593750`，两座 `.578125/.609375`；
- `g4 -> frozen-v6`：`.578125`，两座 `.578125/.578125`。

两张图的 canonical `suspected_simple_cycles` 都为空。不能把 Confirmation 中因历史遗忘或
raw/bundle 分歧入选的独立 edge 事后拼成 cycle。

## Anchor 强度与训练 parent

下表为 paired mean 与 paired 95% CI：

| mode | policy | vs Greedy | vs OneStep |
|---|---|---:|---:|
| raw | g0 | .234375 [.164062, .304688] | .210938 [.140625, .281250] |
| raw | g1 | .304688 [.226562, .390625] | .234375 [.164062, .312500] |
| raw | g2 | .289062 [.210938, .375000] | .210938 [.132812, .289062] |
| raw | g3 | .304688 [.218750, .390625] | .273438 [.203125, .351562] |
| raw | g4 | .312500 [.226562, .398438] | .210938 [.140625, .281250] |
| raw | frozen-v6 | .273438 [.195312, .351562] | .210938 [.140625, .289062] |
| bundle | g0 | .441406 [.351562, .531250] | .312500 [.226562, .398438] |
| bundle | g1 | .468750 [.382812, .554688] | .328125 [.242188, .414062] |
| bundle | g2 | .406250 [.320312, .500000] | .382812 [.289062, .476562] |
| bundle | g3 | .476562 [.382812, .570312] | .421875 [.335938, .507812] |
| bundle | g4 | .468750 [.375000, .562500] | .390625 [.312500, .468750] |
| bundle | frozen-v6 | .476562 [.382812, .570312] | .406250 [.320312, .492188] |

所有 raw policy 对两个 anchor 的 95% CI 上界都严格低于 `.5`。bundle 没有任何候选的
Greedy CI 下界高于 `.5`；对 OneStep，g0/g1/g2/g4/frozen-v6 的上界不高于 `.5`，g3
跨过 `.5` 但仍未证明优势。另有明显座位脆弱性，例如 g3 bundle 对 Greedy 两座为
`.593750/.359375`，g4 bundle 对 OneStep 为 `.437500/.343750`。

机械 parent 规则
`maximin-then-one-step-then-greedy-then-raw-id-v1` 选择 `g4`：它对其他 learned raw
policies 的 worst paired mean 为 `.523438`，对 OneStep/Greedy 分别为
`.210938/.312500`。`g4` 只是 T1 规格的默认起点，不是 strength 或 release 结论。

raw restricted mixture 的 row/column 权重约 `99.9982% g4`，restricted saddle gap
`0.000002278`。bundle row mixture 约为 `37.0227% g1 / 37.2789% g4 / 25.6978%
frozen-v6`，column mixture 约为 `37.0049% / 37.0088% / 25.9858%`，gap
`0.000750596`。这些只是在六策略受限经验矩阵上的统计，不能称为完整游戏 Nash、NashConv
或 exploitability。

## Sealed Confirmation plan

`artifacts/ai-training/population-crossplay-v1/confirmation/plan.json` 在任何
Confirmation root 被读取前封存；`confirmation_read=false`，canonical plan SHA256 为
`02458b87124e7d3b2600abe1f4ce01a157b9d5e64f25ce7f1e2d66e50abfbb96`，固定新域
`[57280,57344)`。计划只有以下 3 项，每项仍为 64 roots 双座位：

1. raw `g1 -> frozen-v6`：`historical-beats-frozen-v6` 与
   `raw-bundle-direction-disagreement`；
2. bundle `g4 -> frozen-v6`：`historical-beats-frozen-v6`；
3. bundle `frozen-v6 -> g1`：`raw-bundle-direction-disagreement`。

confirmed edge 要求 paired 95% CI 下界严格大于 `.5`，且两个座位 point estimate 均严格
大于 `.5`。由于 Development plan 没有登记任何 suspected cycle，即使三项全部确认，T1
也必须保持原有 opponent distribution，只允许优先设计 loss-only regularization；不能启用
payoff-aware sampler。

## 资源、隔离与复核

- 所有 54 cells 均为 64 roots、128 games；terminal totals 为 civilian `3,842`、draw
  `3`、military `1,329`、political `1,131`、science `607`；
- 最大 peak RSS `667,984 KiB`（约 `652.3 MiB`），低于 `4 GiB`；
- 最大单 decision `1.871140485 s`，低于 `5 s`；最大 P95 `395.2650462 ms`，低于
  `500 ms`；无 null 或 non-finite P95；
- runtime 为 ARM64、Python `3.12.3`、PyTorch `2.10.0a0+b558c986e8.nv25.11`、
  Clang `17.0.6`，torch intra/inter-op threads 均为 `1`；
- `network_used=false`、`training_performed=false`、`self_play_generated=false`、
  `demonstration_payloads_read=false`、`selection_read=false`、`validation_read=false`、
  `test_read=false`；
- ComfyUI 保持 stopped/disabled，正式容器已按 `--rm` 退出，watcher 已 inactive。

宿主路径直接调用 `_revalidate_development` 会因 policy token 绝对路径从正式容器的
`/workspace/7wd` 变为 `/home/xxh/7wd` 而 fail closed；这不是 evidence 损坏。随后使用同一
pinned image、`--network none`，并把仓库只读挂载回 `/workspace/7wd` 重新执行语义验证，
得到：

```text
SEALED_DEVELOPMENT_REVALIDATED
raw_cycles 0
bundle_cycles 0
confirmation_tasks 3
confirmation_read False
```

正式 Development 命令为：

```bash
docker run --rm --network none --user 1000:1000 \
  -e SEVEN_WONDERS_DUEL_IMAGE_ID=sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -v /home/xxh/7wd:/workspace/7wd:ro \
  -v /home/xxh/7wd/artifacts/ai-training:/workspace/7wd/artifacts/ai-training \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd \
  sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  python3 -m tools.ai.run_population_crossplay \
  --stage development \
  --runner /workspace/build/duel_evaluation_runner \
  --protocol-test /workspace/build/duel_evaluation_protocol_test
```

## 裁决与下一检查点

T0 Development 已完整、有效且可复核。它回答了三个问题：当前受限策略集中没有登记环；
存在两条需独立确认的历史相对信号；raw 与 bundle 在 `g1/frozen-v6` 上方向相反。当前唯一
合规下一步是在人工评审后，原样运行 sealed plan 中 3 个 Confirmation tasks。

在该评审检查点前保持 Confirmation、Selection、Validation 与 Test 未读，不启动训练。

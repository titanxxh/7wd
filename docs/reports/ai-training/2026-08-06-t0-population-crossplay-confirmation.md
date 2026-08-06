# T0 population cross-play Confirmation：VALID，零 confirmed edge

结论：**VALID CONFIRMATION / ZERO CONFIRMED EDGES / T0 COMPLETE**。sealed plan 中
3/3 tasks 已在固定 Confirmation 域 `[57280,57344)` 完整执行，每项 64 roots 双座位，
共 384 games；missing/invalid 均为 `0`。三条 Development signal 全部未达到
“paired 95% CI 下界严格大于 `.5` 且两个座位 point estimate 均严格大于 `.5`”的
confirmed 门。

因此 raw/bundle 均没有 confirmed simple cycle，
`payoff_aware_opponent_sampler_allowed=false`，T1 必须
`retain-existing-opponent-distribution`。T0 只支持以机械选出的 raw `g4` 为初始化点，
进入 loss-only regularized `DenseResMlp` policy-gradient 规格；不支持 PSRO/league、
payoff-aware sampler、Selection、Validation、Test、发布或任何强度通过声明。

## 正式身份与规模

- formal source commit：`87e74a694fafd06a980c0c2a14d8a88fd1edaba4`；
- source tree：`ef117b4ae8a479ed5e2a4843eb0216aff37670da`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `7a079167a59a6f94531b7a0379fe60c68210a536eeab25f66f805f17d6330110`；
- protocol test SHA256：
  `d009a9e487ddbefb798b7fae2c379da2cc6f520bd194a2545e57db2048ac9493`；
- CMake cache SHA256：
  `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458`；
- policy inventory SHA256：
  `f910bc1ca19baae45dc2b880bfdfd6ccf2d54df851d48d1814a8e9087e41263d`；
- runner descriptions SHA256 前后均为
  `acec57fb89f7dee949f283786b4831b296b7ca42cfdabef5cb5b712b7341edc4`，
  `identity_checks.unchanged=true`；
- Development canonical report SHA256：
  `8f9c7984ef922249cc802438f9f8fea9aaac657032c20aab7230871d39ffa970`；
- sealed plan canonical SHA256：
  `02458b87124e7d3b2600abe1f4ce01a157b9d5e64f25ce7f1e2d66e50abfbb96`；
- Confirmation canonical report SHA256：
  `8929af5d9c6951ad08a304ee78619da61f913117109f91d758c07e3c58c9971c`；
- Confirmation cell evidence SHA256：
  `ea0ad459bfea3c16ddb0f5bcdb470001b44db0966ba8136019b28f2da8971441`；
- started `2026-08-06T11:17:15.763404+00:00`，finished
  `2026-08-06T12:15:09.466358+00:00`，elapsed `3,473.702954 s`
  （约 57 分 54 秒）。

Development 6,912 games 加 Confirmation 384 games，T0 共完成 7,296 games；两个正式
阶段记录的 elapsed 合计 `38,450.008135 s`（约 10 小时 40 分 50 秒）。这不是端到端日历
wall time，也不包含两阶段间的人工评审时间。

正式 aggregate 位于
`artifacts/ai-training/population-crossplay-v1/confirmation/report.json`。最终完整树为
61 个 files、64 个 directories；所有 JSON mode `0600`、directory mode `0700`，无
symlink、特殊文件或 `.failures` 残留。aggregate 文件本身的普通 file SHA256 为
`b6aa5c8ae5124763db8059a72a75fe7fdb9a242eec16a61b5d17aabe729336e8`；它与排除自身
hash 字段计算的 canonical report SHA256 不是同一概念。

## 三项 Confirmation 结果

| mode / edge | Development score | Confirmation score | paired 95% CI | seat 0 / 1 | W-D-L | confirmed |
|---|---:|---:|---:|---:|---:|---|
| raw `g1 -> frozen-v6` | `.636719` | `.531250` | `[.445312, .617188]` | `.484375 / .578125` | `68-0-60` | **false** |
| bundle `g4 -> frozen-v6` | `.578125` | `.562500` | `[.484375, .648438]` | `.578125 / .546875` | `72-0-56` | **false** |
| bundle `frozen-v6 -> g1` | `.578125` | `.515625` | `[.429688, .601562]` | `.578125 / .453125` | `66-0-62` | **false** |

raw `g1 -> frozen-v6` 的 score 从 Development 到 Confirmation 下降 `.105469`，CI 下界
不过门且 seat 0 低于 `.5`。它同时关闭
`historical-beats-frozen-v6` 与 `raw-bundle-direction-disagreement` 两个入选理由，不能
描述成 confirmed historical forgetting。

bundle `g4 -> frozen-v6` 两座 point estimate 都高于 `.5`，但 CI 下界只有 `.484375`，
所以 historical signal 未确认。不能因 point estimate `.5625` 接近 Development 就忽略
预注册不确定性门。

bundle `frozen-v6 -> g1` 的 CI 下界只有 `.429688`，且 seat 1 为 `.453125`；raw/bundle
方向分歧没有独立复现。三项均为 `confirmed=false`，不是三项“弱确认”。

每个 cell 的 canonical result / sealed report SHA256 分别为：

- raw `g1 -> frozen-v6`：
  `000dec449773e1da524c734edd7eeecb1ab6adddd56d662535bdc0ff0f2ba674` /
  `1a2ec1e757e277a284df2bfb3bc55ea5a6b65620f4a617c59b4c78d5724cd17d`；
- bundle `g4 -> frozen-v6`：
  `2606a03f0b3f087ce896b0aada892875ac0b97bbc04cdf05bff6b3914387db1d` /
  `61bad18ebdbe9201d0490286f0fe26ece9d9631b6b0f15dbce06dd74debe844d`；
- bundle `frozen-v6 -> g1`：
  `74d7ecef9afb5cf17a49ca8518788839dbe12711239943afad9381c52eb72e35` /
  `1fff0aec5d9f7de5c760f0e9855fec90d41fdf1f5700e20727c36c0a111fd9c2`。

## 资源、终局与隔离

- terminal totals：civilian `287`、draw `0`、military `74`、political `21`、science
  `2`，合计 384 games；
- 最大 peak RSS `644,904 KiB`（约 `629.8 MiB`），低于 `4 GiB`；
- 最大单 decision `1.022897277 s`，低于 `5 s`；
- 最大 P95 `397.55968385 ms`，低于 `500 ms`；
- raw cell 完成约 `39.9 s`；两个 bundle cells 分别约 `1,677.5 / 1,684.3 s`；
- `network_used=false`、`training_performed=false`、`self_play_generated=false`、
  `demonstration_payloads_read=false`；
- `selection_read=false`、`validation_read=false`、`test_read=false`；
- `confirmation_read=true` 是本阶段唯一新增的保留域读取；
- ComfyUI 保持 stopped/disabled，正式容器按 `--rm` 退出，没有并发训练或 GPU 工作。

runtime 为 ARM64、Python `3.12.3`、PyTorch
`2.10.0a0+b558c986e8.nv25.11`、Clang `17.0.6`，torch intra/inter-op threads 均为
`1`。三个 cells 都固定 `evaluation_workers=3`、`root_batch_size=1`。

## Source mount 与首次无效启动

Development 结束后，主分支按授权提交了纯文档报告，当前 HEAD 已不再是 formal source
`87e74a`。Confirmation 入口会严格要求当前 Git HEAD 同时等于 sealed run-manifest 与
Development report 的 source commit。为避免回退、切换或改写 `develop`，本次创建了一个
临时独立 clone，detached 到 `87e74a`，并验证其 tree 与原 commit 都为
`ef117b4ae8a479ed5e2a4843eb0216aff37670da`。容器内仍只读挂载为固定
`/workspace/7wd`；正式 artifact 根从主仓库单独挂回同一容器路径。

首次临时 clone 使用 Git object alternates；容器内不可见 host 的 alternate path，故正式
入口在第一道 `git status --porcelain` 以 exit `128` fail closed。当时
`confirmation/report.json` 与全部 confirmation cells 都不存在，目录仍只有 sealed
`plan.json`，没有读取 root。随后把 clone repack 成自包含 object database，删除
`alternates`，并在同一 image 内先验证 clean status 与 HEAD，再执行有效运行。

有效运行命令为：

```bash
docker run --rm --network none --user 1000:1000 \
  -e SEVEN_WONDERS_DUEL_IMAGE_ID=sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -v /tmp/seven-wonders-t0-source-87e74a:/workspace/7wd:ro \
  -v /home/xxh/7wd/artifacts/ai-training:/workspace/7wd/artifacts/ai-training \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd \
  sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  python3 -m tools.ai.run_population_crossplay \
  --stage confirmation \
  --runner /workspace/build/duel_evaluation_runner \
  --protocol-test /workspace/build/duel_evaluation_protocol_test
```

这只改变 host 上提供 exact frozen tree 的暂存位置；容器 source path、commit/tree、image、
build、policies、artifact tree、runner 参数与所有 protocol identities 均与 Development
一致，并由入口在读取 roots 前后再次验证。临时 clone 在复核后移入系统回收站（可恢复），
主分支始终未切换。

## 独立语义复核

正式运行 exit `0` 并在写 aggregate 后调用 `_validate_confirmation_tree()`。随后又在同一
pinned image、`--network none`、source/artifact 双只读 mount 下逐项执行：

1. 重读三个 sealed cell reports；
2. 对每项重新运行 `validate_cell_report()`；
3. 从 cell observations 重算 `analyze_confirmation()`；
4. 与 aggregate `analysis` 逐字段比较；
5. 重新验证完整 exact tree、权限与 canonical hashes。

结果为：

```text
SEALED_CONFIRMATION_REVALIDATED
report_sha256 8929af5d9c6951ad08a304ee78619da61f913117109f91d758c07e3c58c9971c
tasks 3
paired_mean_sum 1.609375
```

## T0 最终裁决与出口

T0 完整回答了预注册问题：Development 中没有 suspected cycle；两个历史相对 signal 与
一个 raw/bundle 方向分歧在独立 Confirmation 上均未达到 confirmed 门。结果不证明这些
策略完全等强，也不排除更小效应；它证明现有证据不足以改变 opponent sampler 或升级为
population/PSRO 路线。

机械 parent 仍是 raw `g4`，但它在 Development 对 Greedy/OneStep 只有
`.312500/.210938`，不是强策略。下一票应冻结新的 ARM64 training contract，并以同一
`g4` state 做 entropy 与 reverse-KL 单因素、三 seed、同预算的 loss-only
regularized-PG 实验。先提高 response quality；structured residual、VRPO 与 population
路线继续由各自硬门解锁。

T0 到此完成并停在新的 review checkpoint。Selection `[60000,60512)`、Validation
`[60512,61536)` 与 Test `[40000,48192)` 全部保持未读。

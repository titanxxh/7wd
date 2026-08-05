# Rapid v37 双决策 OneStep 前缀：development NO-GO

## 结论

Rapid v37 在 clean source
`1e9adf230a93f71c46a9c8d89f13d69cdc141304` 上完成两次独立 256-root 双决策
OneStep 前缀 + frozen v6 terminal 重分析。两次从 raw game、全新 bots、空 statistics
和逐 chunk 重载 TorchScript 开始，semantic view 逐 bit 一致，`integrity=true`，正式
verdict 为 **NO-GO**。

该 teacher 有正的平均方向：control/audit macro gain 分别为 `0.0044900764` /
`0.0003139182`，等权 combined 为 `0.0024019973`，相对同-row v33 baseline 改善
`0.0025519334`。但是 10,000 次 pair bootstrap 95% 区间为
`[-0.0038314899,0.0083714381]`，下界没有严格大于零；88 个 discordant roots 只有
`38/88 = 43.18%` 为正；audit actor 0 为 `-0.0002741938`，audit g2 为
`-0.0189444496`。因此平均收益仍由少数较大正值驱动，不能证明跨 root、actor 和
generation 的稳定 policy correction。

没有生成 direction、模型、bundle 或 candidate，`selected=null`、
`candidate_use=forbidden`。不得把正的 combined mean 单独提升为 teacher ticket，亦
不得事后删除 audit actor 0/g2、只选 early/特定 age、扫描 KL、扩大 belief quantile
或增加 prefix decision 来挽救本机制。

## INVALID 尝试与窄修复

第一次正式尝试从 source `1e89e53a7612e4b320f8f9280ef03f3ecd5b802a`
完成 runner 后，因两个纯元数据实现错误按规格归类 **INVALID**：process
`peak_rss_kib` 被错误纳入 semantic comparison；outcome-isolation 字典含两个预期
为 `false` 的 read flags，却被错误地用 `all(values)` 验证。该 report 错误写成
`NO-GO`，不能作为效果结论；它以 semantic SHA256
`cc880be4178f3c091bc0348a9e0daf5f01f62c85e8e4bd409a9fdf3f43109a71`
保留在 ignored artifact
`artifacts/ai-training/rapid-v37-two-onestep-prefix/invalid-attempt-1-source-1e89e53/report.json`。

修复只排除 process RSS、改成精确 isolation 合同，并让 semantic/integrity failure
fail closed 为 INVALID。回放首次 report 后，两轮除 process RSS 外完全一致，原
isolation payload 也精确符合正负 read-flag 合同。修复没有改变 pair、root、world、
teacher、parent、chunk、KL、bootstrap 或效果门；新增回归后，从空 canonical output
在新 clean commit 完整重跑。

## 正式命令、运行时与输出

```text
docker run --rm --name rapid-v37-formal-1e9adf2 --network none --gpus all \
  --ipc=host --user 1000:1000 \
  -e HOME=/tmp/duel-home \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build:ro \
  -w /workspace/7wd --entrypoint python seven-wonders-duel-dgx:25.11-v1 \
  tools/ai/probe_two_onestep_prefix_reanalysis.py \
  --output artifacts/ai-training/rapid-v37-two-onestep-prefix/development-v1 \
  --build-root /workspace/build
```

- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- device/runtime：NVIDIA GB10，20 CPU workers，CUDA FP32，fixed batch `256`；
- first progress：`4.563705 s`，门为 `<60 s`；
- repetition 1/2：`405.779387 / 405.738302 s`；总计 `811.611140 s`，门为
  `<1800 s`；
- peak CUDA：`139,334,656 B`；process/runner peak RSS：
  `1,075,164 / 2,577,332 KiB`；cgroup peak：`2,800,640,000 B`；
- report semantic/file SHA256：
  `ad93aa0d123da5f273695380ad96b4d9f9eb358f610817aec734832e9236b78b` /
  `ebb90956905ccd3026dc4bdaf725357ba1dd4b2346dfc91106b949fe08df255b`；
- output/report mode：`0700` / `0600`，canonical output 只有 `report.json`；
- report semantic SHA 已独立重算一致；`clean_worktree=true`、
  `forbidden_inputs_read=[]`、`fresh_strength_roots_read=false`、
  `recovery_heldout_read=false`、`selection_validation_test_read=false`。

## 输入、轨迹与复现完整性

冻结 subset semantic SHA256 为
`dbff22f582e6790f07aa59aba0e2ba8345b07393276cc4946b021948832ef390`，
partition roots 精确为 update/control/audit `64/96/96`。parent bundle/model SHA256
分别为
`a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
`9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`，
OneStep policy hash 为 `770259415840d80e`。

每次 repetition 都完成：

- roots/root actions/四 belief trajectories：`256 / 2,598 / 10,392`；
- OneStep decisions：`20,740`；v6 decisions/batches：`615,975 / 3,164`；
- chance actions：`74,410`；maximum history：`184`；
- chunk roots：`[1,32,32,32,32,32,32,32,31]`，每块 process 完成即释放；
- 所有 root 都有四个 unique worlds，合计 `1,024`，无重复 quantile；
- illegal mask exact、parent policy parity exact，actor value 未读取；
- teacher trace、terminal returns、Q、scale、prediction、gain、bootstrap、root identity
  与全部 semantic fields 两轮逐 bit 一致；teacher trace SHA256 为
  `aafc2251b5e128fd66e9510960dfb36d9328e8ced3a5d22ab8b900ade7caced4`，
  terminal return SHA256 为
  `7998fa3a47dd7f44e691b8d4e0f3d8af4128556d33fe572358cefde4e89fe1d1`。

## 正式指标与失败门

64 个 outcome-free update roots 拟合的 scale 为 `0.3117585564`，64 次 float64
bisection 后 update KL 为 `0.001999999999999998`，满足 target `0.002`。

| View | Macro gain | KL | Q support positive | Argmax changed | Positive discordant |
| --- | ---: | ---: | ---: | ---: | ---: |
| update | `0.0111254534` | `0.0020000000` | `59.375%` | `3.1250%` | `16/31 = 51.61%` |
| control | `0.0044900764` | `0.0019872837` | `63.542%` | `4.1667%` | `18/39 = 46.15%` |
| audit | `0.0003139182` | `0.0020551247` | `66.667%` | `5.2083%` | `20/49 = 40.82%` |
| control/audit combined | `0.0024019973` | — | — | `4.6875%` | `38/88 = 43.18%` |

正式失败四个预注册 gate：

1. `bootstrap_lower_positive=false`：95% 下界 `-0.0038314899`；
2. `positive_discordant_fraction=false`：`38/88 = 43.18% < 58%`；
3. `actor_cells_positive=false`：audit actor 0 为 `-0.0002741938`，其余三个
   control/audit actor cell 为正；
4. `generation_cells_protected=false`：audit g2 为
   `-0.0189444496 < -0.001`；八个 generation cells 仍有七个为正。

control/audit mean、combined mean、v33 improvement、update/control/audit KL、argmax
change、Q support、family diversity、concordant-zero、discordant count、复现、信息边界、
首根与总时限门均通过。正式失败是效果稳定性不足，不是输入污染、数值、资源或运行时
失败。

## 测试、服务隔离与出口

正式重跑前的当前源码门禁为：

- 聚焦修复测试：`20/20`，`0.204 s`；
- 全部 `test_neural_search_*.py`：`252/252`，`34.727 s`；
- Clang 17 `duel_evaluation_runner` 重建成功；
- `duel_evaluation_protocol_test`、`duel_evaluation_runner_contract_test`、
  `duel_frozen_policy_bundle_contract_test`：`3/3` 通过。

正式运行后 vLLM PID `394939` 继续监听 `127.0.0.1:8000`，ComfyUI PID `263535`
继续监听 `127.0.0.1:8189`；没有停止、重启或修改服务。

v37 关闭“两个真实 OneStep decision events + frozen v6 terminal + 四 belief quantiles +
固定 KL tilt”机制，不授权 fresh prefix2 teacher ticket、fresh strength 或 Rapid Seed，
更不授权 Selection、Validation 或 Test。后续快速有效性工作必须预注册独立的新监督机制；
不能根据本次失败 cell 过滤、扩张或调参挽救 v37。

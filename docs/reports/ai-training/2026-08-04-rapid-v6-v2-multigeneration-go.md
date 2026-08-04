# Rapid v6 v2：四代均衡恢复 GO

## 结论

Rapid v6 v2 在全新 32-root 双座 confirmation 上得到有效 `GO`。
候选 `balanced-g1-g4-signed-kl2` 对 g0 为 60.9375%，两座分别为
62.5% / 59.375%；相对同 root、同座位的 g0→OneStep 基线，总体提升
6.25pp，两座分别提升 9.375pp / 3.125pp。direct 与 OneStep 两个事前门
均通过。

这只是快速恢复票，不是最终强度结论。按冻结合同，它只授权在全新
64-root 域独立复现，不授权 Selection、Validation、Test 或发布。

## v1 资源中断

v1 在提交 `e65f9c23996bac763c6c1a2281f65e4dff534e74` 上完成训练并密封候选，
但外部交互执行会话在第一项 confirmation 完成前终止。没有 evaluation
report 被密封，也没有读取 partial payload。v1 因此记录为资源
`INVALID`，不是强度 `NO-GO`：

- terminal report：
  `f01fad06470dba2c102bf00adad08354d1411f7373fff67bcc24c3d44091ff6b`；
- run manifest：
  `59824feb31ac1913036ca1e32b82b039fe96f00b19508ea14f536f237fa91777`；
- training report：
  `f181b16137b7c3069dce3befe0916866cca34ed8ecb0d087c2a5b6b5b3b48c5e`；
- candidate bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`。

v2 只复用该密封 bundle，不重新训练、不读取 v1 `evaluations/`，并通过
detached user systemd service 完成运行。

## 正式运行身份

- source commit：`596327a2983bf62ad02b1499c824c402fe8d085c`；
- runner SHA256：
  `38f740419ac6d9f14316fd7f709a64e58a4de7a0192d8ae36ef409b8914cc291`；
- evaluation set：`learner-multigeneration-v2-confirmation`；
- root domain：`[51584,51616)`，每个 root 交换座位，共 64 局/项；
- run manifest：
  `4574d6e9a8f7bbebcbb0aae20c74926f4c8837fcdcb807650a4052657c6f8378`；
- terminal report：
  `85e9399623a5e25a945951bf075a911645ddd33af37981c8773bb6197dee908f`；
- 总耗时：1,794.038 秒（29.90 分钟），硬截止 3,900 秒；
- systemd result：`success`，exit status 0。

## 强度结果

| 对局 | 总体 | seat 0 | seat 1 | W-D-L | report SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| candidate vs g0 | 60.9375% | 62.5% | 59.375% | 39-0-25 | `54ecae775f49e2f981f2aa6e3001c935f6519e20142031a791739900833dbe6c` |
| g0 vs OneStep | 32.8125% | 25.0% | 40.625% | 21-0-43 | `899a554cee85c5379d7e0489dddd0e514edf1ce84c2e1ed7c1ef716b096a8abb` |
| candidate vs OneStep | 39.0625% | 34.375% | 43.75% | 25-0-39 | `f9cf18999b01ee4ca8d32de3e0eb5f1fd547f30704f7f6bc87e504ef4ef2e14a` |

direct 门要求总体至少 51.5625%、两座均至少 46.875%，candidate-vs-g0
实际为 60.9375% / 62.5% / 59.375%，通过。
OneStep 配对差要求总体不退化、两座最多退化 3.125pp，实际为：

- overall：`+6.25pp`；
- seat 0：`+9.375pp`；
- seat 1：`+3.125pp`。

现有 1,519 局 BGA 数据的先手胜率粗估为 56.024%，但本次每个 root
候选与对手交换座位，OneStep 又按同 root/同座位配对，因此先手优势不能
制造上述候选增益。两座候选点估计也分别高于 g0。

## 资源门

| 对局 | candidate P95 | opponent P95 | peak RSS |
| --- | ---: | ---: | ---: |
| candidate vs g0 | 292.381 ms | 297.194 ms | 637,008 KiB |
| g0 vs OneStep | 267.552 ms | 155.982 ms | 605,664 KiB |
| candidate vs OneStep | 266.598 ms | 169.026 ms | 598,908 KiB |

三项双方 decision P95 均低于 500 ms，peak RSS 均远低于 4 GiB。

## 运行前验证

以下门在 retry 源提交前通过：

```text
python3 tools/ai/generate.py --check
python3 -m unittest tools.ai.tests.test_generation
# 6 tests OK

docker ... python -m unittest \
  tools.ai.tests.test_neural_search_multigeneration \
  tools.ai.tests.test_neural_search_recovery \
  tools.ai.tests.test_neural_search_bundle
# 17 tests OK

cmake --build /workspace/build \
  --target duel_evaluation_runner duel_evaluation_protocol_test --parallel 2
ctest --test-dir /workspace/build \
  -R duel_evaluation_protocol_test --output-on-failure
# 1/1 passed
```

真实 v1 输入校验同时确认 candidate bundle
`a5432019…95b31` 与新 runner `38f74041…c291`。

## 隔离证明

run manifest 明确记录：没有重新抓 replay、没有生成 self-play、没有重训，
没有读取 v1 partial evaluation payload、Rapid v5 比赛 payload、replay
heldout、Selection、Validation 或 Test roots。

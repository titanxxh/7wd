# Rapid v39 末段 full-OneStep：outcome-free root balance INVALID

结论：**INVALID (OUTCOME-FREE ROOT BALANCE)**。冻结的 12 个 roots 全部成功重建，
每 root 恰好 16 个唯一 compatible worlds，但 actor 分布为 `0/1 = 7/5`，与预注册
`6/6` 合同冲突。资格在 C++ runner 启动前停止；没有调用 OneStep，没有生成或读取
terminal return、Q、best action、improvement、模型、bundle、candidate 或任何 fresh
strength payload。

## 正式身份与输出

- clean source：`e5ee0d2`；
- image：`seven-wonders-duel-dgx:25.11-v1`，ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `1f5a419e8c2e1a1e54eeb8a9c5c6c54a9be62aebae0dae77d7c9c837bd3aa35e`；
- pyspiel SHA256：
  `00fefb874d11ef8fe0a6983b7c5f27b00cc428c7ff752558dea1a66a2f8743c0`；
- CMake cache SHA256：
  `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458`；
- root identity SHA256：
  `9d9ae09f1a497801d112ddb54819f3cfad65e93cf1274a86a9bd543a7c993703`；
- wall time：`6.78 s`；exit code `1`；
- terminal output：

```json
{"error":"v39 frozen roots do not have actor 0/1 = 6/6","ok":false}
```

formal building root 已清除；ignored artifact parent 保持空、mode `0700`。没有残留
runner/probe process。

## Outcome-free 边界证据

正式逻辑只读取 pair split、policy-only fields 和 raw prefix，选中：

- update g1/g2/g3/g4：`90 / 20 / 92 / 24`；
- control g1/g2/g3/g4：`86 / 94 / 81 / 9`；
- audit g1/g2/g3/g4：`81 / 64 / 6 / 117`。

12/12 roots 都通过信息串、18,134 维 tensor、合法动作、serialize round-trip 与每 root
16 个唯一 worlds 的条件边界证明。actor 计数只由这些 public information boundaries
得到，不读取 source terminal、winner、return、root chosen target 或任何 v34–v38
effect payload。发现 `7/5` 后立即按合同停止，未以新 root 挽救 v39。

## 实现与回归证据

- 新 C++ mode `rapid-v39-late-full-onestep-terminal-rollout` 已实现；它只用 20 个
  worker-local OneStep bots、16-world full terminal continuation 和 action-independent
  common-random-number chance domain，不加载 TorchScript/CUDA；
- 12 项 v39 Python focused tests：PASS；
- neural-search 全套：`279` tests PASS，`1` 个既有 skip，`36.474 s`；
- Clang 17 build：`duel_evaluation_runner` 与 `duel_evaluation_protocol_test` PASS；
- focused CTest：`duel_evaluation_protocol_test` `1/1` PASS；
- Python `black` 与 `git diff --check` PASS；容器没有 `clang-format-17`，因此没有把
  不存在的 formatter 检查写成通过。

## 出口

v39 只关闭这组冻结 root identities；它没有评价 full-OneStep teacher 的方向或强度。
下一票可以在读取任何 teacher terminal 前，使用 pair metadata + reconstructed root actor
预注册一个确定性的 `6/6` selector。新票必须使用全新 root identity hash、仍排除 v38/
v39 roots，并保留 `<60 s` 首反馈、`<600 s` 双跑、16 worlds、全部合法动作和同一效果
门。Selection `[60000,60511]`、Validation `[60512,61535]` 与 Test
`[40000,48191]` 均保持未读。


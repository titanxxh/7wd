# Rapid v38 末段 sampled-belief MCCFR：runtime INVALID

结论：**INVALID (RUNTIME)**。没有生成 teacher policy、bundle、candidate 或方向；没有
读取 fresh strength、recovery heldout、Selection、Validation、Test 或 source terminal
return。这个结论只否定当前资格的快速反馈可执行性，不评价 MCCFR teacher 的学习效果。

## 冻结合同与输入完整性

- 最终 clean source：`b685cd5b3bf04c76feb2998d53156573a8e29a27`；worktree clean。
- image：`seven-wonders-duel-dgx:25.11-v1`，ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。
- runner / pyspiel / CMake cache SHA256：
  `f6841dae06ba3ad71426d96ce5299f6b16a281e1d0e00895a870d4df9a780475` /
  `00fefb874d11ef8fe0a6983b7c5f27b00cc428c7ff752558dea1a66a2f8743c0` /
  `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458`。
- clean outcome-free replay 重新证明 12 个冻结 roots、actor `0/1 = 6/6`、每 root
  16 个唯一 worlds；root identity SHA256 为
  `b5cc69445f09087e4f6d6423ff47ef30aabb2ba4d1ee6e8b91bb5c94d28451ee`。
- policy source loader 只 map `information_state`、`actor`、`visit_offsets`、
  `visit_actions`、`visit_counts`；terminal-return 不 open/hash/map。runner input 不含
  visits/source behavior。

## 正式运行证据

首次 clean run（source `7fc28d6`）使用串行的三个 seed solver。首 root 没有在门槛内
返回，hard timeout 后输出：

```text
{"error": "v38 runner exceeded the qualification hard timeout", "ok": false}
real 61.13
```

该次运行没有 stdout policy 或 report。按 spec 只冻结调度窄修：每 root 三 seed 独立
并行，首 root 仍独占；首 root 通过后才允许其余 one-root subprocess 最多 4 并发。
roots、worlds、seeds `[11,23,37]`、checkpoints `[25000,50000]`、simple average 和门槛
全部不变。

唯一允许的 clean rerun（source `b685cd5`）输出：

```text
{"error": "v38 runner exceeded the qualification hard timeout", "ok": false}
real 62.31
```

首 root 仍未返回，所以剩余 root 并发没有启动，checkpoint/seed TV、JS 和 top-1 gates
均不可观察。两次失败均清除了 subprocess 与 scratch；最终 artifact root 为空且 mode
`0700`。没有将工程失败误判成 NO-GO。

## 验证

```text
cmake --build /workspace/build \
  --target duel_sampled_belief_subgame_test duel_mccfr_probe_runner --parallel 2
# PASS

ctest --test-dir /workspace/build --output-on-failure \
  -R '^duel_sampled_belief_subgame_test$'
# 1/1 PASS, 0.86 s

python -m unittest discover -s tools/ai/tests -p 'test_neural_search*.py'
# 267 tests PASS, 1 existing skip, 36.306 s

# clean outcome-free 12-root boundary replay
# PASS: roots=12, actors={0:6,1:6}, worlds=16 each, 9.168 s
```

正式运行前 ComfyUI 队列为 0/0、主机约 96% CPU idle；运行使用 `--network none`，
没有停止或修改 ComfyUI。BGA replay capture timer 已按用户“不要重新抓”的既有要求停止
并禁用，v38 未使用本轮新增 replay。先手优势不在本资格中用 outcome 判断，保留的
Selection/Validation/Test roots 全部未读。

## 出口

关闭“second-last branching + deterministic 16-world belief + 50k external-sampling
MCCFR”资格。不得减少迭代、world support 或放宽 60 秒门来挽救本票；下一条路线必须
重新预注册，并继续优先首轮快速反馈。

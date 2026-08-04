# Rapid v14：神经先验与规则叶值搜索 NO-GO

## 结论

Rapid v14 从干净提交派生了唯一候选：逐字节复用 v6 outcome/KL 模型，以
`release-search-neural-prior-heuristic-leaf-v1` 在 256-simulation PUCT 中用
固定 `tanh((h0-h1)/8192)` 规则叶值替代冻结零 neural value。无 strength-root
资格门、16-root screen、时延和资源门全部通过，但 32-root confirmation 的
direct 与 OneStep paired delta 同时失败，正式裁决为有效 `NO-GO`。

screen 对 g0 得到 `21/0/11`、`0.65625`，两个座位为 `0.8125/0.5`；独立
confirmation 却只有 `29/0/35`、`0.453125`，两个座位为
`0.4375/0.46875`。direct 要求 overall `>=0.515625`、两个座位均
`>=0.46875`，因此 overall 与 seat 0 失败。

同一 confirmation roots 上，g0 对 OneStep 为 `0.453125`，v14 对 OneStep
只有 `0.3125`。paired delta 为 `-0.140625`，两个 candidate seat 的 delta 为
`-0.21875/-0.0625`；overall `>=0` 和 seat `>=-0.03125` 均失败。规则叶值没有
补足 v6 的零 value，反而在新域同时损害 direct 与 OneStep 强度。

终局报告：

- semantic SHA256：
  `59bff5ba7ec9a00df9c99d91b7718634d2a7c43180cc26a34204358bdc92bafb`；
- verdict：`NO-GO`；
- reason：`valid heuristic-leaf candidate failed confirmation`；
- systemd invocation：`a05f96211cd44d72969cf9b0a66cf48d`；
- service/docker exit：`0`，`Result=success`；
- 总耗时：`2291.45342` 秒，低于 `3900` 秒上限。

## 冻结身份与运行边界

- source commit：`a6638200a8c4d680d267526d4d5d5577be1e5f7c`；
- clean worktree：`true`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `e59171f3873eea69bb0ef8709157eeb28997646c1ce49853052c968c5d8568e7`；
- run manifest SHA256：
  `278a012292e0394ae9faf98140866491c789d072d23668290db933dfd77a07fe`；
- derivation record SHA256：
  `11768f4877b63a577e832bc8333a4640c621b96a1cd55112c0cd5197340bd413`；
- candidate lock SHA256：
  `a6376c2b87c33b71c848eac21290c904090b21dce057caaf5c184927a2cf63be`；
- qualification report SHA256：
  `01a64eb799f927fa8664b2150ff990a16df7bec6a3034395113dbe89e2553acc`；
- screen armed SHA256：
  `4dfe903d8eb097eb1f61759d812db5e424aa5ca20ec287370fb4c9a1bcbacbbb`；
- confirmation armed SHA256：
  `58bdd1b76652ccbf9ebb7de5f0eafd5b80269e6d03a6891476903735d4fc80b6`。

run manifest 记录没有重抓 replay、重标 sidecar、生成新逻辑对局、重训或重新
导出 v6、读取历史逐局 payload、复用旧 strength roots 或按 strength 选择搜索
合同；BGA supervised heldout、Selection、Validation 与 `test-v1` 均未读取。

## 候选派生与无-root资格门

v14 源模型身份：

- v6 bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- model file：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- model state：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen value state：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- logical checkpoint：
  `0774aed8df7870355bc48da4abd43a0f9cdb59a9d2b919507342ce7980340e5b`；
- training mix：
  `453a841b75734cf91e93ad671ef5d27f46a2a49887bf4531e55e31d8e3d3a4d6`。

两次 manifest 构造完全一致。候选 bundle 为
`f32e12c370e0161dd596ff3c7a5773d85926cefa48d816806268e5a475365854`，policy ID
为 `17522963830766835229`；候选 `policy.ts` 与 v6 文件逐字节相同，没有重新
导出或训练。

固定真实 fixture 的资格结果：

- 旧 `release-search-v1` bundle 继续正常加载；
- 新合同 sequential/parallel action、root targets 与 trace 逐字节相同；
- 256/256 visits，所有动作合法、所有 root value 有限且在 `[-1,1]`；
- `heuristic_leaf_evaluations=256`；
- `neural_leaf_evaluations=0`；
- maximum choice depth `4 <= 8`；
- 同一候选重开决策完全确定。

资格门 `passed=true` 后才写 screen arm seal。

## Fresh-root 强度结果

全部评估使用同一 root 双座配对。约 `56.024%` 的先手优势因此不会直接转化为
候选优势；两个 candidate seat 都有独立门槛。

| 阶段/对局 | Roots / games | W-D-L | Overall | Seat 0 | Seat 1 | 裁决 |
|---|---:|---:|---:|---:|---:|---|
| screen v14 vs g0 | 16 / 32 | 21-0-11 | `0.65625` | `0.8125` | `0.5` | 通过 |
| confirmation v14 vs g0 | 32 / 64 | 29-0-35 | `0.453125` | `0.4375` | `0.46875` | **direct 失败** |
| confirmation g0 vs OneStep | 32 / 64 | 29-0-35 | `0.453125` | `0.5625` | `0.34375` | paired baseline |
| confirmation v14 vs OneStep | 32 / 64 | 20-0-44 | `0.3125` | `0.34375` | `0.28125` | **OneStep 失败** |

confirmation direct paired 95% CI 为 `[0.375,0.53125]`；v14-vs-OneStep paired
95% CI 为 `[0.21875,0.421875]`。后者相对 g0 的 paired delta 是
`-0.140625`，分座位是 `-0.21875/-0.0625`。

报告 identity：

- screen：
  `2e318201e4b1f7602ddcd31f03d06b59f3fdde0be57934f28ab5fa71d2df6adc`；
- confirmation v14-vs-g0：
  `eb8b89d7aa3d718014a08cf295a0943de27915a42ad77a023cf249e12e2a7671`；
- confirmation g0-vs-OneStep：
  `24a5f2aca747025908b8540c62cdb5b0b1ce0f12c53857f36d9585dc998f8f25`；
- confirmation v14-vs-OneStep：
  `e775b95d6a903bec161bd5933c8fe4fe6fb0d6f68adcbd97c9024c8eb50fe7e6`。

已消耗并永久封存：

- `learner-neural-prior-heuristic-leaf-v1-screen=[53376,53392)`；
- `learner-neural-prior-heuristic-leaf-v1-confirmation=[53504,53536)`。

没有分配或读取 64-root replication、Selection、Validation 或 Test。

## 性能与资源

| 对局 | Candidate P95 | Opponent P95 | Peak RSS |
|---|---:|---:|---:|
| screen v14 vs g0 | `289.740 ms` | `283.568 ms` | `626,792 KiB` |
| confirmation v14 vs g0 | `292.687 ms` | `296.568 ms` | `637,032 KiB` |
| confirmation g0 vs OneStep | `267.177 ms` | `147.782 ms` | `601,632 KiB` |
| confirmation v14 vs OneStep | `266.666 ms` | `131.277 ms` | `595,000 KiB` |

所有 P95 均低于 `500 ms`，peak RSS 低于 `4 GiB`。没有非法动作、NaN、assert、
crash、OOM 或 read-once/domain 违约，性能与资源门通过。

## 验证命令与独立验签

实现前置门：

```bash
python3 tools/ai/generate.py --check
python3 -m unittest tools/ai/tests/test_generation.py
docker run --rm --gpus all --ipc=host \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  -e PYTHONPATH=/workspace/7wd \
  seven-wonders-duel-dgx:25.11-v1 \
  python -m unittest \
    tools.ai.tests.test_neural_search_heuristic_leaf \
    tools.ai.tests.test_neural_search_bundle \
    tools.ai.tests.test_neural_search_recovery \
    tools.ai.tests.test_neural_search_success_conditioning \
    tools.ai.tests.test_neural_search_seat_router \
    tools.ai.tests.test_ppo_evaluation
docker run --rm --gpus all --ipc=host \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd seven-wonders-duel-dgx:25.11-v1 \
  ctest --test-dir /workspace/build \
    -R '^duel_evaluation_protocol_test$' --output-on-failure
```

结果为 generator 6/6、相关 Python 36/36、CTest 1/1；Clang 17 的
`duel_evaluation_runner` 与 `duel_evaluation_protocol_test` 重建成功。正式运行
前还用派生 bundle 真实执行 bundle contract、search contract 与 route parity，
全部通过。

正式运行后另起 pinned container：

- 重算 11 个 semantic seal；
- 重放无-root资格、screen 与 confirmation gate；
- 重新加载源/候选 bundle 并逐字节比较 `policy.ts`；
- 检查四份评估报告的 root domain、root count 与 game count；
- 枚举 artifact 树确认 Selection、Validation、`test-v1` 不存在。

独立验签全部通过，终局 report SHA 保持
`59bff5ba7ec9a00df9c99d91b7718634d2a7c43180cc26a34204358bdc92bafb`。

## 解释与停止条件

v14 给出了比 v13 更直接的反证：已有 v6 policy prior 与 R23 的规则叶值各自在
旧域曾有正信号，但固定组合没有形成可复现强度。16-root screen 高达 `0.65625`
仍不能替代独立 confirmation；后者不仅 direct 低于 g0，还显著远离 OneStep。

按预注册停止条件，不在已读 roots 上调整 leaf scale、PUCT、深度、simulation、
worker 或 Top-K，也不把 screen 当作候选选择集。Rapid v14 到此关闭；下一方向
必须改变可学习 representation/target 或搜索信息，而不是继续把同一 v6 policy
与手工规则叶值做标量/预算微调。

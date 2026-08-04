# Rapid v12：绝对座位路由的冻结策略组合

状态：正式运行完成，`NO-GO`（2026-08-05）。验收证据见
[Rapid v12 结果报告](../../reports/ai-training/2026-08-05-rapid-v12-absolute-seat-router.md)。

## 决策

Rapid v11 的固定半步候选通过 fresh audit、screen、OneStep paired delta、性能
和资源门，但 direct confirmation 在 seat 0/1 分别得到 `0.40625/0.5625`。
同一 roots 上，它对 OneStep 相对 g0 的 paired delta 为
`-0.03125/+0.15625`。本轮只检验一个新变量：在绝对 seat 0 使用 g0 完整搜索
策略，在绝对 seat 1 使用 v11 半步完整搜索策略。

评测 runner 的 `Policy::Choose(state, seat, ...)`、batch game loop 和线上 worker
请求都显式携带绝对 seat 0/1，因此路由不得从 observation 推断，也不修改
information-state schema。每个子策略的 model、belief sampler、256-simulation
search、policy ID、RNG lane 和 trace 保持原样；路由只在一次顶层决策进入哪个
完整子策略时分叉。

这不是重新训练、模型插值、按结果选座位或 root 后处理。本轮不调 `alpha`、不
读取 v11 逐局 payload 来构造动作，也不允许在新 roots 后交换两个 child。

## 冻结 child 与 router 身份

### Seat 0 child

- 角色：绝对先手/seat 0；
- bundle：Rapid g0 warm-start bundle；
- bundle SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`。

### Seat 1 child

- 角色：绝对后手/seat 1；
- bundle：Rapid v11 固定半步 candidate bundle；
- bundle SHA256：
  `379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec`；
- v11 candidate lock SHA256：
  `41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4`；
- v11 audit report SHA256：
  `5f5069c95010da94ea514a675dd18c39aae01c2a6355b6c054bf94b4018c8675`；
- v11 terminal report SHA256：
  `a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6`。

router manifest 的规范化身份 payload 固定为：

```json
{
  "candidate_kind": "neural_search_deterministic",
  "children": {
    "0": {
      "bundle_sha256": "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776",
      "directory": "seat-0"
    },
    "1": {
      "bundle_sha256": "379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec",
      "directory": "seat-1"
    }
  },
  "contract_id": "seat-routed-neural-search-v1",
  "routing": "absolute-acting-seat-v1",
  "schema_version": 1,
  "source": {
    "rapid_v11_candidate_lock_sha256": "41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4",
    "rapid_v11_report_sha256": "a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6"
  }
}
```

按 sorted-key、compact JSON UTF-8 bytes 计算的 router bundle SHA256 必须为
`e5fb8e711029520f0492be1b2d6c0843b4031f57cb1229053a1d04b27d14e761`，policy ID
必须为其前 16 hex 对应的无符号整数 `16571995870093464079`。最终 manifest 只
追加这两个派生字段。

router artifact 必须自包含两个 regular、non-symlink child directories；打开时
同时验证 outer canonical hash、policy ID、两个 child manifest/model hash 与
冻结 child SHA256。评测报告的顶层 policy hash 使用 router hash，逐决策 verbose
trace 保留实际 child 的 policy hash，从而 trace 证明每个座位真正走了哪个 child。

## 路由等价合同

任何 fresh strength root 读取前必须通过下列确定性合同：

1. 固定同一 state/root/decision index，router seat 0 的 action、targets 和完整
   verbose trace 与直接 g0 child 逐字节相同；
2. 同样条件下，router seat 1 与直接 v11 child 逐字节相同；
3. 两次 open/begin/end 周期结果相同，不共享上一局 search game 状态；
4. 非 0/1 seat、child hash 漂移、symlink、路径逃逸、outer hash 或 policy ID
   漂移必须拒绝；
5. Python evaluator 与 C++ runner 对 router artifact/hash/ID/kind 的解释一致。

路由没有新的 logits、value 或训练数据，故不重复使用已经历史化的 audit 选模；
v11 fresh-audit 只证明 seat 1 child 的模型资格。路由等价合同通过后立即冻结
router lock，之后不得换 child。

## Fresh-root 强度门

所有 root 双座运行，防止已有 BGA 对局约 `56.024%` 的先手胜率掩盖失败。

### Screen

- domain：`learner-seat-router-v1-screen=[52864,52880)`；
- 16 roots/32 games，只比较 router vs g0；
- 总体 `>=0.50` 且两个 candidate seat 均 `>=0.375` 才能 armed confirmation。

### Confirmation

- domain：`learner-seat-router-v1-confirmation=[52992,53024)`；
- 32 roots/64 games each，固定顺序 router-vs-g0、g0-vs-OneStep、
  router-vs-OneStep；
- direct：总体 `>=0.515625`，两个座位均 `>=0.46875`；
- OneStep paired delta：总体 `>=0`，两个座位均 `>=-0.03125`；
- 双方 decision P95 `<=500 ms`、peak RSS `<4 GiB`；
- 非法动作、NaN、assert、crash、domain/read-once/hash/route 违约均为
  `INVALID`。

screen 只作灾难早停。有效 `GO` 必须同时通过 router identity/equivalence、
screen、direct、OneStep delta、性能与资源门。GO 只授权在全新 64-root domain
做一次同一 router 的独立 replication；在 production worker 的 router parity
和 correctness gates 完成前，不授权 Selection、Validation、Test 或发布。

## 顺序、资源与停止条件

1. 冻结并提交本规格；
2. 实现自包含 router bundle、Python/C++ 双重 validator、顶层 absolute-seat
   routing、equivalence tests 和新 root protocol；
3. 在 pinned DGX image 运行 generator、focused Python、Clang 17 focused CTest、
   child/runner/clean-worktree preflight；
4. 构造 router、验证预注册 hash/ID，执行两次 route-equivalence，写入 router lock；
5. lock 后才运行 screen；screen 通过才按固定顺序运行 confirmation；
6. 65 分钟仍无 terminal report 即 `INVALID` 并停止。

本轮禁止重新抓 replay、重标 sidecar、生成新逻辑对局、训练或改写任何 child、
读取 v11 逐局 payload、复用 v11 roots、BGA supervised heldout、Selection、
Validation 或 Test；也禁止结果后改变路由、child、threshold 或 root 数。

## Required Evidence

- source commit、clean-worktree、image、runner、g0/v11 child、v11 lock/audit/
  terminal identities；
- outer manifest canonical bytes、router hash/ID、两个自包含 child 的文件和
  semantic identity、non-symlink/path containment 证明；
- 两次 seat 0/1 route-equivalence 的 action/targets/trace hash 与 reset 证明；
- router lock、screen/confirmation armed 顺序与 read-once 证明；
- screen/confirmation W-D-L、总体/双座、OneStep paired delta、P95、RSS 和报告
  hash；
- 总耗时、exit status、OOM/invalid 计数与 terminal 裁决；
- 明确证明所有被禁止的数据和根域均未读取。

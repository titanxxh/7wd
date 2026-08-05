# Rapid v16：公共 Age 3 神经搜索 / OneStep 路由

状态：无-root资格与正式 Screen 完成；Screen 三个强度门均失败，整票有效
`NO-GO`（2026-08-05）。结果与独立复核见
[Rapid v16 强度 NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v16-public-age-router-strength-no-go.md)。

## 决策

Rapid v16 不再训练 Dense-ResMLP value，也不修改任何神经权重。它冻结一个新的
完整游戏决策机制：

```text
DuelState::Age() in {0,1,2} -> Rapid v6 release-search-v1
DuelState::Age() == 3       -> one_step:v1
```

边界只能读取完整状态中的 public `DuelState::Age()`，不得读取 absolute seat、
actor、generation、终局剩余步数、hidden world、teacher score 或终局结果。Age
只能为 `0..3`；其他值、chance/terminal node 或无合法动作必须 fail-closed。

本票由 [公共 Age 3 边界无-root探针](../../reports/ai-training/2026-08-05-rapid-v16-public-age-boundary-probe.md)
授权。control Age 3 teacher-total AUC 为 `0.718910`，八个 generation×actor
子组均大于 `0.65`；v6 source 与 OneStep 在 Age 3 只同意 `27.4784%`。这些证据
只选择公开边界，不替代后续因果强度门。

## 非同构边界

历史 ISMCTS R4–R27 把 OneStep 用作全局 root guidance/prior/Top-K/leaf 组件；
Rapid v9–v15 尝试把 teacher 信号蒸馏进网络或组合搜索。Rapid v12 按 absolute
seat 路由两个 neural child。本票都不同：它不把 OneStep 分数放入搜索或网络，
也不按座位选择模型，而是在公开、单调的游戏阶段边界直接切换两个已冻结决策
机制。

纯 `one_step:v1` 仍是全局基线，不是本票候选。Rapid v16 的 Age 0–2 必须执行
v6 neural information-set search；Age 3 必须执行 OneStep，不允许 fallback、
ensemble、比较两个分支分数或从 screen 结果改变 threshold。

## 冻结来源

- Rapid v6 bundle SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- v6 `policy.ts` SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- v6 search：原样 `release-search-v1`；不得改变 worlds、simulations、workers、
  PUCT、depth、proof 或 selection；
- OneStep token/hash：`one_step:v1` / `770259415840d80e`；
- Rapid v6 GO report SHA256：
  `acd6987a73f41f34f4eb6c52284bdcbceaebd22de2f95c5450c5d0854c52c113`；
- Rapid v7 replication report SHA256：
  `2d1125ab39f3b4008c64a633a42eb8e8c17c0548840d6ddd9b35832bdf643db1`；
- Age boundary report SHA256：
  `069df7239f07422fab59978d215e3399e3656b1433597061b9b8d64da809532c`。

v7 的 `NO-GO` 不被改写：v6 单独没有达到 scale 门。本票只把 v6 作为冻结 early
child，并单独检验新的完整候选。

## 自包含候选身份

outer manifest 在加入 `bundle_sha256` 与 `policy_id` 前的 canonical JSON 为：

```json
{"candidate_kind":"neural_search_deterministic","children":{"early":{"bundle_sha256":"a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31","directory":"early-neural"},"late":{"policy":"one_step:v1","policy_hash":"770259415840d80e"}},"contract_id":"public-age-routed-neural-onestep-v1","routing":{"early_age_max":2,"id":"public-duel-age-v1","late_age":3,"public_source":"DuelState::Age()"},"schema_version":1,"source":{"age_boundary_report_sha256":"069df7239f07422fab59978d215e3399e3656b1433597061b9b8d64da809532c","rapid_v6_report_sha256":"acd6987a73f41f34f4eb6c52284bdcbceaebd22de2f95c5450c5d0854c52c113","rapid_v7_report_sha256":"2d1125ab39f3b4008c64a633a42eb8e8c17c0548840d6ddd9b35832bdf643db1"}}
```

- outer bundle SHA256：
  `f485cbf549c98fe3cce007be9936cdeaaa69c1c046e05e46268fcc16ff8b32e4`；
- policy ID：`17619713371522306019`；
- `early-neural/manifest.json` 与 `early-neural/policy.ts` 必须是 regular、
  non-symlink、自包含副本，semantic bundle/model hash 与上文完全相同；
- late child 是仓库内建 `one_step:v1`，不得复制或加载外部模型；
- outer/child 未知字段、路径逃逸、symlink、hash/ID/source/routing 漂移必须拒绝；
- Python evaluator 与 C++ runner 都把 outer identity 解释为
  `neural_search_deterministic`，policy contract/hash 均为 outer SHA256。

## Trace 与生命周期合同

每个 verbose trace 顶层必须同时记录：

- `action`；
- `router_contract = public-age-routed-neural-onestep-v1`；
- `router_policy_hash`；
- `public_age`；
- `route = early-neural | late-one-step`；
- 原分支完整、未修改的 `child_trace`。

`child_trace.action` 必须等于顶层 action。early `child_trace.policy_hash` 必须是
v6 child SHA，late `child_trace.policy_hash` 必须是 OneStep hash。outer trace
加入路由元数据，但 `child_trace` 与同 game seed、同分支生命周期的直接 child
输出必须逐字节相同。

每局 `BeginGame` 只打开一个 v6 game-scoped search；Age 0–2 的 early decisions
连续使用该 child 的 decision counter。进入 Age 3 后永不返回 early；late 分支
不得推进或重开 early child。`EndGame` 清空 seed、counter 和 route state。两个
open/begin/end 周期必须 action、child targets、child trace、outer trace 全相同。

## 无 strength-root资格门

读取 screen 前必须全部满足：

1. source commit/worktree、pinned image、v6 bundle/model、OneStep、三个报告身份
   精确匹配；
2. Python manifest builder/loader 与 C++ loader 对 canonical identity、path、
   source、route 和 unknown-field 拒绝行为一致；
3. 发布两次 bundle 得到同一预注册 outer hash/ID，child bytes 未被改写；
4. 固定真实 player-node fixtures 覆盖 Age 1/2/3：Age 1/2 的 action、root targets
   与 `child_trace` 等于直接 v6；Age 3 的 action/`child_trace` 等于直接 OneStep；
5. 至少覆盖两个 actor/seat 视角，证明 route 只随 age 改变；
6. 两次 begin/end reset parity；错误 child、outer、source、policy ID、age、node、
   symlink 与路径逃逸均 fail-closed；
7. generator、focused Python、Clang 17 protocol/runner contract tests、真实 bundle
   route parity 全部通过；
8. 写入 candidate lock，记录 source commit、runner、image、outer/child identity、
   parity report hash，并再次确认 `strength_roots_read=false`。

任一项失败为 `INVALID`，不得读取 screen。资格门不得用历史比赛 payload、BGA
heldout、v15 audit、Selection、Validation 或 Test。

## Fresh-root 强度门

所有对局固定完整 base + Pantheon + Agora，每个 root 交换候选座位。已有 BGA
对局约 `56.024%` 的先手胜率不能覆盖任何分座位门。

### Screen

- domain：`learner-public-age-router-v1-screen=[54016,54032)`；
- 16 roots / 32 games，只比较 Rapid v16 vs v6 parent；
- overall `>=0.5625`、两个 candidate seat 均 `>=0.5` 才允许 confirmation；
- 双方 decision P95 `<=500 ms`、peak RSS `<4 GiB`。

### Confirmation

- domain：`learner-public-age-router-v1-confirmation=[54144,54176)`；
- 32 roots / 64 games each，固定顺序 v16-vs-v6、v6-vs-OneStep、
  v16-vs-OneStep；
- direct：v16-vs-v6 overall `>=0.515625`，两个座位均 `>=0.46875`；
- OneStep paired delta：相对同 root/同座位的 v6-vs-OneStep，overall `>=0`，
  两个 candidate seat 均 `>=-0.03125`；
- 双方 decision P95 `<=500 ms`、peak RSS `<4 GiB`，零 illegal/NaN/crash/OOM。

全部 confirmation 门通过只授权同一 locked bundle 在
`learner-public-age-router-v1-replication=[54272,54336)` 做一次 64-root / 128-game
独立复现。replication 使用相同 direct 与 paired-delta 门，不得追加 root 或改变
threshold。独立复现通过后仍需按 #33 执行 correctness、Selection、fresh
Validation、sealed Test、CPU/UI 和不可变发布链。

## 顺序与停止条件

1. 提交本规格；
2. 实现 self-contained bundle、Python/C++ validator、公开 age route、trace、
   protocol domains、正式编排器及测试；
3. 在 pinned DGX image 完成全部无-root资格并提交冻结身份；
4. 从 clean source commit 构造 candidate lock；
5. lock 后才 armed/read screen；screen GO 后才 armed/read confirmation；
6. confirmation GO 后才注册并运行 replication；
7. 任一有效 `NO-GO` 立即关闭本票，不分析单局调 threshold、不回退到 last-N、
   不追加训练或 root。

正式运行禁止重新抓 replay、训练/导出/改写 v6、重标 sidecar、生成自博弈、读取
历史逐局 strength payload、复用旧 root、读取 BGA supervised heldout、Selection、
Validation 或 Test。screen+confirmation 最长 `45` 分钟；replication 最长 `65`
分钟。超时、环境/identity/route 不一致为 `INVALID`，只能在全新 output root、
原合同重跑。

## Required Evidence

- clean source commit、image、runner、v6/OneStep/report/outer/child identity；
- Python/C++ exact-key/hash/path/route validator 与拒绝测试；
- Age 1/2/3、双 actor/seat、两次 reset 的 direct-child equivalence；
- child trace/targets 与 outer route trace hash；
- candidate lock、armed/read-once 顺序和禁止域未读证明；
- screen/confirmation/replication 的 root domain/count、W/D/L、overall、双座、
  paired delta、P95、RSS、report hash、wall time、exit status 和 terminal verdict。

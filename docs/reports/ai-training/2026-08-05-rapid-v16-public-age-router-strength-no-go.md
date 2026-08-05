# Rapid v16：公共 Age 路由强度资格 NO-GO

规格：[Rapid v16：公共 Age 3 神经搜索 / OneStep 路由](../../specs/ai-training/2026-08-05-rapid-v16-public-age-router.md)

边界依据：[公共 Age 3 边界无-root探针](2026-08-05-rapid-v16-public-age-boundary-probe.md)

## 结论

Rapid v16 冻结了一个只读取 public `DuelState::Age()` 的完整候选：Age 0–2
逐字节执行 Rapid v6 `release-search-v1`，Age 3 直接执行 `one_step:v1`。Python
与 C++ 的 identity、route、trace 和生命周期资格门全部通过，但在全新 16-root
双座 Screen 对 v6 只得到 `13-0-19`、overall `0.40625`；candidate seat 0 为
`0.4375`，seat 1 为 `0.375`。三项均低于预注册门，因此得到有效 `NO-GO`。

程序在 Screen 后立即停止，`confirmation_armed=false`。没有创建或读取
Confirmation/Replication artifact，也没有读取 Selection、Validation、Test 或
BGA supervised heldout。Age 3 的离线 teacher-total AUC `0.718910` 只证明这个
公开边界可预测终局，不能替代因果对局强度；不得追加 root、修改 Age 边界或事后
调整门槛挽救本票。

## 正式身份

- source commit：`afb357a70e6d63b7c9ce9f3556e266ada9d34803`；
- clean worktree：`true`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `0b6506c602559bf9f963380caafbcc0cf31c74cd9cef0eca5040dfd73f077243`；
- run manifest SHA256：
  `428157ff68e4d5af71577ecc72a5ed0e597b783fc4756e9b2cb6d2a07573eddc`；
- outer bundle SHA256：
  `f485cbf549c98fe3cce007be9936cdeaaa69c1c046e05e46268fcc16ff8b32e4`；
- outer policy ID：`17619713371522306019`；
- Rapid v6 child bundle SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- Rapid v6 child model SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- OneStep token/hash：`one_step:v1` / `770259415840d80e`；
- route equivalence report SHA256：
  `8d82da0ccb8078a5d422c222032e84694cf57fad2e3a0d96193085a288ca5974`；
- candidate lock SHA256：
  `1a6cd0fabb1f46ef6b6f081724f68a56960eed8880642fb46074985ece974281`；
- Screen armed SHA256：
  `3e4b0131c649e5ae9f6678f5d0d5e4209cd3645f97a59fdebc9431f5cfef6bbc`；
- Screen report SHA256：
  `a54e1b60a15c63bf6a5025e44e5ab1d5c91ca964f59214dced3063ca6a5b4fc9`；
- terminal report SHA256：
  `aefec09e4c88a3850c211dbb64269ca854c4ca3a7a062a0c7e52654450e9c8b6`。

正式运行从 `2026-08-05T00:05:29.459452+00:00` 到
`2026-08-05T00:12:38.869035+00:00`，总耗时 `429.409583 s`，低于
`2,700 s` 上限。User systemd unit 终态为 `Result=success`、
`ExecMainStatus=0`。

## 无-root资格门

两次真实 C++ route-contract 运行得到相同报告 SHA256
`c97f6148065d54673a4d1452f7247d780def22461720b11c9195ad4178bde2bf`。
资格报告确认：

- Age 0/1/2 的 action、targets 和完整 child trace 与直接 v6 精确相同；
- Age 3 的 action 与完整 child trace 与直接 OneStep 精确相同；
- actor 0/1 均覆盖，两次 begin/end reset 完全一致；
- invalid seat `-1/2` 与 Age 3 回退到 Age 2 均 fail-closed；
- 发布的 early child 是 self-contained regular non-symlink 副本，manifest/model
  identity 未改写；
- lock 前 `strength_status=unread`，route qualification 未读取任何强度 root。

## Screen 结果

Domain 为 `learner-public-age-router-v1-screen=[54016,54032)`；16 roots，每根交换
候选座位，共 32 局。

| 视图 | W-D-L | mean score | 冻结门 | 结果 |
|---|---:|---:|---:|---|
| overall | 13-0-19 | 0.40625 | >=0.5625 | **失败** |
| candidate seat 0 | 7-0-9 | 0.4375 | >=0.5 | **失败** |
| candidate seat 1 | 6-0-10 | 0.375 | >=0.5 | **失败** |

Overall paired 95% CI 为 `[0.3125, 0.5]`；paired advantage interval 为
`[-0.1875, 0.0]`。32 局终局为 22 civilian、7 military、3 political，零
draw/science。先手约 `56.024%` 的历史优势没有覆盖任何分座位门；候选在两个座位
都失败，所以本结论不依赖座位方向解释。

## 性能与资源

| 项目 | 结果 | 门 | 结果 |
|---|---:|---:|---|
| candidate decision P95 | 283.613 ms | <=500 ms | 通过 |
| v6 opponent decision P95 | 291.439 ms | <=500 ms | 通过 |
| peak RSS | 652,236 KiB | <4 GiB | 通过 |

Runner 完成全部 32 局，未报告 illegal action、NaN、crash 或 OOM。资源门通过，
终局报告中的唯一失败门是 `screen_strength=false`。

## 隔离与独立复核

run manifest 记录 `replay_refetched=false`、`training_run=false`、
`early_model_rewritten=false`、`new_logical_games_generated=false`，并明确记录
BGA supervised heldout、历史逐局 strength payload、Selection、Validation 与
Test 均未读取。

独立只读复核按各自合同重新计算了 run、outer/child bundle、两次 route、
equivalence、lock、armed、evaluation 与 terminal 的语义 hash；确认
`54016..54031` 每个 root 恰好包含 candidate seat 0/1 两局，并从 32 个 game
payload 重算 overall、分座 W-D-L/mean score、双方全部 decision sample 的 P95
和 RSS。artifact 树中不存在 Confirmation/Replication armed、scratch、root 或
report。复核终态为 `VERIFIED-NO-GO`，与 terminal report 完全一致。

Rapid v16 到此关闭。公开 Age 路由是一个有效、非同构且工程合同完整的实验，但
Age 3 单独切换 OneStep 显著弱于冻结 v6 parent，不得进入后续门。

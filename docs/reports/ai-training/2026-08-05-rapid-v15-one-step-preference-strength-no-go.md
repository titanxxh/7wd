# Rapid v15：全动作偏好强度资格 NO-GO

规格：[Rapid v15：跨代 OneStep 全动作偏好蒸馏](../../specs/ai-training/2026-08-05-rapid-v15-cross-generation-one-step-preferences.md)

离线阶段：[Rapid v15 离线资格 GO](2026-08-05-rapid-v15-one-step-preference-offline-go.md)

## 结论

Rapid v15 在离线 control/audit 上学到了可复现的 OneStep 全动作偏好方向，但同一
冻结 bundle 在全新 16-root 双座 screen 上得到 `18-0-14`、overall `0.5625`，
candidate seat 0 为 `0.6875`，seat 1 只有 `0.4375`。总体恰好达到预注册门且
seat 0 通过，但 seat 1 低于 `0.5`，因此 15B 得到有效 `NO-GO`。

程序在 screen 后立即停止，`confirmation_armed=false`、`replication_read=false`。
没有读取 confirmation、64-root replication、Selection、Validation 或 Test；不得
以总体分数或明显的先手方向差异覆盖 seat 1 失败，也不得追加 root 或调整门槛。

## 无-root INVALID 与修复

第一次 15B 启动使用 source commit
`0c5769da9f7af0c064b87b53c1435d39bd1ab6e3`，在 `0.061678 s` 内由 Python
root-domain allowlist 报 `unknown evaluation set`。该 v1 artifact 只有 run
manifest、screen armed marker 和 `INVALID` terminal report，没有 scratch、root
或 evaluation report，未读取任何 root：

- v1 run manifest SHA256：
  `7a20b9c0a046f806bf5509718834e5d519ff6a6a6455f568a2c804a2ace6304b`；
- v1 INVALID report SHA256：
  `81dce24a8b6b429a0bedcc7aa51cd9e5abba20b7cac8f21409f08ed429cc0f86`。

修复只把预注册的 screen/confirmation/replication 域加入 C++ 与 Python 协议注册，
没有改变候选、parent、root 区间、搜索合同、门槛或编排顺序。C++ protocol test、
27 个相关 Python tests 和三个越界零-root parser probe 通过后，从全新 v2 output
root 原合同重跑。新 runner SHA256 为
`5cb86b29ab210c2500f17bcc69da9540e8e09948c30292b128be48cb47683686`。

## 正式 v2 身份

- source commit：`c4cc8987d3af435a598be77f2823d06491c01283`；
- run manifest SHA256：
  `007dfc8b2a5972cb9c797226283bedab77a45d8c299ff735948e33c9977b6cf9`；
- screen armed SHA256：
  `e3cdeeee017f1bfe053e371a421ff22b9774f2a36f76fb82c7cb13600592122c`；
- screen report SHA256：
  `e3c87d3419b759760aaec4aae6a428bbda40252acb7a7c1c95e55df1c223156c`；
- terminal report SHA256：
  `9b75fa8babfcaab6f0788cce4d9cc421d6664346b66c4aa27ef97e22fa7c1398`；
- candidate bundle SHA256：
  `0024b0229845f73fc968d31d7dc375c7a2b9943d56a62be1fabd9b5509f0149d`；
- Rapid v6 parent bundle SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- offline GO report SHA256：
  `ad1e9deba013d1d4cefc81c9c6e77b8df46ed30240a9ccaa371e86a4b2345fb0`。

正式 v2 耗时 `464.453205 s`，低于 `2,700 s` 上限。User systemd unit 终态为
`Result=success`、`ExecMainStatus=0`。

## Screen 结果

Domain 为 `learner-one-step-preference-v1-screen=[53632,53648)`；16 roots，
每根交换座位，共 32 局。

| 视图 | W-D-L | mean score | 冻结门 | 结果 |
|---|---:|---:|---:|---|
| overall | 18-0-14 | 0.5625 | >=0.5625 | 通过 |
| candidate seat 0 | 11-0-5 | 0.6875 | >=0.5 | 通过 |
| candidate seat 1 | 7-0-9 | 0.4375 | >=0.5 | **失败** |

Overall paired 95% CI 为 `[0.40625, 0.71875]`；paired advantage interval 为
`[-0.09375, 0.21875]`。32 局终局为 22 civilian、9 military、1 political，
零 draw/science。

## 性能与资源

| 项目 | 结果 | 门 |
|---|---:|---:|
| candidate decision P95 | 296.279 ms | <=500 ms |
| parent decision P95 | 283.244 ms | <=500 ms |
| peak RSS | 656,740 KiB | <4 GiB |

Runner 完成全部 32 局，未报告 illegal action、NaN、crash 或 OOM；性能与资源门
通过，失败原因只有 seat 1 强度。

## 独立复核

独立只读脚本重新计算了 run/armed/evaluation/terminal 四个语义 hash，枚举确认
`53632..53647` 每个 root 恰好有 candidate seat 0/1 两局，并从 32 个 game
payload 重算 overall 与分座 W-D-L/mean score。它还从全部 decision samples
独立重算 P95、检查 RSS、候选/parent/runner identity、45 分钟上限和 artifact
树中不存在 confirmation/replication。复核终态为 `VERIFIED-NO-GO`，与 terminal
report 完全一致。

Rapid v15 到此关闭。虽然全动作偏好目标改善了 teacher 指标，但不足以形成可复现
的双座强度；不得继续使用相同 bundle 读取后续 roots。

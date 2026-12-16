# BGA all-time Elo top100 元数据重扫（2026-07-24 → 2026-09-10）

日期：2026-09-10

状态：**SNAPSHOT COMPLETE / CAPTURE CLOSED AT 403 OF 596 / LIVE CORPUS V2 FROZEN**

本报告记录第二份 BGA 高水平玩家元数据快照的重新扫描。扫描口径与
`training-games/bga/alltime-elo-top100-1y` 冻结快照一致，窗口改为
`2026-07-24T00:00:00Z .. 2026-09-10T14:09:21Z`，并按用户要求**重新计算** top100 名单。
本轮包含元数据扫描、抓取、来源快照合同扩展与 live 语料 v2 冻结，没有改动任何既有冻结物。


## 结论

新快照落在 `training-games/bga/alltime-elo-top100-20260724-20260910/`，产出 596 个
`capture-targets-elo-gt-1800` 目标桌，`table_info_errors` 为 0。596 个目标与冻结目标清单
零重叠、且没有一个已在本地抓取，已全部追加进
`training-games/bga/scheduled-replay-queue.txt`。抓取已收尾：596 个目标中抓到 403 局，语料从 4,311 增至 4,715；未抓到的
是 69 个不可抓的认输局与 122 个超出 BGA replay 保留期的对局。

榜单确实发生大幅变动：新旧 top100 仅 63 人重合，37 人新进榜、37 人掉出。沿用旧名单会漏掉
三分之一的来源玩家。

## 榜单重算

| | 冻结快照（2026-07-24） | 本轮（2026-09-10） |
| --- | --- | --- |
| 名次来源 | `gamepanel/gamepanel/getRanking.html`（`mode=elo`） | 同 |
| Elo 区间 | 2195.78 – 1825.41 | 2196.12 – 1827.28 |
| 榜首 | frankenStain 2195.78 / 539 局 | frankenStain 2196.12 / 540 局 |
| 与旧榜重合 | — | 63 / 100 |

榜内位移同样显著：jjthejetplane246 `#63 → #12`，mikestephens914bear `#91 → #37`；
StephCurryMasca `#36 → #83`，billcat `#61 → #93`。

## 扫描口径

1. `getRanking.html`（`game=1266&mode=elo`，每页 10 条）取 all-time Elo 前 100 名 →
   `players.csv`。
2. 每名玩家分页 `message/board?type=playerresult`，按 `subject_id=1266` 与窗口过滤 →
   候选桌。
3. 逐桌 `table/table/tableinfos.html`，过滤器与冻结快照逐字段相同：
   `game_id=1266`、option `105`(Pantheon)`=1`、option `110`(Agora)`=1`、
   `table_status=archive`、未取消、未中立化。
4. 双方赛前 Elo 严格 `> 1800` → `capture-targets-elo-gt-1800.txt`。

列推导（写入 `summary.json.derivations`，不再依赖口口相传）：

| 列 | 推导 |
| --- | --- |
| `player_N_elo_before` | `result.player[].rank_after_game - result.player[].point_win` |
| `finished_at` | 玩家结果历史的 unix `timestamp`（多玩家发现同一桌时取最小值） |
| `game_end_status` | `result.endgame_reason`（`normal_concede_end` → `concession`） |
| `victory_type` | `result.concede`；若本地已有 capture 则用其终局类型细化 |
| `ranked` | `result.player[].arena_points_win` 是否存在 |

## 对冻结快照的实证校验

推导逻辑在正式扫描前先对 `alltime-elo-top100-1y` 做了两项现场校验：

- **列推导**：抽样 44 桌（覆盖 `normal_end` 与 `concession`），
  `player_1_id`、`player_2_id`、双方 `elo_before`、`game_end_status`、`ranked`
  与冻结 `games.csv` **逐位一致，0 处不符**。
- **历史窗口**：对玩家 `87798033` 重扫 `2026-07-01 .. 2026-07-24`，8 页翻页得 208 个候选、
  207 桌合格，与该玩家冻结 `capture-progress` 在同窗口的 207 行**完全一致**
  （缺失 0、多余 0、`finished_at` 偏差 0）。

## 相对冻结快照修正的两处口径

1. **`unranked` 桌的 Elo**：BGA 对 `unranked=1` 的桌把 `point_win`/`rank_after_game`
   报成 `null`，`Number(null) === 0` 会把 `elo_before` 静默算成 `0`。冻结 `games.csv`
   中确有 173 行 Elo 低于 100（最小 `0.0`）即此成因。这些行因 `0 <= 1800` 未进入目标，
   冻结语料未被污染，但元数据是错的。新工具用严格数值解析将其记为
   `missing_elo` 排除（本轮 20 桌）。
2. **`finished_at` 时区**：`result.time_end` 是按账号时区渲染的本地时间，夏令时可复原、
   冬令时会偏 1 小时（抽样 40 桌中 3 桌用 `+02:00` 无法对上）。新工具改用与时区无关的
   历史 unix 时间戳。

## 本轮产物

| 字段 | 值 |
| --- | --- |
| 窗口 | `2026-07-24T00:00:00Z .. 2026-09-10T14:09:21Z` |
| 玩家历史行 | 13,470 |
| 去重候选桌 | 12,938 |
| `tableinfos` 成功 / 失败 | 12,938 / 0 |
| 合格桌 | 2,786（`normal_end` 2,537、`concession` 249） |
| **目标桌（双方 Elo > 1800）** | **596** |
| 目标终局 | `normal_end` 527、`concession` 69 |
| 目标 Elo 区间 | 1800.03 – 2194.56，涉及 80 名玩家 |
| 目标月度分布 | 2026-07：91；2026-08：337；2026-09：168 |
| 无合格桌的榜上玩家 | 51 / 100 |

不合格原因分布：`ruleset_pantheon` 9,042、`ruleset_agora` 886、`cancelled` 192、
`missing_elo` 20、`table_status_finished` 11、`endgame_abandon_by_tournamenttimeout` 1。
Pantheon 占绝对多数，因为当前 arena 赛季关闭了 Pantheon，重度 arena 玩家（如 siGlle 674 局、
modjo13 632 局）在窗口内几乎没有 Pantheon+Agora 对局。

## 抓取队列

原队列 4 桌已备份到
`.scratch/scheduled-replay-queue-before-elo-scan-20260724-20260910-<timestamp>.txt`；
新队列为「原 4 桌 + 596 新目标（按 `finished_at` 倒序）」共 600 条，权限 `0600`，
通过 `run_bga_capture_cycle.cjs` 的队列合同校验（全数字、无重复）。保留原队首是为了不破坏
manifest 前缀提交与 `--reconcile-only` 的对齐假设。

抓取由 systemd user timer `bga-replay-capture.timer` 每 8 小时触发一次
（`run_bga_capture_cycle.cjs`，3 账号轮转）。扩容前该流水线已长期空转：最近数轮收尾均为
`consumed=0 remaining=4`，因为队列只剩 4 张持续返回 `Replay returned HTTP 500` 的老桌。

首轮抓取于 2026-09-10 23:04:00 手动启动，23:30:41 结束：

| 账号 | 结果 |
| --- | --- |
| account1 | 3 次尝试全部消耗在队首死桌的轮转上，0 抓取 |
| account2 | `consumed=98`，抓成 80，跳过 18，撞当日 replay 限额 |
| account3 | `consumed=2`（抓成 1、跳过 1），随后 3 次 HTTP 500 耗尽尝试 |

语料从 4,311 增至 **4,392（+81）**。

19 个跳过全部报 `Terminal game state is missing`，交叉核对后**全部是认输局**：认输局的
replay 日志没有终局状态，抓不下来，但**仍会打开 replay 页面消耗当日配额**；即使抓下来也会被
`bga_canonical.py` 以 `ineligible_terminal` 隔离。account2 当轮 18% 的配额因此浪费。

据此在服务空闲窗口清理队列（备份于
`.scratch/scheduled-replay-queue-before-purge-<timestamp>.txt`）：移除 4 张死桌与
50 个剩余认输局，队列 500 → **446 条纯 `normal_end` 目标**，通过队列合同校验，
且不会误触发 `--reconcile-only` 的残留前缀提交。

后续由定时器自动消费，446 桌预计仍需多天。手动触发：

```bash
systemctl --user start --no-block bga-replay-capture.service
```

### BGA replay 约五周过期，决定了这份快照的上限

2026-09-13 的抓取给出了一个清晰的分界：同一轮里 2026-08-08 的桌连抓 8 局成功，
2026-08-06 的桌全部在 `page.waitForFunction` 上静默超时 60 秒；随后的单桌对照实验
（同账号、同时刻：08-06 失败、09-05 一次成功）排除了账号限流与网络因素。当日
09-13 距 08-07 恰好 37 天，因此 **BGA 的 replay 大约只保留五周**，过期后无法再抓。

据此把队列中 2026-08-06 及更早的 121 张桌移出队列，逐条记入
`training-games/bga/unknown-error-tables.json`（`reason: replay_retention_expired`，
附对局结束时间与判据），它们不是被静默丢弃，而是带着原因留在账本里。

最终账目（596 个目标）：

| | 数量 | 说明 |
| --- | ---: | --- |
| 已抓到 | 403 | 对局日期 2026-08-07 .. 2026-09-10 |
| 认输局 | 69 | replay 无终局状态，本就不可抓，亦会被 canonical 以 `ineligible_terminal` 隔离 |
| 已过期 | 122 | 超出 replay 保留期 |
| 队列剩余 | 2 | 一张单桌损坏、一张持续 HTTP 500 |

按真正可用的 527 个 `normal_end` 目标计，抓到率 76%。

**给后续扫描的约束**：窗口应收到四周以内，且扫描完成后立即开抓。本轮 7 周窗口中最早的
两周在开抓时即已过期或在多日抓取过程中过期，122 局的损失完全可以避免；以每日约 196 局的
吞吐与 37 天的窗口计算，可持续采集量远超单次扫描规模，真正的约束是保留期而非账号配额。

### unknown error 不再堵死队首

2026-09-12 07:05 那轮抓成 51 桌后，在桌 `894616582` 上 `page.waitForFunction` 60 秒超时。
cycle 原本对 unknown error 完全 fail closed：抛错退出，且不像 HTTP 5xx 那样把桌轮转到队尾，
于是该桌留在队首，account2/account3 当轮未执行，其后每一轮都会重复撞死在同一张桌上。
单桌重试确认该 replay 无法初始化（两次运行共 4 次尝试全部超时），已手动移出队列。

据此调整 `run_bga_capture_cycle.cjs`：unknown error 与 server error 同样轮转到队尾并继续，
但按桌累计失败次数（`BGA_UNKNOWN_ERROR_LIMIT`，默认 3）；达到上限即从队列移除，并连同错误
文本与时间戳记入 `training-games/bga/unknown-error-tables.json`，因此坏桌不会被静默丢弃。
`BGA_STRICT_RECAPTURE=1` 的审计模式维持原有 fail closed 语义不变。

该计数器随即暴露出一个必须修正的缺陷：本机网络抖动时，`net::ERR_CONNECTION_CLOSED` 也会被
计入桌的失败次数，三张 2026-08-20 的**好桌**因此被记为 `attempts=1`，再抖两次就会被当作坏桌
永久丢弃。两类失败的特征串可以干净区分——过期是 `page.waitForFunction: Timeout`，网络是
`net::ERR_*` / `socket hang up` / `ECONNRESET`。现在网络类错误仍然轮转（不挡住队首），但只
累加 `network_failures`，不触碰 `attempts`、不触发丢弃；那三张桌的计数已重置并标注重分类理由。

分类的正确性由同批次对照验证：2026-08-20 的三张桌在同一轮、同一网络下两张抓成、一张失败，
因此该失败是单桌损坏，既非过期也非网络——账本对它记 `attempts=2` 是准确的。

## 来源快照合同扩展

原先 `tools/ai/bga_canonical.py` 的 `SNAPSHOT_SHA256` 只钉死 `alltime-elo-top100-1y`
的三个文件，逐局校验对不在该目标集合内的桌抛 `outside_frozen_target`，新抓对局因此无法进入
canonical 转换。本轮把单快照合同扩展为**已登记快照的注册表**：

- `SOURCE_SNAPSHOTS` 按 `id` + `window` + 三文件 `sha256` 登记每一份快照；
  `SNAPSHOT_SHA256` 保留为第一份（主快照）的别名，取值不变。
- 加载时按**内容哈希**匹配注册表，未登记的目录一律 `source_snapshot_hash_mismatch`
  fail closed——目录名、路径和顺序都不构成信任来源。
- 额外快照需要显式 `--corpus --extra-snapshot <dir>` opt-in（可重复）。缺省行为与改动前
  逐字节一致，既有冻结语料保持可复现。
- 合并语义：`targets` 取并集；`metadata` 按 `table_id` 合并，主快照优先；同一桌若在两份
  快照中的合同字段（双方 id、双方 `elo_before`、`game_end_status`）不一致则
  `source_snapshot_row_conflict`；同一份快照重复传入则 `duplicate_source_snapshot`。
- manifest 的 `source_audit.snapshot` 增加 `sources` 列出每份快照的 id、窗口、哈希与行数；
  `sha256` 字段维持原有扁平形状，`audit_migrated_replays.py` 等既有消费者不受影响。

**`SOURCE_CONTRACT_ID` 未改动**，这是硬约束：它参与 HMAC 消息体
（`f"{SOURCE_CONTRACT_ID}:{kind}:{value}"`），一旦变更所有 `game_id`/`group_id` 与 split
分配都会变，既有冻结语料与下游冻结物全部失效。

### 证据

| 检查 | 结果 |
| --- | --- |
| 仅主快照加载 | `metadata_rows=22548`、`targets=4318`、`hashes == SNAPSHOT_SHA256`，与改动前一致 |
| 主 + 新快照 | `metadata_rows=25334`、`targets=4914`、去重后 25,331 张桌（3 张边界重叠） |
| 两份快照的 3 张重叠桌 | 合同字段**逐位一致**——相隔 46 天的两次独立扫描互为交叉验证 |
| 未登记快照目录 | `source_snapshot_hash_mismatch` |
| 同一快照传两次 | `duplicate_source_snapshot` |
| 重叠桌合同字段冲突 | `source_snapshot_row_conflict` |
| 5 局真实新抓对局过 `_eligibility_gate` | 仅主快照：全部 `outside_frozen_target`；主+新：全部 PASS |
| 既有 22,548 张快照桌的回归 | 合同字段改写 0 处、`targets` 归属变化 0 处，`targets` 只增不减（+596）。`_eligibility_gate` 仅读 `metadata[table_id]` 与 `targets`，故既有语料判定不可能改变 |
| `--extra-snapshot` 未配 `--corpus` | CLI 拒绝 |
| `tools/ai/tests/test_bga_canonical.py` | 23 tests / 23 pass（新增 5 例） |

## live 语料 v2 冻结

抓取收尾后于 2026-09-14 完成冻结，产物在 `artifacts/bga-canonical/live-corpus-v2/`：

```bash
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python:. python3.11 \
  -m tools.ai.bga_canonical --corpus \
  --source-list training-games/bga/corpus-live-source-v2.txt \
  --extra-snapshot training-games/bga/alltime-elo-top100-20260724-20260910 \
  --output artifacts/bga-canonical/live-corpus-v2
```

| | live-corpus-v1 | live-corpus-v2 |
| --- | ---: | ---: |
| 来源清单 | 2,607 | 3,010 |
| 通过完整性 | 2,607 | 3,010 |
| 来源合格 | 2,411 | 2,814 |
| canonical 采纳 | 2,106 | **2,775** |
| 隔离 | 501 | **235** |
| `bc_train` / `bc_holdout` | 1,896 / 210 | 2,498 / 277 |
| 训练样本 | 250,756 | **332,814** |

`dataset_sha256` 为
`27fdadd479b3f699654e85f92f4703cd0a2b5ca10485030511c4781598dd8b8b`。
隔离以 `ineligible_terminal`（196，认输与行政终局）为主；**`outside_frozen_target` 为 0**，
即 403 局新对局无一因不在冻结目标集被拒——来源快照合同扩展在真实冻结中端到端成立。
`source_audit.snapshot.sources` 同时记录了两份快照（合并 `metadata_rows=25334`、
`target_tables=4914`），`source_contract_id` 仍为 `bga-demonstration-source-v1`。

采纳数较 v1 增加 669 而来源仅增加 403，因为隔离率从 19% 降到 7.8%：v1 中大量
`no_compatible_world_at_decision_*` 已被此后的转换器修复消除。

### 两处需要记录的执行前提

1. **语料分两类，来源清单不能用全量 glob。** 首次尝试让工具按默认行为 glob 全部 4,714 局
   capture，其中 1,704 局属于原始来源不可恢复的迁移快照，必然整片隔离并连累 golden 源，
   以 `golden_source_not_admitted` 中止。正确口径是沿用 `corpus-live-source-v1.txt` 那条
   live 线：只收 `.scratch` 中 raw provenance 完整的桌，v2 为 3,010 条，且完整包含 v1 的
   2,607 条。
2. **引擎需按本仓库 HEAD 重建，且本机无法联网取源码。** `codeload.github.com` 不可达，
   CMake FetchContent 直接 SSL 失败。核对本仓库与既有构建的 7 个依赖 pin 完全一致后，用
   `FETCHCONTENT_FULLY_DISCONNECTED=ON` 配合 `FETCHCONTENT_SOURCE_DIR_*` 复用本机缓存源码
   完成构建。构建产物对应 Python 3.11，`num_distinct_actions` 为 4512，与
   `tools/ai/ppo/contract.py` 和 `neural_search/run_manifest.py` 钉死的值一致
   （`cpp/generated/schema_manifest.json` 的 `action_count=4506` 是另一口径，
   见 `rule_diff.py` 的 `num_distinct_actions() - 4506`）。

## 定时调度：每四周扫描一次并自动入队

本轮证实 replay 约五周过期，手工扫描很容易错过窗口，因此把「重算 top100 → 扫描 → 入队」
固化为定时任务：`tools/ai/run_bga_elo_scan_cycle.cjs` 由 `bga-elo-scan.timer` 每日 03:30
评估一次（`Persistent=true`）。

- **按状态判定是否到期**：读取最近一份完成快照 `summary.json` 的 `to`，距当天 UTC 零点满
  28 天（`BGA_ELO_SCAN_INTERVAL_DAYS`）才扫描。重启、关机、漏跑都不会打乱节奏；
  `OnUnitActiveSec=4w` 这类相对计时在重启后会被重置，不可用。
- **窗口首尾相接**：`from` 取上一份快照的 `to`，`to` 对齐当天 UTC 零点，同日重试可续扫。
  现有快照止于 2026-09-10T14:09:21Z，首次自动扫描的窗口截至 2026-10-09T00:00Z。
  定时器按本地时间（+08）03:30 触发，此时仍处于前一个 UTC 日，因此实际执行在本地
  2026-10-10 03:30 前后；10 月 9 日当天的评估会正常输出 `due: false`。
- **入队前过滤**（`selectQueueTargets`）：跳过非 `normal_end`（认输局不可抓）、超过 35 天
  保留期（`BGA_REPLAY_RETENTION_DAYS`）、已抓到、已在队列或 inbox 中的桌；其余按对局结束
  时间从旧到新入队，先抓最快过期的。
- **队列只有一个写入者**：扫描任务只写 `training-games/bga/queue-inbox/<slug>.txt`（原子
  rename），capture cycle 在每轮开始时把 inbox 合并到队尾并删除已合并的文件。capture cycle
  在账号之间会重写队列文件，两边直接写会互相覆盖。
- **可恢复**：扫描前写 `scan-plan.json`，中断后下次运行按同一窗口续扫（扫描工具的缓存按
  窗口命中）；扫描完成但入队前崩溃的快照，下次运行补入队。只有带 `scan-plan.json` 的快照
  会被自动入队，手工快照不受影响。
- **每份快照留 `enqueue-report.json`**：含各类计数，以及可直接加入
  `bga_canonical.py` `SOURCE_SNAPSHOTS` 的注册条目（id、窗口、三文件 sha256）。
- **扫描默认用 account3**（`BGA_ELO_SCAN_ACCOUNT`）：扫描只调 API、不打开 replay，account3
  的 replay 配额几乎为零但 API 可用。

真实数据冒烟：在隔离目录伪造一份「昨日结束」的快照、间隔设为 1 天，用真实扫描工具和
account3 扫一天窗口。首跑在 250/287 张桌时被外层 580 秒超时 SIGTERM，cycle 正确转发信号并
保留 plan；慢在网络（16 次 tableinfos 60 秒超时、8 次 TLS/socket 断连、1 次 BGA「请求过快」
提示），历史扫描本身只有 100 页。同参数重跑 12 秒完成：复用中断窗口，276/287 张桌命中缓存，
6 个目标中跳过 1 个认输局、入队 5 张，inbox 与报告正确生成。改动后的 capture cycle 在真实
空队列上运行，inbox 不存在时合并为空操作，干净退出。

**仍需人工的一步**：新快照要进 canonical 语料，需把 `enqueue-report.json` 的
`source_snapshot_entry` 加入 `SOURCE_SNAPSHOTS` 后再冻结。冻结是刻意保留的人工步骤。

**维护窗口**：凡是要求停止 `bga-replay-capture.timer` 的维护流程，也应同时停止
`bga-elo-scan.timer`。

单元文件入库于 `tools/ai/systemd/`（同时收录了此前只存在于本机的 capture 单元）：

```bash
cp tools/ai/systemd/bga-elo-scan.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now bga-elo-scan.timer
```

## 工具与测试

扫描工具已入库为 `tools/ai/scan_bga_elo_snapshot.cjs`（`npm run scan:bga-elo`），
纯函数部分由 `tools/ai/scan_bga_elo_snapshot.test.cjs` 覆盖并纳入
`npm run test:capture-cycle`（29 tests / 29 pass）。工具支持断点续扫
（`.scratch/bga-elo-scan-<slug>/`）、限速与并发参数、`SIGINT` 优雅停止，
并且只把错误消息首行写入日志与 `metadata-errors.csv`——Playwright 的错误消息会带上
含 Cookie 的 call log，不能整条落盘。

第一份快照的扫描脚本当年没有入库，只留下产物，本次不得不从产物反推口径；工具入库即为消除
该复现缺口。

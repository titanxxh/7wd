# S3 架构与输入升级规格 · 实体关系图主干与实体指针组合动作头（v2）

**状态：Phase 0a/0b–0d、Phase 1、Phase 1.5（`v2.2`）与 Phase 2a（`B0` vs `V2-96` 60 分钟等墙钟 PPO 对照，互打 `79.08%`、`OneStep +22.62 pp`、全对手显著领先）均已封存并复核通过；2026-12-24 用户已批准豁免独立 200 批压测、直接启动 Phase 2b（`V2-96` 底座上的价值头与短期悬崖预警单变量升级，70 分钟/臂并闭环 ≥ 200 批工程门禁）。**
每个阶段或子阶段（2b-0 4 批混合池小试准入与梯度平衡核验 → 2b-1 70 分钟/臂等墙钟训练与全量评测）完成后均须停止、封存证据清单，并向「训练监督」（`orca_session_id:b3f3320b-0cb2-44bb-845c-9dc87544d862`）发送 `question` 汇报评估结果；未经复核批准，不得进入 Phase 3，不得修改默认生产模型或配额，不得读取 `bc_train` / `Validation` / `Test`，不得自动 `git commit`。

---

## 0. 背景、根因与不可突破的工程红线

### 0.1 为什么必须升级输入与动作输出头

截至 2026-12-21，两轮对照诊断已经给出清晰证据：

1. **价值余量诊断（`artifacts/restart-s3/value-headroom-v2/`）**：
   - 隐藏信息导致的残余方差仅 **4.67% `[3.27%, 6.22%]`**（远低于 10% 线），未来随机与策略分支占 **63.5%**；首要瓶颈不是先造昂贵的隐状态信念推断器，而是把 **100% 合法可见的盘面拓扑、经济报价、四赛道算术与动作后果**表达清楚。
   - 现行 `1,236` 维 ResMLP 在自博弈留出题上去噪 $R^2 = 0.573$（时代 I 仅 `0.261`），在 BGA 人类留出 `bc_holdout` 上 $R^2 = 0.011$、Top-1 仅 `35.2%`、NLL `2.92`。
2. **OneStep 配额对照（`artifacts/restart-s3/onestep-quota-a6e15ca-formal/controlled/`）**：
   - 在旧 `1,236` 维 ResMLP + `4,512` 平面头起点上把 OneStep 从 10 局升至 50 局，主检反而显著恶化（`-1.57 pp [-2.91, -0.24]`），政治失利率完全持平（`19.79% vs 19.82%`），面对 `Strategist v9` 仍超 **61%** 被政治终结且主动政治胜率为 **`0.00%`**，科学失利率在三个独立评测域全部显著上升。
3. **现行两套网络的代码级硬伤**：
   - **S3 `Perspective + ActorCritic`**（[perspective.py](../../../tools/ai/ladder/perspective.py)、[model.py](../../../tools/ai/ladder/model.py)）：金字塔坐标被压成 `asinh(pos/20)/10` 丢失压牌有向图；183 行卡牌缺费用/产出/连锁/科学符号/法令语义，全靠 `Linear(1236, 512)` 硬背；48 种 `NodeKind` 与 32 层 `pending` 栈当连续浮点喂入；`Linear(512, 4512)` 吃掉全网 **45.5% 参数（231 万）**，2,912 个建奇迹/准备阴谋动作零参数共享。
   - **静态 ID 候选头**（`Embedding(4506, 32)` + 点积）：仍按扁平动作 ID 死记硬背、不感知动态局面上下文，且线性点积难以表达“释放高危牌但本动作带额外回合”这类非线性门控逻辑。

### 0.2 绝对不可突破的合同与边界铁律

1. **底层引擎与契约零破坏**：
   - 支持规则始终为 **基础 + 万神殿 + 议会全扩**。
   - 保持 `schema_version = 1`、`kGameActionRegistryVersion = 1`（`4,506` 生成动作 + `6` 内部支付 = `4,512`）、`kStateFormatVersion = 11`、`kObservationTensorSize = 1,236`、`kInformationStateTensorSize = 18,134` 完全不变。
   - **禁止手改 `cpp/generated/`**；禁止改动现有 `ObservationTensor` / `InformationStateTensor` 语义。
2. **源码基线与隔离目录**：
   - 绑定当前干净提交的只读快照（优先锁定 `develop` 最新包含 `2f81b8e`、`1e68559`、`32913b0`、`a6e15ca`、`8103e64`、`0686aec`、`8cb5e74` 的完整规则修复与 `Strategist` 基线；准入阶段显式记录提交哈希、二进制 `pyspiel.so` 指纹与各对手策略哈希）。
   - 所有新增实验代码、数据与产物写入忽略目录 `artifacts/restart-s3/arch-v2/`（或经评审后落入隔离模块），**绝不覆盖、修改或污染**既有 `704 / 1289 / 1417 / value-headroom-v2 / onestep-quota-a6e15ca-formal`，也绝不触碰宿主机工作区中无关的未提交文件（如 `tools/ai/run_bga_*.cjs`）。
3. **信息边界铁律（由接口构造强制保证）**：
   - 新的结构化视角编码器 `EncodeStructuredView` **严禁接收裁判态 `DuelState` / `DuelStateData`**，只允许仿照 [cpp/ai/ladder_viewer.cc](../../../cpp/ai/ladder_viewer.cc) 的 `Visible(prefix)` 路线，**仅从 `(information_state_tensor[18134], legal_action_ids)` 纯函数重建行动方可见视图**。
   - 任何暗牌、未翻开的金字塔牌、对手暗扣阴谋、未知神殿槽位绝不得以任何方式（包括顺序、位置偏移、标志位或动作后果特征）泄露隐藏身份。
4. **数据分区隔离铁律**：
   - **严禁读取 `BGA bc_train`、`Validation`、`Test`**（本规格默认不开放 `bc_train`；若后续需增加 BGA 对比轨，须单独请用户书面授权）。
   - 已封存的 `value-headroom-v2` Module A `bc_holdout` 面板（277 局 / 91 组 / 34,024 行）仅可在 Phase 0 模型全部锁定后作一次只读跨分布参考，绝不参与训练、特征归一化、早停或选超参。
5. **全新互斥种子域**：
   - 预留专属区间 **`[2026429000000, 2026429999999)`**（左闭右开），启动前程序必须与 53 个协议区间、全部历史区间、`value-headroom-v2`、`onestep-quota-*` 以及其他训练线已登记区间做全量两两无交集校验，冲突即停。

---

## 1. 输入表征设计 · C++ 视角确定性编码器 `EncodeStructuredView`

在 `cpp/ai/`（挂载到 `_duel_ladder`）实现高性能 C++ 批量/单步编码器，直接复用 [cpp/game/duel_rules.h](../../../cpp/game/duel_rules.h) 的 `PaymentTable`、`PantheonActivationCost`、`ScoreCategories`、`ChamberController`、`ControlsDecree`、`DistinctScientificSymbols` 等精确规则计算器。

### 1.1 四块输出张量总览

对单条决策样本 `(info[18134], legal_ids[K])`（行动方 `me = int(info[2]) - 1`，对手 `rival = 1 - me`），编码器输出以下全部按**行动方相对视角**归一化的张量：

| 张量名 | Shape & Dtype | 作用 |
|---|---|---|
| `global_cont` | `float32[156]` | 节奏/奇偶性、双边经济、四赛道悬崖仪表盘、30 维可见历史摘要 |
| `global_cat` | `int16[8]` | 离散枚举索引：`current.kind`, `pending[0..3].kind`, `age`, `pending_opp_btype`, `phase_flags` |
| `entity_feats` | `float32[64, 48]` | 固定 64 个活跃实体槽位（Tensor Core 对齐），零变长主干 padding |
| `entity_valid` | `bool[64]` | 活跃槽位掩码（空槽位严格屏蔽注意力） |
| `edge_type` | `int8[64, 64]` | 实体间显式有向关系图边类型（`0..11`，注入每层 Attention Bias） |
| `action_pack` | 见第 3 节（`K_pad ∈ {16, 32, 64, 128}`） | 合法动作分解 `(legal_ids, kind, arg1_ref, arg2_ref, param_code, fallback_ctx, action_feats[24])` |

---

### 1.2 全局特征 `global_cont[156]` 与 `global_cat[8]`

1. **离散状态索引 `global_cat[8]`**（在 PyTorch 中各自过独立 `nn.Embedding`，杜绝除以 48/187 喂连续浮点）：
   - `0`: `current.kind`（`0..48`，共 49 类含 `kChoosePaymentPlan`，Embedding 大小 `49`）
   - `1..4`: `pending[0..3].kind`（`0` 留空，非空填 `kind + 1 ∈ 1..49`，Embedding 大小 `50`）
   - `5`: `age`（`0..3`）
   - `6`: `pending_opponent_building_type`（`0..9`）
   - `7`: `pending_turn_mode`（`0=无, 1=己方普通, 2=己方额外回合, 3=对手普通, 4=对手额外回合`）
2. **全局连续特征 `global_cont[156]`（全视角归一化：己方在前/正号，对手在后/负号）**：
   - **节奏与奇偶（12 维）**：`is_game_start_player`, `is_age_start_player`, `draft_cards_remaining / 25`, `draft_cards_remaining_odd (0/1)`, `face_down_remaining / 25`, `pending_stack_depth / 8`, `may_trigger_prepared_conspiracy`, `extra_turn_pending`, `own_tempo_tools`（未建额外回合奇迹 + 可买明神 + 已准备阴谋数）, `rival_tempo_tools`, `built_wonders_total / 7`, `wonders_left_before_cap = max(0, 7 - built_wonders_total) / 7`。
   - **双边经济与城市结构（52 维，己方 26 + 对手 26）**：
     - `log1p(coins)/4`, `log1p(astarte_coins)/3`, `total_money = log1p(coins+astarte)/4`, 5 种固定资源产量（`/4`）, `flex_raw/3`, `flex_goods/3`, `trade_surcharge/10`, `discard_coin_yield/10`, 8 种建筑色计数（棕/灰/蓝/绿/黄/红/紫/参议员，各 `/8`）, `blue_effective_for_senator/10`（含 12 号法令 `+2`）, `unbuilt_wonders/4`, `affordable_draft_count/10`, `free_chain_draft_count/6`, `affordable_gods_count/6`, `offering_tokens_count/3`。
   - **四条终局赛道悬崖仪表盘（62 维）**：
     - **政治（14 维）**：`own_halls/6`, `rival_halls/6`, `tied_halls/6`, `own_min_cubes_to_6_halls/12`（控制全部 6 厅还需最少净增方块数，按当前每厅差值 $\sum_{c=1}^6 \max(0, 1 - (\text{own}_c - \text{rival}_c))$ 计算）, `rival_min_cubes_to_6_halls/12`, `own_reserve/12`, `rival_reserve/12`, `own_halls>=4`, `own_halls>=5`, `rival_halls>=4`, `rival_halls>=5`, `own_prepared_conspiracies/4`, `rival_in_hand_conspiracies/4`, `rival_prepared_conspiracies/4`（加己方/对手溢出槽位计数，确保不丢信息）。
     - **科学（24 维）**：己方 7 种科学符号各自计数（含蛇标记，`/2`）、对手 7 种科学符号各自计数（`/2`）、`own_distinct_symbols/6`, `rival_distinct_symbols/6`, `own_pairs/4`, `rival_pairs/4`, `own_symbols>=4`, `own_symbols>=5`, `rival_symbols>=4`, `rival_symbols>=5`, `draft_up_own_new_symbols/4`, `draft_up_rival_new_symbols/4`。
     - **军事（12 维）**：`signed_conflict / 9`, `own_steps_to_mil_win / 9`（`rival_steps` 由 `1 + signed_conflict / 9` 线性确定，不重复占维）, 4 枚按行动方视角镜像排序的军事标记存活位（己方2档、己方5档、对方2档、对方5档）及已触发位（8 维）, `minerva_present`, `signed_minerva_pos / 9`。
     - **民事计分（12 维）**：`own_score/80`, `rival_score/80`, `(own_score - rival_score)/40`, `own_blue_vp/40`, `rival_blue_vp/40`, `(own_blue_vp - rival_blue_vp)/20`, `own_progress_count/6`, `rival_progress_count/6`, `own_senate_vp/15`, `rival_senate_vp/15`, `own_conspiracy_overflow`, `rival_conspiracy_overflow`。
   - **轻量可见历史摘要（30 维，从 `info[1236:]` 扫描，严格只读行动方事件带）**：
     - 完整复刻 [tools/ai/ladder/value_headroom/viewer.py:203-245](../../../tools/ai/ladder/value_headroom/viewer.py#L203-L245) 已验证零泄露的 **20 维私有记忆摘要**：看过放回的 4 类发展标记计数、看过放回的盒子绿牌/参议员计数、对手在万神殿放过的 5 类神话家族计数及 6 神位家族归属、对手阴谋余牌放顶/放底次数及最近一次方向。
     - 补充 **10 维近期节奏摘要**（最近 8 条可见事件中：对手拿建筑/弃牌/建奇迹/招参议员/放移影响力/准备阴谋/触发阴谋/激活神牌/拿绿牌/拿红牌计数，均除以 4）。

---

### 1.3 固定 64 活跃实体槽位 `entity_feats[64, 48]`

> **关键规则校核**：启用 Agora 后，由 [seven_wonders_duel.h:247-275](../../../cpp/game/seven_wonders_duel.h#L247-L275) `DecodeDraftPosition` 可知，Age 1 为 **25 槽**（3+4+5+6+7）、Age 2 为 **25 槽**（7+6+5+4+3）、Age 3 为 **23 槽**（2+3+4+5+4+3+2），因此金字塔区必须分配 **25 槽**（`0..24`），而非基础版的 20 槽！

| 槽位区间 | 数量 | 实体类型 | 排序与匿名性约定 |
|---|---:|---|---|
| `0..24` | 25 | 当前时代金字塔槽位 | 与 `seven_wonders_duel.cc` 的 `DecodeDraftPosition` / `ZeusDraftCandidates` 规范槽序严格 1:1 对齐；Age 3 末两槽 `23..24` 置 `valid=False`；**暗牌槽位仅填 `exists=1, face_up=0, takeable, depth, blockers/blocked_by`，静态牌面与报价全填 0** |
| `25..30` | 6 | 参议院 6 个议事厅 | 固定按厅号 `1..6` 映射至 `25..30` |
| `31..36` | 6 | 万神殿 6 个神殿槽位 | 固定按位置 `1..6` 映射至 `31..36`；**仅在 `kChooseAndPlaceDivinity` 摆放提示时激活可选空位（`valid=True`），在空间列填位置索引与双方公开空间印刷费用（`me == start ? 9-pos : pos+2` 与对手值），报价列、身份语义列与神牌边全为 0**；未知暗神同样报价列全 0，仅在空间列填双方公开印刷费用与已知历史家族 |
| `37..44` | 8 | 奇迹槽位 | Age 0 选奇迹阶段（含第二轮已选 5/6/8 座情形）：当前可选奇迹按 ID 升序从 `37..40` 左对齐（`is_neutral=1, is_takeable=1`），已归属奇迹先按顺序放 `41..44`，超过 4 座的部分依次填入 `37..40` 空出的尾槽（`is_mine/is_rival` 标归属，`is_takeable=0`），全程零丢失；正常对局：`37..40` 放己方前 4 奇迹、`41..44` 放对手前 4 奇迹，若因拉神使单方超过 4 座，溢出奇迹按 ID 升序放入另一侧空余槽位，始终以 `is_mine/is_rival` 标明归属（双方合计始终 ≤ 8） |
| `45..49` | 5 | 场上 5 枚可用发展标记 | 按材质 ID 升序排列；已拿走则 `valid=False` |
| `50..57` | 8 | 己方未触发阴谋 | 仅放己方手牌/已准备阴谋，按材质 ID 升序排列（已准备标志在特征列中）；超出 8 张时溢出计数记入 `global_cont` |
| `58..61` | 4 | 对手未触发阴谋（匿名） | **严格匿名**：先排全部 `prepared=1`，再排 `prepared=0`，所有行身份特征全为 0，绝不体现获得顺序或隐藏 ID |
| `62..63` | 2 | `ME_GLOBAL` / `RIVAL_GLOBAL` | 始终 `valid=True`，作为双边实体聚合枢纽 |

**统一 48 维实体特征布局 `F_e = 48` + 共享可见材质 ID 嵌入**（未适用列置 0，所有实体经共享投影进 $\mathbb{R}^{192}$，同时加上可学 `SlotTypeEmbedding[8]` 以及**仅对行动方明确可见实体启用的共享 `MaterialIdEmbed(184, 32, padding_idx=0)`**——其中 `0 = UNKNOWN/EMPTY/ANONYMOUS`，`1..183 = material_idx + 1`，与 `MaterialFallbackEncoder` 共用同一份材质嵌入表，彻底消除 16 阴谋/16 法令/15 神牌/15 发展标记的 24 维同码碰撞；议事厅 `25..30` 因阴谋 #15 `ApplyMoveDecree` 可使单厅同时持有至多 2 张法令，使用 `decree_ids[64, 2]`（暗置与空位均填 `0`）过共享 `DecreeIdEmbed(17, 16, padding_idx=0)` 后按两槽求和合并；任何暗牌、未知神槽、对手匿名阴谋与空槽强制填 `0`，**绝不使用 4,512 动作 ID 嵌入**）：
- **`0..7`（槽位类型 & 通用状态，8 维）**：`slot_kind_norm`, `face_up`, `is_mine`, `is_rival`, `is_neutral`, `is_constructed_or_prepared`, `is_locked_or_blocked`, `is_takeable_or_active`。
- **`8..15`（空间/拓扑结构，8 维）**：金字塔：`row/7`, `col/14`, `blocker_cnt/2`, `blocked_by_cnt/2`, `min_steps_to_uncover/7`, `sole_uncovers_cnt/2`, `has_visible_chain_parent`, `has_future_chain_child`；议事厅：`own_cubes/6`, `rival_cubes/6`, `(own-rival)/6`, `own_controls`, `rival_controls`, `is_tied`, `cubes_to_flip_own/6`, `cubes_to_flip_rival/6`；神殿：`slot_idx/6`, `own_printed_cost/8`, `rival_printed_cost/8`, `known_history_family_flag`, `own_offering_usable`, `is_gate`, 其余 0。
- **`16..23`（双边实时经济报价 / 议事厅公开身份与分值，8 维）**：
  - 建筑/神殿/奇迹槽（全部由 C++ `PaymentTable` / `PantheonActivationCost` 实时算出，暗牌/未知槽全为 0）：`own_cost/15`, `own_affordable`, `own_free_chain`, `own_coins_left_after/15`, `rival_cost/15`, `rival_affordable`, `rival_free_chain`, `rival_coins_left_after/15`；
  - 议事厅槽（`25..30`，复用未适用的报价区，不增维度与参数）：`16..21` 填公开厅号 `1..6` 的 one-hot，`22` 填公开印刷分值 `{1, 2, 3, 3, 2, 1} / 3`，`23` 置 `0`（避免无明置法令且方块数相同的不同厅退化为完全相同的实体向量）。
- **`24..47`（静态材质语义查表，24 维，来自 `cpp/generated/material_data.cc`，暗牌全为 0）**：
  - 建筑色/材质类别编码（8 维：棕/灰/蓝/绿/黄/红/紫/参议员，或奇迹/发展/神牌/阴谋/法令专属位）
  - 即时属性（7 维）：`vp/10`, `military/3`, `coins/10`, `extra_turn`, `senator_politician`, `senator_conspirator`, `is_guild_or_special`
  - 科学符号 / 效果桶（9 维）：7 种科学符号 one-hot（建筑/发展标记共用）+ 政治/破坏/经济/复活/军事/发展效果语义位（用于阴谋/神牌/法令/奇迹复用）。

---

### 1.4 显式关系图边矩阵 `edge_type[64, 64]`

共 **12 种边类型（`0..11`）**，在每层 Self-Attention 中作为可学每头偏置 $B_{\ell, h}[\text{edge\_type}_{ij}]$ 加入注意力 logits：

| 边 ID | 名称 | 连接规则（严格仅基于可见信息！） |
|---:|---|---|
| `0` | `NONE` | 无显式结构边 |
| `1` | `DRAFT_COVERS` | 金字塔槽 $u$ 压着 $v$（即 $v$ 的 blocker 集合含 $u$，且 $u,v$ 均存在） |
| `2` | `DRAFT_COVERED_BY` | `DRAFT_COVERS` 的反向边 |
| `3` | **`DRAFT_SOLE_BLOCKER`** | $u$ 是 $v$ 当前**唯一剩余压牌**（拿走 $u$ 立刻使 $v$ 变为可拿/翻明！优先级高于 `DRAFT_COVERS`） |
| `4` | **`DRAFT_SOLE_BLOCKED_BY`** | `DRAFT_SOLE_BLOCKER` 的反向边 |
| `5` | `DRAFT_SAME_ROW` | 同一时代金字塔同排相邻可见/存在槽位 |
| `6` | `CHAIN_LINK` | 金字塔明牌之间存在免费前置→后置连锁关系 |
| `7` | `SENATOR_TO_HALL` | 金字塔**明牌**参议员 ↔ 6 个议事厅（`25..30`）双向边 |
| `8` | `CONSPIRACY_TO_HALL` | 己方已知政治类阴谋（`50..57`）↔ 6 个议事厅（`25..30`）双向边 |
| `9` | `GOD_TO_TRACK` | 万神殿明神/己方已知暗神（`31..36`）↔ `ME/RIVAL_GLOBAL` 及相关奇迹槽 |
| `10` | `OWN_TO_ME` | 己方奇迹/己方阴谋/己方控制议事厅 ↔ 槽 `62`（`ME_GLOBAL`） |
| `11` | `RIVAL_TO_RIVAL` | 对手奇迹/对手匿名阴谋/对手控制议事厅 ↔ 槽 `63`（`RIVAL_GLOBAL`） |

> **隐私与边冲突防线**：① 若金字塔槽 $u$ 是暗牌，则 `DRAFT_COVERS` / `DRAFT_SOLE_BLOCKER`（纯几何公开信息）正常连边，但绝不连 `CHAIN_LINK` 或 `SENATOR_TO_HALL`；② 若同一对金字塔明牌同时存在压牌几何边与 `CHAIN_LINK`，单边矩阵优先级为 **`3/4`（`DRAFT_SOLE_BLOCKER`） > `1/2`（`DRAFT_COVERS`） > `6`（`CHAIN_LINK`）**，连锁信息同步保留在可见槽位特征列中并用构造例验证。

---

## 2. 主干网络设计 · Compact Entity-Graph Transformer

采用紧凑参数规模，既避免 8 月 1,300 万参数方案的吞吐崩盘与价值过拟合，又能吃满 DGX Spark GB10 当前空余的 GPU 算力：

- **超参数（默认配置 `Compact-192`）**：
  - 实体槽数 $N = 64$，隐藏宽度 $d = 192$，层数 $L = 3$，注意力头数 $H = 6$（$d_k = 32$），FFN 宽度 $d_{\text{ff}} = 512$（SwiGLU 或 GELU，Pre-LayerNorm）。
- **前向流**：
  1. `g_emb = GlobalEncoder(global_cont[156], Embed(global_cat[8])) -> R^{192}`
  2. `E_0 = Linear(48 -> 192)(entity_feats) + SlotTypeEmbed + GlobalCondition(g_emb)`（其中槽 62/63 额外注入 `g_emb`）
  3. 3 层 `RelationBiasedTransformerBlock`：
     $$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{32}} + B_{\ell,h}[\text{edge\_type}] + M_{\text{valid}}\right) V$$
     其中无效槽位 $M_{\text{valid}}$ 填 $-\infty$，并在每层输出后将无效槽位清零。
  4. 汇聚全局表示：
     $$h_{\text{global}} = \text{LN}\Big(\text{SiLU}\big(W_g [H[62] \| H[63] \| \text{MeanPool}_{\text{valid}}(H) \| g_{\text{emb}}]\big)\Big) \in \mathbb{R}^{192}$$
- **参数量估计**：主干约 **`1.15M` 参数**，单样本 FLOPs 约 `~135 MFLOPs`。

---

## 3. 动作输出头设计 · 实体指针 + 规则增量 + 候选横向交互头

本节是 **Phase 0 最小消融实验的核心验证对象**。

### 3.1 全部 4,512 个动作的完整分解契约（无一遗漏）

任意合法动作 $a \in \{0, \dots, 4511\}$ 在 C++ 中映射为确定性元组：
`legal_id`, `action_kind ∈ [0..41]`（41 类生成动作 + 第 42 类 `kChoosePaymentSymbol` 涵盖 `4506..4511`）, `arg1_ref`, `arg2_ref`, `arg1_ctx`, `arg2_ctx`, `param_code`, `action_feats[24]`。

- **双路径实体引用规则（`arg_ref`）**：
  - `0..63`：目标实体就在活跃 64 槽中 → 直接 `Gather` 主干动态上下文向量 $H[\text{arg\_ref}] \in \mathbb{R}^{192}$；
  - `64..246`（即 `64 + MaterialIndex`）：**场外实体统一回退路径**（适用于弃牌堆、双方已建城市、盒子/弹窗、神牌顶牌、以及罕见的 `kConstructWonderWithDiscardedBuilding`！）→ 经共享 `MaterialFallbackEncoder(MaterialIdEmbed[mat_idx+1], static_material[mat_idx], arg_ctx)` 映射至同维 $\mathbb{R}^{192}$；其中 `arg_ctx` 编码目标当前所在 `Zone`（弃牌/己城/敌城/盒子/弹窗/卡组）与相对归属；
  - `-1`：`NULL_ENTITY`（可学向量 `null_entity_emb ∈ R^{192}`）。
- **无损合法集长度**：常规按 `{16, 32, 64, 128}` 分桶打包；若出现 `K > 128` 的合法集（如 `kConstructWonderWithDiscardedBuilding` 弃牌数 × 未建奇迹数），走无损动态慢路径 `K_pad = K`，**严禁截断任何合法动作**，并在 0a 增加 `K > 128` 合成压力测试。

**41 + 6 类动作全量映射表**：

| 动作家族（注册数量） | `arg1_ref` | `arg2_ref` | `param_code` / 视角对称化说明 |
|---|---|---|---|
| `construct_wonder` (1,456) | 建筑槽（正常在金字塔 `0..24`；若处于 `kConstructWonderWithDiscardedBuilding` 则走弃牌堆回退 `64+mat`） | 己方奇迹槽 `37..40` | `0` |
| `prepare_conspiracy` (1,456) | 金字塔建筑槽 `0..24` | 己方阴谋槽 `50..57`（溢出走回退 `64+mat`） | `0` |
| `swap_building` (314) | 对手城市建筑（回退 `64+mat`, `ctx=rival_city`） | 己方城市建筑（回退 `64+mat`, `ctx=own_city`） | `0` |
| `choose_and_place_divinity` (90) | 候选神牌（回退 `64+mat`, `ctx=select`） | 目标神殿槽 `31..36` | `0` |
| `choose_divinity_from_deck` (45) | 选中神牌（回退 `64+mat`, `ctx=select`） | 放回堆顶神牌（若有则回退 `64+mat`，否则 `-1`） | `0` |
| `move_influence` (10) / `move_decree` (30) | 源议事厅 `25..30` | 目标议事厅 `25..30` | `0` |
| `construct_building` (91) / `discard_building` (91) / `discard_available_card` (91) | 金字塔建筑槽 `0..24`（若跨场景不在金字塔则自动回退 `64+mat`） | `-1` | `0` |
| `choose_opponent_building` (91) / `place_snake_token` (91) / `take_building` (91) | 对手城市建筑（回退 `64+mat`, `ctx=rival_city`） | `-1` | `0` |
| `choose_discarded_building` (91) / `construct_building_from_box` (91) | 弃牌堆/盒中建筑（回退 `64+mat`, `ctx=discard/box`） | `-1` | `0` |
| `activate_divinity` (128) | 万神殿神槽 `31..36`（优先查该神牌所在神殿槽；若不在则回退 `64+mat`） | `-1` | `param = offering_mask (0..7)`（3-bit 供奉标记子集） |
| `select_wonder` (16) / `deconstruct_wonder` (16) / `destroy_constructed_wonder` (16) / `take_unconstructed_wonder` (16) | 奇迹活跃槽 `37..44`（优先命中，否则回退） | `-1` | `0` |
| `choose_progress_token` (15) / `lock_progress_token` (15) | 场上发展标记槽 `45..49`（命中优先，否则回退） | `-1` | `0` |
| `choose_progress_token_from_box` (15) / `choose_enki_progress_token` (15) | 盒中/Enki 候选标记（回退 `64+mat`, `ctx=select`） | `-1` | `0` |
| `choose_conspiracy` (16) / `trigger_conspiracy` (16) | 阴谋槽 `50..57` 或选牌弹窗回退 `64+mat` | `-1` | `0` |
| `choose_divinity_from_top_cards` (15) | 神牌候选（回退 `64+mat`, `ctx=select`） | `-1` | `0` |
| `place_influence` (6) / `remove_influence` (6) | 议事厅槽 `25..30` | `-1` | `0` |
| `discard_age_card` (25) | 金字塔槽 `location (0..24)`（1:1 对齐 `ZeusDraftCandidates`） | `-1` | `0` |
| `place_minerva_token` (19) | `-1` | `-1` | **视角相对化**：`signed_pos = pos * direction ∈ [-9..+9]` 映射到 `param ∈ [8..26]` |
| `discard_military_token` (4) / `apply_military_token` (4) | `-1` | `-1` | **视角相对化**：按己方2/5档、对方2/5档映射到 `param ∈ [27..30]` |
| `choose_divinity_deck` (5) | `-1` | `-1` | 5 神话家族映射到 `param ∈ [31..35]` |
| `select_start_player` (2) | `-1` | `-1` | **视角相对化**：`is_self_start (0/1)` 映射到 `param ∈ [36..37]` |
| `choose_conspire_remnant_position` (2) | `-1` | `-1` | `top (0/1)` 映射到 `param ∈ [38..39]` |
| 5 个无参控制动作 (`conspire` / 各类 `skip_*` / `choose_conspirator_place_influence`) | `-1` | `-1` | `0` |
| 6 个内部支付动作 (`4506..4511`) | `-1` | `-1` | `kind = 41`，6 种资源映射到 `param ∈ [40..45]` |

### 3.2 24 维精确一步可见规则增量 `action_feats[K, 24]`

**红线**：严禁写死启发式权重、严禁窥视暗牌；若某张被释放的金字塔牌是暗牌，仅置 `uncovers_face_down = 1`，所有“释放明牌风险位”严格为 `0`。所有效果位**仅标记单个动作已确定的公开可见后果**（包括明确免费连锁与公开最小报价）；依赖未决支付分支、隐藏信息、机会节点或后续选择的后果均置 `0`，绝不预判。

| 维度 | 特征名 | 精确定义（全部基于行动方可见状态） |
|---:|---|---|
| `0..4` | 经济账（5 维） | `net_coin_cost / 15`（弃牌为负即净赚金币）、`coins_left_after / 15`、`is_free_chain`、`uses_astarte_coins`、`uses_offering_discount` |
| `5..10` | 金字塔解锁后果（6 维） | `num_newly_uncovered / 2`、`uncovers_face_down_cnt / 2`、`uncovers_rival_new_science_cnt / 2`、`uncovers_rival_affordable_senator_cnt / 2`、`uncovers_rival_high_mil_cnt / 2`（明牌红牌盾数 $\ge 2$ 或足以一步压线）、`uncovers_high_vp_blue_cnt / 2`（明牌蓝牌 $\ge 5$ 分） |
| `11..18` | 即时赛道变化（8 维） | `delta_own_halls / 2`、`delta_rival_halls / 2`（对放/移/删影响力精确计算）、`delta_signed_military / 3`、`gains_own_new_science`、`completes_own_science_pair`、`grants_extra_turn`、`provable_immediate_win`（**仅凭公开信息即可确定此步后直接获胜，无机会/暗牌分支**）、`is_conspiracy_action` |
| `19..23` | 卡位与资源牵制（5 维） | `adds_new_resource_type`、`raises_rival_surcharge`、`completes_7th_wonder`、`denies_rival_new_science`（拿走/弃掉的明牌正是对手缺的科学符号）、`denies_rival_free_chain`（拿走/弃掉的明牌对手原本可免费连锁） |

### 3.3 四步前向算式与超参数（约 `227K` 参数）

1. **复合向量拼接**：
   $$x_k = \big[\; E_{\text{kind}}[\text{kind}_k](32) \;\|\; v_1(192) \;\|\; v_2(192) \;\|\; E_{\text{param}}[\text{param}_k](16) \;\|\; f_{\text{act},k}(24) \;\big] \in \mathbb{R}^{456}$$
2. **状态-动作非线性融合**：
   $$u_k = \text{LN}\Big(\text{SiLU}\big(\text{Linear}(192 + 456 \to 128)([h_{\text{global}} \| x_k])\big)\Big) \in \mathbb{R}^{128}$$
3. **合法候选间横向交互（1 层无位置编码 Candidate Self-Attention）**：
   - `MHA(d_a=128, heads=4)` + `FFN(128 -> 256 -> 128, SiLU)`，Pre-Norm 残差；
   - **关键掩码**：注意力严格遮蔽 `legal_ids < 0` 的 padding 位置，且每子层后把 padding 位置清零，保证对 `K_pad` 和合法动作输入顺序**绝对不变**。
4. **标量打分输出**：
   - `z_k = Linear(128 -> 1)(u_tilde_k)`（权重用 `std = 0.01`、偏置 `0` 初始化，确保初始策略高熵）；
   - 训练高速路径在 `[B, K_pad]` 上直接算 `log_softmax`；兼容导出路径 `scatter_` 回 `[B, 4512]`，非法位填 `-1e9`。

---

## 4. Phase 0 · 最小消融实验详细方案（当前唯一放行阶段）

Phase 0 的核心目的：**在投入任何强化学习长训之前，用 1–2 小时内可完成的严格受控实验，量化验证“实体指针动作头（及其子组件）+ 实体图主干”相对现有 `Flat 4512` 与 `ID-Embedding` 头的真实收益。**

### 4.1 阶段 0a：C++ 编码器与数学不变性准入（必须 100% 通过才进 0b）

1. **构建与合同核验**：在锁定引擎快照上编译 `_duel_ladder` 新编码接口，重跑 CTest 全套、Python 全套、41+6 动作映射覆盖单测（须专门覆盖 `kConstructWonderWithDiscardedBuilding`、`kDiscardAgeCard`、`swap_building`、`activate_divinity` 供奉组合、`select_start_player` 双座镜像、`place_minerva_token` 双座镜像）。
2. **信息边界零泄露门禁**：
   - 抽取固定前缀 + 新小试对局（种子 `2026429000000..2026429000063`，64 局），对双座四类暗项（暗牌跨类/同类换位、神牌私选、阴谋私选、对手手牌/准备阴谋）逐一实换，断言编码器全部输出张量（`global_cont/cat`、`entity_feats`、`edge_type`、`action_feats`、`arg_ref`）最大绝对差严格为 **`0.0`**。
   - 正对照：暗牌翻明、己方已知私选变化、议事厅方块变化必须触发对应槽位与 `action_feats` 响应。
3. **动作头数学不变性单测**：
   - **Padding 无关性**：同一样本分别打包到 `K_pad = 16 / 32 / 64 / 128`，合法动作 logits 最大差 `< 1e-6`；
   - **置换等变性**：对同一局面的合法动作列表随机重排 10 次，重排回原序后 logits 最大差 `< 1e-6`；
   - **导出等价性**：紧凑路径 `[B, K_pad]` 与兼容导出路径 `forward(info, legal_mask) -> [B, 4512]` 在 GPU/CPU 上最大差 `< 5e-5`，非法动作严格为 `-1e9`。
4. **单步编码微基准**：在单线程 C++ 上测量 `EncodeStructuredView` 平均与 P99 耗时（目标均值 `< 15 µs`）。

### 4.2 阶段 0b：离线多教师策略数据集（隔离种子、零 BGA 触碰）

在专属种子域 `[2026429100000, 2026429110000)` 用锁定引擎生成离线监督数据集（严禁读取 `bc_train`、`Validation`、`Test`）：

- 先用前 `16` 副发牌小试校准生成耗时与磁盘占用；目标采集规模（按实际单局耗时微调，须保证非强制决策行 **≥ 100,000 条**，覆盖全部 4 种终局与长尾动作）：
  1. **强政治/战术组**：`Strategist` 自博弈（目标 `384`–`512` 副换座 = `768`–`1,024` 局，记录双席非强制决策）；
  2. **跨分布攻防组**：`Strategist vs OneStep`（目标 `384`–`512` 副换座 = `768`–`1,024` 局，记录 `Strategist` 席全部非强制决策）；
  3. **长尾组合补充组**：`OneStep` 自博弈 + `OneStep vs TunedGreedy`（各 `256` 副换座 = `1,024` 局，记录 `OneStep` 席非强制决策，重点补足科学/奇迹/阴谋组合分布）。
- **整局防泄露切分**：严格按**发牌种子**整对分层划分为 **`70% Train / 15% Val / 15% Test`**（保证三组来源与四种终局比例在三个分区均衡，同一发牌绝不跨区）。
- **有效决策口径**：主指标仅计**非强制决策**（`len(legal) >= 2` 且非内部支付）；6 类内部支付动作单独统计不混入主 NLL。

### 4.3 阶段 0c：六臂单变量消融矩阵

所有 6 臂使用**完全相同的训练集/验证集/测试集、相同种子、相同 AdamW 优化器（cosine LR、batch=512、按 Val NLL 早停，最多 20 epoch，训练损失仅用策略交叉熵 CE，不混入额外辅助损失以保持单变量纯粹）**：

| 臂 ID | 状态编码器 + 主干 | 动作输出头 | 隔离回答的核心问题 |
|---|---|---|---|
| **`B0`** | `Perspective(1,236)` + `ResMLP(512×4)` | `Flat Linear(512→4512)` | 现行 S3 完整基线 |
| **`H0`** | `Entity-Graph Transformer (N=64, d=192, L=3)` | `Flat Linear(192→4512)` | **输入 + 实体图主干单独收益**（`H0 vs B0`） |
| **`H1`** | 同 `H0` 主干 | `Static ID-Embedding(4506,32)+Kind(41,16)` 点积头 | **Fresh 风格静态候选头 vs Flat**（`H1 vs H0`） |
| **`H2a`** | 同 `H0` 主干 | `Entity-Pointer`（`E_kind + v1 + v2 + E_param`，**不含 `f_act`**，无 Set-Attn） | **纯实体组合指针结构化泛化收益**（`H2a vs H0, H1`） |
| **`H2b`** | 同 `H0` 主干 | `Entity-Pointer + f_act(24)`（无 Set-Attn） | **24 维一步可见规则增量纯收益**（`H2b vs H2a`） |
| **`H3`** | 同 `H0` 主干 | `Entity-Pointer + f_act(24) + 1层 Candidate Self-Attn` | **候选横向比价交互纯收益**（`H3 vs H2b`） |

- **低样本泛化附加测试**：固定同一批切分，分别取 `10%`、`25%`、`100%` 训练集发牌，额外对比 **`H0` vs `H2a` vs `H3`**，量化组合动作头在低样本下对长尾动作的样本效率优势。
- **离线价值附带检查（只读诊断，不改主消融）**：在 `value-headroom-v2` 封存的 `Suite-Self`（1,400 fit / 600 test `info32` 真值，5 折按发牌分组）上，额外对比 `1,236 ResMLP` 主干与 `Entity-Graph Transformer` 主干拟合去噪价值头的 $R^2_{\text{true}}$（检验新输入与实体图是否同时打破了 Age I `R²=0.261` 的局势判断瓶颈）。

### 4.4 阶段 0d：评估指标、实战验真与通过门槛

所有配对差值均按**发牌种子**（BGA 按玩家组）执行 `10,000` 次有放回聚类 Bootstrap（种子 `20261216`），报告点值与 95% 置信区间：

1. **离线 5 大切片指标（在 15% 留出 Test 上计算 `NLL / Top-1 / Top-3`）**：
   - 全量非强制决策；
   - **长尾双实体组合切片**：`construct_wonder` + `prepare_conspiracy` + `swap_building`；
   - **议会政治操作切片**：`place/move/remove_influence` + `move_decree` + 招募参议员；
   - **高压防守切片**：对手已控 $\ge 4$ 厅或已集 $\ge 4$ 种科学符号；
   - **场外实体弹窗切片**：弃牌堆/城市/盒子/神殿选牌决策。
2. **实战验真（防离线指标过拟合）**：
   - 取 `100%` 训练集锁定的 `B0`、`H0`、`H2b`、`H3`（纯策略采样，不加搜索），在全新独立发牌域 `[2026429200000, 2026429201024)` 上分别与 `OneStep`（`512` 副换座 = `1,024` 局）和 `TunedGreedy`（`512` 副换座 = `1,024` 局）对战，逐局重放并报告总得分率、四类败因占比与**可避免漏防局率**。
3. **只读人类校准参照（锁定后仅跑一次）**：
   - 在 `value-headroom-v2` 封存的 `bc_holdout`（277 局 / 91 组 / 34,024 行）上只读计算 `B0 / H0 / H2a / H2b / H3` 的 `NLL / Top-1 / Top-3`，显式披露未接触人类训练数据及面板引擎版本边界。
4. **事前判定与分支规则**：
   - **动作头通过门**：相对同主干 `H0`，最优新头（`H3` 或 `H2b`）在全量测试集满足 **`ΔNLL ≤ -0.05` 且 95% 区间上界 `< 0`**，在长尾双实体组合切片满足 **`ΔNLL ≤ -0.10` 且上界 `< 0`**；同时在 `OneStep` 实战中相对 `B0` 得分率有统计显著提升（下界 `> 0`）或可避免漏防率显著下降（上界 `< 0`）。
   - **组件精简规则**：若 `H3 vs H2b` 离线与实战增益均跨零，则裁剪 Candidate Self-Attention，采用更轻的 `H2b`；若 `H2a` 不如 `H0` 而仅 `f_act` 有效，则停在评审点诊断实体槽融合，不强行推进。
   - **止损规则**：若 0a 任一零泄露/不变性断言失败，立即停下修复；若新头整体未过通过门，停止推进 Phase 1–3 并提交完整失败归因报告。

---

## 5. 后续阶段蓝图

### 5.1 Phase 1 · GB10 吞吐、显存剖析与无损加速门禁（2026-12-21 用户已批准启动）

Phase 0 已证明 `H2b`（默认首选）与 `H3`（长尾与 TunedGreedy 显著更强）均大幅超越旧 `B0`，但同时暴露了未优化 eager FP32 实体图主干单轮耗时相对 `B0` 偏高（`41.6–46.3 s` vs `1.8 s`）与显存偏高（`4.5–4.9 GiB` vs `0.49 GiB`）的工程瓶颈。**Phase 1 专攻端到端吞吐、显存与关键路径加速，确保新架构在等墙钟时间 PPO 下具备实战竞争力，再决定是否放行 Phase 2。**

1. **基线、隔离目录与种子**：
   - 保持 `8cb5e74` 引擎快照、`schema 1` / `action 1` / `state 11` 以及 `phase0/`、`phase0-bcd/` 完全只读不动。
   - 新增独立封存目录 `artifacts/restart-s3/arch-v2/phase1/`；计时基准发牌使用预留域内全新子段 **`[2026429300000, 2026429320000)`**（启动前须与全部已登记区间做互斥校验，冲突即停）。
   - **不启动 Phase 2 正式 RL 训练，不读取 `bc_train`、`bc_holdout`、`Validation` 或 `Test`，不改写工作区文件，不自动提交。**
2. **三模型同口径对照对象（统一挂载完整 RL 头以反映真实 Phase 2 成本）**：
   - **`B0`**（现行 S3 `Perspective 1236 + ResMLP 512×4 + Flat 4512` + 价值/终局/分差头，含既有 `gb10.py` 加速路径）作为 `1.00×` 锚点；
   - **`H2b`**（`Compact-192, L=3` + 实体指针 + 24 维 `f_act` + 价值/终局/分差头）；
   - **`H3`**（`H2b` + 1 层 Candidate Self-Attention + 价值/终局/分差头）。
3. **四档递进优化与算子剖析**（每档均须独立报告算子级耗时占比与内存峰值）：
   - **Tier 0（原样基线）**：Phase 0 原版 eager FP32 IEEE（复现 0c 瓶颈并按模块拆解：Entity Graph Attention / EdgeBias / FFN / ActionHead / Backward / 打包与 H2D）。
   - **Tier 1（无损 FP32 IEEE 工程加速）**：消除每层重复 `edges.long()` 与大张量 `permute`；采用 `F.scaled_dot_product_attention`（或融合偏置内核）；对 `H2b` 验证**零填充 CSR 压缩候选打包**，对 `H3` 验证按合法数分桶打包；测试 `torch.compile` / 推理 CUDA Graph。须通过与 Tier 0 前向及梯度误差 `< 5e-4` 核验。
   - **Tier 2（GB10 Tensor Core 精度加速：`TF32` 与 `BF16 AMP`）**：保持 softmax、损失、主权重与优化器状态为 FP32，仅前向/反向线性与注意力使用 TF32 或 BF16 AMP。除测速与显存外，须检验梯度有限性、Padding/置换不变性，并在 Phase 0 已封存切分（`phase0-bcd` 训练集/验证集，不碰测试集与人类面板）快速复验监督拟合 **Val NLL 无明显退化（`ΔNLL ≤ +0.005`）**。
   - **Tier 3（条件触发：轻量几何 Pareto 扫描）**：若 Tier 1/2 下的 `Compact-192, L=3` 仍未通过端到端 PPO 吞吐红线，再测 `L=2, d=192`、`L=3, d=128`、`L=2, d=128`（均测 `H2b` 与 `H3`），并在 `phase0-bcd` 既有 train/val 切分上补测离线 Val NLL / 长尾 Val NLL（严格不碰 `bc_holdout`），产出「精度-吞吐」Pareto 前沿。
4. **实测指标与自然空载计时铁律**：
   - 全部正式计时仅在自然空载窗口进行（沿用空载准入：无并行重任务、外部均值 ≤ 3.5 核、GPU 峰值 ≤ 15%）；若分别测 9 核与 18 核，**严禁跨核数计算倍率**，比率均按同核数对比。
   - 必须完整报告以下 4 组实测数据与 Amdahl 关键路径分解：
     1. 纯推理微基准（`B = 1, 64, 256, 384, 512`，ms/batch 与 rows/s）；
     2. 纯 PPO 更新微基准（模拟真实 215k 行 × 4 epoch，含 `B = 512, 2048, 4096` 扫描，报告 `PPO learning rows/s` 与峰值显存）；
     3. 纯推理端到端自博弈吞吐（完整局/秒，含 C++ 引擎推演 + `EncodeStructuredView` + GPU 批推理）；
     4. **完整 PPO 单批端到端吞吐**（`2,560` 局混合池或自博弈 + 打包 + 4 epoch PPO 更新，报告总秒数、完整局/秒、有效学习行/秒、相对 `B0` 墙钟倍率，以及 C++ 推演 / 编码 / 推理 / 打包通信 / PPO 更新五段占比）。
5. **Phase 1 通过门槛与评审停止点**：
   - **纯推理自博弈底线**：9 核 ≥ **80 局/秒**（若测 18 核则 ≥ **120 局/秒**）；
   - **完整 PPO 单批预算**：最优无损档相对同核数 `B0` 的整批墙钟倍率 **≤ 2.5×**（目标 ≤ **1.5–2.0×**），峰值显存安全且稳定无 OOM；
   - 完成后封存 `phase1/README.md`、`phase1/results/benchmark.json`、`phase1/evidence.sha256` 并停在评审点，向「训练监督」发送 `question` 汇报，待评审裁决进入 Phase 2 的最终候选（`H2b` vs `H3`、精度档、几何档）。

### 5.1.5 Phase 1.5 · 架构 `v2.2` 轻量主干升级（1-Hop 稀疏边 + 单向量全局 ResMLP + 实体指针头，2026-12-23 用户已批准立项）

Phase 1 已证实：64 槽稠密 Transformer 即使缩至 `128×2`（单步 `14.09M` MACs），四轮 IEEE PPO 更新仍需 `34.94 s`（整批 `44.87 s = 6.77× B0`），无法满足 `2.5×`（`16.58 s`）预算；而 Phase 0 已证实绝大部分实战收益来自 **C++ 结构化特征 + 实体指针动作头（`H2b / H3`）**。**Phase 1.5 保持 0a C++ 编码器与 `H2b / H3` 指针头核心不变，仅将占 80% 算力的 64 槽稠密 Transformer 替换为与 `B0` 同乘加量级（`~2.8–3.7M` MACs/行）的轻量主干，同步验收精度与严苛 IEEE 吞吐双门槛。**

1. **零重写输入与边界铁律**：
   - 严格复用 0a 已封存的 `8cb5e74` 引擎、`pyspiel.so`（`755aa9bc...`）、`EncodeStructuredView`（`4.72 µs`）全部输出张量，不改动 `schema 1` / `action 1` / `state 11` / 编码器 / `phase0/` / `phase0-bcd/` / `phase1/`。
   - 独立封存目录：`artifacts/restart-s3/arch-v2/phase1-v22/`；全新专属种子子段 **`[2026429400000, 2026429430000)`**（其中 `[2026429400000, 2026429420000)` 用于 18 核计时基准，`[2026429420000, 2026429420512)` 用于锁定后 `OneStep` 实战验真），启动前须做全量区间互斥核验。
   - 严禁读取 `bc_train`、`bc_holdout`、`Validation`、`Test`；不启动 Phase 2 正式 RL 训练；不改动工作区跟踪文件；不自动 `git commit`。

2. **架构 `v2.2` 精确结构（严格 IEEE FP32）**：
   - **轻量实体编码（`d_e = 64`）**：仅对有效实体计算 `e_0 = LN(SiLU(Linear(48 -> 64)(entity_feats) + SlotTypeEmbed(8, 64) + IdentityProj(concat[MaterialIdEmbed(184, 32, pad=0), DecreeIdEmbed(17, 16, pad=0).sum(2)] -> 64)))`，无效槽清零。
   - **1-Hop 显式规则边聚合（无 64×64 稠密自注意力、无逐槽大 FFN）**：直接从现有 `edge_type[64, 64]` 派生 3 个确定性有向通道：
     - 通道 1（`sole_blocker`）：`edge_type == 3` 求和聚合（`m_sole[u] = Σ e_0[v]`，将拿牌立刻释放的危牌直接送入压牌节点）；
     - 通道 2（`pyramid_cover`）：`edge_type ∈ {1, 2, 4}` 度归一化均值聚合（分母 `deg.clamp_min(1)`，零度得 `0`）；
     - 通道 3（`semantic_link`）：`edge_type ∈ {6, 7, 8, 9}` 度归一化均值聚合（连锁、参议员↔议事厅、阴谋↔议事厅、神牌↔轨道）。
     - 残差更新：`e_1 = LN(e_0 + Linear(3*d_e -> d_e)(concat[m_sole, m_pyr, m_sem]))`，无效槽清零。
   - **按实体类型分组池化 + 单向量全局 ResMLP（`d_g = 384`, `3` 残差块，每行仅 1 个向量！）**：
     - 从 `e_1` 提取：`p_draft_takeable`（`0..24` 中 `is_takeable==1` 的 sum + max，空组安全掩码回 `0`）、`p_draft_blocked`（`0..24` 其余有效槽 mean）、`p_halls_flat`（`25..30` 六厅各自先 `Linear(64->32)` 再展平为 `192` 维，完整保留六厅独立结构）、`p_pantheon`（`31..36` sum + max）、`p_wonders`（`37..44` 按己方/对手分别 sum）、`p_progress_consp`（`45..49`、`50..57`、`58..61` 各自 sum）；
     - 拼接 `global_cont[156]` 与 `global_cat` 嵌入（`64`），送入 3 层 Pre-Norm `ResMLP(384)` 得 `h_global ∈ R^{384}`；
     - 全局回注实体：`h_e = (e_1 + Linear(384 -> 64)(h_global).unsqueeze(1))`（无效槽清零）。
   - **高效实体指针动作头（按行投影复用全局偏置，避免将 `h_global` 重复乘 `K` 次）**：
     - 共享 `MaterialFallbackEncoder(MaterialIdEmbed(184,32), static(24), ContextEmbed(14,16) -> 64)` 与 `null_emb(64)` 解析 `v1, v2 ∈ R^{64}`；
     - 动作融合：`u_k = LN(SiLU(W_g h_global + W_x concat[E_kind(32), v1(64), v2(64), E_param(16), f_act(24)] + b)) ∈ R^{128}`；
     - **`V1`（`v2.2-H2b`）**：CSR 零填充候选打分（`MLP(128->128->1)`，无候选注意力）；
     - **`V2`（`v2.2-H3`）**：在 `u_k` 上保留 1 层无位置编码 Candidate Self-Attention（`d_a = 128, H = 4, FFN = 256`，严格按合法 ID 排序保证置换一致，分桶打包）；
     - 完整 RL 头（价值 `tanh`、5/9 终局、45 分差）直接挂在 `h_global ∈ R^{384}` 上。

3. **三步验收与双重硬门槛**：
   - **1.5a · 精度与边界验证（复用 `phase0-bcd` 既有 Train 896 副 / Val 192 副，不碰 Test / BGA）**：
     - 按 0c 原优化器与早停规则训练 `V1 (v2.2-H2b)` 和 `V2 (v2.2-H3)`；
     - **精度门槛**：相对 `phase0-bcd` 既有 `B0 (1.288 / 3.317)` 与 `H2b/H3 192×3 (0.983/2.644, 0.978/2.487)`，要求 **Val 全量 NLL `≤ 1.015`（目标 `≤ 0.995`）且 Val 长尾 NLL `≤ 2.75`（`V2` 目标 `≤ 2.55`）**；仅当 `V1` 与 `V2` 均未达精度门槛时，允许追加 1 档轻量扩容（`d_e = 96` 或 `2-Hop` 稀疏边，仍无稠密 64 槽注意力）。
     - **正确性与安全门禁**：空组无 NaN/Inf、Padding/10×置换不变性（`< 1e-6`）、`2,303` 组隐情换位 `max_diff == 0.0`、兼容导出一致（`< 5e-5`）、IEEE 跨批行为复算 **`max(|Δlogp|, |ΔV|) ≤ 5e-4`**。
   - **1.5b · 18 核自然空载 IEEE 吞吐与连续内存验收（复现 Phase 1 协议）**：
     - 挂载完整 RL 头，在 `[2026429400000, 2026429420000)` 测 `V1`、`V2`（及 1 组同窗 `B0` 复核锚点）：
       - 纯推理自博弈 **`≥ 120 局/秒`**；
       - 完整 2,560 局全自博弈 + 双席 GAE + 4 轮 IEEE PPO 整批墙钟 **`≤ 2.5× B0`（≤ 16.58 s）**；
       - 连续 **5 批**完整 PPO 更新峰值显存无泄漏/无 OOM；
       - 输出逐行 MACs 核算与真实混合池 Amdahl 换算估计。
   - **1.5c · 锁定后一次性只读验真（仅对同时通过 1.5a + 1.5b 的候选执行）**：
     - 在权重和实现全部锁定后，对通过双门的候选（至多 `V1`、`V2` 各 1 份），在 `phase0-bcd` 既有 `192 副 Test` 上只读核对一次全量/长尾/议会/高压/未见组合 NLL（绝不据此返工调参）；
     - 在全新发牌 `[2026429420000, 2026429420512)` 上与 `OneStep` 换座对打 `512` 副（`1,024` 局，同发牌配对锁定 `B0`），全量重放并做可避免漏防审计，确认实战 `+10 pp` 以上收益在 `v2.2` 上完整保留。
   - 完成后封存 `phase1-v22/README.md`、`results/`、`evidence.sha256` 并停在评审点，向「训练监督」发 `question` 汇报，经复核通过后即可推进 Phase 2 正式等时间 PPO 消融。

### 5.2 Phase 2a · 干净引擎等墙钟时间核心 2 臂 PPO 消融（`B0` vs `V2-96`，2026-12-23 用户已批准启动）

Phase 1.5（`artifacts/restart-s3/arch-v2/phase1-v22/`）已证实 `V2-96` 在严格 IEEE FP32 下兼具表达力（锁定后 `OneStep` 实战相对 `B0` `+14.94 pp [+10.94, +18.85]`、可避免漏防 `-5.37 pp`、政治败局减 `113` 局）与可训练吞吐（全自博弈 `15.45 s = 2.31× B0`、混合池 Amdahl 估算 `15.35 s = 1.52× B0`）。**Phase 2a 在完全干净的 `8cb5e74` 引擎上执行从零初始化（无 BC / 无 BGA 热启动）的严格单变量等墙钟时间 PPO 对照，直接检验“真实 RL 自博弈 + 混合对手池下，`V2-96` 能否在相同墙钟时间（60 分钟/臂）内稳定压过旧 `B0`”。**

1. **基线、隔离目录与专属种子域**：
   - **严格锁定基线**：沿用 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`、`pyspiel.so`（`755aa9bc...`）、`libarch_export.so`（`b4f7a839...`）、`schema 1` / `action 1` / `state 11` 与 `EncodeStructuredView`（`4.72 µs`）；严禁修改前序封存目录（`phase0/`、`phase0-bcd/`、`phase1/`、`phase1-v22/`）或仓库跟踪文件，严禁自动 `git commit`。
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase2a-ppo/`（所有代码、日志、检查点、轨迹、评测结果、清单均写入此忽略目录）。
   - **全新专属互斥种子域**（因 `B0` 60 分钟预计运行 ~320–360 批 ≈ `820k–920k` 局，超出 `2026429500000..2026429999999` 剩余容量，故单独开辟 400 万容量区间 **`[2026430000000, 2026434000000)`**，启动前须对全部 7 棵工作树与既有登记区间做全量互斥校验，冲突即停）：
     - **正式训练发牌域（两臂共享同序发牌，起点偶数，容纳至多 781 批）**：`[2026430000000, 2026432000000)`；
     - **2a-0 4 批混合池小试准入域**：`[2026432000000, 2026432100000)`；
     - **2a-1 全量配对评测域（各对手与各里程碑严格互不重叠）**：
       - 60 分钟主终点 `OneStep`（`2,048` 副换座 = `4,096` 局/臂）：`[2026432100000, 2026432102048)`；
       - 60 分钟主终点 `V2-96 vs B0` 直接互打（`2,048` 副换座 = `4,096` 局）：`[2026432110000, 2026432112048)`；
       - 60 分钟主终点 `Strategist` v12（`9c3304c33e33df49`，`1,024` 副换座 = `2,048` 局/臂）：`[2026432120000, 2026432121024)`；
       - 60 分钟主终点 `TunedGreedy`（S1 第 18 代，`1,024` 副换座 = `2,048` 局/臂）：`[2026432130000, 2026432131024)`；
       - 60 分钟主终点 `Greedy`（`619757e46452cca2`，`1,024` 副换座 = `2,048` 局/臂）：`[2026432140000, 2026432141024)`；
       - 30 分钟中点诊断（`OneStep` `1,024` 副 + `V2-96 vs B0` `1,024` 副）：`[2026432150000, 2026432160000)`；
       - 等批数样本效率诊断（`OneStep` `1,024` 副 + `V2-96 vs B0` `1,024` 副 + `Strategist` `512` 副）：`[2026432160000, 2026432170000)`。
   - **数据隔离铁律**：全程严禁读取 `bc_train`、`Validation`、`Test`；常规评测遵守既定决议**移除 `Random`**；仅在两臂训练权重全部锁定后，允许在已封存的 `value-headroom-v2` `bc_holdout` 面板（`277` 局 / `91` 组 / `34,024` 行）上做一次只读描述性校准参考（显式披露 `1e68559` vs `8cb5e74` 引擎差异与零人类训练数据，绝不作为选型或早停依据）。

2. **严格单变量对照设计（仅改变网络架构）**：
   - **对照两臂（均为纯随机初始化，零 BC / 零 BGA 热启动）**：
     - **控制臂 `B0`**：现行 S3 `Perspective(1,236) + ResMLP(512×4) + Flat 4512` + 默认 `TerminalHeads()`（价值 `tanh`、5 类终局、45 档分差），沿用 `tools/ai/ladder/` 既有 `gb10.py` IEEE 加速路径；
     - **实验臂 `V2-96`**：Phase 1.5 锁定的 `v2.2` 唯一通过架构（`EncodeStructuredView` + `d_e=96` 轻量实体编码 + 1-Hop 三通道显式规则边 + 分组池化 + 3 层 Pre-Norm `ResMLP(384)` + 全局回注 + `V2` 一层 4 头 `d_a=128` 候选自注意力实体指针头 + 相同默认 `TerminalHeads()`，末层打分线性层 `std=0.01, bias=0`）。
   - **完全共享的 PPO 排程与损失（对齐 `tools/ai/ladder/train.py` 与 `model.py` 官方 S1 协议）**：
     - 混合对手池每批 **`2,560` 局**：`1,280` 局自博弈（双席学习）+ `640` 局历史快照池（单席学习，`snapshot_every = 16` 且含 `update = 0` 初始快照）+ `640` 局规则陪练（单席学习：`10` 局 `OneStep` + `316` 局 `Greedy` + `314` 局 `TunedGreedy-S1`，与 `opponents.rule_groups(2560, 10, tuned_opponent("s1"))` 逐局一致）；
     - 种子与更新：`seed = 20261216`，两臂第 $u$ 批共用完全相同的发牌区间 `[2026430000000 + (u-1)*2560, 2026430000000 + u*2560)` 与历史快照抽样 RNG；`epochs = 4`、`minibatch = 4096`（保留尾批）、`gamma = 1.0`、`gae_lambda = 0.95`、`clip = 0.2`、`vf_coef = 0.5`、`ent_coef = 0.03`、`aux_coef = 0.1`；
     - 优化器与学习率：`Adam(lr=3e-4, eps=1e-5, fused=True)`，沿用官方 S1 线性衰减 `lr(games) = 3e-4 * max(0.1, 1.0 - 0.9 * games / 2_000_000)`（下限 `3e-5`），梯度裁剪 `clip_grad_norm_(0.5, error_if_nonfinite=True)`；
     - **100% 严格 IEEE FP32 与数值红线**：启动前显式断言 `matmul` 与 `conv` 均为严格 IEEE（零 TF32 / 零 BF16 / 零 AMP），每批行为复算门禁 **`behavior_error ≤ 5e-4`**，全量轨迹抽检/重放与按座 GAE 误差严格为 `0`。

3. **Phase 1.5 审计遗留的强制工程纪律**：
   - **固定单 CUDA 捕获流**：两臂全部 CUDA Graph 捕获与 PPO 反向图必须复用唯一固定捕获流（`capture_stream(device)`），禁止每批创建新流；每批记录 `peak_allocated_mib`、`peak_reserved_mib`、`post_cleanup_allocated_mib`，验证跨 200+ 批活动显存长期平稳无泄漏。
   - **历史快照复用与规则局推理**：历史对手复用固定 GPU 槽位并原地加载权重（不随快照增加无限积累 CUDA Graph）；`V2-96` 的 640 局规则对手可采用 CPU 推理或 GPU 批量推理，但须保证零隐藏信息泄露、采样流确定性、并通过每批 `behavior_error ≤ 5e-4` 与全量重放校验。
   - **禁用高块数窄 `uint8` CUDA 拼接**：吸取 Phase 1.5 `cat-tail.json` 教训，打包或统计路径禁止对 >128 块小宽 `uint8` 直接执行 CUDA `torch.cat`。
   - **18 核固定绑核与空载准入**：两臂统一绑定 `0-3,5-13,15-19` 共 18 核，开跑前通过自然空载门禁（外部 CPU ≤ 3.5 核、GPU ≤ 15%），并全程每分钟记录宿主机外部 CPU / GPU 占用与温度，确认两臂训练环境无外部重任务干扰。

4. **两步执行与精确等墙钟对齐口径**：
   - **步骤 2a-0 · 开工核验与 4 批混合池小试准入（短停止点）**：
     - 完成源码/引擎/种子互斥/空载核验后，在隔离小试域 `[2026432000000, 2026432100000)` 上对 `B0` 和 `V2-96` 各跑 **`4` 批真实混合池 PPO（`snapshot_every = 2`，强制覆盖历史快照切换与 640 规则陪练）**。
     - 验证：全 4 批零 NaN/Inf、`behavior_error ≤ 5e-4`、全量轨迹重放与 GAE 差为 `0`、固定单流下批次 2→4 释放后活动显存平稳、初始 PPO 诊断健康（`approx_kl` / `clip_fraction` / `entropy` / `grad_norm` 无发散），并实测真实混合池每批墙钟秒数。
     - **2a-0 完成后立即停下并向「训练监督」发送 `question` 汇报**；复核通过后由「训练监督」直接放行 2a-1（若发现超参不稳定或混合池实测超预期退化，则先评审再动 2 小时正赛）。
   - **步骤 2a-1 · 60 分钟/臂等墙钟正式训练与全量离线评测**：
     - 离线评测全程不计入训练墙钟；训练期间不跑在线评测，仅按 `snapshot_every = 16` 保存模型快照（并额外记录达到 `1,800 s` 与 `3,600 s` 前最后已完成批的权重）。
     - **精确墙钟定义**：`cum_train_wall_s = Σ batch_wall_s`，其中每批 `batch_wall_s` 涵盖完整迭代（同步权重 → 2,560 局混合池采集 → 打包 → 行为核验 → 4 轮 IEEE PPO 更新 → 到期快照落盘）。当累计墙钟首次达到或超过 `3,600.0 s` 时停止训练，**严格以 `cum_train_wall_s ≤ 3,600.0 s` 的最后已完成批作为 60 分钟主终点**（绝不赠送超时批；同时记录 `≤ 1,800.0 s` 的 30 分钟中点批）。
     - **免费等批数对齐点**：令 $N_{\text{eq}} = 16 \cdot \lfloor \min(N_{B0}, N_{V2}) / 16 \rfloor$（或直接额外保留先完成较少批数一臂精确批号处的对照臂权重），同步评估等批数样本效率。
     - 训练全部锁定后，在 2a-1 全新配对发牌域上执行离线评测（全部按发牌聚类 `10,000` 次 Bootstrap，种子 `20261216`，温度 1 采样无搜索，全量轨迹重放 + 可避免漏防审计）：
       1. **60 分钟主终点**：`OneStep`（`2,048` 副）、`V2-96 vs B0` 直接互打（`2,048` 副）、`Strategist` v12（`1,024` 副）、`TunedGreedy`（`1,024` 副）、`Greedy`（`1,024` 副）；
       2. **30 分钟中点轨迹诊断**：`OneStep`（`1,024` 副）+ `V2-96 vs B0`（`1,024` 副）；
       3. **等批数样本效率诊断**：`OneStep`（`1,024` 副）+ `V2-96 vs B0`（`1,024` 副）+ `Strategist` v12（`512` 副）；
       4. **训练动态与价值校准诊断**：全过程 PPO 指标曲线（`policy / value / entropy / approx_kl / clip_fraction / grad_norm / old_value_mse / 吞吐与显存`）；`OneStep` 与 `Strategist` 评测轨迹上的价值 `MSE / R² / AUC / ECE`、均值偏差平方与去均值方差拆分、政治/科学败局倒数 10 步乐观偏差；以及锁权后一次性只读 `bc_holdout` 校准参照。

5. **事前通过门槛与分支裁决规则**：
   - **通过门（满足全部 4 项 → 报请用户批准进入 Phase 2b）**：
     1. **等墙钟直接互打（`V2-96 vs B0`，2,048 副）**：`V2-96` 得分率 **`> 50.0%` 且 95% 下界 `> 50.0%`**；
     2. **等墙钟 `OneStep` 主检（2,048 副）**：`ΔScore(V2-96 - B0) ≥ +2.0 pp` 且 95% 下界 **`> 0`**，且双席均无显著退步（任一席上界不低于 `0`）；
     3. **非回归与防守护栏**：对 `Strategist`、`TunedGreedy`、`Greedy` 均无显著退步（95% 上界 `> -2.0 pp`），且 `OneStep` 可避免漏防率不显著恶化（期望上界 `< 0`）；
     4. **工程稳定性**：全程零 NaN/Inf/OOM、每批 `behavior_error ≤ 5e-4`、活动显存跨 200+ 批无失控增长、所有评测局 100% 重放无规则差异。
   - **混合结果分支**：若等批数 `V2-96` 显著优于 `B0`，但 60 分钟等墙钟因吞吐未拉满而持平，停在评审点分析 30→60 分钟斜率与单步更新优化空间，决定是否拉长墙钟或先做更新加速。
   - **失败止损分支**：若即使在等批数下 `V2-96` 仍未在 PPO 中胜过 `B0`，停止推进 Phase 2b/3，聚焦排查 PPO 专属问题（如熵系数、学习率、价值与策略共享 `ResMLP(384)` 主干干扰）。
   - 完成后封存 `phase2a-ppo/README.md`、`results/`、`evidence.sha256` 并停在评审点，向「训练监督」发送 `question` 汇报，等待复核裁决。

### 5.2.5 Phase 2b · `V2-96` 价值头与短期悬崖预警单变量升级（2026-12-24 用户已批准启动）

Phase 2a（`artifacts/restart-s3/arch-v2/phase2a-ppo/`）已证实 `V2-96` 全面压制旧架构 `B0`（60 分钟互打 `79.08%`、`OneStep` `56.16% vs 33.54%` / `+22.62 pp`、`TunedGreedy +40.01 pp`、`Greedy +25.39 pp`、`Strategist v12 +14.99 pp`），但同时暴露了三大精确病灶：① 对 `OneStep` 的 `91.4%` 败局集中在政治（`982`）与科学（`658`），对 `Strategist v12` 仅 `18.51%`；② `V2-96` 在政治/科学死前 10 步仍有 `54.17%` / `46.69%` 给出正估值，且 `bc_holdout` `AUC` 虽跃升至 `0.6681` 但 `R² = -0.071` 仍负；③ 60 分钟均值 `18.338 s/批` 使预算内落于第 `196` 批（独立 `197` 批），差 3 批满字面 `200` 批工程覆盖。**Phase 2b 保持 `V2-96` 编码器、实体主干、指针动作头与混合对手池完全不变，仅在训练侧零推理代价地升级价值头与终局/悬崖监督，并在 70 分钟（`4,200 s`）等墙钟下同步闭环 `≥ 200` 批工程覆盖。**

1. **基线、隔离目录与全新互斥种子域**：
   - **严格锁定基线**：沿用 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`、`pyspiel.so`（`755aa9bc...`）、`libarch_export.so`（`b4f7a839...`）、`schema 1` / `action 1` / `state 11` 与 `EncodeStructuredView`（`4.72 µs`）；严禁修改前序封存目录（`phase0/`、`phase0-bcd/`、`phase1/`、`phase1-v22/`、`phase2a-ppo/`）或任何仓库跟踪文件，严禁自动 `git commit`。
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase2b-value/`（下设 `2b-0/`、`2b-0b/` 与 `2b-1/` 独立不可变封存）。
   - **全新专属互斥种子域**（400 万容量区间 **`[2026434000000, 2026438000000)`**，启动前须对全 7 棵工作树与全部既有登记区间做全量两两互斥核验，冲突即停）：
     - **正式训练发牌域（两臂同序共享，起点偶数）**：`[2026434000000, 2026436000000)`；
     - **2b-0 4 批混合池小试准入域**：`[2026436000000, 2026436100000)`；
     - **2b-1 全量离线配对评测域（各对手与各里程碑互不重叠，继续移除 `Random`）**：
       - 70 分钟主终点 `OneStep`（`2,048` 副换座 = `4,096` 局/臂）：`[2026436100000, 2026436102048)`；
       - 70 分钟主终点 `V2-96-VC vs V2-96-Base` 直接互打（`2,048` 副换座 = `4,096` 局）：`[2026436110000, 2026436112048)`；
       - 70 分钟主终点 `Strategist v12`（`9c3304c33e33df49`，`1,024` 副换座 = `2,048` 局/臂）：`[2026436120000, 2026436121024)`；
       - 70 分钟主终点 `TunedGreedy-S1`（`1,024` 副换座 = `2,048` 局/臂）：`[2026436130000, 2026436131024)`；
       - 70 分钟主终点 `Greedy`（`1,024` 副换座 = `2,048` 局/臂）：`[2026436140000, 2026436141024)`；
       - 35 分钟中点轨迹诊断（`OneStep` `1,024` 副 + 直接互打 `1,024` 副）：`[2026436150000, 2026436160000)`；
       - 等批数对齐诊断（若两臂 70 分钟批数不同：`OneStep` `1,024` 副 + 直接互打 `1,024` 副）：`[2026436160000, 2026436170000)`。
   - **数据隔离铁律**：全程严禁读取 `bc_train`、`Validation`、`Test`；仅在两臂权重全部锁定后，允许在已封存的 `value-headroom-v2` `bc_holdout` 面板（`277` 局 / `91` 组 / `34,024` 行）上做一次只读同局面校准对比（显式披露 `1e68559` vs `8cb5e74` 引擎差异与零人类训练数据）。

2. **严格单变量 2 臂设计与精确数学定义**：
   - **共享底座与同源初始化**：两臂均为纯随机初始化（零 BC / 零 BGA），使用完全相同的 `V2-96` 编码器、实体主干与指针策略头；**强制在 `seed = 20261216` 下先初始化共享的 `V2-96` 主干与策略头（两臂起始主干与策略权重逐字节相等），再初始化各自 RL 头**，彻底消除初始权重随机噪声。
   - **控制臂 `V2-96-Base`**：与 Phase 2a 逐项一致（标量 `tanh(Linear(384, 1))` + `0.5 * MSE` + 默认 `TerminalHeads(False, False)` 5 类终局与全量 45 档分差，无悬崖头）。
   - **实验臂 `V2-96-VC`（三项零推理代价的训练侧价值/悬崖升级，合计仅增 `10,780` 参数 = `+0.62%`）**：
     1. **21-bin HL-Gauss 分布价值头**：
        - 将 `value` 头替换为 `value_logits = nn.Linear(384, 21)`（零初始化偏置），固定 FP32 桶中心 $c_k = -1.0 + 0.1 k$（$k=0,\dots,20$，桶宽 $\Delta = 0.1$）、桶边界 $e_k = -1.05 + 0.1 k$（$k=0,\dots,21$）、平滑宽度 $\sigma = 0.75\Delta = 0.075$。
        - 标量估值（供 GAE、采样、行为复算与离线校准复用）：$V(h) = \sum_{k=0}^{20} c_k \cdot \operatorname{softmax}(\text{value\_logits}(h))_k \in [-1, 1]$。
        - 目标分布构造（对 GAE 回报目标 $y = \operatorname{clamp}(V_{\text{old}} + \hat{A}, -1.0, +1.0)$ 采用**尾概率归入端点桶**的精确公式，恒保 $\sum_{k=0}^{20} q_k = 1$ 且无除法稳定性风险）：
          $$\Phi_j = \frac{1}{2}\!\left(1 + \operatorname{erf}\!\left(\frac{e_j - y}{\sigma\sqrt{2}}\right)\right), \quad q_0 = \Phi_1, \quad q_k = \Phi_{k+1} - \Phi_k\;(1 \le k \le 19), \quad q_{20} = 1 - \Phi_{20}$$
        - 损失项：$L_{\text{hl}} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{k=0}^{20} q_{i,k}\log\operatorname{softmax}(\text{value\_logits}_i)_k$，权重 **`vf_hl_coef = 0.25`**（**2026-12-24 经 `2b-0` 实测修订**：初版 `1.0` 仅按逐行独立假设估计 `h_global` 范数比 `1.007×`，但在 4,096 行小批下 21 桶分布误差的跨行相干均值叠加 `pool(z, h)` 非零均值，使 `u=1` 参数梯度达 `8.61`（`Base` 的 `2.93×`），`u=4` 升至 `15.78`（均范数 `21.92`，`base.global_net.0.weight` 占总梯度平方 `94.71%`、`51/51` 小批 `value_projection = 1.018–1.043`、全局裁剪缩放被压至 `0.0266` 导致策略/辅助头与 `value_logits` 同步饥饿、`b4` 批内 `value_mse` 震荡停滞）；下调至 `0.25` 后 `u=1` 价值参数梯度折算至 `~2.15`（对齐 `Base` `2.94`）、`h_global` 价值/策略/终局/分差梯度回到同量级；同步记录去目标熵后的 $D_{\text{KL}}(q\|p)$、标量 `value_mse` 与预测分布标准差 $\sigma_p(h)$）。
     2. **4 维短期悬崖预警辅助头（严格仅作终局后训练目标，绝不进入推理输入）**：
        - 新增训练头 `cliff = nn.Linear(384, 4)`；损失为 `L_cliff = F.binary_cross_entropy_with_logits(cliff_logits, cliff_targets)`（对批次与 4 维取均值），权重 **`cliff_coef = 0.1`**。
        - **精确确定性标签定义（零额外推演、零隐情泄露、C++ 与独立 Python 重放须逐位一致）**：
          对已结束对局的全部玩家决策序列 $d_0, \dots, d_{T-1}$（不含机会节点，含双席与强制/支付决策），记 $S_m$ 为执行动作 $a_m$ 并解完所有紧随机会节点后的盘面（即 $m < T-1$ 时为决策 $d_{m+1}$ 的盘面，$m = T-1$ 时为终局盘面）。对第 $k$ 个决策（行动方 `me = seat(d_k)`、对手 `rival = 1 - me`，军事方向符号 `dir = +1 if me == game_start_player else -1`，严格对齐 `seven_wonders_duel.cc:743-753`），扫描随后 6 步玩家行动窗口 $m \in [k, \min(k + 5, T - 1)]$ 内的结果状态 $S_m$：
          - `w[0]`（`rival_political_cliff_6`）：存在 $S_m$ 满足 `halls[rival] >= 5` 或（终局且 `reason == political` 且 `returns[rival] == +1`）；
          - `w[1]`（`rival_science_cliff_6`）：存在 $S_m$ 满足 `distinct_science[rival] >= 5` 或（终局且 `reason == science` 且 `returns[rival] == +1`）；
          - `w[2]`（`rival_military_cliff_6`）：存在 $S_m$ 满足 `dir * conflict_position <= -7` 或（终局且 `reason == military` 且 `returns[rival] == +1`）；
          - `w[3]`（`own_early_win_6`）：$T - 1 \le k + 5$ 且终局满足 `reason ∈ {military, science, political}` 且 `returns[me] == +1`。
     3. **分座 9 类终局头 + 掩码民事分差头（复用仓库已验证的 `TerminalHeads(seat_outcomes=True, scoring_margin=True)`）**：
        - `outcome = nn.Linear(384, 9)` 区分 `(military/science/political/civilian × win/loss) + draw`（权重 `0.1`）；
        - `margin = nn.Linear(384, 45)` 严格沿用 [tools/ai/ladder/model.py:157-161](../../../tools/ai/ladder/model.py#L157-L161) 与 [terminal_heads.py:51-64](../../../tools/ai/ladder/terminal_heads.py#L51-L64) 的掩码口径（仅民事计分终局及非双科学平局贡献分差损失，保持全批次行分母，权重 `0.1`），停止在政治/科学暴毙局强行灌输民事分差噪声。
   - **完全共享的 PPO 排程与工程纪律（与 Phase 2a 完全一致）**：
     - 混合池每批 `2,560` 局（`1,280` 自博弈 + `640` 历史快照 `snapshot_every=16` + `10 OneStep` + `316 Greedy` + `314 TunedGreedy-S1`），`epochs=4`、`minibatch=4096`（保留尾批）、`gamma=1.0`、`gae_lambda=0.95`、`clip=0.2`、`ent_coef=0.03`、`Adam(lr=3e-4, eps=1e-5, fused=True)` 200 万局线性衰减至 `3e-5`、`grad_clip=0.5`；
     - 100% 严格 IEEE FP32（`matmul + conv` 均无 TF32/BF16/AMP）、每批行为复算 `behavior_error ≤ 5e-4`、固定单 CUDA 捕获流、复用 `32,768` 对齐预分配行缓冲（初始 `294,912` 行）、禁用 >96/128 块 CUDA `uint8` 拼接、固定 18 核 `0-3,5-13,15-19` 与空载监控。

3. **分步执行与 70 分钟闭环排程**：
   - **步骤 2b-0 · 4 批混合池小试准入与梯度平衡核验（已完成并不可变封存于 `2b-0/`）**：
     - 在 `[2026436000000, 2026436100000)` 上对 `V2-96-Base` 与 `V2-96-VC`（初版 `vf_hl_coef=1.0`）各跑 `4` 批混合池 PPO（`snapshot_every=2`）。
     - 全部功能、隐情（`2,303` 组 `max_diff=0`、`72/72` 正对照）、`20,480` 局重放与 4 维悬崖标签（误差 `0`）、显存（活动极差 `0.000 MiB`）与墙钟比（`1.0127×`）门禁均已通过；同时成功截获 `vf_hl_coef=1.0` 下的梯度失衡与全局裁剪饥饿风险，停止放行 `2b-1`。
   - **步骤 2b-0b · `vf_hl_coef = 0.25` 单变量 4 批复核（短停止点，独立封存于 `2b-0b/`，保留 `2b-0/` 完全不动）**：
     - 仅改单一系数 `vf_hl_coef: 1.0 → 0.25`，其余架构、超参、`σ=0.075`、初始共享/全参数指纹（`b3cb22fd...` / `2b687f99...`）与 4 批小试发牌 `[2026436000000, 2026436010240)` 均与 `2b-0` 逐项一致；仅跑 `V2-96-VC`（对照已封存的 `2b-0` `V2-96-Base` 与 `VC(1.0)`）。
     - 复核门槛：① `b4` 裁剪前总参数梯度范数回落至健康区间（目标 `≤ 8.0`、无持续发散）且平均裁剪缩放恢复（目标 `≥ 0.08`）；② `b4` 冻结 51 个小批的 `value_projection` 中位数 `< 0.90`（无全批 `> 1.0` 反向压制）；③ `b4` 批内 `ep1→ep4` 的 `hl_kl` 与 `value_mse` 持续稳定下降而非震荡回弹；④ `behavior_error ≤ 5e-4`、零 NaN/Inf/OOM/retries、活动显存极差 `0.000 MiB`、重放/GAE/标签误差 `0`。完成后立即停下向「训练监督」发 `question` 汇报，复核通过后放行 `2b-1`。
   - **步骤 2b-1 · 70 分钟（`4,200 s`）等墙钟正式训练与全量离线评测（封存于 `2b-1/`）**：
     - 先跑 `V2-96-VC` 至累计有效墙钟首次跨过 `4,200.0 s`（严格取 `cum_train_wall_s ≤ 4,200.0 s` 最后已完成批 $N_{VC}$，并记录 `≤ 2,100.0 s` 的 35 分钟中点批；按 `18.3–19.0 s/批` 预计覆盖 `~220–230` 批，稳跨 `≥ 200` 批工程覆盖线），随后空载准入跑 `V2-96-Base` 至 `4,200.0 s`（同步在精确批号 $N_{VC}$ 留存权重，如 $N_{Base} < N_{VC}$ 则反查快照对齐）。
     - 锁权后在 `[2026436100000, 2026436170000)` 执行全量配对评测（10,000 次发牌聚类 Bootstrap，种子 `20261216`，温度 1 无搜索，100% 重放与漏防审计），并完成**同局面价值交叉校准**（除各自轨迹外，在锁权后一次只读 `bc_holdout` 同局面上对比 `V2-96-VC` vs `V2-96-Base` 的 `MSE / R² / AUC / ECE`、偏差平方/居中方差拆分、政治与科学败局末 10 步乐观占比，并附 `V2-96-VC` 4 维悬崖头 AUC/Brier 与分布方差诊断）。

4. **事前判定与分支规则（70 分钟等墙钟主终点）**：
   - **全面采纳 `V2-96-VC` 作为 Phase 3 底座**须满足：
     1. **实战收益与非回归**：直接互打（`2,048` 副）不劣于基线（95% 上界 `> 50%`），且在 **`直接互打`（下界 `> 50%`）、`OneStep`（`Δ ≥ +1.5 pp` 且下界 `> 0`）或 `Strategist v12`（`Δ ≥ +2.0 pp` 且下界 `> 0`）** 中至少一项显著胜出；对全部四规则对手无显著退步（95% 上界 `> -1.5 pp`），`OneStep` 可避免漏防不恶化（下界 `≤ 0`）；
     2. **价值与悬崖校准改善**：在 `OneStep` 政治或科学败局末 10 步显著压低正估值乐观占比（95% 上界 `< 0`）或显著压低政治+科学合并败率，**和/或**在锁权后只读 `bc_holdout` 同局面上显著降低 `MSE`（提升 `R²`，`ΔMSE` 上界 `< 0`）；
     3. **工程与 200 批闭环门禁**：两臂预算内独立批次数均 **`≥ 200`**（同时透明报告单进程最长连续合格批）、零 NaN/Inf/OOM/retries、`behavior_error ≤ 5e-4`、释放后活动显存极差 `0.000 MiB`、全量评测与 4 维悬崖标签重放误差为 `0`。
   - **价值专精分支（待评审）**：若 `V2-96-VC` 实战持平但价值校准与乐观偏差显著改善，仍具备极高的 Phase 3 搜索底座价值，停在评审点裁决采纳；若实战显著退步，则停在评审点依据 `||∇_{h_global}||` 诊断梯度权重与三项组件拆分。
   - 完成后封存 `phase2b-value/README.md`、`results/`、`evidence.sha256` 并停在评审点，向「训练监督」发送 `question` 汇报，未经批准不得进入 Phase 3 或提交代码。

### 5.2.6 Phase 2b-2 · 去 HL-Gauss 轻量辅助头消融（2026-12-24 用户已批准启动）

Phase 2b-1（`artifacts/restart-s3/arch-v2/phase2b-value/`，已按实战显著退步结项并保留 `V2-96-Base`）完成了 `≥ 200` 批零漂移工程闭环（`Base` 225 批、对 `OneStep 57.57%` / `Strategist v12 22.41%`，`0.000 MiB` 活动显存极差），同时暴露了 `V2-96-VC` 实战退步（互打 `34.14%`、`OneStep -12.52 pp`、`v12 -7.67 pp`、`bc_holdout AUC -0.0366`）的主导根因：**21 桶窄高斯 HL-Gauss（`σ = 0.075`、`vf_hl_coef = 0.25`）在 4 轮 PPO 内暴力背诵单批噪声（`u100–u225` 批内 `value_mse` 从 `0.189` 骤降至 `0.0176`，反致跨批 `old_value_mse` 恶化至 `0.793–0.852`），且不可衰减的 `hl_kl`（`0.62 → 0.71`）使中/终点价值梯度投影维持在 `0.854 / 0.809`（`Base` 为 `0.214 / 0.170`）、全局裁剪缩放压低至 `0.202 / 0.456`（`Base` 为 `0.630 / 0.817`），持续饿死策略更新**；而 4 维悬崖头预测 AUC 高达 `0.975–0.997` 且对 `h_global` 梯度仅 `28.4 × 10⁻⁶`。**Phase 2b-2 彻底移除 HL-Gauss，在完全保留 `V2-96-Base` 标量 `tanh` 价值头（`0.5 * MSE`）与相同初始权重的基础上，单测「分座 9 类终局 + 掩码民事分差 + 新版换手轮次 `H = 6` 悬崖预警头」的纯净增益。**

1. **基线、隔离目录与全新互斥种子域**：
   - **严格锁定基线**：沿用 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`、`pyspiel.so`（`755aa9bc...`）、`libarch_export.so`（`b4f7a839...`）、`schema 1` / `action 1` / `state 11` 与 `EncodeStructuredView`；严禁修改前序封存目录（`phase0/`、`phase0-bcd/`、`phase1/`、`phase1-v22/`、`phase2a-ppo/`、`phase2b-value/`）或任何仓库跟踪文件，严禁自动 `git commit`。
   - **默认内置 `2b-1` 零漂移恢复初始化**：自起始代码起直接采用经 `2b-1-resume-diag` 实证的恢复初始化顺序（先建 `Slots(net)`，再在既有捕获流 `slots.stream` 上执行 `opt.load_state_dict` 并 `synchronize()`），同时严格保留 `limits.py` 的 ±1 字节活动显存零漂移硬停红线。
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase2b-aux/`（下设 `2b-2-0/` 4 批准入小试与 `2b-2-1/` 70 分钟正式双臂对照，均独立不可变封存）。
   - **全新专属互斥种子域**（400 万容量区间 **`[2026438000000, 2026442000000)`**，启动前须对全 7 棵工作树与全部既有登记区间——含 `phase2b-value` 的 `[2026434000000, 2026438000000)`——做全量两两互斥核验，冲突即停）：
     - **正式训练发牌域（两臂同序共享，起点偶数）**：`[2026438000000, 2026440000000)`；
     - **`2b-2-0` 4 批小试准入域**：`[2026440000000, 2026440100000)`；
     - **`2b-2-1` 全量离线配对评测域（无 `Random`，5 组主终点满配 + 2 组轻量 512 副轨迹诊断）**：
       - 70 分钟主终点 `OneStep`（`2,048` 副换座 = `4,096` 局/臂）：`[2026440100000, 2026440102048)`；
       - 70 分钟主终点 `V2-96-Aux vs V2-96-Base` 直接互打（`2,048` 副换座 = `4,096` 局）：`[2026440110000, 2026440112048)`；
       - 70 分钟主终点 `Strategist v12`（`9c3304c33e33df49`，`1,024` 副换座 = `2,048` 局/臂）：`[2026440120000, 2026440121024)`；
       - 70 分钟主终点 `TunedGreedy-S1`（`1,024` 副换座 = `2,048` 局/臂）：`[2026440130000, 2026440131024)`；
       - 70 分钟主终点 `Greedy`（`1,024` 副换座 = `2,048` 局/臂）：`[2026440140000, 2026440141024)`；
       - 35 分钟中点轻量诊断（`OneStep` `512` 副 + 直接互打 `512` 副）：`[2026440150000, 2026440160000)`；
       - 等批数轻量诊断（若两臂 70 分钟批数不同：`OneStep` `512` 副 + 直接互打 `512` 副）：`[2026440160000, 2026440170000)`。
   - **数据隔离铁律**：全程严禁读取 `bc_train`、`Validation`、`Test`；仅在两臂权重锁定后，在封存 `value-headroom-v2` `bc_holdout` 面板（`277` 局 / `91` 组 / `34,024` 行）上执行一次只读同局面校准对比（显式披露 `1e68559` vs `8cb5e74` 引擎差异与零人类训练数据）。

2. **严格双臂消融设计与精确数学定义**：
   - **同源初始化（含标量价值头逐字节一致）**：两臂均为纯随机初始化（零 BC / 零 BGA），**在 `seed = 20261216` 下先初始化完全共享的 `V2-96` 编码器、实体主干、指针策略头与标量 `value = nn.Linear(384, 1)` 价值头（两臂起始主干、策略头及标量价值头参数均逐字节相等）**，随后再初始化各自辅助头（`outcome / margin / cliff`）。
   - **控制臂 `V2-96-Base`**：与 Phase 2a / 2b-1 的 `V2-96-Base` 逐项一致（标量 `tanh(Linear(384, 1))` + `0.5 * F.mse_loss(v, old_value + adv)` + `TerminalHeads(False, False)` 5 类终局 `0.1` + 全量 45 档分差 `0.1`，无悬崖头）。
   - **实验臂 `V2-96-Aux`（砍掉 HL-Gauss，仅增 `3,080` 参数 = `+0.18%`，零推理开销）**：
     1. **标量价值头与损失与 `Base` 逐项完全一致**：保留 `value = nn.Linear(384, 1)` + `tanh` + `0.5 * F.mse_loss(v, old_value + adv)`（无 HL-Gauss，无回报截断差异）。
     2. **分座 9 类终局头 + 掩码民事分差头**：复用 `TerminalHeads(seat_outcomes=True, scoring_margin=True)`：`outcome = nn.Linear(384, 9)`（权重 `0.1`），`margin = nn.Linear(384, 45)` 严格沿用 [tools/ai/ladder/model.py:157-161](../../../tools/ai/ladder/model.py#L157-L161) 掩码口径（仅民事终局与非双科学平局贡献分差损失，保持全批次行分母，权重 `0.1`）。
     3. **4 维换手轮次悬崖预警头（`H = 6` 连续同席行动段，零推理输入、零隐情泄露）**：
        - `cliff = nn.Linear(384, 4)`，损失 `0.1 * F.binary_cross_entropy_with_logits(cliff_logits, cliff_targets)`（批次与 4 维取均值）。
        - **精确确定性标签定义（严格实现 §5.3 的连续同席行动段 `H = 6`，即 3 个完整攻防来回；显式命名 `*_t6` 与 `2b-1` 的 `6-ply` 严格区分）**：
          对已结束对局的全部玩家决策序列 $d_0, \dots, d_{T-1}$（不含机会节点，含双席与强制/支付决策；$S_j$ 为执行 $a_j$ 并解完紧随机会节点后的盘面），按行动方切换（`actor[i] != actor[i-1]`）将下标 $0 \dots T-1$ 划为连续同席行动段 $R_0, \dots, R_{M-1}$，记段 $r$ 的排他尾下标为 $\text{end}(r)$（$\text{end}(M-1)=T$），决策 $k$ 所属段为 $s = \text{seg}(k)$（`me = actor(R_s)`、`rival = 1 - me`、军事方向 `dir = +1 if me == game_start_player else -1`）。定义扫描排他上界 $E(k) = \text{end}(\min(M - 1, s + 5))$，在窗口 $j \in [k, E(k))$ 内检查 $S_j$：
          - `w[0]`（`rival_political_cliff_t6`）：存在 $S_j$ 满足 `halls[rival] >= 5` 或（$j = T - 1$ 且 `reason == political` 且 `winner == rival`）；
          - `w[1]`（`rival_science_cliff_t6`）：存在 $S_j$ 满足 `distinct_science[rival] >= 5` 或（$j = T - 1$ 且 `reason == science` 且 `winner == rival`）；
          - `w[2]`（`rival_military_cliff_t6`）：存在 $S_j$ 满足 `dir * conflict <= -7` 或（$j = T - 1$ 且 `reason == military` 且 `winner == rival`）；
          - `w[3]`（`own_early_win_t6`）：$E(k) = T$（即 $M - 1 \le s + 5$）且 `reason ∈ {military, science, political}` 且 `winner == me`。
          - 当窗口内无连动（每段长度 1）时，该定义严格退化为 `6-ply`；遇到议事厅多放块或奇迹连动时自动按完整换手轮次扩展，彻底消除连动吞窗盲区。
   - **完全共享的 PPO 排程与工程纪律**：与 `2b-1` 逐项一致（混合池 `2,560` 局/批、`epochs=4`、`minibatch=4096` 保留尾批、`gamma=1.0`、`gae_lambda=0.95`、`clip=0.2`、`ent_coef=0.03`、`Adam(lr=3e-4→3e-5/2M, eps=1e-5, fused=True)`、`grad_clip=0.5`、100% IEEE FP32、`behavior_error ≤ 5e-4`、固定单 CUDA 捕获流与 18 核 `0-3,5-13,15-19`、空载监控）。

3. **分步执行与短停止点**：
   - **步骤 `2b-2-0` · 4 批小试准入与新版换手标签/梯度核验（短停止点，独立封存于 `2b-2-0/`）**：
     - 在 `[2026440000000, 2026440010240)` 上对 `V2-96-Aux` 与 `V2-96-Base` 各跑 `4` 批混合池 PPO（`snapshot_every=2`）。
     - 必过准入门槛：① 起始共享参数（主干 + 策略头 + 标量 `value` 头）逐字节一致；② 全量隐情换位 `max_diff == 0` 及正对照全过；③ `H = 6` 换手悬崖标签的定向单测（覆盖无连动退化至 `6-ply`、单方多步连动计 1 段、己方/对手连动绝杀边界）与全量 `20,480` 局 C++/独立 Python 重放误差为 `0`；④ `u1 / u4` 冻结梯度与批内 4 轮曲线验证 `V2-96-Aux` 无价值/辅助头梯度劫持（`grad_norm`、`mean_clip_factor`、`value_projection` 与 `Base` 同量级健康跟踪）；⑤ 释放后活动显存极差 `0.000 MiB`、`behavior_error ≤ 5e-4`、零 NaN/Inf/OOM/retries、墙钟比 `Aux/Base ≤ 1.05×`，且第 4 批断点往返零漂移复测通过。完成后立即停下向「训练监督」发 `question` 汇报，复核通过后放行 `2b-2-1`。
   - **步骤 `2b-2-1` · 70 分钟（`4,200 s`）等墙钟正式双臂对照与离线评测（独立封存于 `2b-2-1/`）**：
     - 先跑 `V2-96-Aux` 至累计有效墙钟首次跨过 `4,200.0 s`（取 `≤ 4,200.0 s` 最后完整批 $N_{\text{Aux}}$ 与 `≤ 2,100.0 s` 中点批），再跑 `V2-96-Base` 至 `4,200.0 s`（保留等批数 $\min(N_{\text{Aux}}, N_{\text{Base}})$ 权重）；保留 `u1, u4, u16, mid, final` 五节点冻结梯度复核。
     - 锁权后在 `[2026440100000, 2026440170000)` 执行全量换座配对评测（10,000 次发牌聚类 Bootstrap，种子 `20261216`，温度 1 无搜索，100% 轨迹重放、漏防审计与 `H = 6` 换手悬崖标签双路径复算），并在锁权后执行一次只读 `bc_holdout` 同局面校准对比（附 `V2-96-Aux` 4 维 `H = 6` 换手悬崖 AUC/Brier 诊断，明确标注与 `2b-1` 窗口定义不同）。

4. **事前判定与分支规则（70 分钟等墙钟主终点）**：
   - **全面采纳 `V2-96-Aux` 作为 Phase 3 底座**：
     1. **实战胜出与非回归**：直接互打（`2,048` 副）95% 上界 `> 50%`，且在 **`直接互打`（下界 `> 50%`）、`OneStep`（`Δ ≥ +1.5 pp` 且下界 `> 0`）或 `Strategist v12`（`Δ ≥ +2.0 pp` 且下界 `> 0`）** 中至少一项显著胜出；四名规则对手均无显著退步（95% 上界 `> -1.5 pp`）；`OneStep` 可避免漏防差下界 `≤ 0`；
     2. **工程与梯度健康门禁**：两臂预算内独立批次数均 `≥ 200`、零 NaN/Inf/OOM/retries、`behavior_error ≤ 5e-4`、释放后活动显存极差 `0.000 MiB`、全量训练与评测轨迹/GAE/`H=6` 换手标签重放误差为 `0`，且透明报告冻结价值投影与末 16 批裁剪缩放对比。
   - **平手辅助头分支（待评审）**：若 `V2-96-Aux` 实战与 `Base` 统计持平（互打上界 `> 50%` 且四规则对手无显著退步、漏防不恶化），同时在 `OneStep` 政治/科学败局末 10 步校准或只读 `bc_holdout` 同局面 `MSE/AUC` 上显著改善，且 `H = 6` 换手悬崖 AUC 扎实、无速度或梯度裁剪代价，则停在评审点裁决是否携带 `V2-96-Aux` 进入 Phase 3；若实战显著退步，则结项并锁定纯 `V2-96-Base` 进入 Phase 3。
   - 完成后封存 `phase2b-aux/README.md`、`results/`、`evidence.sha256` 并停在评审点，向「训练监督」发送 `question` 汇报，未经批准不得进入 Phase 3 或提交代码。

### 5.2.7 Phase 2c · `V2-96-Aux-Fast` 极速训练基建冲刺（2026-12-24 用户已批准启动，目标 `≥ 2×` 吞吐）

Phase 2b-2（`artifacts/restart-s3/arch-v2/phase2b-aux/`）证实：移除 HL-Gauss 后，`V2-96-Aux`（标量 `tanh` 价值 + `0.5 * MSE` + `TerminalHeads(True, True)` + `H = 6` 换手悬崖头）在几乎零训练开销（`1.0016×`）与零推理代价下，将 `Strategist v12` 漏防显著压低 `-3.125 pp`、`v12` 估值 MSE 降 `-0.2559`、`OneStep` 偏差近乎归零（`+0.0095`）、真人 277 局 ECE 降 `-0.0258`，且三组实战点估计全面领先（互打 `50.90%`、`OneStep 59.77%`、`v12 23.14%`）。**进入 Phase 3 搜索蒸馏前，用户批准先做一轮纯粹的训练速度基建冲刺，将 `V2-96-Aux` 单批耗时从当前 `18.69 s/批`（采集 `9.17 s` + PPO `8.58 s` + 行为复算 `0.81 s` + 刷盘 `0.12 s`）压低至目标 `≤ 9.35 s/批`（`≥ 2.0×` 吞吐），并严格通过数值精度、零漂移与等批数实战等价验收。**

1. **基线、隔离目录与全新互斥种子域**：
   - **严格锁定基线**：沿用 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`、`pyspiel.so`、`libarch_export.so`、`schema 1 / action 1 / state 11`、`V2-96-Aux` 网络结构与 `H = 6` 换手悬崖定义；严禁修改前序封存目录（`phase0/` 至 `phase2b-aux/`）或任何仓库跟踪文件，严禁自动 `git commit`。
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase2c-speed/`（下设 `2c-0/` 基准测试与精度/重叠准入、`2c-1/` 224 批生产验收与等批数实战等价对照，独立不可变封存）。
   - **全新专属互斥种子域**（400 万容量区间 **`[2026442000000, 2026446000000)`**，启动前须对全 7 棵工作树与含 `phase2b-aux` 在内的全部既有区间做两两互斥核验，冲突即停）：
     - **`2c-1` 正式训练发牌域（224 批 = 573,440 局）**：`[2026442000000, 2026444000000)`；
     - **`2c-0` 基准与多档精度/重叠小试准入域**：`[2026444000000, 2026444100000)`；
     - **`2c-1` 精简强对手配对评测域（长期常态口径：移除 `Random`、`Greedy`、`TunedGreedy-S1`，仅保留互打、`OneStep`、`Strategist v12` 与锁权后一次只读 `bc_holdout`）**：
       - `OneStep`（`1,024` 副换座 = `4,096` 局，含全量一手漏防穷举）：`[2026444100000, 2026444101024)`；
       - `Direct H2H`（`V2-96-Aux-Fast u0224` vs 封存 `2b-2-1 V2-96-Aux u0224`，`1,024` 副换座 = `2,048` 局）：`[2026444110000, 2026444111024)`；
       - `Strategist v12`（`9c3304c33e33df49`，`512` 副换座 = `2,048` 局，含全量一手漏防穷举 + `128` 局二次全搜索核验）：`[2026444120000, 2026444120512)`。
   - **数据隔离铁律**：全程严禁读取 `bc_train`、`Validation`、`Test`；`2c-1` 仅在锁权后读取一次封存 `bc_holdout`（277 局）核验价值与 `*_t6` 校准无退步。

2. **四大实测提速杠杆（分档剥离测试，拒绝黑盒叠加）**：
   - **杠杆 A · GB10 Tensor Core 精度升级（在 `2c-0` 同发牌对比 4 档，用实测数据择优）**：
     - `P0`：现行严格 `IEEE FP32` 锚点（`NVIDIA_TF32_OVERRIDE=0`）；
     - `P1`：**全链路 `TF32`**（开启 `matmul.fp32_precision='tf32'` 与 `cudnn.conv.fp32_precision='tf32'`，权重、优化器、损失、`log_softmax` 保持 FP32；前序 Phase 1 已实测 `H3+TF32` 监督 NLL 差仅 `-0.000047`）；
     - `P2`：**混合精度（推理 `TF32` + PPO 前反向 `BF16` autocast 且保留头/打分/`log_softmax`/损失/Adam 为 FP32）**，避开 Phase 1 暴露的 `BF16` 候选头批量漂移，同时吃满 GB10 BF16 Tensor Core 的 PPO 反向吞吐；
     - `P3`：**推理+PPO 主干 `BF16` autocast（仅头/损失/Adam 为 FP32）**（仅当精度门禁通过时考虑）。
     - **精度门禁（`2c-0` 必过）**：① 相对 `P0` 同权重单批前向行为误差透明报告（`TF32` 推理目标 `max |Δlogp| ≤ 3e-3`、`mean ≤ 2e-4`、`max |ΔV| ≤ 1e-3`；若超过则不得放行全 BF16 推理）；② 连续 4 批（及 16 批稳定性探针）下，训练曲线（`approx_kl`、`entropy`、`grad_norm`、`pre_value_mse`、`old_value_mse`、`cliff_t6`）与 `P0` 保持健康一致，零 NaN/Inf/梯度爆炸。
   - **杠杆 B · 历史对手多桶 CUDA Graph 重放与尾批并发消除（攻克 `collect_and_pack` `9.17 s`）**：
     - 改造 `layout22.py` 的 `Tower.dispatch`：在单一固定捕获流上为常用行桶（如 `{64, 128, 256, 512}`，具体由实测帧长分布定）捕获固定形状 `global_net` 图，推理时将不足桶宽的 `tower` 输入零填充至最近上界桶后重放再切片 `[:q.n]`（因 `Tower.network` 严格逐行独立，数学零误差、零显存漂移），将历史对手图重放从 **`0` 次** 提至接近 `100%`；
     - 消除 `mix.py` 串行逐组等待 128 局历史快照尾局的 CPU 空转（如采用双历史权重槽或预启动下一历史组，保留固定地址池与确定性发牌/随机流）。
   - **杠杆 C · PPO 零搬运打包 + 分层行为核验 + 异步落盘（攻克杂项开销 `~1.3 s/批`）**：
     - 消除 `learner.py` 每小批 `ix.cpu().numpy()` 往返与重复张量分配，复用预分配 GPU 索引与 `arrange()` 缓冲；
     - 全批 `behavior()`（原 `0.81 s/批`）改为 `u1, u4, u16`、全部 `16` 倍数快照批及断点恢复批执行全量核验，其余批执行单小批（`4,096` 行）快速门禁抽检；
     - 轨迹与权重刷盘移入后台异步写线程（在下一批存盘前严格 join 同步并保留原子 rename + `fsync`）。
   - **杠杆 D · 双缓冲异步采集 / PPO 重叠（`lag = 1` 流水线，攻克 CPU/GPU 串行空闲）**：
     - 预分配双份固定地址 `BatchBuffers`（`bank[0], bank[1]`）与冻结推理权重槽，在主线程跑 `PPO(u)` 的同时后台流水线采集 `collect(u+1)`（`lag = 1` 时 PPO 重要性采样比率天然修正单批滞后）。
     - **强制拆层对比**：`2c-0` 必须分别实测 **纯同步 `lag=0`（杠杆 A+B+C）** 与 **异步重叠 `lag=1`（杠杆 A+B+C+D）** 的真实 `s/批`、显存占用（仍须 `0` 字节漂移）、`approx_kl` / `clip_fraction` 变化与断点恢复一致性，由「训练监督」依据实测加速比与数值洁净度裁决 `2c-1` 采用哪一档！

3. **分步执行与验收门槛**：
   - **步骤 `2c-0` · 微基准、四档精度门禁与同步/异步对比（短停止点，预计 25–35 分钟，封存于 `2c-0/`）**：
     - 在 `[2026444000000, 2026444100000)` 上完成全部 4 档精度探针 + 杠杆 B/C 叠加 + 杠杆 D (`lag=0` vs `lag=1`) 的受控计时与 4 批（含 16 批短稳定性探针）数值/梯度/显存/断点往返测试。
     - 必过门槛：释放后活动显存极差 `0.000 MiB`、零 NaN/Inf/OOM/retries、隐情换位 `max_diff == 0`、`H = 6` 换手标签 C++/Python 误差 `0`、断点恢复后 0 字节漂移、以及清晰透明的逐杠杆加速瀑布表。完成后立即停下发 `question` 汇报，经独立复核选定唯一胜出配置后再放行 `2c-1`。
   - **步骤 `2c-1` · 224 批生产验收与等批数实战等价证明（预计 ~55–65 分钟，封存于 `2c-1/`）**：
     - 用选定的 `V2-96-Aux-Fast` 在 `[2026442000000, 2026444000000)` 上连续训练完整 **224 批**（与 `2b-2-1` 封存 `V2-96-Aux u0224` 精确等批数），全程零漂移、零 OOM/重试/NaN，验证实际训练墙钟加速比（核心目标 `≥ 1.8×`，冲刺 `≥ 2.0×`，即 224 批 `≤ 35–39 min`）。
     - 锁权后在精简强对手域（`Direct 1,024`、`OneStep 1,024`、`Strategist v12 512`，GPU 批推理 + `v12` 128 局二次重搜）上与封存 `2b-2-1 V2-96-Aux u0224`（`6e68ffb4...`）配对换座对照，并做一次只读 `bc_holdout` 277 局校准与 `Aux-Fast` 分层关键批重放。
     - **验收门禁**：① 224 批全量工程门禁通过（`0` 字节漂移、零 NaN/OOM/重试、分层重放与评测标签误差 `0`）；② 实战与校准无退步（与 `2b-2-1 Aux u0224` 互打 95% 上界 `> 50%` 且下界 `≥ 47%`、`OneStep` 与 `v12` 差值上界均 `> -1.5 pp`、`OneStep` 漏防不恶化、`bc_holdout` MSE/AUC/ECE 无显著退步）。
     - 完成后封存 `phase2c-speed/README.md`、`results/`、`evidence.sha256` 并附 **「耗时拆解与可加速点」** 复盘，停在评审点汇报；未经批准不得启动 Phase 3 或提交代码。

### 5.3 Phase 3 · 搜索蒸馏与进阶路线（2026-12-24 用户已批准启动 Phase 3a；3b 待 3a 复核后放行）

- **长期工程与汇报规范（2026-12-24 用户已确立，自 Phase 2b-2 起强制执行）**：
  1. **每次训练或评测阶段完成必须总结耗时拆解与可加速点**：列出各子阶段、外部避让、离线各评测组、重放与封存核验的准确秒数及占比，并给出 2–3 条最直接的下一轮提速建议及预计节省时长；
  2. **常态离线评测移除弱规则对手**：不再评测 `Random`、`Greedy`、`TunedGreedy-S1`，聚焦 **直接互打 + `OneStep`（含漏防） + `Strategist v12`（含漏防） + 锁权后一次只读 `bc_holdout`**，并使用 GPU 批推理与分层关键批重放压缩离线等待。
- **悬崖预警窗口治本升级（已在 Phase 2b-2 落地验证，后续沿用）**：
  - **问题实证**：在 `2b-1` 第 229 批 `2,560` 局真实对局中，单玩家连续不换手的行动段（奇迹连动 + 议员多放块 + 法令/阴谋子决策）`P90 = 3`、`P99 = 5`、最高达 **`17` ply**；固定 `6-ply` 窗口下，政治绝杀最后 6 ply 赢家平均独吞 `4.21` ply，`7/190`（`3.7%`）败局输家零出手。
  - **精确定义（连续同席行动段 / 换手轮次 `H = 6`，即 3 个完整攻防来回）**：
    - 将已结束对局的全部玩家决策 $d_0, \dots, d_{T-1}$（不含机会节点）按行动方切换（`actor[i] != actor[i-1]`）划为连续同席行动段 $R_0, R_1, \dots, R_{M-1}$。无论单方在一次连动中连续执行 1 次还是 17 次 `ApplyAction`，整个不换手爆发段统一计为 **1 个行动段**（同时免疫己方连动与对手连动吃窗口）。
    - 对属于第 $s$ 段（`me = actor(R_s)`）的第 $k$ 个决策，4 维悬崖标签扫描窗口定义为：**从当前步 $k$ 起至第 $\min(M - 1, s + 5)$ 段的末尾**（含当前我方剩余连动 + 随后完整 **3 个对手爆发段**与 **2 个中间我方行动段**，即 3 个完整攻防来回）；四项触发条件（对手 `≥ 5` 厅/政治胜、对手 `≥ 5` 种科学/科技胜、对手方向冲突 `≥ 7` 格/军事胜、己方提前胜）与零推理输入/零隐情泄露铁律不变。
    - 同批 `2,560` 局实测对照：阳性率仅温和升至 `2.83% / 0.87% / 2.51% / 1.18%`，政治绝杀输家覆盖率从 `183/190` 升至 **`190/190`**（每局最少覆盖 `3` 个完整输家行动段，实际有效跨度中位 `10.0` ply、最高随连招自动扩至 `17` ply）。

#### 5.3.1 Phase 3a · `V2-96-Aux` 冻结 Gumbel-16 在线搜索接入与强对手评测（2026-12-24 已批准启动）

Phase 2c-0 已确认 `V2-96-Aux` 在 GB10 上受带宽/小算子制约，`P0 (IEEE FP32) + B (多桶 {64,128,256,512} CUDA Graph) + C` 是零滞后、零精度损失的最佳推理与训练底座。**Phase 3a 在不训练新权重的前提下，将仓库已验证的原生 C++ Gumbel-16 信息集搜索（`cpp/ai/ladder_search.{h,cc}` 与 `cpp/ai/political_reply.{h,cc}`）桥接到冻结的 `V2-96-Aux u0224` 实体图指针网络与多桶 CUDA Graph 推理器上，先验证搜索正确性、吞吐与对强对手的在线增益，再决定 Phase 3b 在线搜索蒸馏方案。**

1. **锁定基线、隔离目录与全新互斥种子域**：
   - **冻结权重**：严格只读绑定 `artifacts/restart-s3/arch-v2/phase2b-aux/2b-2-1/models/V2-96-Aux/u0224.pt`（SHA-256 `6e68ffb430242c438ee66523e35cef99ceb98d4eb8915db3f2235b4083847ad3`，参数摘要 `620d18f84e34`，纯零知识训练、零人类数据）。
   - **锁定引擎与零修改纪律**：沿用 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`、`pyspiel.so`、`libarch_export.so`、`schema 1 / action 1 / state 11` 与 `EncodeStructuredView`；严禁修改前序封存目录（`phase0/` 至 `phase2c-speed/`）或仓库跟踪文件，严禁自动 `git commit`，严禁读取 `bc_train`、`bc_holdout`、`Validation` 或 `Test`。
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase3-search/3a/`（独立不可变封存，不启动 `3b`）。
   - **全新专属互斥种子域**（Phase 3 总预留 400 万区间 **`[2026446000000, 2026450000000)`**，启动前对全 7 棵工作树与含 `phase2c-speed` 在内的全部既有区间完成两两互斥核验）：
     - `3b` 未来训练预留域（`3a` 禁用）：`[2026446000000, 2026448000000)`；
     - `3a` 吞吐与正确性验证域：`[2026448000000, 2026448100000)`（含 `128` 局热身 `[2026448000000, 2026448000128)` 与 `3 × 512 = 1,536` 局双边搜索吞吐计测 `[2026448001000, 2026448002536)`）；
     - `3a` 冻结强对手配对评测域（无弱规则对手）：
       - `Search vs Bare V2-96-Aux u0224`：`[2026448100000, 2026448100512)`（主搜索 `ReplyMode::kOn` 跑满 `512` 副换座 = `1,024` 局；消融 `ReplyMode::kOff` 跑前 `256` 副换座 = `512` 局）；
       - `Search vs OneStep`：`[2026448110000, 2026448110512)`（`kOn` 与 `Bare` 各 `512` 副换座 = `1,024` 局/臂，`kOff` 跑前 `256` 副 = `512` 局，全量一手漏防穷举）；
       - `Search vs Strategist v12`（`9c3304c33e33df49`）：`[2026448120000, 2026448120512)`（`kOn` 与 `Bare` 各 `512` 副换座 = `1,024` 局/臂，`kOff` 跑前 `256` 副 = `512` 局，全量一手漏防穷举 + 每 16 副取第 1 副执行二次 `v12` 全搜索复核）。

2. **精确搜索架构与零隐情泄露桥接**：
   - **原生 C++ Gumbel-16 信息集搜索**：严格复用 `cpp/ai/ladder_search.{h,cc}` 与 `cpp/ai/political_reply.{h,cc}`（`kSimulations = 16`、`K = min(4, legal)` 两轮 Sequential Halving、`kChoiceDepth = 5`、`DuelBeliefSampler::Sample(state, r, 16)` 观察封闭信念世界、`KnowledgeHash + SameNode` 节点共享、`ImmediateWins` 静态一步胜检查、以及 `ReplyMode::kOn` vs `ReplyMode::kOff` 政治连招反击对照）。
   - **实体图推理桥接（`P0 + B` 严格 IEEE FP32 多桶 CUDA Graph）**：搜索叶/子节点请求 `Search::Request()` 仅通过 `InformationStateTensor(CurrentPlayer)` + `LegalActionList()` 经冻结 `arch::EncodeStructuredView` 编码为 `V2-96-Aux` 实体图张量，由 GB10 GPU 严格 IEEE FP32 多桶 `{64, 128, 256, 512}` `Tower` CUDA Graph 批处理返回合法 `logits` 与标量 `v ∈ [-1, 1]`（预警头与终局/分差辅助头不参与推理）。
   - **零隐情泄露铁律**：搜索绝不访问真实裁判隐藏状态或发牌种子；须对搜索决策与 `π_imp` 目标执行双座隐情换位验证（改变暗牌/未翻神话/对手备战阴谋等不可见信息时，同一观察信息集下搜索输出 `max_diff == 0`，仅依赖可见信息与独立确定性 `KnowledgeHash` 随机子流），并全量重放全部对战对局与抽样深度复算搜索树轨迹（误差为 `0`）。

3. **事前验收门槛与停机点（`3a` 结束停审）**：
   - **正确性与工程门禁**：① 隐情换位与正对照全过；② 全部对战轨迹与搜索抽样重放误差 `0`，GPU vs CPU 跨设备抽检 `behavior_error ≤ 5e-4`，零 NaN/Inf/OOM/retries、活动显存稳定零漂移；③ 双边开搜索自博弈吞吐 **`≥ 5.0` 完整局/秒**（分别报告 `kOn` 与 `kOff` 的真实局/秒与单步耗时拆解）。
   - **在线搜索增益门禁（以 `ReplyMode::kOn` 为主线，同时透明报告前 256 副上 `kOn` vs `kOff` 差值）**：
     1. `Aux + Gumbel-16 (kOn)` 对 `Bare Aux u0224` 换座互打（`512` 副 = `1,024` 局）95% 区间下界严格 **`> 55%`**；
     2. 对 `OneStep` 与 `Strategist v12` 相对 `Bare Aux u0224` 显著提升（95% 下界 `> 0`）且一手漏防不恶化（`OneStep` / `v12` 漏防差上界不恶化，重点观察对 `v12` 政治败局的压制幅度）。
   - 完成后封存 `phase3-search/3a/README.md`（含完整 **「耗时拆解与可加速点」**，细分信念采样、C++ 状态转移、`political_reply`、`EncodeStructuredView` 与 GPU 批推理占比）、`results/`、`evidence.sha256` 并停在评审点向「训练监督」发 `question` 汇报，**未经批准不得启动 `3b` 或提交代码**。

#### 5.3.1a Phase 3-perf · 16 核硬限与在线搜索 / `v12` 评测零差异性能冲刺（2026-12-25 用户已批准优先执行）

Phase 3a 实测暴露两项直接卡住后续 `3a+`（`G32/G64`）与 `3b`（在线搜索蒸馏）迭代速度的瓶颈：① 全部 86 分钟流程中 `Strategist v12` 独占 `2,867 秒`（对战+复核占比 `80.23%`，单局最慢 `326 秒` 致批末 `388.6 秒` 空转）；② 双边 `G16` 在线搜索虽达 `29.06 局/秒`，但主循环 CPU（`30.07 s`）与 GPU（`22.14 s`）完全串行、搜索 CPU 侧未优化项高达 `351.7` 线程秒、GPU 侧仅 `Tower` 入图且每波重复分配缓冲。同时，为给宿主/桌面/调度留足余量并降低外部负载干扰，用户明确要求：**先做一轮零行为差异性能冲刺，并将全部后续阶段 CPU 占用永久硬限至 16 核**。

1. **永久 16 核 CPU 硬限治理（自 `3-perf` 起适用于 `3a+`、`3b` 及全部后续阶段）**：
   - GB10 实测拓扑为 `20` 核：`10` 颗 `3.9 GHz` 大核（`CPU 5-9, 15-19`）+ `10` 颗 `2.8 GHz` 小核（`CPU 0-4, 10-14`）。
   - 取消原 18 核绑核（`0-3,5-13,15-19`，`17` 线程），统一改为严格 **16 核上限**：
     - Docker 硬限：**`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`**（保留全部 `10` 颗 `3.9 GHz` 大核 + `6` 颗小核，永久留出 `4` 颗小核 `3,4,13,14` 给宿主/系统/Orca）；
     - 进程内工作线程上限 **`≤ 15`**（`15` 工作线程 + `1` 主/GPU 线程 = 总活跃线程 `≤ 16`，`OMP/OPENBLAS/MKL_NUM_THREADS=1`）；
     - 每个计时窗在容器内实测校验 `/sys/fs/cgroup/cpuset.cpus.effective == 0-2,5-12,15-19` 且 cgroup 实耗核数 `≤ 16.0`。

2. **隔离目录、零跟踪修改与专属计测子域**：
   - **独立目录**：`artifacts/restart-s3/arch-v2/phase3-search/3-perf/`（不可变封存；**严禁修改任何仓库跟踪文件、前序封存目录 `phase0/` 至 `phase3-search/3a/` 或读取任何 BGA 分区，严禁 `git commit`**）。
   - **冻结参照基准**：沿用只读 `V2-96-Aux u0224.pt`（`6e68ffb4...` / 参数 `620d18f84e34`）、引擎 `8cb5e749...`、封存 `pyspiel.so`（`755aa9bc...`，作为原生 `ladder_search` 与 `Strategist v12` 的逐位对照真值）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`，`deterministic=True`，禁用 `BF16/TF32`）、`kBeliefWorldLimit = 16`、`ReplyMode::kOn`。
   - **零浪费正确性回放源**：直接只读复用封存 `phase3-search/3a/runs/` 的全部 `2,560` 局 `Strategist v12`（含 `310–330 s` 最慢长尾局 `2026448120041 / 2026448120352 / 2026448120442`）、`2,560` 局 `OneStep` 与 `3a` 搜索对局轨迹作零差异回归，**不额外消耗正式评测发牌**。
   - **专属 16 核同牌 A/B 性能计测子域**：在 Phase 3 预留域内分配 **`[2026448150000, 2026448190000)`**（与 `3b` `[2026446M, 2026448M)`、`3a` `[2026448000000, 2026448130000)`、`3a-plus` `[2026448200000, 2026448400000)` 严格互斥，启动前完成全 7 棵工作树与含 `3a` 在内全部既有区间两两互斥核验）：
     - 双边搜索 16 核同牌对照（`128` 局热身 + `3 × 512 = 1,536` 局 `G16 kOn` 计测，另在末尾对优化引擎加测 `G32`/`G64` 短吞吐摸底各 `256` 局以预估 `3a+` 耗时）：`[2026448150000, 2026448160000)`；
     - `Strategist v12` 16 核同牌对照（`256` 副换座 = `512` 局 `G16 kOn vs v12`，16 核基线版 vs 16 核优化版同发牌对比）：`[2026448170000, 2026448170256)`。

3. **两条主干零差异优化路线（均在 `3-perf/code/` 独立编译，不改跟踪源码）**：
   - **路线 A · 在线搜索引擎（服务 `3a+` 深宽缩放与 `3b` 搜索自博弈）**：
     1. 先做 128 局细粒度剖析，拆清 `3a` 中占比 `40.01%`（`140.7` 线程秒）的搜索 CPU「其余」项（`Find()`、`tree_`、`DuelState` 构造/析构、`Select()`、审计录音等）；
     2. **双队列 Ping-Pong CPU/GPU 流水线重叠**（零延迟、零近似）：将活跃局拆为两个独立确定性队列交替推进，队列 B 在 CPU 推进与编码的同时，GPU 在独立线程/流执行队列 A 推理，各队列轨迹与原单队列逐位等价；
     3. **C++ 搜索热路径零差异加速**（`3-perf/code/fast_search.*`，同时内建 §5.3.1b 参数化 `(B, K_max, D)` 接口供 `3a+` 直接复用）：① `ImmediateWins` 公共状态精确必要条件短路（经全量 `3a` 对局证明零漏报）；② `Find()` 哈希索引与复用 `DuelState` 模拟槽（消除百万次堆分配）；③ 消除 `CheckWorlds` 对 `Sample()` 已核验信息的重复全扫（保留可切换严格审计模式）；④ 经 `DuelEvaluator` 友元接口直编 `DuelStateData → arch::View`（跳过 `18,134` 浮点的 `72.5 KB` 中间张量写读往返，须与 `EncodeStructuredView(InformationStateTensor)` 逐位零差异）；
     4. **GPU 推理路径加速（保持严格 IEEE FP32）**：预分配锁页主机缓冲与静态设备缓冲 + 异步 H2D/D2H + C++ 单遍打包（消掉每波 Python 张量分配），并探索按离散桶 `(N_b, M_b, A_b)` 将 `state + Pool + Tower + features + score` 整步入 CUDA Graph 或融合小算子（须通过跨设备 `≤ 5e-4`、隐情零差与显存零漂移）。
   - **路线 B · `Strategist v12` 评测引擎零差异加速（直击 `80.2%` 评测瓶颈）**：
     1. **跨臂连续动态调度 + 长尾单局多世界确定性并行**：消除固定 512 局批边界；当剩余活跃局数少于空闲工作线程时，将长尾局 `EndOfAgeSearch` 的 `8` 个信念世界（及 `SelectOneStepDecision` 的 `16` 个根世界）分发到空闲线程按固定序号确定性归约，严格处于 16 核 cgroup 限额内；
     2. **隔离命名空间 `FastStrategist` C++ 热路径优化**（`3-perf/code/fast_v12.*`，`-ffp-contract=off`）：剖析 `SelectOneStepDecision` 与 `EndOfAgeSearch` 热点，消除 `EndOfAgeSearch::Value()` 中每节点每动作的 `std::make_unique<DuelState>` 堆分配，优化 `CollectFacts` / `Evaluate` 高频扫描与只读静态查表；**任何改变哪怕 1 步决策的改动立即淘汰**。

4. **事前验收门槛与停机点（`3-perf` 结束停审，不自动启动 `3a+`/`3b`）**：
   - **门禁 1（16 核硬限）**：全部窗口实测 `cpuset.cpus.effective == 0-2,5-12,15-19`、`workers ≤ 15`、cgroup `own_cores ≤ 16.0`。
   - **门禁 2（零差异正确性）**：① 直编器 vs `EncodeStructuredView(InformationStateTensor)` 逐位差 `0`；② 优化版 `G16 (16,4,5)` 通过双座 `2,303` 对隐情换位 `max_diff == 0`、`72/72` 正对照、与原生 `ladder_search` 在同批序下逐字节零差异（或仅因重分桶/全图重放产生 `≤ 5e-4` 浮点边界时须逐项披露并保持动作与 `π_imp` 严格达标），GPU vs CPU `≤ 5e-4`，活动显存零漂移、零 NaN/OOM/重试；③ `FastStrategist` 在封存 `3a` 全部 **`2,560` 局 `v12` 对局的每一处非强制决策上与原生 `pyspiel.so` `StrategistBot::Step` (`9c3304c33e33df49`) 误差严格为 `0`（零步不同）**，并在新跑 `512` 局上经每 16 副双席原生二次全搜复验为 `0` 差异。
   - **门禁 3（16 核同牌实测收益）**：透明报告 16 核基线 vs 16 核优化版分项消融与端到端加速比（目标：双边 `G16` 吞吐与 `v12` 512 局墙钟均冲击 **`≥ 2.0×`**，并给出优化引擎在 16 核下 `G32`/`G64` 的实测局/秒）。
   - 完成后封存 `phase3-search/3-perf/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报；**未经批准不得启动 `3a+`、`3b` 或提交代码**。

#### 5.3.1b Phase 3a+ · 冻结 `V2-96-Aux` 在线搜索缩放上限探索（`G16 → G32 → G64`，待 `3-perf` 验收后使用 16 核优化底座放行）

Phase 3a（`artifacts/restart-s3/arch-v2/phase3-search/3a/`）八项门槛全部通过：`Gumbel-16 (ReplyMode::kOn)` 双边吞吐达 `29.06 局/秒`，相对裸网 `Aux u0224` 互打 `66.41%`、对 `OneStep` 升至 `64.65%`（`+6.15 pp`，一手漏防由 `47` 局压至 `2` 局）、对 `Strategist v12` 升至 `33.25%`（`+10.21 pp`，一手漏防由 `120` 局压至 `27` 局），但政治败局仍占对 `v12` 败局的 `75.84%`。**待 `3-perf` 完成 16 核硬限与零差异性能优化并经评审批准后，直接使用 `3-perf` 验收通过的 16 核优化底座执行 `3a+`：沿用同一份冻结权重 `V2-96-Aux u0224` 与 `ReplyMode::kOn`，系统对比 `G16 → G32 → G64` 三档搜索宽度与深度，精确区分当前 `33.25%` 瓶颈是「搜索预算/深度不足」还是「中前盘价值与先验表征天花板」。**

1. **锁定基线、隔离目录与全新互斥种子域**：
   - **冻结权重、16 核硬限与零修改纪律**：继承 §5.3.1a 永久 **16 核 CPU 硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`，`workers ≤ 15`）及经 `3-perf` 验收通过的零差异加速引擎；沿用只读 `phase2b-aux/2b-2-1/models/V2-96-Aux/u0224.pt`（SHA-256 `6e68ffb4...`，参数 `620d18f84e34`）、引擎 `8cb5e749...`、`P0` 严格 IEEE FP32、`kBeliefWorldLimit = 16` 与 `ReplyMode::kOn`；严禁修改前序封存目录（`phase0/` 至 `phase3-search/3-perf/`）、仓库跟踪文件或读取任何 BGA 分区（`bc_train / bc_holdout / Validation / Test`），严禁自动 `git commit`。
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase3-search/3a-plus/`（独立不可变封存，不启动 `3b`）。
   - **全新专属互斥种子域**（在 Phase 3 已预留域内开辟独立子段 **`[2026448200000, 2026448400000)`**，与 `3a` `[2026448000000, 2026448130000)` 及 `3b` 预留域 `[2026446000000, 2026448000000)` 严格互斥，启动前完成全 7 棵工作树与含 `3a` 在内全部既有区间两两互斥核验）：
     - 吞吐与正确性计测域：`[2026448200000, 2026448210000)`（每档 `128` 局热身 + `3 × 256 = 768` 局双边开搜索计测）；
     - 强对手缩放配对评测域（三档 `G16 / G32 / G64` 在完全相同发牌上换座配对，不测弱对手）：
       - `Direct H2H`（`G32 vs G16` 与 `G64 vs G16`，各 `256` 副换座 = `512` 局/对）：`[2026448210000, 2026448210256)`；
       - `OneStep`（`G16 / G32 / G64` 各 `256` 副换座 = `512` 局/档，全量一手漏防穷举）：`[2026448220000, 2026448220256)`；
       - `Strategist v12`（`9c3304c33e33df49`，`G16 / G32 / G64` 各 `256` 副换座 = `512` 局/档，全量一手漏防穷举 + 每 16 副取首副双席二次全搜核验，启用跨批连续调度以压低 `3a` 暴露的 `v12` 批末空转）：`[2026448230000, 2026448230256)`。

2. **三档参数化搜索配置与精确 Sequential Halving 合同**：
   - 在 `3a-plus/code/` 内构建参数化搜索器（不改动跟踪文件 `cpp/ai/ladder_search.{h,cc}`），**必须通过 `(B=16, K_max=4, D=5)` 与原生 `cpp/ai/ladder_search` 逐字节零误差回归核验**，随后精确运行三档（均保持 `ReplyMode::kOn`、`kBeliefWorldLimit = 16`、`Node::Scale() = 0.1 * (50 + max_visits)` 与 `remaining = D - trial.depth`）：
     - **`G16`（基线锚点）**：`B = 16`、`K_max = 4`、`D = 5`（与 `3a kOn` 逐位一致）；
     - **`G32`（中档缩放）**：`B = 32`、`K_max = 8`、`D = 7`；
     - **`G64`（深宽摸顶）**：`B = 64`、`K_max = 8`、`D = 9`。
   - **精确分轮减半规则（对齐 `mctx` 通用公式，`(16,4)` 严格退化为原 `ladder_search.cc`）**：令 $K = \min(K_{\max}, |\text{legal}|)$，轮次候选数按 $k \to \lceil k/2 \rceil$（当 $k>4$）与 $k \to 2$（当 $k \in \{3,4\}$）递减至 $2$，共 $P$ 轮；前 $P-1$ 轮每候选分配 $v = \max(1, \lfloor B / (P \cdot k) \rfloor)$ 次模拟并按 `L + g + σ(Q)` 截半（并列取小动作号），末轮（$k=2$）将剩余 $B - \text{used}$ 次模拟按本轮起始排名交替分完（如奇数则排第 1 名多 1 次），总模拟恒精确等于 $B$。

3. **正确性门禁、诊断解读与停机点**：
   - **工程与正确性硬门禁**：① 参数化 `(16,4,5)` 对原生 `ladder_search` 零差异；② `G32` 与 `G64` 均通过双座 `2,303` 对隐情换位 `max_diff == 0` 及 `72` 正对照；③ 全部 4,096 局正式对战重放与搜索树摘要误差 `0`，GPU vs CPU 跨设备抽检 `≤ 5e-4`，活动显存零漂移、零 NaN/OOM/重试；④ 透明报告三档真实双边吞吐（局/秒与单步 `ms`）及单局政治反击触发率与深度分布。
   - **核心决策判读（供 `3a+` 评审直接定夺 Phase 3b 路线，非淘汰门槛）**：
     - 产出配对缩放曲线 **`G16 → G32 → G64`**（10,000 次发牌聚类 Bootstrap 95% 区间）：包括 `G32/G64` 对 `G16` 互打得分、对 `OneStep` 与 `Strategist v12` 得分差、一手漏防差及政治败局率差；
     - 区分「搜索预算显著爬坡（如 `G64` 对 `v12` 逼近或突破 `45%+`、相对 `G16` 净增 `≥ +8 pp`）」vs「收益快速饱和（`G64 - G16` 有限、政治败局仍由中前盘价值乐观偏差主导）」，据此决定下一步是用深搜当教师跑 `3b` 蒸馏，还是优先补中前盘价值/人类直觉。
   - 完成后封存 `phase3-search/3a-plus/README.md`（附完整 **「耗时拆解与可加速点」**，重点对比连续调度对 `v12` 批末空转的实际节省）、`results/`、`evidence.sha256` 并停在评审点发 `question` 汇报；**未经批准不得启动 `3b` 训练或提交代码**。

#### 5.3.2 Phase 3b · 在线搜索蒸馏与等墙钟纯 PPO 止损对照（基于 `3a+` 结论与 16 核 `3-perf` 底座分步推进）

Phase 3a+（`artifacts/restart-s3/arch-v2/phase3-search/3a-plus/`，`evidence.sha256` `b0b6534a...`）在 16 核 `3-perf` 底座上全部门禁通过，揭示出两条直接决定 `3b` 设计的实证规律：
1. **搜索缩放持续爬坡，但存在「质量 vs 迭代速度」权衡**：同牌换座下，对 `Strategist v12` 得分由 `G16 28.71% → G32 32.81% → G64 36.72%`（`G64 - G16 = +8.01 pp [+2.93, +12.89]`，政治败局降 `6.05 pp`），对 `OneStep` 升至 `67.19%` 且一手漏防清零（`0/512`）；但 `G64` 双边每局开销达 `G32` 的 `1.95×`（`13.14` vs `25.64 局/秒`），而 `G64 - G32 = +3.91 pp [-0.98, +8.79]` 区间跨零。
2. **叶估值乐观偏差是头号天花板**：`G64` 全部 148.8 万次模拟中 **`97.72%` 止于新叶**（平均深度仅 `2.18`，仅 `0.02%` 触达第 9 层），对 `v12` 根估值均值 **`+0.400`** 对实际胜负 **`-0.121`**（政治败局末段仍有 `61.83%` 估正），必须通过**闭环搜索蒸馏更新裸网策略与无偏终局价值头**，而不能靠纯堆冻结搜索深度。

吸取旧架构 `B0` S3b 纯 CE 无正则坍缩（`-32.46 pp`）与 `2b-1` HL-Gauss 挤压策略梯度的教训，Phase 3b 分为两步：**先跑 4 批准入小试 `3b-0`（验证防坍缩目标、显存零漂移、断点一致与 `G32`/`G64`/`Cont-PPO` 实测批速），经独立复核后再放行 70 分钟正式对比 `3b-1`**。

##### 5.3.2a Phase 3b-0 · 4 批在线搜索蒸馏准入小试（2026-12-25 已批准启动）

1. **隔离目录、永久 16 核硬限与零人类数据纪律**：
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase3-search/3b-0/`（不可变封存；严禁改动仓库跟踪文件、前序封存目录 `phase0/` 至 `phase3-search/3a-plus/` 或读取任何 BGA 分区 `bc_train / bc_holdout / Validation / Test`，严禁 `git commit`）。
   - **永久 16 核硬限**：严格沿用 `--cpuset-cpus 0-2,5-12,15-19 --cpus 16`，工作线程 `≤ 15`，`OMP/OPENBLAS/MKL_NUM_THREADS=1`，每窗核验 cgroup 核数 `≤ 16.0`。
   - **冻结起点与底座**：三臂从同一份只读 **`V2-96-Aux u0224.pt`**（SHA-256 `6e68ffb4...`，全参数 `620d18f84e34`，保留全部 5 个头：策略、`tanh` 标量价值、`outcome`、`margin`、`cliff_t6`）启动；引擎 `8cb5e749...`，只读绑定 `3-perf`（`a807f715...`）与 `3a-plus`（`b0b6534a...`）已验收的 `reactor`/`relay` 搜索对象；严格 `P0` IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`，禁用 `BF16/TF32`），`kBeliefWorldLimit = 16`，`ReplyMode::kOn`，政治证明上限 `min(remaining, 4)`。
   - **专属互斥种子域**（位于 Phase 3b 预留域 `[2026446000000, 2026448000000)` 内，启动前完成全 7 棵工作树与含 `3a`、`3-perf`、`3a-plus` 在内全部既有区间两两互斥核验，留出 `[2026446100000, 2026448000000)` 给 `3b-1`）：
     - `Distill-G32` 与 `Distill-G64`（同发牌 4 批 × 512 局 = 2,048 局）：`[2026446000000, 2026446002048)`；
     - `Cont-PPO`（4 批 × 2,560 局 = 10,240 局）：`[2026446010000, 2026446020240)`。

2. **三臂配置与防坍缩搜索蒸馏目标**：
   - **双搜索蒸馏臂（`Distill-G32` 用 `(32,8,7)`、`Distill-G64` 用 `(64,8,9)`）**：
     - **采集配比（零规则对手、防循环）**：每批 `512` 局 = `384` 局当前网络双边开搜索自博弈（双席全部进入学习）+ `128` 局当前网络开搜索对历史快照池（`3b-0` 仅含初始冻结 `u0224`，对手座使用 `G16` 或裸策略，仅学习座进入学习，按发牌换座），单批约 `50,000+` 条搜索决策行；严禁在训练中使用 `Strategist v12` 或 `OneStep` 等评测对手。
     - **防坍缩蒸馏 + 辅助总损失**（所有策略项仅对非强制决策 `m_i = 1[|L_i| > 1]` 求均值，含 `ImmediateWins` 根与全部展开搜索根；强制步仅参与价值与辅助头损失）：
       $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{distill}} + 0.05\,\mathcal{L}_{\text{anchor}} - 0.03\,\mathcal{H} + 0.5\,\mathcal{L}_{\text{value}} + 0.1\,\mathcal{L}_{\text{outcome}} + 0.1\,\mathcal{L}_{\text{margin}} + 0.1\,\mathcal{L}_{\text{cliff}}$$
       其中 $\mathcal{L}_{\text{distill}} = \text{KL}(\pi_{\text{imp}} \,\|\, \pi_\theta)$（`d.target` 严格归一且仅在合法动作上计算，`0\log 0 = 0`），$\mathcal{L}_{\text{anchor}} = \text{KL}(\pi_{\text{old}} \,\|\, \pi_\theta)$（相对采集期冻结行为策略 `π_old` 的信赖域锚定），$\mathcal{H} = H(\pi_\theta)$（沿用 `2b-2` 熵权 `0.03`），$\mathcal{L}_{\text{value}} = \text{MSE}(V_\theta(s), z)$（纯无偏终局胜负 `z ∈ {-1, 0, +1}`，禁止用偏乐观 `Q_root` 自举），`outcome` / 掩码 `margin` / 换手 6 段 `cliff_t6` 严格沿用 `2b-2-1` 定义与 `0.1` 权重。
     - **优化器与排程**：`Adam(eps=1e-5, fused=True)`（三臂均从 `u0224.pt` 权重干净初始化一二阶矩），4 批线性热身 `3.75e-5 → 7.5e-5 → 1.125e-4 → 1.5e-4`，每批 **`2` 轮**（`minibatch = 4096`，保留尾批，固定 `torch.Generator` 种子 `20261216 + u`），全局 `grad_clip = 0.5`。
   - **纯 PPO 续训对照臂（`Cont-PPO`）**：
     - 从同一 `u0224.pt` 权重起步，沿用 `2b-2-1` 经 `2c-0` 验收的 `P0+B+C` 16 核同步底座、原 `V2-96-Aux` PPO+GAE+Aux 损失（`2,560` 局/批、`4` 轮、`minibatch = 4096`、`grad_clip = 0.5`）与相同 4 批热身至 `2.23e-4`（对应 `u0224` 原排程学习率），不引入搜索。

3. **准入门禁与停机点（`3b-0` 结束停审，禁止自动启动 `3b-1`）**：
   - **门禁 1（工程、隐情与断点）**：全部容器通过 16 核硬限；三臂初始化 79+ 共享及辅助张量逐字节一致；`Distill-G32/G64` 与 `Cont-PPO` 均通过隐情换位零差、换手 `cliff_t6` 与终局/分差标签双路径零差、搜索/采集轨迹精确重放零差、行为复算 `≤ 5e-4`；活动显存零漂移、零 NaN/Inf/OOM/重试；三臂各自从 `u3` 冷恢复重算 `u4` 与原件逐字节一致（按 `2b-1` 捕获流加载 Adam 纪律，零显存偏移）。
   - **门禁 2（防坍缩梯度健康）**：在 `u1` 与 `u4` 审计冻结梯度投影（`distill_proj`、`anchor_proj`、`value_proj`、`aux_proj`、`cliff_proj`）、`clip_factor`、`anchor_kl`、`distill_kl`、`entropy` 与策略首选改变量：须满足无价值头主导（`value_proj < 0.70` 且单小批不超 1）、无策略坍缩（`entropy ∈ [0.65, 1.50]`、`anchor_kl ≤ 0.05`）、`distill_kl` 在更新后严格下降且策略首选有效更新。
   - **门禁 3（`3b-1` 预算标定）**：实测并报告三臂在 16 核下的逐批耗时拆解（搜索采集 / 打包 / 复算 / 反向更新 / 存盘），据此精确换算 70 分钟预算下 `G32`、`G64` 与 `Cont-PPO` 的预计批数与样本量，支撑 `3b-1` 教师档位定夺。
   - 完成后封存 `phase3-search/3b-0/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报；**未经批准不得启动 `3b-1` 或提交代码**。

##### 5.3.2a2 Phase 3b-0b · `G32` 梯度平衡定向四批小试（2026-12-25 已批准启动）

Phase 3b-0（`artifacts/restart-s3/arch-v2/phase3-search/3b-0/`，`evidence.sha256` `17719063...`）全部工程、16 核硬限、隐情零差、重放与 `u3→u4` 冷恢复逐字节一致门禁均通过，且 `Cont-PPO`（`18.187 s/批`，70 分钟约 `230` 批）健康门槛全过；但两搜索蒸馏臂均被事前 `value_proj < 0.70` 门槛精准拦截：`G32` 与 `G64` 在 `u1` 的 `value_proj` 中位数分别为 `0.74563` 与 `0.73728`（13/13 与 10/13 小批越线），策略蒸馏投影 `distill_proj` 在 `u1` 仅 `0.0134` / `0.0158`（`u4` 仅 `0.0721` / `0.1064`），`‖g_value‖ / ‖g_distill‖ = 4.90 / 4.57`、`cos(g_value, g_aux) = +0.690 / +0.634`、`cos(g_distill, g_entropy) = -0.291 / -0.624`（`u4`），导致 `value + aux` 合计占据 `94.6%–98.2%` 梯度且 `-0.03 H` 与教师熵（`~0.945 < 1.085`）反向拉扯，四批累计首选命中教师率反降 `-0.197 / -0.086 pp`。

基于 `3b-0` 完整冻结 Gram 矩阵的精确反事实推演（证明单降 `w_value` 会让 `aux` 反升至 `40%–55%` 继续饿死蒸馏，必须联合重平衡 `distill / anchor / entropy / value / outcome / margin`，并保留 `cliff_t6 = 0.10`），**维持暂停 `3b-1`，先在 `G32` 执行独立四批定向梯度平衡小试 `3b-0b`**：

1. **隔离目录、零修改纪律与专属互斥种子域**：
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase3-search/3b-0b/`（不可变封存；严禁改动仓库跟踪文件、前序封存目录 `phase0/` 至 `phase3-search/3b-0/` 或读取任何 BGA 分区，严禁 `git commit`）。
   - **永久 16 核硬限与只读复用**：严格沿用 `--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`P0` IEEE FP32、单捕获流、`u0224.pt`（`6e68ffb4...` / `620d18f84e34`，全 85 张量校验）、`3b-0` 锁定 `G32 (32,8,7)` + `ReplyMode::kOn` + `kBeliefWorldLimit = 16` 搜索采集底座（无需重跑已通过的 `Cont-PPO` 与 `G64`）；零规则对手。
   - **专属互斥种子域**（位于 Phase 3b 已激活小试子域 `[2026446000000, 2026446100000)` 内，完全避开 `3b-0` 已用区间并保留 `[2026446100000, 2026448000000)` 完整不动）：
     - `G32-B1` 与 `G32-B2` 共用同发牌与机会流（4 批 × 512 局 = 2,048 局，每批 384 双边搜索自博 + 128 对裸 `u0224` 按发牌交替学习席 64/64）：**`[2026446030000, 2026446032048)`**。

2. **两组 Gram 标定损失配方（其余超参严格固定，与 `3b-0` 唯一差异为损失系数）**：
   - 保持 `2` 轮、`minibatch = 4096`（保留尾批）、`torch.Generator(20261216 + u)`、干净零矩 fused `Adam(eps=1e-5)`、4 批线性热身 `3.75e-5 → 1.5e-4`、`grad_clip = 0.5` 与 `w_anchor / w_distill = 0.05` 比例完全不变；保留 `cliff_t6 = 0.10`（其梯度范数仅 `~0.005`，不参与价值主导）：
     - **`G32-B1`（均衡轻熵配方，对齐 `Cont-PPO` 梯度几何）**：
       $$\mathcal{L}_{B1} = 2.0\,\mathcal{L}_{\text{distill}} + 0.10\,\mathcal{L}_{\text{anchor}} - 0.01\,\mathcal{H} + 0.20\,\mathcal{L}_{\text{value}} + 0.05\,(\mathcal{L}_{\text{outcome}} + \mathcal{L}_{\text{margin}}) + 0.10\,\mathcal{L}_{\text{cliff}}$$
       （`3b-0` 冻结 Gram 预估：`G32 u1→u4` `v_proj = 0.444→0.230`、`d_proj = 0.368→0.584`、`aux_proj = 0.189→0.212`、`‖g‖ = 0.948→0.653`、`clip = 0.547→0.768`；且在 `G64` 上同样预估为 `v_proj = 0.425→0.248`、`d_proj = 0.370→0.638`）。
     - **`G32-B2`（策略强化零熵配方，对照验证去除熵阻力的净收益与熵稳定边界）**：
       $$\mathcal{L}_{B2} = 2.0\,\mathcal{L}_{\text{distill}} + 0.10\,\mathcal{L}_{\text{anchor}} + 0.00\,\mathcal{H} + 0.15\,\mathcal{L}_{\text{value}} + 0.05\,(\mathcal{L}_{\text{outcome}} + \mathcal{L}_{\text{margin}}) + 0.10\,\mathcal{L}_{\text{cliff}}$$
       （`3b-0` 冻结 Gram 预估：`G32 u1→u4` `v_proj = 0.342→0.161`、`d_proj = 0.453→0.637`、`aux_proj = 0.192→0.207`、`‖g‖ = 0.845→0.627`）。

3. **事前验收门禁、只读跨发牌探针与停机点（`3b-0b` 结束停审，禁止自动启动 `3b-1`）**：
   - **门禁 1（工程、损失复算与冷恢复）**：全部窗口满足 16 核硬限；两配方均通过独立 FP64 损失复算与强制/填充行零策略梯度单测；4 批全量重采、行为复算（`≤ 5e-4`）及独立 CPU `pyspiel` 轨迹/标签复核误差为 `0`；活动显存零漂移、零 NaN/Inf/OOM/重试；两臂各自从 `u3` 冷恢复重算 `u4` 与原件逐字节一致（`0` 字节显存差）。
   - **门禁 2（升级版梯度与蒸馏健康门槛，`u1` 与 `u4` 分别独立判定，策略项按非强制行）**：
     - **无价值主导**：`value_proj` 中位数 **`< 0.60`**（严于 `3b-0` 的 `0.70`），单小批最大 **`≤ 1.0`**；
     - **防辅助接管与有效策略信号**：`distill_proj` 中位数 **`≥ 0.20`**，且 `aux_proj` 中位数 **`< 0.45`**；
     - **防坍缩与同批收敛**：每批更新后 `entropy ∈ [0.65, 1.50]`、`anchor_kl ≤ 0.05`、`distill_kl` 严格下降，且四批累计同批首选命中教师率**严格上升（`post > pre`）**。
   - **门禁 3（零成本跨发牌只读泛化探针）**：在已封存、发牌严格互斥的只读数据集 `3b-0/runs/g32a/u01`（`[2026446000000, 2026446000512)`，`50,631` 非强制行）与 `3b-0/runs/g64a/u01`（`50,434` 非强制行）上，对 `u0224`、`3b-0 g32a u4`、`G32-B1 u4`、`G32-B2 u4` 做一次只读前向对比，报告 `distill_kl`、非强制及立即胜利首选命中率、`anchor_kl`、`entropy`、`value_mse` 与 `value_bias`；要求准入配方在 `g32a/u01` 上相对 `u0224` 实现 **`distill_kl` 严格下降**、**首选命中率严格上升**且 `value_mse` 恶化不超过 `+0.03`。
   - 若出现任何越界原样报告、不擅自二次调参；完成后封存 `phase3-search/3b-0b/README.md`（含 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报。

##### 5.3.2a3 Phase 3b-0c · 跨发牌策略漂移归因与快速实战校验（2026-12-25 已批准启动）

Phase 3b-0b（`artifacts/restart-s3/arch-v2/phase3-search/3b-0b/`，`evidence.sha256` `ca16cfd5...`）全部工程、16 核、冷恢复及升级版梯度健康门槛均通过（`B1/B2` `u1→u4`：`value_proj` `0.394→0.258` / `0.285→0.226`、`distill_proj` `0.367→0.549` / `0.447→0.544`、同批 `distill_kl` 全降、累计首选命中 `+0.110 / +0.211 pp`，且互斥跨发牌 **价值 MSE 大幅改善 `-0.060 / -0.057`**、`g64a/u01` 改善 **`-0.068 / -0.069`**、价值偏差归零至 `+0.00025`），但两组在冻结 `G32(u0224)` 跨发牌探针上 `distill_kl` 上升 `+0.028 / +0.025`、首选命中率下降 `-3.11 / -2.76 pp`，因此维持暂停 `3b-1`。

对 `3b-0b/runs/cross01/{g32a,g64a}.npz` 全部 `50,631 / 50,434` 行原始 logits 做逐行 Fisher 剖析后发现三项关键规律：
1. **严格 4× 步长过冲（方向为正）**：线性插值 $L(\alpha) = L_{\text{u0224}} + \alpha(L_{B2} - L_{\text{u0224}})$ 在 $\alpha = 0.10\text{–}0.20$ 时在 `g32a`（`KL -0.0028`、`top1 +0.03 pp`）与 `g64a`（`KL -0.0038`、`top1 +0.12 pp`）上均**同时严格改善 KL 与首选命中**，随后在 $\alpha \approx 0.45$ 过零并在 $\alpha = 1.0$ 过冲（精确吻合二次型 $\Delta \text{KL}(\alpha) = -\alpha \cdot 0.0247 + \alpha^2 \cdot 0.050$，$\alpha^* = 0.247$）；
2. **跨发牌、跨 35× 权重的高度同向漂移**：`3b-0 old32`（`distill_proj = 1.3%`，训于 `[...0000..02048)`）与 `3b-0b B2`（`distill_proj = 44.7%`，训于互斥 `[...30000..32048)`）的策略 logits 位移竟具有 **`Fisher-cos = 0.7495`**，且 `B2` 累计 `KL(u0224 || u4) = 0.050` 为四批单批 `anchor_kl` 之和（`0.028`）的 `1.8×`——证明该位移并非 512 局随机噪声，而是系统性同向漂移（`base.global_net.5.layers.1.weight` 在 13/13 小批仍为头号主梯度层，且 `value/outcome/margin/cliff` 与指针策略共用 `384` 维 `h_global`）；
3. **两类竞争机制待 4 分钟定性拆解**：该系统漂移究竟是「(A) 共享主干被价值/辅助重标定 + 冷 Adam 大步长误伤裸网策略（实战变弱）」，还是「(B) 冻结 `G32(u0224)` 探针天然惩罚任何偏离 `u0224` 达 `KL≈0.05` 的更新（包括健康 `Cont-PPO u4`），而实际对局（裸网与开搜）并未退步或反而变强」？

**执行快速、零新搜索采集的诊断与归因阶段 `Phase 3b-0c`**（独立封存 `artifacts/restart-s3/arch-v2/phase3-search/3b-0c/`，严禁修改跟踪文件与前序封存、严禁读 BGA 或动用 `3b-1` 保留域 `[2026446100000, 2026448000000)`、严禁 `git commit`、全程执行 16 核硬限）：

1. **Part 1 · 既有封存模型现实校验（只读 `u1..u4` 跨发牌曲线 + 快速同牌实战配对）**：
   - **完整轨迹探针**：在已封存 `3b-0/runs/g32a/u01` 与 `g64a/u01` 上只读补测 **`Cont-PPO u1..u4`**（来自 `3b-0/runs/ppoa`）、`old32 u1..u4`、`B1 u1..u4`、`B2 u1..u4`，报告逐批 `distill_kl`、`top-1`、`anchor_kl`、抵消项、`entropy`、`value_mse`、`value_bias` 与 `Fisher-cos(ΔL_ContPPO_u4, ΔL_B2_u4)`。
   - **快速配对实战检验**（位于已激活小试子域内专属互斥区间 **`[2026446050000, 2026446060000)`**，全部 10,000 次发牌聚类 Bootstrap 95% 区间，全程 16 核硬限与精确重放核验）：
     - 裸网互打 `vs u0224`（`[2026446050000, 2026446050256)`，256 副换座 = 512 局/对）：`B1 u4`、`B2 u4`、`old32 u4`、`Cont-PPO u4`；
     - 裸网对 `OneStep`（`[2026446051000, 2026446051256)`，256 副换座 = 512 局/模型，全量一手漏防穷举）：`u0224`、`B2 u4`、`old32 u4`、`Cont-PPO u4`；
     - 开搜 `G32 (kOn)` 互打 `vs u0224 + G32`（`[2026446052000, 2026446052256)`，256 副换座 = 512 局/对，复用 `3-perf relay`）：`B2 u4 + G32` 与 `Cont-PPO u4 + G32`。

2. **Part 2 · 基于已封存 `3b-0b/runs/b2a/u01..u04` 的 5 组离线因果消融（零新搜索采集）**：
   - 严格只读复用 `3b-0b/runs/b2a/u01..u04`（`205,624` 行与完全相同小批顺序），从同一冻结 `u0224.pt` 与零矩 fused Adam（`P0` FP32）出发，顺序跑 4 批离线更新并记录每批冻结梯度投影与 `u1..u4` 跨发牌探针（`g32a/u01`、`g64a/u01`），并将全部 5 个 `u4` 终点与 `u0224` 在 `[2026446050000, 2026446050256)` 跑 512 局裸网互打（且对跨发牌及裸网互打最优的前 2 名补跑 `[2026446052000, 2026446052256)` `G32` 互打）：
     - **`A1-PolicyOnly`**：`distill=2.0, anchor=0.10, entropy=0, value=0, outcome=0, margin=0, cliff=0`（原 `lr` 2 轮）——测纯蒸馏上限；
     - **`A2-ValueAuxOnly`**：`distill=0, anchor=0, entropy=0, value=0.15, outcome=0.05, margin=0.05, cliff=0.10`（原 `lr` 2 轮）——直测价值+辅助对共享主干的策略副损伤；
     - **`A3-DetachedVA`**：同 `B2` 权重与原 `lr` 2 轮，但 `outputs(logits, h.detach(), details)` 截断价值/终局/分差/换手头向共享主干的反传（全 85 张量与推理路径零改动）；
     - **`A4-LowLR-1ep`**：同 `B2` 权重且保留共享主干，改为每批 `1` 轮、`lr` 降至 `1/4`（`9.375e-6 → 3.75e-5`，对齐 $\alpha^* \approx 0.25$）；
     - **`A5-StrongAnchor`**：同 `B2` 权重、原 `lr` 与共享主干，仅将每批锚定增至 `w_anchor = 0.50`（`5×` 强信赖域）。
   - 完成后封存 `phase3-search/3b-0c/README.md`（含 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报，由监督据此定夺最终配方并放行 70 分钟 `3b-1`（或先做快速在线验证）。

##### 5.3.2b Phase 3b-1 · 等墙钟 70 分钟在线搜索蒸馏（`G32-B2`）vs 纯 PPO 续训（`Cont-PPO`）正式对照（2026-12-25 已批准启动）

Phase 3b-0c（`artifacts/restart-s3/arch-v2/phase3-search/3b-0c/`，`evidence.sha256` `e9ae2dfa...`，`8,704` 局全量零差重放与 `1,030` 个聚类区间复算零差）给出了决定性实证：
1. **旧教师探针机制彻底澄清**：不仅 `B2` 在旧 `G32(u0224)` 上 `KL` 升至 `0.17329`（首批降 `0.14817→0.14649`，后三批随策略进化超越 `u0224` 而偏离），健康的 `Cont-PPO` 在同一探针上也升至 `0.20719`（首选 `76.48%`）；后续仅将冻结 `G32(u0224)`/`G64(u0224)` 保留为**只读诊断项**，不再作为 `u4+` 准入门槛。
2. **`G32-B2` 仅 4 批（`2,048` 局 / `101 s`）即全面领跑**：裸网对 `u0224` 达 **`58.98% [55.27, 62.70]`**（显著压过 `B1 53.71%` 与 `old32 53.32%`，高于 `Cont-PPO 55.47%`），裸网对 `OneStep` 飙升至 **`69.73% [65.62, 73.63]`**（较 `u0224` **`+10.55 pp [+5.08, +15.82]`**、政治败局直降 **`-10.16 pp`**，较 `Cont-PPO` **`+5.66 pp [+0.20, +11.33]`**），双方开 `G32` 对 `u0224+G32` 达 **`63.09% [58.98, 67.19]`**（高于 `Cont-PPO+G32` 的 `58.01%`）。
3. **直上 `3b-1` 而暂不另跑 `A3` 4 批短试**：离线 `A3`（`h.detach()`）在 `G32` 互打中得 `64.84%`（相对 `B2` 为 `+1.76 pp [-3.12, +6.45]`，4 批内统计不可区分），且截断价值/辅助对主干反传存在 165 批长跑中阻碍 `base.global_net` 学习中前盘政治估值表征的潜在风险；而 `B2` 已完成全套在线工程、梯度健康、冷恢复与强实战验证。保留 `A3` 作后续备选消融，**正式放行 70 分钟等墙钟 `Phase 3b-1`（`Distill-G32-B2` vs `Cont-PPO`）**。

1. **封存目录、永久 16 核硬限与零泄漏纪律**：
   - **独立封存目录**：`artifacts/restart-s3/arch-v2/phase3-search/3b-1/`（不可变封存；严禁修改跟踪文件、前序封存目录 `phase0/` 至 `phase3-search/3b-0c/` 或提交代码；**全程禁止读取任何 BGA 分区 `bc_train / bc_holdout / Validation / Test`**）。
   - **永久 16 核硬限**：所有容器固定 `--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`，每窗核验 cgroup `≤ 16.0`；严格 `P0` IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、引擎 `8cb5e749...`、`schema 1 / action 1 / state 11`；两臂从同一份只读 `V2-96-Aux/u0224.pt`（`6e68ffb4...` / 全 85 张量 `620d18f84e34`）与全零矩 fused `Adam(eps=1e-5, weight_decay=0)` 启动。
   - **专属互斥种子域**（全部位于 Phase 3b 预留域 `[2026446100000, 2026448000000)` 内，启动前完成全 7 棵工作树与含 `3b-0c` 在内全部既有区间互斥核验）：
     - `Distill-G32-B2` 训练域：**`[2026446100000, 2026446300000)`**（最多 200,000 局，预计 `~165` 批 × `512` ≈ `84,480` 局）；
     - `Cont-PPO` 训练域：**`[2026446400000, 2026447400000)`**（最多 1,000,000 局，预计 `~230` 批 × `2,560` ≈ `588,800` 局）；
     - `3b-1` 专属最终评测域：**`[2026447500000, 2026447600000)`**：
       - `Direct H2H`（`256` 副换座 = `512` 局/对）：`[2026447500000, 2026447500256)`；
       - `OneStep`（`256` 副换座 = `512` 局/配置，全量一手漏防与分座统计）：`[2026447510000, 2026447510256)`；
       - `Strategist v12`（`9c3304c33e33df49`，`256` 副换座 = `512` 局/配置，复用 16 核 `3-perf swift` 连续多臂队列，全量一手漏防 + 每 16 副首副双席原生重搜 + 估值偏差拆解）：`[2026447520000, 2026447520256)`。

2. **等墙钟双臂训练合同（每臂严格 `4,200 s` = 70 分钟）**：
   - **统一停机规则**：只统计有效训练批的同步墙钟（采集 + 打包 + 行为核验 + 反向更新 + 存盘，不含编译、预热、哨兵重采与冷恢复复测）；**两臂均在累计有效训练时间首次达到或超过 `4,200 s` 时结束（不启动起始时刻已 `≥ 4,200 s` 的新批，完整跑完已启动的当前批）**。
   - **臂 1 · `Distill-G32-B2`（零规则对手）**：
     - 沿用 `3b-0b` 锁定的 `G32 (32,8,7)`、`ReplyMode::kOn`、`kBeliefWorldLimit = 16`、政治证明上限 `min(remaining, 4)` 与 `3-perf reactor/relay` 底座；
     - 每批 `512` 局 = `384` 局当前网络双边 `G32` 自博弈（双席学习）+ `128` 局当前网络 `G32` 对裸历史快照池（仅搜索席学习，按发牌号交替 `64/64`；`u ≤ 20` 全部对冻结 `u0224`，`u > 20` 后 `64` 局对冻结 `u0224` + `64` 局按发牌号确定性均匀抽样已存每 20 批快照 `u20, u40, ...`，严禁使用任何规则对手）；
     - 精确沿用 `B2` 损失配方：$\mathcal{L}_{B2} = 2.0\,\mathcal{L}_{\text{distill}} + 0.10\,\mathcal{L}_{\text{anchor}} + 0.00\,\mathcal{H} + 0.15\,\mathcal{L}_{\text{value}} + 0.05\,(\mathcal{L}_{\text{outcome}} + \mathcal{L}_{\text{margin}}) + 0.10\,\mathcal{L}_{\text{cliff}}$（策略项仅对非强制行求均值，含立即胜利根；价值仅回归终局 `z`）；
     - `2` 轮、`minibatch = 4096`（保留尾批）、`Generator(20261216 + u)`、`grad_clip = 0.5`；**纯批号确定性学习率排程**（不依赖墙钟，确保冷恢复逐字节可复现）：`u = 1..4` 线性热身 `3.75e-5 → 1.5e-4`，`u > 4` 按 `max(3.0e-5, 1.5e-4 - 1.2e-4 * (u - 4) / 161)` 线性衰减至 `3.0e-5`。
   - **臂 2 · `Cont-PPO`（等墙钟纯 PPO 止损对照）**：
     - 严格沿用 `3b-0` 已验收的 `P0+B+C` 16 核底座、每批 `2,560` 局（`1,280` 自博弈 + `640` 增长历史池 + `10` OneStep + `316` Greedy + `314` TunedGreedy-S1；历史池含冻结 `u0224` 与每 20 批已存快照）、`4` 轮、`minibatch = 4096`、`grad_clip = 0.5`、原按座 GAE 与 `V2-96-Aux` 五头损失；
     - **纯批号确定性学习率排程**：`u = 1..4` 线性热身 `5.575e-5 → 2.23e-4`，`u > 4` 按 `max(3.0e-5, 2.23e-4 - 1.93e-4 * (u - 4) / 226)` 线性衰减至 `3.0e-5`。

3. **长跑工程审计、熔断红线与最终强对手评测**：
   - **快照与哨兵审计（控体积、保严密）**：每 `20` 批保存一次完整检查点（`u20, u40, ...`）并始终保留末两批 `u_{end-1}`、`u_end`；每批保留轻量统计 JSON、规范化轨迹哈希与在线抽检行为误差（`≤ 5e-4`）；仅对每臂 **3 个哨兵批（`u1`、`u_mid`（最接近 `u_end//2` 的 20 倍数）、`u_end`）** 保留完整原始数组并执行全量独立重采、CPU `pyspiel` 轨迹/标签复核（`0` 差）及首轮冻结梯度投影 Gram 审计；对两臂均执行**终点冷恢复 `u_{end-1} → u_end`** 逐字节一致与 `0` 字节显存漂移验证。
   - **硬熔断止损（触发即停并原样报告，禁止自动调参）**：任一批出现非有限值/OOM/分配重试/活动显存偏移 `≠ 0`/行为差 `> 5e-4`；或连续 `3` 批更新后非强制熵 `< 0.45`；或连续 `3` 批 `anchor_kl > 0.08`。
   - **最终强对手配对评测（全部 10,000 次发牌聚类 Bootstrap 95% 区间，禁用弱规则对手）**：
     - **裸网（温度 `1`，无搜索）**：① 互打 `B2_end vs u0224`、`Cont-PPO_end vs u0224`、`B2_end vs Cont-PPO_end`（另附中点 `B2_mid vs u0224` 检验单调进展）；② 对 `OneStep`（`u0224` / `Cont-PPO_end` / `B2_end`，含分座漏防）；③ 对 `Strategist v12`（`u0224` / `Cont-PPO_end` / `B2_end`，含分座漏防、终局拆解与估值偏差）。
     - **统一开搜 `G32 (kOn)`**：① 互打 `B2_end+G32 vs u0224+G32`、`Cont-PPO_end+G32 vs u0224+G32`、`B2_end+G32 vs Cont-PPO_end+G32`；② 对 `OneStep`（三者开 `G32`，含漏防）；③ 对 `Strategist v12`（三者开 `G32`，含漏防、政治败局拆解与叶/根估值乐观偏差诊断）。
     - **只读诊断探针**：在旧 `g32a/u01`、`g64a/u01` 上报告 `u0224`、`Cont-PPO_end`、`B2_mid`、`B2_end` 的 `value_mse`/`value_bias`/`anchor_kl`/`entropy`/`distill_kl`（纯诊断，不作准入门槛）。
   - 完成后封存 `phase3-search/3b-1/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报。

##### 5.3.2b1 Phase 3b-1-diag · `b201`（`u1..u42`）低熵硬停与梯度尖峰只读诊断（2026-12-25 已批准启动）

`Phase 3b-1` 臂 1 `b201` 在 16 核硬限下运行至 `u42`（累计 `1,104.86 s`、`21,504` 局、活动显存恒定 `2,643,080,704` 字节、零 OOM/重试、42/42 批 `distill_kl` 均下降），因 `u40–u42` 连续三批更新后非强制熵低于 `0.45`（`0.4540 → 0.4445 → 0.4413 → 0.4395`）按合同精准硬停，全部 42 份检查点（`u0001..u0042`）原样保留于 `phase3-search/3b-1/runs/b201/`。

对 `u0001..u0042/summary.json` 复核同时暴露出三项必须先定性再决定修复方案的异常演化：
1. **梯度范数放大 8.6×**：`max_grad_norm` 由 `u4` 的 `0.85` 飙升至 `u27` `4.94`、`u32` `5.57`、`u41` **`7.33`**（`e1 mean = 4.115`）；
2. **训练批价值 MSE 上漂**：`vMSE_pre` 由 `u4` 的 `0.667` 升至 `u32` `0.796`、`u41` `0.787`；
3. **搜索信号衰减 6×**：`d_kl_pre` 由 `u1` 的 `0.156` 收缩至 `u42` 的 `0.026`（`chg%` 由 `4.46%` 降至 `1.38%`），疑似无熵下界与零权重衰减导致策略 logits 尺度扩张并淹没 Gumbel 固定尺度 `σ(Q)`。

**保持 `phase3-search/3b-1/` 完全只读原样不动（不改参、不续训、暂不跑 `Cont-PPO`），在独立目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-1-diag/` 执行只读诊断（严禁改跟踪文件与前序封存、严禁读任何 BGA 分区、严禁动用 `3b-1` 正式评测域 `[2026447500000, 2026447600000)`、严禁 `git commit`，全程 16 核硬限与 `P0` IEEE FP32）**：

1. **检查点棋力演化曲线**（专属互斥诊断评测域 **`[2026447700000, 2026447800000)`**，全部 `256` 副换座 = `512` 局/配置，10,000 次发牌聚类 Bootstrap 种子 `20261216`，同批序与 CPU 重放零差核验）：
   - 裸网互打 `vs u0224`（`[2026447700000, 2026447700256)`）：`u04`、`u10`、`u20`、`u30`、`u42`（精确绘制 `H = 1.03 → 0.82 → 0.61 → 0.51 → 0.44` 裸网强度曲线）；
   - 裸网对 `OneStep`（`[2026447710000, 2026447710256)`，含席 0 / 席 1 漏防）：`u0224`、`u10`、`u20`、`u42`；
   - 开搜 `G32 (kOn)` 互打 `vs u0224 + G32`（`[2026447720000, 2026447720256)`，复用 `3-perf relay`）：`u10+G32`、`u20+G32`、`u42+G32`；
   - 对 **`Strategist v12`**（`9c3304c33e33df49`，`[2026447730000, 2026447730256)`，复用 16 核 `3-perf swift` 连续多臂队列，含分座漏防、每 16 副首副双席原生重搜、政治败局及根估值乐观偏差拆解）：裸网 `u0224 / u20 / u42` 与开搜 `G32` `u0224+G32 / u20+G32 / u42+G32`。

2. **梯度尖峰与 Logit 尺度根因剖析（只读复算，不产生新训练权重）**：
   - 统计 `u0224, u04, u10, u20, u30, u40, u41, u42` 分模块权重范数（`L2`、`max|w|`），并在只读 `3b-0/runs/g32a/u01`、`g64a/u01` 上报告逐节点 `entropy`、`logit_std`、`logit_span`、`top1 − top2` logit 间隔（中位 / p90）、`mean top1_prob`、`value_mse`、`value_bias`、`anchor_kl`、`distill_kl`；
   - 从已存只读 `b201/u0019/state.pt` 与 `u0040/state.pt` 按原发牌精确重采 `u20` 与 `u41`（核对与原 `summary.json` 规范哈希一致），做首轮完整冻结 `9×9` Gram 分支梯度投影与分头范数审计，**精确定位 `u41 max_grad_norm = 7.33` 究竟源于哪个损失分支与参数层**，并统计 `u20` 与 `u41` 上 `G32` 搜改首选比例 `P(argmax π_imp ≠ argmax π_θ)`、`H(π_imp)` 及 `top1−top2` 间隔对 `σ(Q)` 跨度之比。
   - 完成后封存 `phase3-search/3b-1-diag/README.md`（含 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报，由监督据此决定修复方案（如分段熵下界 / logit 约束 / 截断或权重衰减）并重启正式长跑。

##### 5.3.2b2 Phase 3b-1-stab · `u40 → u48` 批内策略偏移控制与 Logit 尺度稳态验证（2026-12-25 已批准启动）

`Phase 3b-1-diag`（`artifacts/restart-s3/arch-v2/phase3-search/3b-1-diag/`，`evidence.sha256` `63a596d5...`，`9,216` 局全量零差重放、`1,086` 个区间复算误差 `0`、`3,360` 项梯度分解复算最大差 `6.71e-14`）已通过独立复核，确立三项关键事实：
1. **低熵停机未见崩塌，且 `u42` 已显著击败 `Strategist v12`**：裸网对 `v12` 从 `21.48%` 飙升至 **`51.56% [47.07, 55.86]`**（`+30.08 pp`，政治败局 `-37.89 pp`），开 `G32` 对 `v12` 达 **`56.64% [52.15, 60.94]`**（较 `u20+G32` 仍显著高 `+7.03 pp [+1.37, +12.89]`，政治败局减少 `170` 局）；`0.45` 熵熔断线过高，真实崩塌底线应下调至 `0.20`。
2. **`u41` 梯度尖峰（`7.33`）由批内策略偏移振荡（`20A` Edge-of-Stability）主导**：高强度区（`logit_span ≈ 13.8`）下策略 Fisher 曲率较 `u20` 放大约 `6×`，而 `lr = 1.224e-4` 仍处于峰值 `81.6%` 且在 Adam 连续裁剪下每步仍移动 `±lr`，导致 `u41` 首轮第 2–3 小批 `20A` 飙升至 `6.989`（投影 `+95.19%`，`R` 投影 `-1.46%`，`clip_factor = 0.218`，价值 MSE 降幅被压缩至 `0.0118`），而非价值头或样本构成所致。
3. **搜索改选空间收窄需防长跑漂移**：`u20 → u41` 期间 `G32` 搜改首选率从 `8.25%` 降至 `5.00%`，固定面板 logit 间隔放大至起点 `3×`（`score.weight` 范数仅增 `8.94%`，主因为候选表征分离增强）。

在重启 70 分钟正式双臂长跑 `3b-1b` 前，先以**约 10–12 分钟**在真实高刚度起点（只读 `3b-1/runs/b201/u0040/state.pt`）上执行精准两段式稳态验证 **`Phase 3b-1-stab`**（独立封存 `artifacts/restart-s3/arch-v2/phase3-search/3b-1-stab/`，严禁修改跟踪文件、`3b-1/` 停机目录或前序封存、严禁读任何 BGA 分区、严禁动用 `3b-1` 正式评测域 `[2026447500000, 2026447600000)` 或 `Cont-PPO` 域 `[2026446400000, 2026447400000)`、严禁 `git commit`；全程永久 16 核硬限、`P0` IEEE FP32、单捕获流、引擎 `8cb5e749...`）：

1. **Part 1 · `u40 → u41` 同批反事实扫描（零新搜索采集，精确复用原 `u41` `512` 局与同小批序列）**：
   - 从只读 `3b-1/runs/b201/u0040/state.pt`（原 85 模型张量 + 原 249 Adam 状态张量，仅覆盖 `param_groups[0]['lr']`；保持 `eps=1e-5, betas=(0.9,0.999), weight_decay=0, fused=True, grad_clip=0.5`）出发，在原 `u41` 精确重采批（`53,436` 非强制行，同 `Generator(20261216 + 41)` 排列，先核对与原 `u41` 规范哈希零差）上对比原 `Base`（`2ep, lr=1.224e-4, λ_z=0`）与以下 6 组正交控制：
     - **`C1` (`2ep-LR3x`)**：`epochs=2, lr=4.0e-5, λ_z=0`；
     - **`C2` (`2ep-LR4x`)**：`epochs=2, lr=3.0e-5, λ_z=0`；
     - **`C3` (`1ep-LR2x`)**：`epochs=1, lr=6.0e-5, λ_z=0`；
     - **`C4` (`1ep-LR3x`)**：`epochs=1, lr=4.0e-5, λ_z=0`；
     - **`C5` (`2ep-LR4x-z3e4`)**：`epochs=2, lr=3.0e-5, λ_z=3.0e-4`；
     - **`C6` (`1ep-LR3x-z3e4`)**：`epochs=1, lr=4.0e-5, λ_z=3.0e-4`。
   - **中心化合法 Logit 方差正则 $\mathcal{L}_z$ 严格定义**：仅对非强制行（`n_legal > 1`）求均值，逐行仅在合法动作上计算均值 $\bar{z}_s = \frac{1}{|A(s)|}\sum_{a\in A(s)} z_{s,a}$ 与方差 $v_s = \frac{1}{|A(s)|}\sum_{a\in A(s)} (z_{s,a}-\bar{z}_s)^2$，再对非强制行取均值并乘系数 $\lambda_z$ 加到总损失（平移不变；强制行与填充位梯度严格为零）。
   - 对 6 组均按扩展 `10×10` Gram（`[distill, anchor, entropy, logit_l2, value, outcome, margin, cliff_t6, aux_sum, total]`）逐小批记录全步实际轨迹的 `‖g‖`、`‖D‖`、`‖20A‖`、`‖R‖`、`20A_proj`、`R_proj`、`value_proj`、`zL2_proj`、`clip_factor`（沿用 `3b-1-diag` 定义）以及更新后全批 `distill_KL`、`anchor_KL`、`entropy`、`value_MSE` 与 `logit_span`（核验 `D=20A+R` 复算差 `< 1e-12`）。
   - **事前锁定 Part 1 → Part 2 自动晋级规则**（禁止事后调参）：
     - 准入条件（全步覆盖该组全部小批）：① 完整小批（`n=4096`）`max_grad_norm_full ≤ 1.50` 且含尾批全部小批 `max_grad_norm_all ≤ 2.00`；② 全步中位 `20A_proj ≤ 0.60` 且中位 `R_proj ≥ +0.25`；③ 均值 `clip_factor ≥ 0.65`；④ 更新后全批 `post_distill_KL < pre_distill_KL` 且 `pre_value_mse − post_value_mse ≥ 0.015`；⑤ 对 `C5/C6` 另须满足中位 `zL2_proj ≤ 0.25`。
     - 晋级槽位（锁名次后再跑 Part 2）：**槽位 A** 取 `{C1, C2, C3, C4}` 中通过准入且全批 `distill_KL` 降幅（`pre_KL − post_KL`）最大者；**槽位 B** 取 `{C5, C6}` 中通过准入且 `distill_KL` 降幅最大者（若两者均未通过，则递补 `{C1..C4}` 次优通过者；若总通过不足 1 组则停在 Part 1 汇报）。平手依次按更高 `median(R_proj)`、更低 `max_grad_norm_full`、更小编号打破。

2. **Part 2 · 晋级 2 组在线 8 批稳态压测（`u41..u48`、`4,096` 局/组）与快速无规则健全核验**：
   - **专属互斥种子域**：在线 8 批共享配对发牌 **`[2026447800000, 2026447804096)`**（两组同从 `b201/u0040/state.pt` 与只读历史池 `{0: u0224, 20: b201/u20, 40: b201/u40}` 出发，每批 `384` 自博弈 + `64` 对裸 `u0224` + `64` 按 `teacher.py` 确定性抽 `{20, 40}`，恒定各自候选 `lr/epochs/λ_z` 跑 8 批 `u41..u48`，零规则对手）；快速裸网健全互打域 **`[2026447810000, 2026447810256)`**（`256` 副换座 = `512` 局/对，仅跑 `SlotA_u48` 与 `SlotB_u48` 分别对 `u0224` 及对 `b201_u42`，不跑 OneStep / v12）。
   - **工程与熔断口径**：沿用全部数值、显存（`active_bytes` 零漂移）、行为误差（`≤ 5e-4`）及连续 3 批 `anchor_kl > 0.08` 硬熔断；低熵熔断线下调至 **`0.20`**（连续 3 批 `< 0.20` 硬停）。对两组均核验：① `u48` 独立重采 + `10×10` Gram 分解（核查稳态 `u42..u48` 是否持续无振荡，且 `G32` 搜改首选率与 `logit_span` 走势稳定）；② **`u47 → u48` 冷恢复逐字节一致**与零显存漂移；③ 固定面板（`g32a/u01, g64a/u01`）探针与 4 组裸网互打精确重放及 10,000 次发牌聚类 Bootstrap（种子 `20261216`）。
   - 完成后封存 `phase3-search/3b-1-stab/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报，由监督据此锁定最终配方并正式放行 70 分钟双臂 `Phase 3b-1b`。

##### 5.3.2b3 Phase 3b-1-stab2 · 优化器阻尼（`reset_m` / `β1` / `eps=1e-3`）批内策略偏移控制与 `u40 → u48` 稳态验证（2026-12-25 已批准启动）

`Phase 3b-1-stab`（`artifacts/restart-s3/arch-v2/phase3-search/3b-1-stab/`，`evidence.sha256` `aed93163...`，`154` 步 `18,648` 项复算误差 `3.675e-14`，`Base` 逐字节复现 `7.329541`）在 Part 1 按零晋级规则干净停机（`0/6`），并直接揭示了单纯降 `lr` 无法在单批全步过线的三重精确机制：
1. **跨批残留动量与 `β1=0.9` 四步谐振**：`Base/C3/C1/C2` 在 `u41` 第 1 次 Adam 更新后（第 2 小批）`‖20A‖ / lr` 恒定为 `3.85e4–3.94e4`，且因 `β1=0.9` 保持 90% 历史动量，第 3 小批继续同向过冲 `1.48×–1.59×`，形成周期 4 步的阻尼振荡；但一旦残留 `m_u40` 在 `C1` 首轮衰减，**`C1` 第二轮即自然降至中位 `20A = 0.4395`、`R = +0.4438`**，且全批 `distill_KL` 降幅（`0.001799`）反超 `Base`（`0.001428`）`+26%`；
2. **`Adam(eps=1e-5)` 过度放大主干小梯度层与 ReLU 稀疏放大器**：只读剖析 `b201/u0040/state.pt` 优化器状态可见，`base.global_net.0.weight`（`526,848` 参，`mean_sv = 8.58e-5`）占全网单步 L2 步长平方的 **`52.16%`**，而 `base.value.weight`（`384` 参）单参梯度尺度大 `20×`（`mean_sv = 1.66e-3`）；同时 `global_net.3/5.layers.1` 中仅 `14/384` 与 `96/384` 个 ReLU 神经元存活（单神经元 `373/323` 独占各自层梯度能量 `99.7% / 74.2%`），使主干微移经 `20A` 剧烈放大，而全局降 `lr` 又同步压慢价值头更新（`Base` 自身在 `u41` 价值 MSE 降幅仅 `0.011765`，故旧门槛 `≥ 0.015` 脱离 `u41` 基准）；
3. **中心化合法 logit 方差正则（`λ_z = 3e-4`）方向有效**：`C5` 将 `logit_span` 从 `14.738` 压至 `14.306`、熵由 `0.442` 护至 `0.451`，且正则投影仅 `0.019`（远低于 `0.25`）。

保持 `3b-1/` 停机目录与 `3b-1-stab/` 封存目录完全只读不动，在独立目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-1-stab2/` 执行优化器阻尼两段式验证（严禁修改跟踪文件与前序封存、严禁读任何 BGA 分区、严禁动用 `3b-1` 正式评测域 `[2026447500000, 2026447600000)`、`Cont-PPO` 域 `[2026446400000, 2026447400000)` 或 `3b-1-stab` 已登记区间、严禁 `git commit`；全程 16 核硬限、`P0` IEEE FP32、单捕获流、引擎 `8cb5e749...`）：

1. **Part 1 · `u40 → u41` 优化器阻尼 6 组反事实扫描（零新搜索采集，精确复用原 `u41` `512` 局与 `Base` 参考）**：
   - 从只读 `3b-1/runs/b201/u0040/state.pt`（原 85 模型张量 + 原 249 Adam 张量；凡标 `reset_m=True` 者在每批更新开始前将全部参数 `exp_avg` 置零，保留 `exp_avg_sq` 与 `step` 连续）出发，保持 `B2` 损失权重、`epochs=2`、`mb=4096`、`weight_decay=0`、`fused=True`、`grad_clip=0.5` 与同排列种子 `20261257`，对比 `Base`（核对逐字节复现 `7.329541`）与以下 6 组正交阻尼配方：
     - **`S1` (`ResetM-LR4e5`)**：`lr=4.0e-5, betas=(0.9, 0.999), eps=1e-5, reset_m=True, λ_z=0`（纯剥离 `m_u40` 对照 `C1`）；
     - **`S2` (`B1_05-LR25e5`)**：`lr=2.5e-5, betas=(0.5, 0.999), eps=1e-5, reset_m=True, λ_z=0`（短记忆 `β1=0.5` 消谐振，方差等效调 `lr`）；
     - **`S3` (`B1_00-LR20e5`)**：`lr=2.0e-5, betas=(0.0, 0.999), eps=1e-5, reset_m=True, λ_z=0`（零动量纯 RMS-Adam，方差等效调 `lr`）；
     - **`S4` (`Eps1e3-LR8e5`)**：`lr=8.0e-5, betas=(0.9, 0.999), eps=1e-3, reset_m=True, λ_z=0`（`eps=1e-3` 抑制主干小梯度放大、保持价值头高效更新）；
     - **`S5` (`Eps1e3-B1_05-LR6e5`)**：`lr=6.0e-5, betas=(0.5, 0.999), eps=1e-3, reset_m=True, λ_z=0`（`eps=1e-3` 主干阻尼 + `β1=0.5` 消谐振联合）；
     - **`S6` (`Eps1e3-B1_05-LR6e5-z3e4`)**：`lr=6.0e-5, betas=(0.5, 0.999), eps=1e-3, reset_m=True, λ_z=3.0e-4`（`S5` + 平移不变中心化合法 logit 方差正则）。
   - 沿用 `3b-1-stab` 完整 `10×10` Gram 分解（复算 `D=20A+R` 最大差 `< 1e-12`）、`health.choice`（`53,436` 行）判定分母（另报全量 `54,023` 行）与全小批算术均值 `clip_factor`。
   - **事前锁定 Part 1 → Part 2 自动晋级规则**（按 `Base u41` 实测基准标定，禁止事后调参）：
     - 准入条件（全步覆盖该组 28 个小批）：① 完整小批 `max_grad_norm_full ≤ 1.50` 且含尾批全部小批 `max_grad_norm_all ≤ 2.00`；② 全步中位 `20A_proj ≤ 0.60` 且中位 `R_proj ≥ +0.25`；③ 均值 `clip_factor ≥ 0.65`；④ `pre_KL − post_KL ≥ 0.0010`（至少达 `Base 0.001428` 的 `70%`）且 `pre_vMSE − post_vMSE ≥ 0.0080`（至少达 `Base 0.011765` 的 `68%`）；⑤ 对 `S6` 另须满足中位 `zL2_proj ≤ 0.25`。
     - 晋级槽位（锁名次后再跑 Part 2）：**槽位 A** 取 `{S1, S2, S3, S4, S5}` 中达标且全批 `distill_KL` 降幅最大者；**槽位 B** 取达标的 `S6`（若 `S6` 未达标则递补 `{S1..S5}` 次优达标者；若仅 `S6` 达标则仅跑 `S6`；若总达标为 0 则立即停在 Part 1 汇报，绝不晋级未达标组）。平手依次按更高 `ΔvMSE`、更高 `median(R_proj)`、更低 `max_grad_norm_full`、更小编号打破。

2. **Part 2 · 晋级组在线 8 批稳态压测（`u41..u48`、`4,096` 局/组）与快速裸网核验**：
   - **专属互斥新种子域**：在线 8 批共享配对发牌 **`[2026447820000, 2026447824096)`**（两组同从只读 `b201/u0040/state.pt` 与只读历史池 `{0: u0224, 20: b201/u20, 40: b201/u40}` 出发，每批开始前按各自配方执行 `reset_m`，保持 `exp_avg_sq` 与 `step` 连续，每批 `384` 自博弈 + `64` 对裸 `u0224` + `64` 按 `teacher.py` 确定性抽 `{20, 40}`，零规则对手）；快速裸网健全互打域 **`[2026447830000, 2026447830256)`**（`256` 副换座 = `512` 局/对，仅跑晋级终点对 `u0224` 及对 `b201_u42`，不跑 OneStep / v12）。
   - **工程、熔断与审计口径**：低熵硬停线 `0.20`（连续 3 批 `< 0.20` 硬停），其余显存零漂移、行为误差 `≤ 5e-4`、连续 3 批 `anchor_kl > 0.08` 硬熔断不变；对每个晋级组核验 `u48` 独立重采 + `10×10` Gram 分解（含稳态 `u42..u48` 梯度、搜改首选率与 `logit_span` 演进）、**`u47 → u48` 冷恢复逐字节一致**与零显存漂移、固定面板（`g32a/u01, g64a/u01`）探针及裸网互打精确重放与 10,000 次发牌聚类 Bootstrap（种子 `20261216`）。
   - 完成后封存 `phase3-search/3b-1-stab2/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报。

##### 5.3.2b4 Phase 3b-1-stab3 · `S1`（`reset_m` + 标准 `Adam`）单/双轮与轮首清零定型及 `u40 → u48` 在线稳态压测（2026-12-25 已批准启动）

`Phase 3b-1-stab2`（`artifacts/restart-s3/arch-v2/phase3-search/3b-1-stab2/`，`evidence.sha256` `68b0a5c4...`，`196` 步 `23,646` 项复算误差 `3.675e-14`，`Base` 逐字节复现 `7.329541`）在 Part 1 按零晋级规则停机（`0/6`），并给出了决定性实证：
1. **`reset_m` + 标准 `Adam(β1=0.9, β2=0.999, eps=1e-5)`（`S1`）全面领先**：仅在批首清零一阶矩，即令首轮完整小批峰值由 `Base 7.330 / C1 2.436` 骤降 **`8.05×`** 至 **`0.9100`**（`0/13` 完整小批超限，首轮中位 `20A = 0.485`、`R = +0.444`、`clip = 0.777`），全批 `distill_KL` 降幅（`0.001986`）与价值 MSE 降幅（`0.013773`）分别反超 `Base` **`+39.1%`** 与 **`+17.1%`**，7 项门槛通过 6 项，仅次轮第 4/8 步（受首轮 775 行尾批冲击与次轮满额动量影响）略超至 `1.860 / 1.512`；
2. **低 `β1` 均被首步系数 `lr × (1 − β1)` 放大**：实测第 2 步 `‖20A‖` 倍率（`3.110 / 4.956 / 3.716`）与理论倍率（`3.125 / 5.000 / 3.750`）精确吻合，`S4 (eps=1e-3)` 在全部核心指标上均弱于 `S1`。

保持所有前序封存、停机目录与原 7 项准入门槛一字不改，在独立目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-1-stab3/` 执行 **`S1` 家族 5 组定型验证**（严禁修改跟踪文件与前序封存、严禁读任何 BGA 分区、严禁动用 `3b-1` 正式评测域 `[2026447500000, 2026447600000)`、`Cont-PPO` 域或前两轮已登记区间、严禁 `git commit`；全程 16 核硬限、`P0` IEEE FP32、单捕获流、引擎 `8cb5e749...`）：

1. **Part 1 · `u40 → u41` `S1` 家族 5 组精确扫描（零新搜索采集，沿用原 `Base` 校准与完全相同 7 项门槛）**：
   - 从只读 `3b-1/runs/b201/u0040/state.pt` 与原 `u41` 精确重采批（`53,436` 非强制行，种子 `20261257`）出发，全部 5 组统一采用标准 `B2` 损失权重与 fused `Adam(betas=(0.9, 0.999), eps=1e-5, weight_decay=0, grad_clip=0.5)`（`exp_avg_sq` 与 `step` 连续）：
     - **`R0` (`S1-1ep-LR4e5`)**：`epochs=1, lr=4.0e-5, reset_m=batch_start, λ_z=0`（直测 `S1` 单轮完整 `ΔdKL` 与 `ΔvMSE`）；
     - **`R1` (`S1-1ep-LR6e5`)**：`epochs=1, lr=6.0e-5, reset_m=batch_start, λ_z=0`（单轮提速与更高步长）；
     - **`R2` (`S1-2ep-LR3e5`)**：`epochs=2, lr=3.0e-5, reset_m=batch_start, λ_z=0`（批首清零 + 双轮 `0.75×` 学习率）；
     - **`R3` (`S1-2ep-ResetEp-LR4e5`)**：`epochs=2, lr=4.0e-5, reset_m=each_epoch, λ_z=0`（每轮开始前均清零 `exp_avg`，消除首轮 775 行尾批冲击并保留 `S1` 满速）；
     - **`R4` (`S1-2ep-ResetEp-LR3e5-z3e4`)**：`epochs=2, lr=3.0e-5, reset_m=each_epoch, λ_z=3.0e-4`（每轮清零 + 中心化合法 logit 方差正则，检验长跑 `logit_span` 与 `G32` 搜改率稳态）。
   - **完全沿用 `3b-1-stab2` 准入门槛与 `health.choice`（`53,436` 行）判定分母（另报 `54,023` 行）与全小批算术均值 `clip_factor`**：① 完整峰值 `≤ 1.50` 且含尾峰值 `≤ 2.00`；② 全步中位 `20A_proj ≤ 0.60` 且中位 `R_proj ≥ +0.25`；③ 均值 `clip_factor ≥ 0.65`；④ `ΔdKL ≥ 0.0010` 且 `ΔvMSE ≥ 0.0080`；⑤ `R4` 另须中位 `zL2_proj ≤ 0.25`。
   - **事前锁定槽位**：**槽位 A** 取 `{R0, R1, R2, R3}` 中达标且 `ΔdKL` 最大者；**槽位 B** 取达标的 `R4`（若 `R4` 未达标则递补 `{R0..R3}` 次优达标者；若仅 `R4` 达标则仅跑 `R4`；若总达标为 0 立即停在 Part 1 汇报）。平手依次按更高 `ΔvMSE`、更高 `median(R_proj)`、更低 `max_grad_norm_full`、更小编号打破。

2. **Part 2 · 晋级组在线 8 批稳态压测（`u41..u48`、`4,096` 局/组）与快速裸网核验**：
   - **专属互斥新种子域**：在线 8 批共享配对发牌 **`[2026447840000, 2026447844096)`**（同从只读 `b201/u0040/state.pt` 与只读历史池 `{0: u0224, 20: b201/u20, 40: b201/u40}` 出发，按各自 `reset_m` 规则保持 `exp_avg_sq` 与 `step` 连续，每批 `384` 自博弈 + `64` 对裸 `u0224` + `64` 按 `teacher.py` 确定性抽 `{20, 40}`，零规则对手）；快速裸网健全互打域 **`[2026447850000, 2026447850256)`**（`256` 副换座 = `512` 局/对，仅跑晋级终点分别对 `u0224` 及对 `b201_u42`，不跑 OneStep / v12）。
   - **工程、熔断与审计口径**：低熵硬停线 `0.20`（连续 3 批 `< 0.20` 硬停），其余显存零漂移、行为误差 `≤ 5e-4`、连续 3 批 `anchor_kl > 0.08` 硬熔断不变；对每个晋级组核验 `u48` 独立重采 + `10×10` Gram 分解（含稳态 `u42..u48` 完整/含尾峰值、搜改首选率与 `logit_span` 走势）、**`u47 → u48` 冷恢复逐字节一致**与零显存漂移、固定面板（`g32a/u01, g64a/u01`）探针及裸网互打精确重放与 10,000 次发牌聚类 Bootstrap（种子 `20261216`）。
   - 完成后封存 `phase3-search/3b-1-stab3/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报，通过后立即定型放行 70 分钟双臂 `Phase 3b-1b`。

##### 5.3.2b5 Phase 3b-1-online · `R2` vs `R2z`（`u41..u48`）在线 8 批稳态、冷恢复与 Logit 跨度实证（2026-12-25 已批准启动）

`Phase 3b-1-stab3`（`artifacts/restart-s3/arch-v2/phase3-search/3b-1-stab3/`，`evidence.sha256` `1885ee40...`，`140` 步 `16,936` 项复算最大差 `3.675e-14`，`Base` 逐字节复现 `7.329541`）在 Part 1 按既有 `1.50` 单批门槛停机（`0/5`），并彻底完成了单批归因收口：
1. **`R2`（`2 轮, lr=3.0e-5, 批首 reset_m, λ_z=0`）已彻底消除 `u41` 振荡**：首轮完整峰值骤降 **`9.00×`** 至 **`0.8142`**（`0/13` 超限，中位 `20A=0.299 / R=+0.606 / clip=0.858`），全批 `28` 步中位 `20A=0.514`、`R=+0.438`、`clip=0.762`，`Δdistill_KL=0.001808`（反超 `Base` **`+26.6%`**），`Δvalue_MSE=0.011686`（达 `Base` `99.3%` 且偏差减半）；26 个完整小批中仅次轮第 4 步一处因 `20A (1.16)` 与高信号 `R (0.67)` **同向叠加（`cos = +0.644`）** 达 `1.6662`——仍严格低于健康 `u20` 的 `1.6733`；
2. **明确排除每轮再清零（`R3`）与单轮（`R0/R1`）**：`R3` 次轮再清零使次轮新增 `KL/MSE` 降幅腰斩且峰值反升 `10.9%`；`R0` 单轮因步数减半使 `ΔvMSE` 降至 `0.00665`；而 `R4` 证实 `λ_z = 3e-4` 可有效反转 `logit_span` 上漂（`14.635 → 14.373`）并轻度护熵（`0.445 → 0.449`）。

**不再围绕单个小批做第 4 轮离线门槛微调**，直接以约 10 分钟执行独立在线 8 批稳态实证 **`Phase 3b-1-online`**（独立封存 `artifacts/restart-s3/arch-v2/phase3-search/3b-1-online/`，严禁修改跟踪文件、前序封存及 `3b-1` 停机目录，严禁读任何 BGA 分区或动用 `3b-1` 正式评测域 `[2026447500000, 2026447600000)`、`Cont-PPO` 域及前序已登记区间，严禁 `git commit`；全程永久 16 核硬限、`P0` IEEE FP32、单捕获流、引擎 `8cb5e749...`）：

1. **双臂配对在线 8 批稳态压测（`u41..u48`、`4,096` 局/臂，零规则对手）**：
   - 两臂同从只读 `3b-1/runs/b201/u0040/state.pt`（原 85 模型张量 + 249 Adam 张量，`step=1100`）及只读历史池 `{0: u0224, 20: b201/u0020, 40: b201/u0040}` 出发，在专属互斥新配对发牌 **`[2026447860000, 2026447864096)`**（第 `u ∈ [41..48]` 批用 `[2026447860000+(u-41)*512, 2026447860000+(u-40)*512)`，每批 `384` 双边 `G32 (32,8,7,kOn)` 自博弈 + `64` 对裸 `u0224` + `64` 按 `teacher.py` 确定性抽 `{20, 40}`）上各自连续运行 8 批：
     - **臂 A · `R2`**：`epochs=2`、恒定 `lr=3.0e-5`、标准 fused `Adam(betas=(0.9,0.999), eps=1e-5, weight_decay=0)`、`grad_clip=0.5`、**仅在每批开始前清零 `exp_avg`（轮间保留动量，`exp_avg_sq` 与 `step` 跨批连续）**、原 `B2` 损失权重（`λ_z = 0`）；
     - **臂 B · `R2z`**：除加入平移不变中心化合法 logit 方差正则 `λ_z = 3.0e-4`（沿用 `3b-1-stab3` 已验定义，强制行与填充位梯度严格为零）外，与 `R2` 逐项一致（同样仅批首清零 `exp_avg`，轮间保留）。
   - **熔断与计时口径**：保留全部数值、显存（`active_bytes` 零漂移）、行为误差（`u41/u48` 全量、其余抽检 `4,096` 行，均 `≤ 5e-4`）及连续 3 批 `anchor_kl > 0.08` 硬熔断；低熵熔断线按 `3b-1-diag` 结论下调至 **`0.20`**（连续 3 批非强制更新后熵 `< 0.20` 硬停）。本阶段以稳态与正确性验收为核心，如实记录各批墙钟与外部负载，不因短时外部负载 `> 3.5` 核而丢弃或重跑确定性训练批（仍严格核验容器 cgroup `≤ 16.0` 核）。

2. **稳态审计、冷恢复与极速裸网配对核验**：
   - 逐批记录两臂 `u41..u48` 的 `health.choice`（另报 `all`）指标：`pre/post distill_KL`、`anchor_KL`、`entropy`、`value_mse`、`value_bias`、`logit_span`、`top1−top2` 间隔、`>99%` 首选占比、`G32` 搜改首选率、`max_grad_full`、`max_grad_all`、`clip_factor` 与 `active_bytes`；
   - 对两臂分别完成：① **`u48` 独立重采 + CPU `pyspiel` 零差重放 + `10×10` 实际轨迹 Gram 分解**（验证 `D=20A+R` 最大差 `< 1e-12`，确认连续 8 批后稳态无振荡）；② **`u47 → u48` 冷恢复逐字节一致**（模型权重、Adam 状态与规范轨迹逐字节一致、活动显存零漂移）；③ 固定面板（`g32a/u01, g64a/u01`）探针（`u40, R2_u48, R2z_u48`）；
   - 在专属新域 **`[2026447870000, 2026447870256)`**（`256` 副换座 = `512` 局/对，裸网温度 `1` 无搜索，精确同批序与 CPU 重放零差 + 10,000 次发牌聚类 Bootstrap 种子 `20261216`）跑 5 组极速互打（共 `2,560` 局，不跑 OneStep / v12）：`R2_u48 vs u0224`、`R2z_u48 vs u0224`、`R2_u48 vs b201_u42`、`R2z_u48 vs b201_u42` 与 **`R2z_u48 vs R2_u48`**。
   - 完成后封存 `phase3-search/3b-1-online/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报，由监督据此锁定最终胜出配方并正式放行 70 分钟等墙钟双臂 `Phase 3b-1b`。

##### 5.3.2c Phase 3b-1b · 稳态化等墙钟 70 分钟在线搜索蒸馏（`Distill-G32-R2`）vs 纯 PPO 续训（`Cont-PPO`）正式对照（2026-12-25 已批准启动）

`Phase 3b-1-online`（`artifacts/restart-s3/arch-v2/phase3-search/3b-1-online/`，`evidence.sha256` `c4bfe896...`，`112` 区间复算误差 `0`，`56` 份 Gram `D=20A+R` 最大差 `4.108e-15`，`u47→u48` 冷恢复逐字节一致与 `0` 字节显存漂移）在真实在线 8 批（`u41..u48`）高刚度区完成了决定性选型：
1. **锁定 `R2`（`λ_z = 0` + 批首 `reset_m`）为 `3b-1b` 正式配方**：`R2` 末两批（`u47–u48`，`52` 个完整小批）超过 `2.0` 为 **`0/52`**（`u48` 峰值 `1.744`，平均 `clip_factor = 0.705`），`8/8` 批均同时降低 `distill_KL` 与 `value_MSE`，且 `u45–u48` 更新后熵已在 **`0.422`** 处自然企稳（`0.4231 → 0.4214 → 0.4222 → 0.4218`）、`G32` 搜改首选率企稳于 **`4.90%`**；
2. **淘汰 `R2z`（`λ_z = 3e-4`）作正式主臂**：`R2z` 虽缩小 logit 跨度（`15.63 → 13.46`），但因降低跨度提高了 softmax 曲率导致末两批出现密集梯度尖峰（`u47` 达 `3.652`、`13/52` 完整小批超 `2.0`、`clip` 跌至 `0.491`），且裸网正面互打（`50.29% [46.29, 54.39]`）与对 `u0224 / b201 u42` 均未见棋力优势。

在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-1b/`** 正式执行 **70 分钟等墙钟双臂对照**（严禁修改跟踪文件、前序封存及 `3b-1` 停机目录，严禁读任何 BGA 分区，严禁 `git commit`；全程永久 16 核硬限 `--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL=1`、`P0` IEEE FP32、单捕获流、引擎 `8cb5e749...`、`schema 1 / action 1 / state 11`；两臂同从只读 `V2-96-Aux/u0224.pt` `6e68ffb4...` / 全 85 张量 `620d18f84e34` 与全零矩 fused `Adam` 启动）：

1. **专属互斥种子域**（全 7 棵工作树与含 `3b-1-online` 在内全部既有区间互斥核验）：
   - 臂 1 `Distill-G32-R2` 训练域：**`[2026447880000, 2026448000000)`**（`120,000` 局 = 最多 `234` 批 × `512`，完全避开 `b201` 旧域）；
   - 臂 2 `Cont-PPO` 训练域：**`[2026446400000, 2026447400000)`**（`1,000,000` 局，原预留域未动用）；
   - `3b-1b` 专属正式评测域：**`[2026447500000, 2026447600000)`**（原预留正式评测域未动用）：
     - `Direct H2H`（`256` 副换座 = `512` 局/对）：`[2026447500000, 2026447500256)`；
     - `OneStep`（`256` 副换座 = `512` 局/配置，含全量分座一手漏防）：`[2026447510000, 2026447510256)`；
     - `Strategist v12`（`9c3304c33e33df49`，`256` 副换座 = `512` 局/配置，复用 16 核 `3-perf swift` 连续多臂队列，含全量分座一手漏防、每 16 副首副双席原生重搜、政治败局拆解与根/叶估值乐观偏差诊断）：`[2026447520000, 2026447520256)`。

2. **等墙钟双臂训练合同（每臂严格 `4,200 s` = 70 分钟）**：
   - **统一预算与外部负载口径**：每臂累计有效训练批同步墙钟（采集 + 打包 + 行为核验 + 重置 + 更新 + 健康复算 + 存盘，不含编译、预热、哨兵重采与冷恢复复测）首次 `≥ 4,200 s` 时结束（完整跑完已启动的当前批，不启动起始时刻已 `≥ 4,200 s` 的新批）。开工前核验 GPU 空闲且无并行训练/评测容器；训练期严格执行 16 核 cgroup 硬限并如实记录每批外部负载，不因共享桌面 `3.5–6.0` 核短时波动而丢弃重跑确定性训练批（仅当出现并行 GPU 任务、单批外部均值持续 `> 6.0` 核或进程中断时隔离该批并从最后干净点同种子冷恢复续跑）。
   - **臂 1 · `Distill-G32-R2`（零规则对手）**：
     - 搜索与对局：沿用 `G32 (32,8,7)`、`ReplyMode::kOn`、`kBeliefWorldLimit = 16`、政治证明上限 `min(remaining, 4)` 与 `3-perf reactor/relay`；每批 `512` 局 = `384` 双边 `G32` 自博弈 + `128` 对裸历史快照（`u ≤ 20` 全对 `u0224`；`u > 20` 为 `64` 对 `u0224` + `64` 按发牌号确定性均匀抽样已存每 20 批快照 `range(20, u, 20)`，零规则对手）；
     - 损失与优化器：沿用 `B2` 损失权重（`distill=2.0, anchor=0.10, entropy=0, value=0.15, outcome=0.05, margin=0.05, cliff_t6=0.10`, `λ_z=0`）、`epochs=2`、`minibatch=4096`（保留尾批）、`Generator(20261216 + u)`、标准 fused `Adam(betas=(0.9,0.999), eps=1e-5, weight_decay=0)`、`grad_clip=0.5`；**每批更新开始前（Epoch 1 MB 1 前）清零全部参数 `exp_avg`（轮间保留一阶矩，`exp_avg_sq` 与 `step` 跨批连续）**；
     - **纯批号确定性分段线性学习率**：`u ∈ [1, 4]` 为 `3.75e-5 * u`（热身至 `1.50e-4`）；`u ∈ [5, 40]` 为 `1.50e-4 − 1.20e-4 * (u − 4) / 36`（平滑降至 `R2` 实证稳态点 `3.00e-5`）；`u > 40` 为 `max(1.50e-5, 3.00e-5 − 1.50e-5 * (u − 40) / 125)`（平滑降至 `1.50e-5` 防止百批后高刚度回弹）。
   - **臂 2 · `Cont-PPO`（等墙钟纯 PPO 对照）**：
     - 完全沿用 §5.3.2b（`3b-0` 已验收 `P0+B+C` 16 核底座、每批 `2,560` 局原混合池、`4` 轮、`mb=4096`、`grad_clip=0.5`、原按座 GAE 与 `V2-96-Aux` 五头损失、纯批号线性排程 `u=1..4` 热身至 `2.23e-4`、`u>4` 按 `max(3.0e-5, 2.23e-4 − 1.93e-4*(u−4)/226)` 衰减）。

3. **长跑熔断、哨兵审计与正式强对手评测**：
   - **硬熔断红线（触发即停并原样报告，禁止自动调参）**：任一批出现非有限值 / OOM / 分配重试 / 活动显存漂移 `≠ 0` / 行为误差 `> 5e-4`；或连续 `3` 批非强制更新后熵 **`< 0.20`**；或连续 `3` 批 `anchor_kl > 0.08`。
   - **检查点、三哨兵与冷恢复**：每 `20` 批保存完整检查点（`u20, u40, ...`）并保留末两批（`u_{end-1}`, `u_end`）；`u1`、每 20 批倍数及 `u_end` 全量行为核验，其余抽检 `4,096` 行；每臂对 **3 个哨兵批（`u1`、`u_mid`（距 `u_end//2` 最近的正 20 倍数，平距取早）、`u_end`）** 执行独立重采、CPU `pyspiel` 零差重放及梯度 Gram 投影审计（`Distill-G32-R2` 另核验 `D=20A+R` 复算差 `< 1e-12`）；两臂均执行 **`u_{end-1} → u_end` 冷恢复逐字节一致**与零显存漂移验证。
   - **最终强对手配对评测（全部 10,000 次发牌聚类 Bootstrap 95% 区间，种子 `20261216`，禁用弱规则对手与任何 BGA 分区）**：
     - **裸网（温度 `1`，无搜索）**：① `Direct H2H`（`R2_end vs u0224`、`Cont-PPO_end vs u0224`、`R2_end vs Cont-PPO_end`、`R2_mid vs u0224`）；② `OneStep`（`u0224`、`Cont-PPO_end`、`R2_end`）；③ `Strategist v12`（`u0224`、`Cont-PPO_end`、`R2_end`）；
     - **统一开搜 `G32 (kOn)`**：① `Direct H2H`（`R2_end+G32 vs u0224+G32`、`Cont-PPO_end+G32 vs u0224+G32`、`R2_end+G32 vs Cont-PPO_end+G32`）；② `OneStep`（三者开 `G32`）；③ `Strategist v12`（三者开 `G32`）；
     - **只读固定面板诊断**：在旧 `g32a/u01`、`g64a/u01` 上报告 `u0224`、`Cont-PPO_end`、`R2_mid`、`R2_end`。
   - 完成后封存 `phase3-search/3b-1b/README.md`（含完整 **「耗时拆解与可加速点」**）、`results/`、`evidence.sha256`、`seal.py verify` 与只读 `recompute.py`，停在评审点向「训练监督」发 `question` 汇报。**本阶段验收结项后、开启下一轮训练前，先按实测高 ROI 收益落地一轮零差异性能优化。**

##### 5.3.3 Phase 3-perf2 · 训练采样、v12 评测/复核与固定小批更新的性能优化冲刺（2026-12-25 已批准启动）

`Phase 3b-1b`（`artifacts/restart-s3/arch-v2/phase3-search/3b-1b/`，`evidence.sha256` `1,982` 项 `c17e22b0...`，`benchmark.json` `74ae0064...`，`sha256sum -c`、`seal.py verify` 与只读 Docker `recompute.py verify` 全部通过；`1,108` 区间复算最大差 `0.0`，`6` 哨兵 `9,216` 局与 `9,728` 局实战同批序/CPU 重放零差，`D=20A+R` 最大差 `5.718e-15`，两臂冷恢复 `21,145,507` 字节逐字节一致，显存漂移 `0` 字节）已正式验收结项：
- **主候选与对照锁定**：保留 **`Distill-G32-R2` 终点 `u157`**（`runs/r202/u0157/state.pt`，SHA `3ef0c248655a...`，参数 `62979f18951b...`，`157` 批、`80,384` 局、`4,208.405 s`）为主候选，保留 **`Cont-PPO` 终点 `u224`**（`runs/ppo27/u0224/state.pt`，SHA `dc14499e93f6...`，参数 `81a8aa0e3c90...`，`224` 批、`573,440` 局、`4,202.404 s`）为等时对照。对 `Strategist v12`，`R2` 裸网 `51.76% [47.46, 56.05]`（超 `PPO` `+21.88 pp [+16.60, +27.34]`）、开 `G32` **`58.98% [54.49, 63.28]`**（超 `PPO` `+22.66 pp [+16.80, +28.52]`，95% 区间下界首次严格超过 `50%`），直接互打裸网 `55.66% [51.56, 59.77]`、开搜 `54.30% [50.00, 58.59]`。
- **留待下轮训练解决的三项科学诊断（本性能阶段不改算法）**：① `R2` 自博弈哨兵 `u80/u157` 科学终局均为 `0/512`，导致对 `OneStep` 科学败局率反超 `PPO` `+10.16 / +7.62 pp`；② `R2` 后段 `u41..157` 仍有 `59` 批完整小批峰值 `> 2.0`（`u157` 在轨 `20A` 投影中位回升至 `0.533`、`G32` 改首选率降至 `3.65%`）；③ 对 `v12` 政治败局末十步根估值仍有 `59.45%` 为正。

在开启下一轮训练前，先在独立目录 **`artifacts/restart-s3/arch-v2/phase3-search/3-perf2/`** 完成聚焦高实测占比瓶颈的性能优化冲刺 **`Phase 3-perf2`**。本阶段**纯作性能与等价性验收**：只读复用 `3b-1b` 已锁权重、检查点与发牌（零新增训练或评测发牌消费，零新模型晋级，零棋力宣称）；严禁修改跟踪文件、前序封存及 `3b-1` 停机目录，严禁访问任何 BGA 分区，严禁 `git commit`；全程执行永久 16 核硬限（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（禁 TF32/BF16）、单捕获流、活动显存漂移 `0` 字节、零非有限/OOM/分配重试。**所有跨版本吞吐验收窗口必须在宿主空载下测得**（外部负载超标窗口仅作正确性证据，不得充当加速验收口径）。

按 `3b-1b` 实测占比分四条优先级主线逐项推进与独立消融（每项均与同卡、同 16 核、同发牌的 `3b-1b` 基线对照）：

1. **主线 1A · `R2` 采样波次合并提交与历史网络调度零差提速（优先度最高，针对 `dispatch_ns = 2,333.7 s` / 占 `R2` 训练 `55.5%`，其中历史网络以 `0.40%` 请求占 `29.32%` 设备推理事件、主机提交达 `450.3 s`）**：
   - 改造 `teacher.py:99-122` 及对应 `Exact`/`NativeExact` 路径：同一波次内所有活跃网络 `(r, n)` 连续提交至单捕获流（各 `pipe[r]` 使用独立 pinned 输出缓冲，无别名冲突），仅在波次末尾做一次合并同步；检查 `r=1`（`u0224`）误未启用 `short`、每调用多次 CUDA 计时事件及重复打包/拷贝开销。
   - **严格分层核验**：
     - **1A-Exact（强制）**：保持与 `3b-1b` 相同矩阵形状与调用顺序，在 `3b-1b` 只读哨兵 `u1`、`u80` 与 `u157`（含全部 7 个历史快照活跃）上验证**逐字节完全一致**（`state.pt` `21,145,507` 字节、规范轨迹数组与搜索 tape 零字节差）；
     - **1A-SmallBucket（选测消融）**：若在 `short` 历史塔上增加更小高度/宽度桶（如 `8/16/32` 替代最小 `64` 桶），须单独验证 `torch.equal`（零 ULP）或严格实测相对 `64` 桶的数值上界与整批决策零差，并与 1A-Exact 分别报耗时。
   - **验收基准**：在空闲窗口上以 `3b-1b` 末段连续 3 批（`u155..u157`，`1,536` 局，历史池最满）实测基线与 1A 的每批墙钟、采集拆解（`advance / pack / submit / wait / device` 主网 vs 历史网）。

2. **主线 1B · `R2` 训练采样双通道乒乓重叠（`2 × 256` 确定性双 lane，针对 `advance_ns = 1,531.1 s` 与 `dispatch_ns = 2,333.7 s` 严格串行导致 `R2` 均值仅 `4.15` 核 / GPU `32.6%`）**：
   - 复用 `ExactGraph` 已预分配的双槽缓冲（`queues[0/1]`、`events[0/1]`）与 `3-perf reactor` 双通道设计，将每批 `512` 局切分为两个负载均衡的确定性 `256` 局通道并共用同一单捕获流：
     - **Lane 0（`256` 局）**：`192` 局双边 `G32` + `64` 局单边对 `u0224`；
     - **Lane 1（`256` 局）**：`192` 局双边 `G32` + `64` 局单边对历史快照（`u ≤ 20` 同对 `u0224`，`u > 20` 保持全部 64 局历史快照聚合在同一通道，避免进一步切碎平均行数）。
   - 通道 `i` 在 GPU 执行期间，15 个 CPU 线程并发推进并编码通道 `1 − i`；打包入训练张量前按原 `0..511` 发牌号规范重排，保持每局根种子、座位、对手映射与 `tape` 规范结构完全一致。
   - **验收门槛**：① 双跑自复现与 `u156 → u157` 冷恢复逐字节一致（`state.pt` 与规范数组零差）；② 独立 CPU `pyspiel` 重放与全部标签差为 `0`、`behavior_error ≤ 5e-4`、`2,303` 对双座隐情差 `0` + `72/72` 正对照通过、活动显存漂移 `0` 字节；③ 在 `u155..u157`（`1,536` 局）空闲窗口上与 `3b-1b` 基线及 `1A` 逐项对比单批墙钟、局/秒、平均核数与 GPU 利用率，并附加 1 批 `G64` 只读吞吐探针（复用 `u157` 发牌，不存新权）评估未来 `G64` 教师算力成本。

3. **主线 2 · `Strategist v12` 评测与漏防复核提速（针对 `swift01 = 988.9 s` + `compare01 defense = 322.5 s` = `1,311.4 s`）**：
   - **2A（强制，零差）· 合并六组 `v12` 漏防与原生复搜为单 15 线程连续优先队列**：改写 `compare.py:54-57` 的 6 次串行 `audit_rules(512)` 为单队列 `3,072` 局并行调度；验证全部 6 组 `.proof.json` 证明记录、漏防计数与 `192` 局 `10,853` 步原生复搜结果与 `3b-1b` **逐项零差**，实测空闲窗口墙钟收益。
   - **2B（强制，零差）· `fast_v12` 单决策内子问题复用**：定位并缓存 `fast_v12` 规则求值内同一决策、同一完整状态的高频重复求值（如翻牌节奏估值子问题），严格保留世界遍历顺序与节点计数；验证在 `3b-1b` 全部 `3,072` 局 `v12`（`175,165` 次非强制规则决策）、`3a` 全部 `2,560` 局（`143,382` 次决策）以及 `192` 局原生 `StrategistBot::Step` 上**决策差严格为 `0`**，实测对 `3b-1b` `swift01` 同牌队列及合并后 `defense` 的空闲墙钟提速。

4. **主线 3 · 固定 `4096` 行小批更新加速（限时探索，针对 `PPO` 更新 `1,937.3 s` 与 `R2` 更新 `185.7 s`）**：
   - 在 `learner.py` 固定 `4,096` 行完整小批上评估反向/更新图复用或静态前向-反向加速（尾批保留原路径），分别在 `3b-1b` `R2 u157` 与 `PPO u224` 上核对 85 模型张量、249 Adam 张量、`step` 与 `grad_norm` 的逐张量误差（目标零差或明确报告精确最大浮点差 `≤ 1e-6`）及空闲窗口更新耗时；若不规则动作轴导致无显著净收益或超误差上限，完整归档诊断记录并回退原更新路径，不阻塞主线 1–2 验收。

5. **交付、封存与评审停机**：
   - 封存 `3-perf2/README.md`（含基线 vs `1A` vs `1A+1B` vs `2A` vs `2A+2B` vs `3` 的同条件空闲对照表、端到端预估 70 分钟可跑批数、以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、规范清单 `evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `recompute.py verify`。
   - 完成后停在 `3-perf2` 评审点向「训练监督」发 `question` 汇报，待复核并书面批准后，再把验收通过的加速器带入下一轮正式训练。

##### 5.3.4 Phase 3b-2 · 基于 `R2 u157` 的 `G64` 教师续训与科技防守补强（2026-12-25 已批准启动）

`Phase 3-perf2`（`artifacts/restart-s3/arch-v2/phase3-search/3-perf2/`，`evidence.sha256` `1,546` 项 `c8deafab...`，`benchmark.json` `fd51425b...`，`sha256sum -c`、`seal.py verify` 与只读容器 `analysis/readonly verify` 全部通过；`4,038` 项复算最大差 `2.842e-14`，`96` 容器峰值 `15.40` 核，显存漂移 `0` 字节）已正式验收结项，并锁定后续默认运行底座：
- **新训练默认采集加速器**：采纳 **`1A+1B 并行打包`**（`2×256` 确定性双通道乒乓重叠，`R2` 末段 `22.868 s/批` = `1.215×`，`G64` 只读探针 `39.925 s/批`；自身批序双跑与冷恢复逐字节一致、`2,303` 对隐情零差、零显存漂移；若合并 `1A` 单事件路径，须在开工前单独核验与 `1A+1B` 逐字节一致后启用）；
- **默认 `v12` 复核加速器**：采纳 **`2A` 合并六组 `v12` 漏防与原生复搜连续队列**（`151.947 s` = `1.995×`，`94,696` 处复核与 `192` 局 `10,853` 步原生复搜零差）；
- **更新路径与备选**：主线 3 回退原 eager 更新，`2B` 与 `1A 小桶` 仅留档不默认启用。

在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-2/`** 启动正式 70 分钟续训与强对手评测 **`Phase 3b-2`**，直击 `3b-1b` 暴露的两大瓶颈——**后段 `G32` 搜索改选率饱和（`3.65%`）**与**纯自博弈科学终局清零（`0/512`）导致的对 `OneStep` 科学败局率反超（`+10.16 / +7.62 pp`）**。全程严禁修改跟踪文件、前序封存及 `3b-1` 停机目录，严禁访问任何 BGA 分区，严禁在训练中接触 `Strategist v12`，严禁 `git commit`；全程执行永久 16 核硬限（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（禁 TF32/BF16）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试。

1. **专属互斥新种子域（全 7 棵工作树与含 `3b-1b`、`3-perf2` 在内全部既有区间互斥核验）**：
   - `Phase 3b-2` 训练域：**`[2026460000000, 2026460200000)`**（`200,000` 局 = 最多 `390` 批 × `512`）；
   - `Phase 3b-2` 专属正式评测域：**`[2026460500000, 2026460600000)`**（与 `3b-1b` 评测域完全互斥）：
     - `Direct H2H`（`256` 副换座 = `512` 局/对）：`[2026460500000, 2026460500256)`；
     - `OneStep`（`256` 副换座 = `512` 局/配置）：`[2026460510000, 2026460510256)`；
     - `Strategist v12`（`9c3304c33e33df49`，`256` 副换座 = `512` 局/配置）：`[2026460520000, 2026460520256)`。

2. **续训起点、教师升级（`G64`）与科技防守对手池合同（`4,200 s` = 70 分钟）**：
   - **起点与优化器连续性**：只读载入 `3b-1b/runs/r202/u0157/state.pt`（SHA `3ef0c248655a7a3d3d97c2afd1a7595f363d1d831259f5b253698181b6e55df9`，全 85 个模型张量 `62979f18951bd21e...` + 全 249 个 Adam 张量，`step = 4,362`）；保持 `exp_avg_sq` 与 `step` 跨阶段连续，延续 **`R2` 批首清零 `exp_avg`（轮间保留一阶矩）**、原 `B2` 损失权重（`distill=2.0, anchor=0.10, entropy=0, value=0.15, outcome=0.05, margin=0.05, cliff_t6=0.10, λ_z=0`）、`epochs=2`、`mb=4096`（保留尾批）、原 eager 更新、`Generator(20261216 + 1000 + u)`、标准 fused `Adam(betas=(0.9,0.999), eps=1e-5, weight_decay=0)`、`grad_clip=0.5`。
   - **平滑连续学习率排程（按 `3b-2` 批号 `u ≥ 1` 纯确定性决定）**：`lr(u) = max(1.00e-5, 1.50e-5 − 0.50e-5 * (u − 1) / 100)`（自 `u157` 的 `1.60e-5` 平滑衔接至 `1.50e-5` 并线性降至 `1.00e-5`，防止切换教师与对手池引发 `20A` 阶跃尖峰）。
   - **`G64` 搜索配置与 `2×256` 双通道对手池（每批 `512` 局，零 `v12` 接触）**：
     - 教师搜索升级为 **`G64 (budget=64, candidates=8, depth=9)`**、`ReplyMode::kOn`、`kBeliefWorldLimit = 16`、政治证明上限 `min(remaining, 4)`；采用 `3-perf2` 验收的 **`1A+1B` `2×256` 双通道乒乓重叠**（打包入训练张量前按原 `0..511` 发牌号规范重排），两通道严格保持每类对手整组不切碎且单边对局按 `i % 2` 两席均分（各 `16` 局席 0 + `16` 局席 1，对手席不参与学习梯度）：
       - **Lane 0（`256` 局）**：`192` 局双边 `G64` 自博弈（双席学习）+ **`32` 局单边 `G64` 对冻结裸网 `R2 u157`**（防遗忘锚点）+ **`32` 局单边 `G64` 对冻结裸网 `Cont-PPO u224`**（只读 `3b-1b/runs/ppo27/u0224/state.pt` `dc14499e...` / `81a8aa0e...`，引入 `13.7%` 科学终局的自然神经网络科技竞速压力）；
       - **Lane 1（`256` 局）**：`192` 局双边 `G64` 自博弈（双席学习）+ **`32` 局单边 `G64` 对裸历史快照**（`u ≤ 20` 全对冻结裸网 `u0224` `6e68ffb4...`；`u > 20` 按发牌号确定性均匀有放回抽取 `3b-2` 已存正 20 倍数快照 `range(20, u, 20)`）+ **`32` 局单边 `G64` 对规则 `OneStepBot`**（`6.25%` 对局占比，直击贪心科技符号推进盲区，对手席不参与学习且在 CPU 重放中逐决策核验 `OneStepBot::Step` 确定性零差）。
   - **预算、外部负载与熔断红线**：沿用 `3b-1b` 纳秒账本（累计有效同步批墙钟首次 `≥ 4,200 s` 跑完当批停机；仅当出现并行 GPU 任务、单批外部 CPU 均值 `> 6.0` 核或进程中断时隔离该批并从最后干净点同种子冷恢复续跑）；保留全部硬熔断（非有限 / OOM / 重试 / `active_bytes` 漂移 `≠ 0` / 行为误差 `> 5e-4` / 连续 3 批非强制更新后熵 `< 0.20` / 连续 3 批 `anchor_kl > 0.08`）。逐批在 `results/training.csv` 额外记录四类终局计数（军事/科学/政治/民事/平局，分自博弈与对对手切片），直接观测科学终局覆盖恢复情况。

3. **三哨兵审计、冷恢复与强对手正式评测（`18` 组 `9,216` 局）**：
   - **检查点、三哨兵与冷恢复**：每 `20` 批保存完整检查点（`u20, u40, ...`）并保留末两批（`u_{end-1}, u_end`）；`u1`、正 `20` 倍数、恢复首批及剩余 `≤ 60 s` 全量行为核验，其余抽检 `4,096` 行；对 **3 个哨兵批（`u1`、`u_mid`（距 `u_end//2` 最近的正 20 倍数，平距取早）、`u_end`）** 执行独立重采、CPU `pyspiel` 零差重放（含 `32` 局 `OneStep` 规则步零差）、首轮冻结及两轮在轨 `10×10` Gram 审计（验证 `D=20A+R` 最大差 `< 1e-12`）；执行 **`u_{end-1} → u_end` 独立进程冷恢复逐字节一致**与 `0` 字节显存漂移核验，以及 `2,303` 对双座隐情零差与 `72/72` 正对照。
   - **锁权后正式强对手评测（专属新域 `[2026460500000, 2026460600000)`，每组 `256` 副换座 = `512` 局，10,000 次发牌聚类 Bootstrap 95% 区间，PCG64 种子 `20261216`，启用 `2A` 单队列 `v12` 漏防与原生复搜）**：
     - **Direct H2H（`6` 组 `3,072` 局）**：裸网 `G64_end vs R2_u157`、`G64_end vs PPO_u224`、`G64_mid vs R2_u157`；同开 `G32 (kOn)` 的 `G64_end vs R2_u157`、`G64_end vs PPO_u224`；同开 `G64 (kOn)` 的 `G64_end vs R2_u157`。
     - **`OneStep`（`6` 组 `3,072` 局，含全量分座漏防与科技/政治败局率差）**：裸网与 `G32 (kOn)` 分别测 `R2_u157`、`PPO_u224`、`G64_end`。
     - **`Strategist v12`（`6` 组 `3,072` 局，连续 `swift` 队列 + `2A` 合并 15 线程漏防与每 16 副首副双席原生复搜 + 政治败局与前中后段根/叶估值偏差拆解）**：裸网、`G32 (kOn)` 与 `G64 (kOn)` 分别测 `R2_u157` 与 `G64_end`。
     - **只读固定面板诊断**：在旧 `g32a/u01`、`g64a/u01` 上报告 `u0224`、`R2_u157`、`G64_mid`、`G64_end`。
   - 完成后封存 `phase3-search/3b-2/README.md`（含与 `R2 u157`、`PPO u224` 的全面配对对照表、科学败局率变化、`G64` 教师改首选率与 `20A` 轨迹、以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `recompute.py verify`，停在 `3b-2` 评审点向「训练监督」发 `question` 汇报。

##### 5.3.5 Phase 3b-2-bga · 只读 BGA 人类开发集评测与 `3b-2` 科学/政治败局根因取证（2026-12-26 已批准启动）

`Phase 3b-2`（`artifacts/restart-s3/arch-v2/phase3-search/3b-2/`，`evidence.sha256` `730` 项 `e07a1cae...`，`benchmark.json` `b77becd4...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全部通过；`9,216` 局重放与 `1,338` 个配对区间复算最大差 `0.0`，`3` 哨兵 `1,536` 局与 `5,382` 次 `OneStep` 规则步零差，`D=20A+R` 最大差 `3.442e-15`，终点冷恢复逐字节一致，显存漂移 `0` 字节）已正式验收结项，并晋升 **`3b-2 u81`**（`runs/g03/u0081/state.pt`，SHA `c1550aae4d27...`，参数 `4076dc57c5ba...`）为新主候选（裸网对 `v12` `62.01% [57.81, 66.21]`、`G32` `66.50% [62.50, 70.61]`、`G64` `66.80% [62.50, 70.90]`；对 `R2 u157` 三档互打 `55.08% / 58.59% / 60.16%` 区间下界均超 `50%`；对 `OneStep` `80.66% / 81.84%`、`G32` `0` 漏防）。

现获用户明确授权，在开启下一轮训练 `Phase 3b-3` 前，在独立目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-2-bga/`** 执行纯只读、零训练、零新发牌的双模块评估 **`Phase 3b-2-bga`**：

1. **严格只读数据边界、隔离目录与硬件约束**：
   - **唯一允许读取的 BGA 人类分区**：`artifacts/bga-canonical/split-20261220-s3-privacy-v1/partition/development.json`（SHA-256 `9c9ee6905ea890aa7bb7cf14730e455cd995db101546bcf3ea2afe57e7398d24`，`415` 局全部 `live` 来源、`189` 组独立对阵 `common_group_id`、`47,863` 步；总清单 `manifest.json` SHA-256 `eaca946f617c6fd84085f40f4541ee060cda36b31063b92475a4b80056ed7100`，`evidence/verification.json` `ok: true`，`weight_updates_allowed: false`）。
   - **最终测试集与训练集永久隔离**：严禁打开或挂载 `partition/evaluation.json`（`277` 局最终留出测试集）、`partition/train.json`、`partition/excluded.json` 或原始 `training-games/bga/`；仅按 `development.json` 精确白名单校验这 `415` 份 `rebuild-20261220-s3-privacy/work/bundle/live/games/<gid>.jsonl` 的 `dataset_sha256` 与 `dataset_bytes` 并以只读方式接入容器（禁止更新任何模型参数、禁止用 BGA 做任何训练/调参/选模型）；起止两端校验 `split-20261220-s3-privacy-v1/SHA256SUMS` 与 `evidence/verification.json` 零改动。
   - **工程、算力与仓库纪律**：全程永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单流活动显存漂移 `0` 字节、零非有限/OOM/重试；引擎提交固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`1e68559..8cb5e74` 对 `18,134` 维信息态、schema `1`、动作表 `1`、状态格式 `11` 零变更）；零新发牌消费，严禁改动主仓 `/home/xxh/7wd` 跟踪文件、前序封存目录（`phase0/` 至 `phase3-search/3b-2/`）或 `3b-1/` 停机目录，严禁 `git commit`。注：同期独立 UI 会话仅在既有工作树 `local-ai-replay` 内作业，不影响本阶段对主仓 `HEAD == 8cb5e749...`、主仓起止 `git status --short` 不变及 7 棵工作树无新增发牌越界的核验。

2. **Part A · 5 个 `V2-96-Aux` 里程碑模型在 BGA `development`（415 局 / 189 组 / 47,863 步）上的全量只读评测**：
   - **5 份只读冻结模型（全部校验文件 SHA-256 与 85 张量参数摘要）**：
     1. **`u0224`**（`phase2b-aux/2b-2-1/models/V2-96-Aux/u0224.pt`，文件 `6e68ffb4...`，参数 `620d18f84e34...`）；
     2. **`PPO u224`**（`phase3-search/3b-1b/runs/ppo27/u0224/state.pt`，文件 `dc14499e...`，参数 `81a8aa0e3c90...`）；
     3. **`R2 u157`**（`phase3-search/3b-1b/runs/r202/u0157/state.pt`，文件 `3ef0c248...`，参数 `62979f18951b...`）；
     4. **`3b-2 u40`**（`phase3-search/3b-2/runs/g02/u0040/state.pt`，文件 `7f8d9620...`，参数 `ddde4efe0d88...`）；
     5. **`3b-2 u81`**（`phase3-search/3b-2/runs/g03/u0081/state.pt`，文件 `c1550aae...`，参数 `4076dc57c5ba...`）。
   - **输入核验与跨设备一致性**：全量 `47,863` 步核验 `len(information_state) == 18134`、`expert_action_id ∈ legal_action_ids`、`legal_action_ids` 升序且落在 `[0, 4505]`、`EncodeStructuredView` 零错通过；抽取 `≥ 1,024` 步（覆盖 4 时代与 4 终局类型）核验 GPU `P0` 路径 vs CPU `Light.by_action` 参考路径的合法 logits 与价值最大绝对差 **`≤ 5e-4`**。
   - **指标与聚类区间口径（全部按 `189` 个 `common_group_id` 聚类 Bootstrap `10,000` 次双侧 95% 区间，PCG64 种子 `20261216`）**：
     - **策略人类对齐**（主报非强制步 `|legal| > 1`，另报全量步）：`Top-1`、`Top-3`、原始 `NLL`、单标量描述性温度标定 `NLL@T*`（区分动作排序与 RL 锐度，不作选参依据）、平均 `entropy`、`logit_span`、`>99%` 首选占比；
     - **价值人类校准**（主报全量步，另报非强制步，相对 `target_return ∈ {-1, 0, +1}`）：`MSE`、`R²`、`ROC-AUC`、`ECE`（固定 10 等宽分箱并明示）、`Bias`、`Sign-Error`、`Positive%`；
     - **终局头（9 类 `outcome` 头）与换手预警头（`cliff_t6`）人类探针**：报告 9 类终局头对人类真实终局类型（民事/军事/科学/政治 × 胜负）的 `NLL`、对手速胜预警 `ROC-AUC` 与按时代概率走势；
     - **细切片与核心配对差**：按 **Age（`0 / 1 / 2 / 3`）**、**终局类型（`civilian / military / political / scientific`）**、**Seat（`0 / 1`）**、**主要动作家族分组**（Wonder 选秀、建造建筑、弃牌、建造奇迹、神祇、议会与阴谋、其他长尾）及 **败方末 `10` 步（分 4 终局类型）** 输出全表，并给出 `3b-2 u81 − R2 u157`、`3b-2 u81 − PPO u224`、`3b-2 u81 − u0224`、`R2 u157 − PPO u224` 全部配对差 95% 区间。

3. **Part B · 基于 `3b-2` 已封存轨迹的零新发牌科学/政治败局根因取证（直接指导 `Phase 3b-3`）**：
   - 只读重放 `phase3-search/3b-2/runs/` 已有评测棋谱（不生成新对局、不改动 `3b-2` 任何文件），完成两项定量归因：
     1. **席 0 科学败局极端不对称取证**（`g32-end-ppo` `70` 局席 0 vs `1` 局席 1、`bare-end-ppo` `69` vs `1`、`g32-end-one` `54` 局科学败局，并与同发牌非科学败局对照）：逐局还原奇迹选秀（Age 0 `select_wonder` 及先后手）、各时代绿牌获取/放任/弃牌与进步标记（含 `Law`）差异，以及对手持有 `3 / 4 / 5` 种不同科学符号时 `u81` 的 `value` 均值、`outcome` 头对手科学胜概率与动作选择分布；
     2. **对 `v12` 剩余政治败局末十步 `74%–76%` 正估值归因**（`g32-end-v12` `97` 局与 `bare-end-v12` `113` 局政治败局末 `10` 步）：逐局统计议会厅控制格局（`5-1 / 4-2 / 3-3`）、蓝牌数与场上有无政客/阴谋家，并列对比 `value` 标量头、`outcome` 对手政治胜概率、`cliff_t6` 预警概率与 `G32` 根价值，明确区分「标量价值头与辅助头脱节」vs「全头共盲」。
   - 完成后封存 `phase3-search/3b-2-bga/README.md`（含 Part A 人类对齐/校准全表、Part B 科学/政治根因量化结论、`Phase 3b-3` 可执行修复建议与完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `analysis/readonly verify`（全部区间复算差 `0`），停在评审点向「训练监督」发 `question` 汇报。

##### 5.3.6 Phase 3b-3-probe · 根搜索探索解冻、对称强对手估值去偏与四厅预警预检（2026-12-26 已批准启动）

`Phase 3b-2-bga`（`artifacts/restart-s3/arch-v2/phase3-search/3b-2-bga/`，`evidence.sha256` `196` 项 `a954a1ae...`，`benchmark.json` `93f93b6c...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全部通过；`100,948` 个区间复算差 `0`、`55,780` 项独立点值最大差 `5.33e-15`，BGA `development` 起止校验零改动）已正式验收结项，确立三项直接主导 `Phase 3b-3` 配方设计的硬事实：
1. **零样本人类对齐单调上升，但时代 I 绿牌被过锐先验彻底锁死**：在未受任何人类训练的 `415` 局 BGA 高手开发集上，`u81` 非强制 `Top-1 = 42.27%`（较 `R2 +1.66 pp [+1.43, +1.87]`、较 `PPO +3.35 pp`）、`Top-3 = 72.82%`、`NLL@T* = 1.6486`、价值 `R² = +0.1582 / AUC = 0.7424 / ECE = 0.0588`；但全局 `T* = 8.80`、时代 I `logit_span = 24.08`、`entropy = 0.336`、`>99%` 首选占 `42.0%`，导致人类时代 I 建造绿牌 `530/5,366` 时 `u81` 首选为 **`0/5,366`（总概率 `0.00010%`，原始 NLL `14.50`）**，致使 `G64` 根搜索无法将绿牌拉入 `K_max = 8` 候选集；同时 `PPO u224` 存在显著的席 1 建绿偏好（`63.40%` vs 席 0 `0.69%`），叠加 `u81` 对 3/4 符号阻断率仅 `19.6%/23.1%`，造成对 `PPO` `70:1` 席 0 科学败局（仅 `7/70` 终结绿牌在上手可直接移除）。
2. **五厅与五符号呈现「辅助头已预警、标量价值头脱节」**：`G32` 对 `v12` 政治败局末十步 `718/970` 正估；在对手控五厅时 `cliff_t6` 命中 `308/312 (98.7%)`、预警均值 `82.44%`，但 `V` 均值仍为 `+0.3743`（`234/235` 脱节），且对 `PPO`/`OneStep` 5 符号时 `cliff_sci = 90.2%/91.2%` 而 `V = +0.640/+0.544`；同期在人类政治败局末十步 `V` 却已为 `-0.291`（仅 `28.95%` 正估），高度指向 `3b-2` 训练中 `128/512` 局对弱裸网/`OneStep` 碾压局（及自博弈缺乏科学/低蓝牌政治击杀）推高了危险局面的经验胜率 `E[z|s]`。
3. **四厅全头共盲**：对手控四厅时 `cliff_t6` 仅命中 `6/245 (2.4%)`（`175/180` 正估风险属共同低估），且 `28/97` 政治败局在己方最后决策前从未出现五厅，直接源于 `horizon.py` 仅将 `opp_chambers >= 5` 标为事件。

在投入 70 分钟 `Phase 3b-3` 长跑前，先在独立目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-3-probe/`** 执行约 10–15 分钟的聚焦预检与三路机制定型 **`Phase 3b-3-probe`**。全程**零 BGA 访问**（严禁挂载或读取任何 BGA 分区）、**零 `v12` 训练**、零模型晋级、零仓库跟踪文件改动与零 `git commit`；严禁修改前序封存目录（`phase0/` 至 `phase3-search/3b-2-bga/`）及 `3b-1/` 停机目录；全程执行永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎提交固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`），主模型只读载入 `3b-2/runs/g03/u0081/state.pt`（SHA `c1550aae...`，参数 `4076dc57c5ba...`，Adam `step = 6,618`）。

1. **专属互斥全新种子域**（与全 7 棵工作树及含 `3b-2` 在内 404 个既有区间互斥核验，留出 `[2026461200000, 2026462000000)` 给正式 `Phase 3b-3`）：
   - 总预留域：**`[2026461000000, 2026461100000)`**
   - `probe-batch`（`1,024` 副，两批 `512` 局采集、吞吐与单批 Gram 稳定核验）：`[2026461000000, 2026461001024)`；
   - `probe-insitu`（`128` 副换座 = `256` 局/配置，原位 `G64` 根温度探索对 `PPO u224 + G32` 与 `OneStep` 检验）：`[2026461010000, 2026461010128)`。

2. **三项独立定型模块（全部只读或临时副本核验，不保存晋级模型）**：
   - **模块 1 · `G64` 根搜索探索温度 `τ_root` 原位解冻与单批梯度稳定审计**：
     - 在 `3b-3-probe/code/` 隔离实现根搜索温度开关（不改动仓库跟踪文件，先在 `τ_root = 1.0` 上与 `3b-2` 原版验证逐字节零差）：比较三档根探索配置（均保持叶/内部节点原始 logits、推理/评测默认仍为 `τ = 1.0`）：
       - `T1.0`（基线）：`τ_root = 1.0`；
       - `T2.0-both`：根先验 `L / 2.0` 同时用于 `Halving` 选候选/晋级与 `Improved()` 目标；
       - `T2.5-both`：根先验 `L / 2.5` 同时用于 `Halving` 与 `Improved()`；
       - `T2.5-sel`（选测对照）：仅在 `Halving::Start` 候选准入（Top-`K_max=8`）使用 `L / 2.5`，`Halving` 比较与 `Improved()` 保留 `L / 1.0`（分离「候选解锁」与「目标软化」）。
     - 在 `probe-insitu`（`128` 副换座对 `PPO u224 + G32` 与 `OneStep`，各 `256` 局/配置，10,000 次发牌聚类 Bootstrap 种子 `20261216`，**分席 0 与席 1 报告**）直接测量：时代 I 绿牌进入 Top-8 候选率与实际建/弃/作地基率、对手 3/4 符号可阻断移除率、`Law/Ishtar` 去重覆盖率、政治/科学/军事败局率与总得分率（验证是否在不伤总分/政治的前提下打破时代 I 绿牌锁死）；
     - 另在 `probe-batch` 首 `512` 局（对称混合批，见模块 2）上，对上述选出不超 2 档 `τ_root` 执行从 `u0081/state.pt` 出发的**单批反事实更新（`10×10` 实际轨迹 Gram 审计，复算 `D=20A+R` 差 `< 1e-12`，测试原目标蒸馏与温度匹配/平滑蒸馏）**，核验 `max_grad_full`、`20A_proj`、`R_proj`、`clip_factor`、`ΔdKL`、`ΔvMSE`、`entropy` 与 `logit_span` 变化，杜绝长跑 `20A` 阶跃尖峰。
   - **模块 2 · `3b-2` 五厅/五符号估值偏差归因（只读旧批）+ 对称搜索强对手池估值与吞吐标定**：
     - **只读旧批实证（零新采集）**：在 `3b-2` 已封存三哨兵批（`u1 / u40 / u81`）上，分对手切片（双边自博弈 vs `R2 bare` vs `PPO bare` vs `history bare` vs `OneStep`）统计真实经验胜率 `mean(z)`、全量 `V` 均值、以及在对手控 `4/5` 厅与持 `3/4/5` 符号条件下的 `mean(z)` vs `mean(V)`，量化 `128` 局弱对手碾压对 `value` 头正偏移的实际贡献；
     - **新对称搜索对手池单批实测（`probe-batch` 512 局，`1A+1B` 16 核双通道）**：测试将 `128` 局单边对手升级为强搜索对手池——`32` 局对 `R2 u157 + G32`、`32` 局对 `PPO u224 + G32`、`32` 局对历史快照 `+ G32`（`u0224`/`u81`）、`32` 局对 `OneStep`（另对比「`value` 损失屏蔽 `OneStep` 碾压局」vs「全批计算 `value` 损失」的单批 `ΔvMSE` 与 5 厅/5 符号条件偏差），精确报告 16 核下每批墙钟、双边自博弈及单边科学/政治终局数、对手 `4/5` 厅与 `3/4/5` 符号下的真实 `mean(z)`。
   - **模块 3 · 四厅政治提前预警定义与假阳性只读基准（零新采集）**：
     - 严格只读复用 `3b-2` 已封存的 `g32-end-v12` 全部 `512` 局（胜局 + 政治败局 + 其他败局，零新 `v12` 对局）与 `3b-2` `u81` 哨兵自博弈 `384` 局，对比 `4` 种纯行动方公开可见的政治事件定义在 6 段换手窗口内的触发率、对 `97` 局政治败局末十步（尤其是四厅 `245` 步与未现五厅的 `28` 局）的命中率（Recall）以及在全部 `340` 局胜局与自博弈中的假阳性率（FPR / Precision）：
       - `E0`（现有基线）：`opp_chambers >= 5`；
       - `E1`：`opp_chambers >= 4`；
       - `E2`：`opp_chambers >= 4` 且（`opp_reserves >= 1` 或对手场上有可移动的盈余立方体，即 `deficit <= 2` 且存在公开可达路径）；
       - `E3`：`opp_chambers >= 4` 且（`undecided >= 1` 且对手具备 `≥ 2` 次参议院操作能力或未备阴谋/场上可见政客阴谋家）。
     - 客观给出推荐阈值（需显著提升四厅命中且控制假阳性不过度淹没正样本），供 `Phase 3b-3` 锁定 `horizon.py` 口径。

3. **交付、封存与评审停机**：
   - 完成后封存 `phase3-search/3b-3-probe/README.md`（含模块 1–3 全部配对表、单批 Gram 稳定结果、对 `Phase 3b-3` 70 分钟正式长跑的锁定配方建议与完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报，**未经批准不得启动 70 分钟 `Phase 3b-3` 或提交代码**。

##### 5.3.7 Phase 3b-3-scale · 通用搜索权威度 `c_scale`、价值重平衡 `B3` 与单槽历史加速预检（2026-12-26 已批准启动）

`Phase 3b-3-probe`（`artifacts/restart-s3/arch-v2/phase3-search/3b-3-probe/`，`evidence.sha256` `310` 项 `4cffcd80a497...`，`benchmark.json` `146211b35c7a...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全部通过；`3,584` 局与 `349,923` 根选择及 `61,796` 次 `OneStep` 重放零差、`4,128` 个区间复算差 `0`、`216` 步在轨 Gram `D=20A+R` 最大差 `6.66e-15`、单流活动显存零漂移）已正式验收结项，并给出四项决定性实证：
1. **明确否决全局提高根温度（`T > 1`）与直接用 `E3` 替代 `E0`**：`T2.5-both` 把随机 `Gumbel(0, 1)` 噪声等效放大 `2.5×` 导致对 `OneStep` 得分骤降 `-10.94 pp [-17.19, -4.69]`、政治败局 `+5.08 pp [+1.56, +8.59]`；`T2-both` 原始学生 `max_grad_full = 9.12`，温度匹配 `L÷2` 反令原始 `logit_span` 升至 `21.86`、熵降至 `0.330`；四档对时代 I 绿牌实建均为 `0/9,201`。同时 `E3` 虽补回四厅召回但将 `v12` 胜局误报推高至 `51.47%`、自博弈非政治终局推高至 `75.07%`，因此训练标签保留 `E0`、`E3` 仅单列观察，价值损失保留完整全批（不屏蔽 `OneStep`）。
2. **不采用规则特化「定向绿牌硬塞 Top-8」补丁，转向根因的三大通用搜索与优化瓶颈**：
   - **瓶颈 A · `c_scale = 0.10` 被高锐度先验压制（搜索权威度饥饿）**：在 `3b-3-probe` `trial06/t10`（`52,652` 个搜索行）上，`u81` 的 `L_top1 − L_top2` 中位数达 `3.61`（均值 `6.00`）、`L_span` 中位数 `19.08`，而固定 `c_scale = 0.10` 给出的 `σ(Q) = c_scale·(50 + max_v)·Q` 跨度中位数仅 **`1.37`**（均值 `1.63`）。结果 `Q_max ≠ nettop` 占 **`45.55%`**，但 `chosen ≠ nettop` 仅 `13.78%`，教师首选改选率跌至 `3.67%–3.90%`（同步解释 `3b-2` `u40 → u81` 停滞与 `G64 vs G32` 对 `v12` 仅 `+0.29 pp`）。仅提高 `c_scale`（保持 `Halving::Start` 的 `L + Gumbel(0, 1)` 完全不变、零额外 Gumbel 噪声、零先验平坦化）仍严格满足 Danihelka et al. (2022) Gumbel 策略改进定理；静态复算显示 `c_scale = 0.20 / 0.30` 可将改选率由 `3.90%` 提升至 `6.78% / 8.90%`、单步 `E[ΔQ]` 提升 `+50% / +88%`。同时对手 `3/4/5` 科学符号的阻断动作在 `T1` 下本就已有 **`96.5% / 100.0% / 100.0%`** 进入 Top-8，无需针对绿牌破坏搜索通用性。
   - **瓶颈 B · 价值头梯度被压缩至 `2.49%` 且极短尾批引发 `5.08` 尖峰**：在 `t10-raw-all` 实测 `10×10` Gram 上，`distill` 占全参投影中位数 `93.9%`（主干 `94.7%`），而 `value` 仅占 **`2.49%`**（中位范数 `0.0934` 对 `distill` `0.6158`，小 `6.6×`），`outcome` 仅 `0.72%`、`cliff_t6 ≈ 0%`。基于实测 Gram 矩阵精确线性代数推算：将损失重平衡为 **`B3`（`w_value = 0.45, w_outcome = 0.10, w_margin = 0.05, w_cliff_t6 = 0.20`，保持 `w_distill = 2.0, w_anchor = 0.10`）**，可将 `median(value_proj)` 从 `0.020` 抬升至 **`0.179`**（最大 `0.439 < 0.70`）且 `max_full_norm = 1.535` 几乎不变，大幅加速 `5` 符号/`5` 厅估值去偏。同时将每轮 `N` 行改为均衡切分 **`K = (N + 4095) // 4096` 份（`np.array_split(perm, K)`，每块严格 `≤ 4,096` 行、保留 `100%` 样本）**，彻底消除 `76` 行尾批导致的 `2.33 / 5.08` 方差尖峰。
   - **瓶颈 C · 对手历史 `G32` 多槽碎片化派发开销**：`t10` 遥测显示 `32` 局历史 `G32` 拆成 `2` 个 `16` 局槽导致 `2 × 4.35 s = 8.7 s` 的低填充 `64` 桶派发开销；改为**单批仅激活 `1` 个历史 `G32` 快照槽承担全部 `32` 局**（正式长跑按批号确定性轮换/抽取历史快照），预计每批直接节省 `~4.3 s`（且 `u > 20` 不再随快照数线性膨胀）。

在启动 70 分钟 `Phase 3b-3` 长跑前，在独立目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-3-scale/`** 执行约 9–11 分钟的聚焦验证 **`Phase 3b-3-scale`**。全程**零 BGA 访问**、**零 `v12` 对局**、零模型晋级、零仓库跟踪文件改动与零 `git commit`；严禁修改前序封存目录（`phase0/` 至 `phase3-search/3b-3-probe/`）及 `3b-1/` 停机目录；全程执行永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`），主模型只读载入 `3b-2/runs/g03/u0081/state.pt`（SHA `c1550aae...`，参数 `4076dc57c5ba...`，Adam `step = 6,618`）。

1. **专属互斥新种子域**（全 7 棵工作树与含 `3b-3-probe` 在内全部既有区间互斥核验，继续完整保留 `[2026461200000, 2026462000000)` 给正式 70 分钟 `Phase 3b-3`）：
   - 总预留域：**`[2026461100000, 2026461200000)`**
   - `scale-batch`（`512` 副，单批对称强池 + 单槽历史 `G32` 吞吐与 `B2/B3` 均衡切分 Gram 核验）：`[2026461100000, 2026461100512)`；
   - `scale-insitu`（`128` 副换座 = `256` 局/组，原位 `G64` `c_scale` 棋力与防守对照）：`[2026461110000, 2026461110128)`。

2. **模块 1 · `c_scale ∈ {0.10, 0.20, 0.30, 0.45}` 原位纯棋力与防守扫描（`11` 组 `2,816` 局，零额外 Gumbel 噪声）**：
   - **隔离实现与校准**：在 `3b-3-scale/code/` 中将 `Node::Scale()` 参数化为 `c_scale * (50 + max_v)`（默认 `0.10`，一致作用于 `Halving::Better`、`Node::Improved` 与 `Node::Select`）；**保持 `Halving::Start` 的 `L + Gumbel(0, 1)`、`τ_root = 1.0`、叶估值与立即胜利旁路完全不变**；先在 `c_scale = 0.10` 上复跑 `3b-2` `u81` 哨兵验证逐字节一致。
   - **三组无偏配对赛（均在全新 `scale-insitu` `128` 副换座 = `256` 局/组，10,000 次发牌聚类 Bootstrap 95% 区间，PCG64 种子 `20261216`，全部对手及基准侧固定 `c_scale = 0.10`）**：
     1. **直接自博弈互打（`3` 组 `768` 局，核心纯棋力标尺）**：`u81+G64(c)` 对 `u81+G64(0.10)`（`c ∈ {0.20, 0.30, 0.45}`）；
     2. **对 `PPO u224 + G32 (c=0.10)`（`4` 组 `1,024` 局）**：`c ∈ {0.10, 0.20, 0.30, 0.45}`（分席 0/1 报告科学败局、`block3/4/5`、`opp_either`）；
     3. **对 `OneStep`（`4` 组 `1,024` 局）**：`c ∈ {0.10, 0.20, 0.30, 0.45}`（报告得分、政治/科学败局率、`block3/4/5`、时代 I 绿牌入围/移除/实建、以及各档 `flip_rate`、`mean_dQ`、`sigma_span`）。
   - **事前锁定 `c_scale*` 晋级单批测试的规则**（始终保留 `0.10` 对照）：
     - 准入安全过滤（须同时满足）：① 对 `PPO+G32` 与对 `OneStep` 的相对 `0.10` 得分差 95% 区间上界均 `≥ 0`（无显著退步）；② 对 `OneStep` 政治败局率相对 `0.10` 差值 95% 区间下界 `≤ 0`（无显著政治恶化）；③ 直接互打 `u81+G64(c) vs (0.10)` 点估计 **`≥ 50.0%`**。
     - 排序：在全部准入候选里取**直接互打得分率最高者**（平分依次取 `PPO` 与 `OneStep` 平均得分增量较高者、较小 `c_scale` 者）；若无候选准入，标记 `diagnostic_only = true` 并取互打得分最高者仅作诊断对比（正式推荐回退 `c_scale = 0.10`）。

3. **模块 2 · 单槽历史 `G32` 吞吐标定、均衡小批切分与 `B2 vs B3` 单批 `10×10` Gram 核验（`scale-batch` `512` 局）**：
   - **单槽历史 `G32` 对称混合池（`512` 局 = `2×256` 双通道）**：
     - Lane 0：`192` 局双边 `G64(c)` 自博弈 + `32` 局对 `R2 u157 + G32(0.10)` + `32` 局对 `PPO u224 + G32(0.10)`；
     - Lane 1：`192` 局双边 `G64(c)` 自博弈 + **`32` 局单槽对 `3b-2 u81 + G32(0.10)`**（单批仅 `1` 个历史 `G32` 槽，消除多槽小桶碎片）+ `32` 局对 `OneStep`。
   - **空载 16 核整批计时**：按 `external ≤ 3.5` 核、启动 GPU `≤ 15%` 标准，分别测 `c = 0.10` 与 `c = c_scale*` 的完整单批墙钟（含搜索、打包、行为核验、均衡切分更新、更新后前向与摘要），与 `3b-3-probe` `pace10 = 60.336 s` 逐项对比，量化单槽历史 `G32` 的净加速收益。
   - **均衡小批切分 + `B2 vs B3` 临时副本反事实更新（`2×2` 矩阵，若 `c_scale* == 0.10` 则 `1×2`）**：
     - 每轮将打乱后的 `N` 条学习行均衡切分为 `K = (N + 4095) // 4096` 块（`np.array_split(perm, K)`，每块严格 `≤ 4,096` 行、零短尾批、保留 `100%` 样本）；从同一只读 `u0081/state.pt`（`step=6618`, `lr=1.095e-5`, 批首清零 `exp_avg`、轮间保留、`grad_clip=0.5`、排列种子 `20262298`）对比：
       - **`B2`**：`distill=2.0, anchor=0.10, entropy=0, logit_l2=0, value=0.15, outcome=0.05, margin=0.05, cliff_t6=0.10`；
       - **`B3`**：`distill=2.0, anchor=0.10, entropy=0, logit_l2=0, value=0.45, outcome=0.10, margin=0.05, cliff_t6=0.20`。
     - 核验普通更新与 `10×10` 在轨 Gram 更新逐张量一致（`D=20A+R` 最大差 `< 1e-12`），验证所有均衡块满足事前准入门槛：**`max_grad_all ≤ 2.0`（含末块）、`clip_factor ≥ 0.55`、`anchor_kl ≤ 0.01`、`Δdistill_KL < 0`、`Δvalue_MSE < 0`、`median(value_proj) ∈ [0.05, 0.50]` 且 `max(value_proj) < 0.70`、`median(20A_proj) ≤ 0.65`、`behavior ≤ 5e-4`、`active_bytes` 零漂移**；同步分切片报告 `全批 / 非 OneStep / OneStep / 5 厅 / 5 符号` 的更新前后 `MSE` 与偏差变化，并完成独立 CPU `pyspiel` 全量重放与 `OneStep` 规则步零差校验（隐情边界继续复核 `2,303` 对零差与 `72/72` 正对照）。

4. **交付、封存与评审停机**：
   - 完成后封存 `phase3-search/3b-3-scale/README.md`（含 `c_scale` 原位三组配对表、`B2 vs B3` 单批 Gram 与切片去偏表、单槽历史 `G32` 实测提速、对 70 分钟 `Phase 3b-3` 的最终锁定配方与完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报，**待监督一键拍板后立即启动 70 分钟正式 `Phase 3b-3`**。

##### 5.3.8 Phase 3b-3-fit · `c_scale = 0.45` 离线蒸馏降权配平与 4 批在线稳态收口验证（2026-12-26 已批准启动）

`Phase 3b-3-scale`（`artifacts/restart-s3/arch-v2/phase3-search/3b-3-scale/`，`evidence.sha256` `743` 项 `ac19ce9d...`，`benchmark.json` `03396807...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全部通过；`4,352` 局次 / `442,666` 根 / `62,124` 次 `OneStep` 零差、`4,206` 区间复算最大差 `1.78e-15`、`112` 步 `D=20A+R` 最大差 `5.11e-15`、两档各 `2,303` 对隐情零差与 `72/72` 正对照通过、显存零漂移）已正式验收结项，确认两大突破与一项待配平项：
1. **`c_scale = 0.45` 无需任何重训即带来显著纯棋力跃升并自然解冻锐度**：在全新 `128` 副换座上，`u81 + G64(0.45)` 对 `u81 + G64(0.10)` 直接互打达 **`64.06% [58.98%, 69.14%]`**（军事败局减半 `10.16% → 5.08%`）；对 `PPO u224 + G32` 达 **`73.44%`**（较 `0.10` 提升 **`+7.42 pp [+0.39, +14.45]`**，改选率由 `4.48%` 升至 **`12.64%`**，`block5` 升至 `87.50%`）；对 `OneStep` 持平 **`87.11%`**（得分差 `0.00 pp`，政治败差 `+0.39 pp`）。单批更新即自然将 `entropy` 从 `0.357` 回调至 `0.426`、`logit_span` 从 `20.82` 放松至 `17.56`、且 `20A` 中位压低至 **`0.099`**（`R` 主导信号达 `0.844`）。同时单槽历史 `G32` 经同牌同权对照实证节省采集 `1.438 s`（`2.75%`，整批 `57.686 s`）。
2. **`0/4` 单批门槛未过的根因仅为 `w_distill = 2.0` 未随 `c_scale = 0.45` 同步缩放**：`c_scale = 0.45` 使初始蒸馏 KL 扩大 `9.5×`（`0.0220 → 0.2093`），原 `w_distill = 2.0` 令首步原始梯度即达 `2.865`、峰值 `4.353`、`clip_factor = 0.242` 并连带把 `B3` 价值投影压缩至 `0.0277`。基于实测 `c45-b3-gram.npz` 的精确线性代数推算，保持 `distill : anchor = 20 : 1` 等比缩放 `(w_distill, w_anchor)` 至 `(0.60, 0.030)` 或 `(0.70, 0.035)` 并搭配 `B3`（`value=0.45`）或 `B3m`（`value=0.35`），可使 `max_grad` 落入 `1.39–1.64`、`clip_factor` 落入 `0.60–0.71`、`value_proj` 中位落入 `0.14–0.24` 且最大 `≤ 0.65`（兼顾后续 KL 衰减后 `value_proj` 不越界）。

现批准在独立目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-3-fit/`** 执行约 5–7 分钟的两段式收口验证 **`Phase 3b-3-fit`**，直接锁死 70 分钟 `Phase 3b-3` 的全部超参。全程**零 BGA 访问**、**零 `v12` 对局**、零模型晋级、零仓库跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-3-scale/`）及 `3b-1/` 停机目录、严禁 `git commit`；全程执行永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`），起点只读载入 `3b-2/runs/g03/u0081/state.pt`（SHA `c1550aae...`，参数 `4076dc57c5ba...`，Adam `step = 6,618`）。

1. **Part 1 · 离线复用 `3b-3-scale/runs/pace03/c45.npz` 的四配方配平筛选（零新发牌、零新采集）**：
   - 只读载入并校验 `3b-3-scale/runs/pace03/c45.npz`（SHA-256 核验后从记录动作重建输入张量，核验与原样本动作/标签/目标/排列逐项一致、`behavior ≤ 5e-4`）；四组均从 `u0081/state.pt`（`step=6618`）出发，`lr = 1.095e-5`，批首清零 `exp_avg`、轮间保留，`grad_clip = 0.5`，均衡切分 `K = (N + 4095) // 4096`（`14` 块 × `3,830` 行），排列种子 `20262298`，`entropy = 0, logit_l2 = 0`，严格保持 `distill : anchor = 20 : 1` 与 `E0` / 全量价值监督：
     - **`D1`**：`distill=0.60, anchor=0.030, value=0.45, outcome=0.10, margin=0.05, cliff_t6=0.20`；
     - **`D2`**：`distill=0.70, anchor=0.035, value=0.45, outcome=0.10, margin=0.05, cliff_t6=0.20`；
     - **`D3`**：`distill=0.60, anchor=0.030, value=0.35, outcome=0.08, margin=0.05, cliff_t6=0.15`；
     - **`D4`**：`distill=0.70, anchor=0.035, value=0.35, outcome=0.08, margin=0.05, cliff_t6=0.15`。
   - **核验与事前晋级规则**：每组核对普通更新与 `10×10` 在轨 Gram 路径 `85+249` 张量逐张量一致、`D=20A+R < 1e-12`、`active_bytes` 漂移 `0`；沿用 §5.3.7 全部 8 项准入门槛（`max_grad_all ≤ 2.0`、`clip_factor ≥ 0.55`、`anchor_kl ≤ 0.01`、`ΔdKL < 0`、`ΔvMSE < 0`、`median(value_proj) ∈ [0.05, 0.50]`、`max(value_proj) < 0.70`、`median(20A_proj) ≤ 0.65`）。若 `0/4` 过线则**立即停在 Part 1（严禁消耗新发牌或启动 Part 2）**；若 `≥ 1` 过线，则锁定唯一胜出配方 `D*` 进入 Part 2：**优先在同时满足 `max(value_proj) ≤ 0.60` 且 `clip_factor ≥ 0.60` 的达标组内选 `−Δvalue_MSE` 最大者（平分依次取 `−Δdistill_KL` 最大、`max_grad_all` 最小者）；若无组满足该优先层，则在全部达标组内按同一顺序排序**。

2. **Part 2 · `D*` 的 4 批连续在线稳态与裸网互打冒烟（仅当 Part 1 产生达标 `D*` 时执行）**：
   - **专属互斥新种子域（`[2026462000000, 2026462100000)`，全 7 棵工作树与含 `3b-3-scale` 在内全部既有区间互斥核验，继续完整留空 `[2026461200000, 2026462000000)` 给正式 70 分钟 `Phase 3b-3`）**：
     - 连续 `4` 批在线训练（`u1..u4`，`2,048` 局）：`[2026462000000, 2026462002048)`；
     - `u4` vs `u81` 极速裸网互打冒烟（`256` 副换座 = `512` 局）：`[2026462010000, 2026462010256)`。
   - **在线配置**：从只读 `u0081/state.pt`（`step=6618`）出发，连续跑 `4` 批（`u1..u4`）：学习席 `G64 (64,8,9, kOn, c_scale=0.45, τ_root=1.0)`；对手席严格 `c_scale=0.10`（Lane 0：`192` 双边自博弈 + `32 R2+G32` + `32 PPO+G32`；Lane 1：`192` 双边自博弈 + `32` 单槽历史 `G32`（`u1, u3` 对 `3b-2 u81+G32`，`u2, u4` 对 `u0224+G32`）+ `32 OneStep`）；恒定 `lr = 1.095e-5`、`R2` 批首清零 `exp_avg`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、损失采用锁定配方 `D*`。保留全量硬熔断（非有限/OOM/重试/`active_bytes` 漂移 `≠ 0`/`behavior > 5e-4`/连续 3 批 `entropy < 0.20`/连续 3 批 `anchor_kl > 0.08`）。
   - **跨批漂移与冷恢复核验**：逐批报告 `u1..u4` 的 `max_grad_all`、`clip_factor`、`pre/post dKL`、`anchor_kl`、`entropy`、`logit_span`、`flip_rate`、`pre/post vMSE`（全批 / `5` 厅 / `5` 符号）、终局分布与每批墙钟；对 **`u4`** 执行完整 `10×10` 在轨 Gram 审计（核验 `distill_KL` 衰减后 `value_proj` 与 `20A` 依然健康、`D=20A+R < 1e-12`）与 **`u3 → u4` 独立进程冷恢复逐字节一致核验**（`85+249` 张量、规范轨迹、零显存漂移）；对全部 `2,048` 局及 `512` 局裸网互打执行独立 CPU `pyspiel` 零差重放（含 `OneStep` 规则步零差）；另在只读固定面板（`g32a/u01, g64a/u01`）对比 `u81` 与 `u4`。验证完成后销毁全部临时权重（不晋级模型）。

3. **交付、封存与评审停机**：
   - 完成后封存 `phase3-search/3b-3-fit/README.md`（含 Part 1 四配方对照表、Part 2 `u1..u4` 跨批稳态曲线、`u4` Gram 与冷恢复证据、`u4_bare vs u81_bare` 聚类区间与完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报，通过后立即放行 70 分钟正式 `Phase 3b-3`。

##### 5.3.9 Phase 3b-3-diag · `u4` 温度 1 采样色散、纯排序与同开搜索的因果分离诊断（2026-12-26 已批准启动）

`Phase 3b-3-fit`（`artifacts/restart-s3/arch-v2/phase3-search/3b-3-fit/`，`evidence.sha256` `709` 项 `b168abae...`，`benchmark.json` `234adc92...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全部通过；`2,560` 局 CPU 重放与 `7,156` 次 `OneStep` 零差、`140` 步 `D=20A+R` 最大差 `3.775e-15`、`u3 → u4` 冷恢复逐字节一致 `af41b711...`、显存漂移 `0` 字节）已正式验收结项，并暴露出一个极其关键的动力学现象：
1. **离线配平 `4/4` 全过且 `u4` 价值头持续改善**：锁定 `D2`（`0.70/0.035/0.45/0.10/0.05/0.20`）在线跑完 `u1..u4` 无硬熔断，`u4` 峰值降至 `0.987`、裁剪 `0.765`、`20A` 中位 `0.045`、`value_proj` 中位 `0.258`（最大 `0.641 < 0.70`），两个固定面板价值 MSE 与偏差均优于 `u81`（`g32a: 0.5940 → 0.5916`，`u1..u4` 五符号偏差持续下降至 `+0.483`）。
2. **`u4_bare` 在温度 `1` 下对 `u81_bare` 仅得 `39.45% [35.55%, 43.55%]`（民事净负 `93` 局），但 `95.16%` 的 logit 变化为统一缩放 `0.590×`**：跨 `u1..u4`，`logit_span` 由 `20.89 → 12.55`、`entropy` 由 `0.356 → 0.586`（即便每步 `teacher_entropy = 0.276..0.367` 始终低于 `student_entropy`，`12%–16%` 改选引发全局层收缩 logit 尺度，使未改首选行上的原首选采样概率从 `87.3%` 降至 `78.7%`，贡献了 `91.4%` 的首选概率降幅），同时固定 `c_scale = 0.45` 相对收缩后的 `L` 不断放大，使 `distill_KL` 由 `0.1999` 逐批抬升至 `0.2409`、`flip_rate` 升至 `16.05%`。

在决定 70 分钟 `Phase 3b-3` 是沿用 `c_scale = 0.45 + D2` 还是调整 `c_scale`（或引入尺度自稳机制）前，先在独立目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-3-diag/`** 执行约 7–8 分钟的因果分离诊断 **`Phase 3b-3-diag`**。全程**零 BGA 访问**、**零 `v12` 对局**、零模型晋级、零仓库跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-3-fit/`）及 `3b-1/` 停机目录、严禁 `git commit`；全程永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32、单捕获流、显存漂移 `0` 字节、引擎 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

1. **逐字节重建临时 `u4` 并补齐 `u3` 在轨 Gram 取证（零新训练发牌）**：
   - 严格沿用 `3b-3-fit` 锁定的 `D2` 配置与原域 `[2026462000000, 2026462002048)`，从只读 `3b-2/runs/g03/u0081/state.pt` 逐字节重现 `u1..u4`；**硬校验重建 `u4` 状态文件 SHA-256 严格等于 `af41b711d97f8b1acf00ad5e6d205167216b6a0ba2c3b68e739fac2bde04d82e`**（并校验 `u1..u4` 规范轨迹哈希与 `3b-3-fit` 一致）；
   - 同时在 `u3` 上执行完整 `10×10` 在轨 Gram 分解（`D=20A+R < 1e-12`，验证普通与 Gram 路径 `85+249` 张量逐字节一致），精确定位 `u3` 首轮第 `3` 块 `2.15959` 尖峰的主导分支（`R` / `20A` / `value`）与主导层。

2. **六组同牌换座因果分离互打（专属全新互斥域 `[2026462100000, 2026462200000)`，继续留空 `[2026461200000, 2026462000000)` 给正式 `Phase 3b-3`）**：
   - 在全新 `diag-h2h` **`[2026462100000, 2026462100256)`**（`256` 副换座 = `512` 局/组，6 组共用同 256 副作配对因果分离，共 `3,072` 局；10,000 次发牌聚类 Bootstrap 95% 区间，PCG64 种子 `20261216`，全量同批序复跑与独立 CPU `pyspiel` 零差重放）：
     1. **`bare-T1`**：`u4_bare(T=1.0)` 对 `u81_bare(T=1.0)`（新牌复现温度 1 基准）；
     2. **`bare-T059`**：`u4_bare(T=0.59)` 对 `u81_bare(T=1.0)`（用固定面板实测缩放比 `0.59` 拉齐采样锐度，剥离纯采样色散损失）；
     3. **`bare-greedy`**：`u4_bare(argmax)` 对 `u81_bare(argmax)`（双方均无采样噪声，同值取最小合法动作索引，纯检验策略顶层排序优劣）；
     4. **`g32-c10`**：`u4 + G32(c=0.10)` 对 `u81 + G32(c=0.10)`（检验当前默认部署搜索档下 `u4` 相对 `u81` 的实战强度）；
     5. **`g64-c45`**：`u4 + G64(c=0.45)` 对 `u81 + G64(c=0.45)`（检验训练搜索档下 `u4` 相对 `u81` 的实战强度）；
     6. **`g64-scaled`**：`u4 + G64(c=0.265)` 对 `u81 + G64(c=0.45)`（按 `0.590 × 0.45 ≈ 0.265` 维持无量纲比 `σ(Q)/L` 恒定，检验 `u4` 收缩后是否应同步缩减 `c_scale`）。
   - **报告指标**：每组给出总分与分席 95% 区间、四类终局计数、民事净胜分差均值/中位数（`u4 − u81`），并给出配对差 `bare-T059 − bare-T1` 与 `bare-greedy − bare-T1`（定量拆分「温度 1 采样色散」与「真实排序变化」各自贡献）。验证后立即销毁重建的临时状态文件（零晋级权重）。

3. **交付、封存与评审停机**：
   - 封存 `phase3-search/3b-3-diag/README.md`（含 `u3` 尖峰归因表、6 组因果分离互打表与配对差、对 70 分钟 `Phase 3b-3` 的直接配方建议及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报。

##### 5.3.10 Phase 3b-3 · 基于 `3b-2 u81` 的 `G64(c=0.45)` + `D2` 价值重平衡与对称强搜索对手池 70 分钟正式训练（2026-12-26 已批准启动）

`Phase 3b-3-diag`（`artifacts/restart-s3/arch-v2/phase3-search/3b-3-diag/`，`evidence.sha256` `176` 项 `dbf0c90b...`，`benchmark.json` `d5c1df59...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全部通过；`3,072` 局 `1,380,137,988` 字节同批序复跑与 CPU `pyspiel` `367,186` 次行动 / `876,625` 次机会零差、`36` 区间复算误差 `0`、`u4` 逐字节重现 `af41b711...`、`u3` 28 步 `D=20A+R` 最大差 `4.219e-15`、显存零漂移）已正式验收结项，彻底澄清了全部机制疑点，正式放行 70 分钟 **`Phase 3b-3`** 训练与盲测：
1. **`bare-T1`（`41.99%`）落后的主因确为温度 1 采样色散，而非策略排序崩塌**：仅将 `u4` 拉齐锐度（`bare-T059`）即追回 `+4.88 pp` 至 `46.88% [42.77, 51.17]`；双方零采样噪声（`bare-greedy`）追回 **`+6.93 pp [+1.46, +12.50]` 至 `48.93% [45.31, 52.64]`**（民事净胜由 `−49` 翻正至 `+12` 局、分差中位数 `+1.0`）；同开训练搜索（`g64-c45`）达 **`48.83% [44.73, 52.93]`**（民事净胜 `+11` 局、均值 `+0.078`）；而单方将 `u4` 缩放至 `0.265`（`g64-scaled`）反降 `−4.88 pp` 至 `43.95%`，实证 **`c_scale = 0.45` 在 `L_span = 12.5` 下依然优于缩放版**。同时分席核验确认席 0 领先席 1 约 `10–12 pp`（`3b-3-scale` 同网互打亦为 `+7.0` 至 `+18.8 pp`）属七大奇迹对决先手固有优势，并非 `u4` 的席 1 缺陷。
2. **`u3` 唯一 `2.16` 尖峰为良性教师残差 `R` 主导，且 `u1..u4` 跨度收缩呈几何阻尼**：`u3` 首轮第 3 块峰值 `R` 投影达 `+119.24%`、`20A` 为 `−14.69%`（非批内偏移振荡），随后 `u4` 峰值自然回落至 `0.987`、裁剪 `0.765`、`20A` 中位 `0.045`；跨 `u1..u4` 的 `Δ(logit_span)` 呈 `−2.89 → −2.24 → −1.77 → −1.40` 几何收敛、`anchor_kl` 逐批降至 `0.00383`，且 `D2` 在 `u1..u4` 持续压低固定面板与五符号价值 MSE。为防范长程未知漂移，本轮在正式训练中显式增设 **高熵（`> 1.50`）与低跨度（`< 4.0`）双硬熔断**，无需再增设与 `R2z` 类似的额外 logit 惩罚。

在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-3/`** 正式执行 **70 分钟（`4,200 s`）单臂训练与盲测 `Phase 3b-3`**。全程**零 BGA 访问**（严禁读取或挂载任何 BGA 分区）、**训练零 `v12` 接触**、严禁修改主仓跟踪文件、前序封存目录（`phase0/` 至 `phase3-search/3b-3-diag/`）与 `3b-1/` 停机目录、严禁 `git commit`；全程永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

1. **专属互斥正式种子域（启用早已预留且从未动用的 `[2026461200000, 2026462000000)`，全 7 棵工作树与含 `3b-3-diag` 在内全部既有区间互斥核验）**：
   - `Phase 3b-3` 训练域：**`[2026461200000, 2026461500000)`**（`300,000` 局 = 最多 `585` 批 × `512`）；
   - `Phase 3b-3` 专属盲测评测域：**`[2026461800000, 2026461900000)`**：
     - `Direct H2H`（`256` 副换座 = `512` 局/组）：`[2026461800000, 2026461800256)`；
     - `OneStep`（`256` 副换座 = `512` 局/组，含全量分座一手漏防与科学/政治拆解）：`[2026461810000, 2026461810256)`；
     - `Strategist v12`（`9c3304c33e33df49`，`256` 副换座 = `512` 局/组，连续 `swift` 队列 + `2A` 15 线程合并漏防与每 16 副首副双席原生复搜 + 政治败局与 `E0/E3` 及根/叶估值偏差拆解）：`[2026461820000, 2026461820256)`。

2. **70 分钟正式训练合同（`4,200 s` 纳秒账本，单臂）**：
   - **起点、损失与优化器**：只读载入 `3b-2/runs/g03/u0081/state.pt`（SHA `c1550aae4d27...`，85 模型张量 `4076dc57c5ba...` + 249 Adam 张量，`step = 6,618`）；沿用 `3b-3-fit` 已验收 **`D2` 权重（`distill=0.70, anchor=0.035, entropy=0, logit_l2=0, value=0.45, outcome=0.10, margin=0.05, cliff_t6=0.20`）**、**`E0` 换手预警标签与完整价值损失（不屏蔽 `OneStep`）**、`epochs = 2`、每轮均衡切分 **`K = (N + 4095) // 4096` 块（`np.array_split(perm, K)`，零短尾批）**、排列种子 `20262298 + u`、原 eager 更新、标准 fused `Adam(betas=(0.9,0.999), eps=1e-5, weight_decay=0)`、`grad_clip = 0.5`、**`R2` 仅批首清零 `exp_avg`（轮间保留，`exp_avg_sq` 与 `step` 跨阶段连续）**。
   - **平滑连续学习率排程（按 `3b-3` 批号 `u ≥ 1` 纯确定性决定）**：`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 70)`（自 `3b-3-fit` 已验的 `1.095e-5` 起步平滑线性冷却至 `6.00e-6`）。
   - **`G64(c=0.45)` 搜索与单槽历史 `G32` 对称对手池（`512` 局/批 = `1A+1B` `2×256` 双通道，零 `v12` 接触）**：
     - 学习席统一 **`G64 (64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)`**（保持 `Halving::Start` 的 `L + Gumbel(0, 1)`、`kBeliefWorldLimit = 16`、政治回复 `min(remaining, 4)` 不变）；全部冻结网络对手严格保持 **`G32 (32, 8, 7, kOn, c_scale = 0.10, τ_root = 1.0)`**；单边对局按相邻发牌号均衡换座且对手席不参与梯度：
       - **Lane 0（`256` 局）**：`192` 局双边 `G64(0.45)` 自博弈 + `32` 局对冻结 `R2 u157 + G32(0.10)` + `32` 局对冻结 `PPO u224 + G32(0.10)`；
       - **Lane 1（`256` 局）**：`192` 局双边 `G64(0.45)` 自博弈 + **`32` 局单槽历史 `G32(0.10)`**（单批仅激活 `1` 个历史快照槽消除多槽小桶碎片：`u ≤ 20` 奇批对 `3b-2 u81 + G32(0.10)`、偶批对 `u0224 + G32(0.10)`；`u > 20` 从 `[u0224, 3b-2_u81] + 已存 3b-3 正 20 倍数快照 (< u)` 中按 `SplitMix64(20261216 ^ u) % len(pool)` 确定性单抽 `1` 份承担该批全部 `32` 局）+ `32` 局对 `OneStepBot`。
   - **预算、外部负载与增强硬熔断**：累计有效同步批墙钟首次 `≥ 4,200 s` 跑完当批停机；仅当出现并行 GPU 任务、单批外部 CPU 均值 `> 6.0` 核或进程中断时隔离该批并从最后干净点同种子冷恢复续跑。**硬熔断红线（触发即停机、保留全部已跑检查点并立即回报，严禁自动调参）**：任一批非有限 / OOM / 分配重试 / `active_bytes` 漂移 `≠ 0` / `behavior > 5e-4`；或连续 `3` 批非强制更新后 `entropy < 0.20`；或连续 `3` 批 `anchor_kl > 0.08`；或**连续 `3` 批非强制更新后 `entropy > 1.50`**；或**连续 `3` 批非强制更新后 `logit_span < 4.0`**。逐批在 `results/training.csv` 额外记录 `max_grad_all`、`clip_factor`、`steps_over_2`、`flip_rate`、`logit_span`、`5` 厅 / `5` 符号价值偏差与四类终局计数。

3. **三哨兵审计、冷恢复与全面盲测（`22` 组 `11,264` 局）**：
   - **检查点、三哨兵与冷恢复**：每 `20` 批保存完整检查点（`u20, u40, ...`）并保留末两批（`u_{end-1}, u_end`）；`u1`、正 `20` 倍数、恢复首批及剩余 `≤ 60 s` 全量行为核验，其余抽检 `4,096` 行；对 **3 个哨兵批（`u1`、`u_mid`（距 `u_end//2` 最近的正 20 倍数，平距取早）、`u_end`）** 执行独立重采、CPU `pyspiel` 零差重放（含 `OneStep` 规则步零差）与两轮完整 `10×10` 在轨 Gram 审计（`D=20A+R < 1e-12`）；执行 **`u_{end-1} → u_end` 独立进程冷恢复逐字节一致**与 `0` 字节显存漂移核验，以及终点模型的 `2,303` 对双座隐情零差与 `72/72` 正对照（`c_scale = 0.10` 与 `0.45` 两档）。
   - **锁权后正式盲测（专属新域 `[2026461800000, 2026461900000)`，每组 `256` 副换座 = `512` 局，10,000 次发牌聚类 Bootstrap 95% 区间，PCG64 种子 `20261216`，启用 `2A` 单队列 `v12` 漏防与原生复搜）**：
     - **Direct H2H（`8` 组 `4,096` 局）**：`3b-3_end vs u81` 的 `Bare(T=1.0)`、`Bare(greedy/argmax)`、`G32(c=0.10)`、`G32(c=0.45)`、`G64(c=0.45)`；`3b-3_mid vs u81` 的 `Bare(T=1.0)`；以及 `3b-3_end vs PPO u224` 的 `G32(c=0.10)` 与 `G32(c=0.45)`（`PPO` 恒用 `G32(0.10)`，直接检验席 0 科学防守）；
     - **`OneStep`（`6` 组 `3,072` 局，含全量分座漏防与科技/政治败局率差）**：`u81` 与 `3b-3_end` 分别测 `Bare(T=1.0)`、`G32(c=0.10)`、`G32(c=0.45)`；
     - **`Strategist v12`（`8` 组 `4,096` 局，连续 `swift` 队列 + `2A` 15 线程合并漏防与每 16 副首副双席原生复搜 + 政治败局 / `E0` 与只读 `E3` 诊断 / 根叶估值偏差拆解）**：`u81` 与 `3b-3_end` 分别测 **`Bare(T=1.0)`、`G32(c=0.10)`、`G32(c=0.45)`、`G64(c=0.45)`**；
     - **只读固定面板诊断**：在旧 `g32a/u01`、`g64a/u01` 上报告 `u81`、`3b-3_mid`、`3b-3_end`（含相对 `u81` 缩放比 `a` 与首选改选率）。
   - 完成后封存 `phase3-search/3b-3/README.md`（含与 `3b-2 u81`、`PPO u224` 的全面配对对照表、`c=0.10` vs `c=0.45` 在 `G32/G64` 盲测 `v12` 上的收益拆分、科学/政治败局与估值偏差演化、`u1/u_mid/u_end` 轨迹与 Gram 审计、以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在 `3b-3` 评审点向「训练监督」发 `question` 汇报。

> **Phase 3b-3 验收结项与复核结论（2026-12-26）**：`phase3-search/3b-3/`（`evidence.sha256` `845` 项 `ad41e0ae...`、`benchmark.json` `5a5fa4f5...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全通过；`56` 批 `28,672` 局 `4,267.247 s` 零熔断零隔离、`11,264` 局盲测与 `14,627` 步原生 `v12` 重搜零差、`1,918+24` 区间误差 `0`、`80` 步 `D=20A+R` 最大差 `3.664e-15`、显存零漂移）已正式结项。**主候选继续保留 `3b-2 u81`**，`3b-3 u56`（`2ab9fb5b...`）留作研究对照。本轮确立两大关键结论：① **纯推理搜索升级创全项目新高**：在冻结 `3b-2 u81` 上将 `c_scale` 升至 `0.45`，盲测 `Strategist v12` 达 **`G32(0.45) = 67.97% [63.87, 72.07]`（`0` 漏防）** 与 **`G64(0.45) = 73.44% [69.73, 77.15]`（`0` 漏防，较 `G32(0.10)` `+6.84 pp [+1.95, +11.91]`）**；② **`u56` 虽在 `G32/G64(0.45)` 互打中以 `56.45% / 56.25%` 显著战胜 `u81`，但在对 `OneStep` 上三档均暴跌 `−23.05` 至 `−34.57 pp`（`G32(0.45)` `49.22%` 对 `83.79%`，政治败局净增 `160` 局、`0` 一手漏防）**：独立抽样重放证实 `u56` 对 `u81` 与 `v12` 的奇迹/议会动作占比正常，唯独对 `OneStep` 弃牌翻倍（`7.6% → 15.0%`）、奇迹骤降（`6.5% → 2.5%`）、放立方体骤降（`10.0% → 6.4%`），直指训练期 `OneStep` 五厅 `10,325` 行经验胜率 `mean(z) = +0.322` 在 `u20..u56` 价值投影升至 `46%` 后毒化了价值头并被 `c_scale = 0.45` 放大。待用户裁决是否优先将 `c_scale = 0.45` 接入本地对弈 UI 或开展下一轮去毒化训练。

##### 5.3.11 Phase 3b-4 · 去毒化 `G64(c=0.45)` + `D5` + 纯强搜索神经网络对手池 70 分钟正式训练（2026-12-26 已批准启动）

获用户明确批准，在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-4/`** 启动 70 分钟去毒化正式训练与 22 组全盲测 **`Phase 3b-4`**，对症清除 `Phase 3b-3` 暴露的两大缺陷，将 `u56` 在大系数互打中展现的 **`+6.45 pp`** 真实棋力增益无损转化为对 `Strategist v12` 与 `OneStep` 的全面突破：
1. **彻底移除训练池中的规则对手 `OneStep`（双杀毒化 + 提速约 `45%`）**：
   - `3b-3` 证实 `OneStep` 一方面以 `10,325` 条 `mean(z) = +0.322` 的五厅失真局面与 `7,866` 条 `mean(z) = +0.213` 的五符号失真局面毒化价值头，另一方面造成通道 1 额外 `21.3 s/批` 未重叠推进等待与 `~6 s/批` 打包复核耗时；
   - 本轮改为**零规则对手、双通道完全均衡（每通道均 `448` 个 `G64` 席 + `64` 个 `G32` 席）的纯强搜索神经网络池**：将原 `32` 局 `OneStep` 置换为加倍的 `PPO u224 + G32(0.10)` 科技竞速压力（`64` 局/批，真实五符号 `mean(z) = −0.184`、零五厅毒化），且 `OneStep` 退回为 **100% 盲测分布外（OOD）考官**。预计单批墙钟从 `76.2 s` 降至 `~50 s/批`，同 70 分钟可跑约 `80–85` 批（`~42,000+` 局）。
2. **用 `D5` 修正 `D2` 后段价值投影越界（经 `3b-3` 实测三哨兵 Gram 精确线性代数验证）**：
   - 在 `3b-3` 的 `u20` 与 `u56` 实测 Gram 矩阵上，`D2`（`w_value = 0.45`）因中后段 `||g_distill||` 自然回落，使 `value_proj` 飙升至中位 `0.460` / 最大 `0.757`（反超蒸馏 `0.433` 并突破 `0.70`）；
   - 将损失锁定为 **`D5`（`distill=0.70, anchor=0.035, entropy=0, logit_l2=0, value=0.25, outcome=0.06, margin=0.05, cliff_t6=0.12`）**，在 `u1 / u20 / u56` 实测 Gram 上分别给出：`u1` `max=2.11, clip=0.618, d_med=0.947`；`u20` `max=0.838, clip=0.945, v_med=0.226, v_max=0.511, d_med=0.717`；`u56` `max=0.844, clip=0.940, v_med=0.216, v_max=0.492, d_med=0.714`，全程落于黄金稳态区间。

全程**零 BGA 访问**、**训练零 `v12` 与零 `OneStep` 接触**、严禁修改主仓跟踪文件、前序封存目录（`phase0/` 至 `phase3-search/3b-3/`）及 `3b-1/` 停机目录、严禁 `git commit`；全程永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

1. **专属互斥全新种子域（`[2026463000000, 2026464000000)`，全 7 棵工作树与含 `3b-3` 在内全部既有区间互斥核验）**：
   - `Phase 3b-4` 训练域：**`[2026463000000, 2026463500000)`**（`500,000` 局 = 最多 `976` 批 × `512`）；
   - `Phase 3b-4` 专属全盲评测域：**`[2026463800000, 2026463900000)`**：
     - `Direct H2H`（`256` 副换座 = `512` 局/组）：`[2026463800000, 2026463800256)`；
     - `OneStep`（100% 分布外盲测，`256` 副换座 = `512` 局/组）：`[2026463810000, 2026463810256)`；
     - `Strategist v12`（`9c3304c33e33df49`，`256` 副换座 = `512` 局/组）：`[2026463820000, 2026463820256)`。

2. **70 分钟正式训练合同（`4,200 s` 纳秒账本，单臂，零规则对手）**：
   - **起点、损失与优化器**：只读载入未受毒化的主候选 **`3b-2/runs/g03/u0081/state.pt`**（SHA `c1550aae4d27...`，85 模型张量 `4076dc57c5ba...` + 249 Adam 张量，`step = 6,618`）；采用 **`D5` 权重（`distill=0.70, anchor=0.035, entropy=0, logit_l2=0, value=0.25, outcome=0.06, margin=0.05, cliff_t6=0.12`）**、**`E0` 换手预警标签**、`epochs = 2`、每轮均衡切分 **`K = (N + 4095) // 4096` 块（`np.array_split(perm, K)`）**、排列种子 `20262298 + u`、原 eager 更新、标准 fused `Adam(betas=(0.9,0.999), eps=1e-5, weight_decay=0)`、`grad_clip = 0.5`、`R2` 仅批首清零 `exp_avg`（轮间保留，`exp_avg_sq` 与 `step` 跨阶段连续）。
   - **平滑冷却学习率排程（按 `3b-4` 批号 `u ≥ 1` 确定性决定）**：`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`（匹配预计 `~80–85` 批全长平滑冷却至 `6.00e-6`）。
   - **完全均衡双通道纯强搜索神经网络对手池（`512` 局/批，零 `OneStep`、零 `v12`）**：
     - 学习席统一 **`G64 (64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)`**；全部冻结网络对手统一 **`G32 (32, 8, 7, kOn, c_scale = 0.10, τ_root = 1.0)`**；单边对局按相邻发牌号均衡换座且对手席不参与梯度：
       - **Lane 0（`256` 局）**：`192` 局双边 `G64(0.45)` 自博弈 + **`64` 局单边对冻结 `PPO u224 + G32(0.10)`**（单对手槽满载 `64` 桶，提供 `2×` 真实神经科学竞速压力）；
       - **Lane 1（`256` 局）**：`192` 局双边 `G64(0.45)` 自博弈 + **`32` 局单边对冻结 `R2 u157 + G32(0.10)`** + **`32` 局单槽历史 `G32(0.10)`**（历史池固定顺序 `[u0224, 3b-2_u81, 已存 3b-4 正 20 倍数升序]`：`u ≤ 20` 奇批 `u81` 偶批 `u0224`，`u > 20` 按 `SplitMix64(20261216 ^ u) % len(pool)` 单抽 1 份复用固定地址槽）。
   - **预算、外部负载与四项硬熔断**：完全沿用 §5.3.10 纳秒账本（累计有效同步批墙钟首次 `≥ 4,200 s` 跑完当批停机；仅当出现并行 GPU 任务、单批外部 CPU 均值 `> 6.0` 核或进程中断时隔离续跑）及全部硬熔断（非有限 / OOM / 分配重试 / `active_bytes` 漂移 `≠ 0` / `behavior > 5e-4` / 连续 3 批非强制更新后 `entropy < 0.20` 或 `entropy > 1.50` 或 `anchor_kl > 0.08` 或 `logit_span < 4.0`）。

3. **三哨兵审计、冷恢复与 `22` 组 `11,264` 局全盲测（与 `3b-3` 完全对齐）**：
   - 每 `20` 批保存完整检查点并保留逐批状态；对 `u1`、`u_mid`（距 `u_end//2` 最近的正 20 倍数，平距取早）、`u_end` 执行独立重采、CPU `pyspiel` 零差重放与完整两轮 `10×10` 在轨 Gram 审计（`D=20A+R < 1e-12`）；执行 `u_{end-1} → u_end` 独立进程冷恢复逐字节核验与终点 `0.10 / 0.45` 两档 `2,303` 对隐情零差 + `72/72` 正对照。
   - **22 组 `11,264` 局盲测（全新域 `[2026463800000, 2026463900000)`，PCG64 种子 `20261216`，10,000 次发牌聚类 Bootstrap 95% 区间）**：
     - **Direct H2H（`8` 组 `4,096` 局）**：`3b-4_end vs u81` 的 `Bare(T=1)`、`Bare(greedy/argmax)`、`G32(0.10)`、`G32(0.45)`、`G64(0.45)`；`3b-4_mid vs u81` 的 `Bare(T=1)`；`3b-4_end vs PPO u224` 的 `G32(0.10)` 与 `G32(0.45)`（`PPO` 恒用 `G32 0.10`）；
     - **`OneStep`（100% OOD 盲测，`6` 组 `3,072` 局）**：`u81` 与 `3b-4_end` 分别测 `Bare(T=1)`、`G32(0.10)`、`G32(0.45)`（验证政治崩塌彻底根治且无漏防退步）；
     - **`Strategist v12`（`8` 组 `4,096` 局，连续 `swift` 队列 + `2A` 15 线程合并漏防与每 16 副首副双席原生复搜 + 政治败局 / `E0` 与只读 `E3` / 根叶估值拆解）**：`u81` 与 `3b-4_end` 分别测 `Bare(T=1)`、`G32(0.10)`、`G32(0.45)`、`G64(0.45)`；
     - **只读固定面板诊断**：在旧 `g32a/u01`、`g64a/u01` 上对比 `u81`、`3b-4_mid`、`3b-4_end`。
   - 完成后封存 `phase3-search/3b-4/README.md`（含与 `3b-2 u81` 的全量配对对照、`OneStep` 政治防守是否彻底恢复、席 0 科学防守变化、`u1/u_mid/u_end` 轨迹与 Gram 审计、以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、`evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在 `3b-4` 评审点向「训练监督」发 `question` 汇报。

> **Phase 3b-4 验收结项与复核结论（2026-12-26）**：`phase3-search/3b-4/`（`evidence.sha256` `1,015` 项 `f070af93...`、`benchmark.json` `005e4a92...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全通过；`91` 批 `46,592` 局 `4,209.612 s`、均批时 `46.259 s` 较 3b-3 降 `39.29%`、`1.647×` 吞吐、零熔断零隔离、`11,264` 局盲测与 `15,494` 步原生 `v12` 重搜零差、`1,918+24` 区间误差 `0`、`80` 步 `D=20A+R` 最大差 `5.329e-15`、显存零漂移）已正式结项。**主候选继续保留 `3b-2 u81`（`c1550aae...`）**，`3b-4 u91`（`06a73cd7...`）仅作研究对照，维持 `E0` 训练标签并单列 `E3` 作只读诊断。本轮得出决定性证伪与新取证线索：① **工程与 `D5` 配方完全达预期**：移除 `OneStep` 后批时降 `39.29%`，`D5` 将中/终点 `value_proj` 稳压至 `0.203 / 0.200`（最大 `0.557`）、`distill_proj` 恢复至 `0.743 / 0.751`、`clip_factor ≈ 0.947`，`u91` 在三档搜索互打中全面战胜 `u81`（`55.18% / 54.88% / 55.57%`）且对 `v12 G64(0.45)` 达 `70.70%`（`0` 漏防、军事败局 `38 → 15` 显著减半）；② **正式证伪「仅移除训练期 `OneStep` + 降 `w_value` 即可消除退步」假说**：零规则步的 `u91` 对 `OneStep` 反而进一步退步至 `bare 53.32% (−28.52 pp)`、`G32(0.10) 51.37% (−35.16 pp)`、`G32(0.45) 41.41% (−39.65 pp)`（政治败局 `29 → 201`，仅 `1` 局一手漏防），对 `v12` 政治败局亦由 `82` 增至 `108`；③ **一线只读取证揭露新根因线索（OOD 零和价值对称性破坏 + 搜索深度 1 跃变幻象）**：在已封存 `.detail` 上核查发现，对 `u81` 与 `v12` 时 `u91` 的 `mean(Q − V)` 正常为 `−0.003` 与 `−0.013`，唯独对 `OneStep` 飙升至 **`+0.3847`**（`DiscardBuilding` 达 **`+0.634`**，`V = −0.114 → Q = +0.520`），中盘 `tb2 (40..59)` 的深度 1 叶减根呈单调恶化：**`3b-2 u81 +0.032` → `3b-3 u56 +0.347` → `3b-4 u91 +0.618`**（`V = −0.151 → −V(s1, opp) = +0.467`，且政治败局呈奇偶深度锯齿 `d1 +0.451 / d2 +0.233 / d3 +0.298 / d4 +0.157`），指向 `OneStep` 龟缩弃牌（`25.9%`）生成的 OOD 盘面上 `V(me) + V(opp) ≪ 0`，导致搜索把「交还回合的弃牌」误判为 `+0.62` 收益而系统性压制额外回合奇迹（`tb2` `11.5% → 2.3%`）与放影响力（`11.2% → 4.1%`），并叠加上 `bare(T=1)` 策略漂移。待用户裁决是否先开展只读 `3b-4-diag` 同牌首次分歧与零和对称性取证。

##### 5.3.12 Phase 3b-4-diag · `OneStep` 首次分歧、OOD 零和价值对称性解耦与 `u81 vs PPO` 科学基线诊断（2026-12-26 已批准启动）

获用户明确批准，在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-4-diag/`** 开展只读根因诊断与定向补齐对照 **`Phase 3b-4-diag`**，在启动下一轮训练前一次性查清 `3b-3` 与 `3b-4` 对 `OneStep` 政治崩盘的真实根因，并补齐 `u81 vs PPO` 同牌双席科学基线。

全程**零新训练、零参数更新、零 BGA 访问、零 `v12` 对局、零模型晋级、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-4/`）及 `3b-1/` 停机目录、严禁 `git commit`**；全程执行永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`），沿用 `3b-4` 冻结搜索代码不改搜索逻辑。

1. **模块 1 · 已封存轨迹上的只读深度取证（零新发牌）**：
   - **1A · `OneStep` 同牌首次分歧与「主动弃牌 vs 无可用防守」分类**：
     - 读取 `3b-4` 已封存的 `g32h-u81-one` vs `g32h-end-one`（`181` 局新增政治败局）与 `bare-u81-one` vs `bare-end-one`（`117` 局新增政治败局），通过 CPU `pyspiel` 逐步重放对齐到**同牌首个分歧步**（完全相同的可见状态与合法动作集）以及 `u91` 在 `tb1/tb2`（及对手控 `≥ 3` / `≥ 4` 厅时）的弃牌决策步；
     - 在同一可见盘面上精确区分：**（i）无可用防守 / 被迫弃牌**（无合法可付的建造/奇迹/放影响力/移影响力/阴谋防守动作）vs **（ii）主动弃牌 / 主动放弃防守**（存在合法可付的建筑/奇迹/放影响力/移影响力/阴谋动作却主动选了 `DiscardBuilding` 或非防守动作）；并同步记录双方可见盘面特征（双方金币、资源、蓝牌、奇迹数、对手控制厅数、时代、合法动作族构成与双方首分歧选招分布）。
   - **1B · 同盘面零和价值对称性与单步视角翻转解耦 + 多检查点演化轨迹**：
     - 复用 `3b-4` 已封存 `g32h-end-one` 全部 `512` 局的非强制根局面，并列纳入分布内对照组 `3b-4` `g32h-end-u81`、`g32h-end-v12` 与跨轮参照 `3b-3` `g32h-end-one`（均为只读重放，零新发牌）；
     - 同时只读加载 **`3b-2 u81`**、**`3b-4` 检查点轨迹 `u1, u5, u10, u20, u40, u60, u80, u91`** 与 **`3b-3` 检查点轨迹 `u1, u5, u10, u20, u56`**（全部从已封存 `runs/d503/uNNNN/state.pt`、`runs/d201/uNNNN/state.pt` 与 `3b-2/runs/g03/u0081/state.pt` 校验 SHA-256 后加载）：
       1. 在每个非强制根局面 `s₀` 上记录裸网 `V(s₀, me)`、`logit_span`、`entropy` 与裸网贪婪 top-1 动作族占比（`DiscardBuilding / ConstructWonder / PlaceInfluence / ConstructBuilding`）；
       2. 对 `s₀` 展开合法单步后继 `s₁ = step(s₀, a)`（对非机会分支直接前推；若需处理机会转移则明确标注并过滤或按确定性规则归类），按**换席动作（`player(s₁) == opp`）**与**同席/额外回合动作（`player(s₁) == me`）**分类计算：
          - 换席零和残差 **`zero_sum_residual = V(s₀, me) + V(s₁, opp)`** 与单步估值跃变 **`step_jump = −V(s₁, opp) − V(s₀, me) = −zero_sum_residual`**；
          - 同席单步估值变化 **`step_jump = V(s₁, me) − V(s₀, me)`**；
       3. 在**同一根局面 `s₀` 上同时存在换席与同席动作（以及同时存在 `DiscardBuilding`、`ConstructBuilding`、`ConstructWonder`、`PlaceInfluence`）的配对子集**上做同行差值比较，直接裁决 `Δ = +0.618` 是**对所有 `OneStep` OOD 盘面的视角对称性破坏 `V(me)+V(opp) ≪ 0`**，还是仅由特定动作/额外回合触发；
       4. 按时代（I/II/III）、turn 段（`tb0..tb3`）、胜负切片与盘面 OOD 特征（对手已弃牌数、金币差、奇迹数、对手控厅数）切片，并在 **`u81 → u1 → u5 → u10 → u20 → u40 → u60 → u80 → u91`**（及 `3b-3` `u1..u56`）上绘制拐点曲线，精确定位退步是在前 10 批（`c=0.45` 收缩 `L_span`）还是中后段长训突然冒出。

2. **模块 2 · 定向配对盲测对照（专属全新互斥种子域 `[2026464000000, 2026464100000)`，全 7 棵工作树与含 `3b-4` 在内全部既有区间互斥核验，`12` 组 `6,144` 局，全部 `256` 副换座 = `512` 局/组，10,000 次发牌聚类 Bootstrap 95% 区间，PCG64 种子 `20261216`，全量同批序复跑与 CPU `pyspiel` 零差重放）**：
   - **2A · `OneStep` 策略/搜索解耦与拐点实测（子域 `[2026464000000, 2026464000256)`，`8` 组 `4,096` 局）**：
     - 纯贪婪裸策略 `Bare(greedy/argmax)`（剥离 `T=1` 高熵采样噪声与搜索，同值取最小合法索引）：
       1. `greedy-u81-one`（`3b-2 u81`）
       2. `greedy-u10-one`（`3b-4 u0010`）
       3. `greedy-u40-one`（`3b-4 u0040`）
       4. `greedy-u91-one`（`3b-4 u0091`）
       5. `greedy-u56-one`（`3b-3 u0056`）
     - `G32(c=0.45)` 搜索实测（与上述 5 组同 256 副牌，直接算配对差 `G32(0.45) − Greedy` 及跨检查点差值）：
       6. `g32h-u81-one`（`3b-2 u81`）
       7. `g32h-u10-one`（`3b-4 u0010`）
       8. `g32h-u91-one`（`3b-4 u0091`）
     - 每组报告总分、分席得分、四类败局、全量一手漏防、动作族构成；三组 `g32h` 另报 `mean(V)`、`mean(Q)`、`mean(Q−V)` 与 `tb0..tb3` 深 1 跃变 `Δ`。
   - **2B · `u81` vs `u91` 对 `PPO u224` 同牌双席科学防守基线（子域 `[2026464010000, 2026464010256)`，`4` 组 `2,048` 局）**：
     - 冻结对手 `PPO u224` 恒用 `G32(c=0.10)`：
       1. `g32-u81-ppo`（`3b-2 u81` `G32 0.10`）
       2. `g32h-u81-ppo`（`3b-2 u81` `G32 0.45`）
       3. `g32-u91-ppo`（`3b-4 u0091` `G32 0.10`）
       4. `g32h-u91-ppo`（`3b-4 u0091` `G32 0.45`）
     - 报告总分、分席 0/1 得分与四类败局（尤其席 0 与席 1 科学败局数及配对差 `u91 − u81` 与 `0.45 − 0.10`）、以及 `block3/4/5` 与时代 I 绿牌机会/实建统计，确立席 0 科学防守的真实同牌基线。

3. **交付、封存与评审停机**：
   - 封存 `phase3-search/3b-4-diag/README.md`（含模块 1A 首次分歧与主动弃牌拆解、模块 1B 同盘面零和对称性及 9+5 检查点演化拐点表、模块 2A `OneStep` 贪婪与搜索解耦表、模块 2B `u81 vs u91` 对 `PPO` 同牌双席科学基线表、以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键演化图与 `evidence.sha256`；通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`；停在评审点向「训练监督」发 `question` 汇报，**待监督复核根因并经用户拍板后再决定下一轮修补与训练配方**。

> **Phase 3b-4-diag 验收结项与复核结论（2026-12-26）**：`phase3-search/3b-4-diag/`（`evidence.sha256` `1,025` 项 `0d2fa4f7...`、`benchmark.json` `3a5a1f45...`，`sha256sum -c`、`seal.py verify` 与纯 CPU 只读容器 `./analysis/readonly verify` 全通过；旧档 `3,584` 局 + 新域 `12` 组 `6,144` 局 `1,299,928,232` 字节同批序及独立 CPU 重放零差、`217,450` 步 `OneStep` 复算与 `150,073` 步漏防穷举、`24,173` 个区间复算最大差 `7.105e-15`、零训练零晋级、末段按用户 GPU 暂停令以零 GPU `runc` 单核纯 CPU 收尾）已正式结项。**继续维持 `3b-2 u81` 为正式主候选并暂停新训练**。本轮一锤定音查明三大根因：① **彻底解耦策略漂移与搜索伤害（`OneStep` 256 副换座）**：纯贪婪裸网 `u81 82.62% → u10 80.86% → u40 76.56% → u91 68.95%`（仅差 `−13.67 pp`，证明策略确实退步但并非主因，且非 `T=1` 噪声所致），而开 `G32(0.45)` 后 `u81` 微升至 `83.59% (+0.98 pp)`、`u10` 已暴跌至 `71.48% (−9.38 pp)`、`u91` 暴跌至 `45.31% (−23.63 pp)`，相对 `u81` 的开搜收益差达 **`−24.61 pp [−31.45, −17.58]`**（零一手漏防，政治败局 `33 → 213`，解释净增 `196` 败中的 `180` 局）；② **精准锁定 `+0.859` 换席跃变幻象与「`V0` 变准、对手视角 `V1` 纹丝不动」的惊人真相**：在 `3,625` 个换席/同席共存中盘根上，换席弃牌相对换席建造/换席奇迹之差仅为 `−0.005` / `+0.047`（与 `u81` 的 `+0.001` / `+0.047` 完全一致），唯独相对同席建造/同席奇迹飙升至 **`+0.879` / `+0.924`**（对 `u81/v12` 分布内盘面则分别为 `−0.126` / `−0.088`），实搜中 `3,623` 共存根出现 `468` 次「同席首选被搜索改走换席（其中 `239` 次改弃牌）」对仅 `64` 次反向；14 检查点追踪揭示 `u81 → u91` 中对手视角 `V1` 始终卡死在 **`−0.651 → −0.665`**，增量 `98.3%` 来自己方根 `V0` 从 `+0.613` 降至 **`−0.185`**（实走 `3,309` 换席步真值 `z = −0.155`，`u91` 根偏差仅 **`−0.029`**、同席后继偏差仅 **`−0.009`**，唯独换席后对手视角折回己方为 `+0.712`、**偏差高达 `+0.867`**——即 `u81` 原本双边同向高估误差意外抵消，`3b-3/3b-4` 只修准了己方视角 `V0`，却因训练期从未对非对称 OOD 对手席做价值监督，使对手视角 `V1` 保持 `−0.665` 过度悲观，在 `c_scale=0.45` 叠加跨度收缩 `20 → 7.2` 下把一切「保留回合的政客/奇迹」打成 `−0.88` 劣势，并自 `u1..u20` 迅速显现）；同时中盘裸网首选奇迹从 `20.7%` 骤降至 `0.6%`；③ **补齐 `u81 vs PPO` 席 0 科学防守同牌基线**：同 256 副换座对 `PPO G32(0.10)`，科学败局（席 0 / 席 1）在 `0.10` 档为 `u81 75/1` 对 `u91 88/1`（席 0 差 `+5.08 pp [−2.73, +12.89]`），在 `0.45` 档为 `u81 67/3` 对 `u91 90/3`（席 0 差 **`+8.98 pp [+1.56, +16.02]`**，`u91` 显著更差），`u81` 在 `0.10/0.45` 总分 `59.57% / 65.23%` 亦全面领先 `u91` 的 `47.85% / 59.47%`。待用户释放 GPU 后裁决下一步先做策略/价值交叉替换只读验证，还是直接设计对称双席价值监督/视角对称性正则修复方案。

##### 5.3.13 Phase 3b-5-swap · 同节点策略与价值 2×2 交叉替换因果干预验证（2026-12-26 已批准启动）

用户已释放 GPU 并批准按「步骤 1 交叉替换只读因果确认 → 步骤 2 20 批双席价值/零和修复小试 → 步骤 3 70 分钟正式 `Phase 3b-5`」顺序推进。先在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-swap/`** 执行步骤 1：**同节点策略/价值 2×2 交叉替换因果干预验证 `Phase 3b-5-swap`**。

全程**零新训练、零参数更新、零 BGA 访问、零 `v12` 对局、零模型晋级、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-4-diag/`）及 `3b-1/` 停机目录、严禁 `git commit`**；恢复原 6 项宿主 GPU 基线准入核验，全程执行永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`），不改动搜索树算法本身。

1. **双网复合求值器 `(P, V)` 与零误差门禁（严禁跨主干拼接线性头，严守零隐情泄漏）**：
   - 因 `V2-96` 共享主干特征坐标系不同，复合求值器 `(P, V)` 在每个搜索根节点与叶节点上对**当前行动方自身合法观测**分别运行两份完整冻结网络：从网络 `P` 取合法动作 `logits`，从网络 `V` 取标量 `value`（其余 `G32(32, 8, 7, kOn, c_scale=0.45, τ_root=1.0)` 搜索逻辑完全不变）。
   - **只读载入三份已封存权重并校验 SHA-256**：`u81`（`3b-2/runs/g03/u0081/state.pt`，文件 `c1550aae...` / 参数 `4076dc57...`）、`u91`（`3b-4/runs/d503/u0091/state.pt`，文件 `06a73cd7...` / 参数 `ad72022c...`）、`ppo`（`3b-1b/runs/ppo27/u0224/state.pt`，文件 `dc14499e...` / 参数 `81a8aa0e...`）。
   - **开工零差与隐情门禁**：① 验证复合路径 `P81_V81` 与 `P91_V91` 在校对切片上与单网原生 `u81`、`u91` 输出的 `logits`、`value` 及搜后动作逐项零差；② 对两个混合臂 `P91_V81` 与 `P81_V91` 执行全量 `2,303` 对双座隐情换位零差与 `72/72` 正对照核验（`c_scale = 0.45`）。

2. **11 组 `5,632` 局 2×2 因果干预配对盲测（专属全新互斥域 `[2026464200000, 2026464300000)`，全 7 棵工作树与含 `3b-4-diag` 在内全部既有区间互斥核验；每组 `256` 副换座 = `512` 局，主臂统一 `G32(32, 8, 7, kOn, c_scale = 0.45)`，PCG64 种子 `20261216`，10,000 次发牌聚类 Bootstrap 95% 区间，全量同批序复跑与独立 CPU `pyspiel` 零差重放）**：
   - **2A · 对 `OneStep` 2×2 完整因果拆解（子域 `[2026464200000, 2026464200256)`，`4` 组 `2,048` 局）**：
     1. `p81v81-one`（`P=u81, V=u81`）
     2. `p91v81-one`（`P=u91, V=u81` — 替换回对称价值头，直测能追回多少 `−38.28 pp` 与政治败局）
     3. `p81v91-one`（`P=u81, V=u91` — 仅注入 `u91` 不对称价值头，直测是否单独击穿 `u81`）
     4. `p91v91-one`（`P=u91, V=u91`）
     - 每组报告总分、分席得分、四类败局、全量原生复搜与一手漏防、动作族构成（弃牌/建造/奇迹/放影响力）、`mean(V)`、`mean(Q)`、`mean(Q−V)` 与 `tb0..tb3` 深 1 跃变 `Δ`（分换席叶/同席叶）；给出精确 2×2 配对效应表：**纯价值效应**（`p91v91 − p91v81` 与 `p81v91 − p81v81`）、**纯策略效应**（`p91v81 − p81v81` 与 `p91v91 − p81v91`）及交互项。
   - **2B · 对冻结 `PPO u224 G32(0.10)` 2×2 科学防守拆解（子域 `[2026464210000, 2026464210256)`，`4` 组 `2,048` 局）**：
     5. `p81v81-ppo`
     6. `p91v81-ppo`
     7. `p81v91-ppo`
     8. `p91v91-ppo`
     - 报告总分、分席 0/1 得分与四类败局（重点席 0 科学败局率 `2×2` 配对拆解）、`block3/4/5` 与时代 I 绿牌统计，并**分席 0/1 报告 `tb0..tb3` 深 1 跃变 `Δ`（分换席叶/同席叶）与 `Q−V`**，直接裁决 `PPO` 席 0 退步是否与 `OneStep` 同源。
   - **2C · 对 `u81 G32(0.45)` 直接互打增益归因（子域 `[2026464220000, 2026464220256)`，`3` 组 `1,536` 局）**：
     9. `p91v81-u81`（对手恒为原生 `u81 G32 0.45`）
     10. `p81v91-u81`
     11. `p91v91-u81`
     - 报告总分、分席得分、四类败局与配对差，直接拆解 `u91` 相对 `u81` 的 **`+5 pp` 真实互打优势**由 `P91` 还是 `V91` 贡献，为步骤 2（20 批双席价值 + 单侧零和修复小试）锁定精确的 `c_train` 与损失配方。

3. **交付、封存与评审停机**：
   - 封存 `phase3-search/3b-5-swap/README.md`（含 `OneStep`、`PPO`、`H2H` 三张 2×2 因果效应拆解表、换席深 1 跃变对照、对步骤 2 训练配方的直接建议与完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报，**复核后再立即派发步骤 2（20 批修复验证）**。

> **Phase 3b-5-swap 验收结项与复核结论（2026-12-26）**：`phase3-search/3b-5-swap/`（`evidence.sha256` `310` 项 `a7be2639...`、`benchmark.json` `e3ea171e...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全通过；`11` 组 `5,632` 局 `2,026,108,076` 字节同批序及 CPU 重放零差、`108,268` 步原生 `OneStep` 复搜零差、`27,095` 区间最大差 `7.105e-15`、`5,742` 精确求和最大差 `3.33e-16`、单双网逐波零差与两混合臂各 `2,303` 对隐情零差/`72/72` 正对照全过、显存恒定零漂移、最高 `15.27` 核、零训练零提交）已正式结项。**主候选继续保留 `3b-2 u81`**。本轮 2×2 因果干预彻底锁死三大因果事实：① **对 `OneStep` 存在双源独立退步与显著负交互**：`P81/V81 → P91/V81 → P81/V91 → P91/V91` 得分依次 `85.55% → 72.27% → 67.58% → 47.27%`（政治败局 `21 / 76 / 89 / 195`）；固定 `P91` 换回 `V81` 追回 **`+25.00 pp [+19.53, +30.47]`（`65.3%` 缺口、少 `119` 局政治负）**，但 `P91` 独立带来 **`−13.28 pp`** 退步与 **`+6.96 pp`** 弃牌增量，且 `P×V` 交互项显著（得分 `−7.03 pp [−13.87, −0.20]`、政治负 `+9.96 pp [+4.10, +15.62]`）；中盘换席新叶跃变 `V` 贡献高达 **`+0.752`**（同席仅 `+0.011`）；② **对 `PPO` 席 0 科学恶化与 `OneStep` 同源，几乎全由 `V91` 驱动**：席 0 科学败局 `64 → 68 → 83 → 91`（席 1 为 `2/1/1/1`），`V` 平均贡献 **`+8.20 pp [+3.52, +12.89]`**（`P` 仅 `+2.34 pp` 跨零），`V` 对席 0 中盘换席跃变贡献 **`+0.364`**（席 1 仅 `+0.018`），固定 `P91` 换回 `V81` 即把总分由 `57.81%` 救回 `65.43%`、席 0 科学负由 `91` 降回 `68`；③ **对 `u81` 互打三格为 `51.95% / 51.37% / 52.73%`**（均跨 `50%`），表明在解决 `V` 不对称与 `P` 弃牌漂移前，大系数续训并未换来稳健的跨对手增益。据此立即进入步骤 2（`Phase 3b-5-pilot`），以受控双臂 20 批小试同步验证「双席对称价值 + 单侧零和 Bellman 约束」以及「训练期 `c_train = 0.45` vs `0.10` 解耦」。

##### 5.3.14 Phase 3b-5-pilot · 20 批双席价值监督与单侧零和 Bellman 约束双臂修复验证（2026-12-26 已批准启动）

按用户批准的三步计划，基于 `Phase 3b-5-swap` 锁定的双源因果证据，在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-pilot/`** 执行步骤 2：**20 批双臂受控修复验证 `Phase 3b-5-pilot`**，一次验证两个决定性问题：① 「单边局双席标量价值监督 + 单侧 Bellman 零和约束」能否在 `u1..u20` 彻底消灭 `OneStep`（`+0.752`）与 `PPO` 席 0（`+0.364`）的换席估值跃变；② 修复 `V` 后，`c_train = 0.45`（`F1`）是否会同步消除 `P` 的 `−13.28 pp` 策略漂移与 `+6.96 pp` 弃牌飙升，还是必须将训练期搜索系数解耦为 `c_train = 0.10`（`F2`）并保留推理期 `c_eval = 0.45`。

全程**零 BGA 访问、零 `v12` 对局、训练零 `OneStep` 接触、零模型晋级、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-swap/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

1. **专属全新互斥种子域（`[2026464400000, 2026464500000)`，全 7 棵工作树与含 `3b-5-swap` 在内全部既有区间互斥核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`F1` 与 `F2` 完全同源发牌与机会流）：**`[2026464400000, 2026464410240)`**；
   - 锁权后盲测评测域（`256` 副换座 = `512` 局/组）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局）：`[2026464480000, 2026464480256)`；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局）：`[2026464485000, 2026464485256)`；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局）：`[2026464490000, 2026464490256)`。

2. **两项核心修复实现（零隐情泄漏、可精确复算与 Gram 审计）**：
   - **修复 1 · 单边局对手席标量价值监督 (`MSE_both`)**：
     - 沿用 `3b-4` 的双通道纯强搜索神经池（`512` 局/批，零 `OneStep`、零 `v12`：Lane 0 `192 SP + 64 PPO u224 G32(0.10)`；Lane 1 `192 SP + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`，前 20 批奇批 `u81` 偶批 `u0224`）。
     - 在单边对局（`128` 局/批）中，同步导出对手席的每步**自身合法信息集观测**（严禁混入己方隐情），以该对手席真实终局回报 `z_opp = −z_learner`（平局为 `0`）加入标量价值监督，合并自博弈双席与单边双席全部真实玩家决策行做一次均方误差均值 `MSE_both(V, z)`；新增对手行严格设置 `policy_mask = 0` 与 `aux_mask = 0`（**只参与标量价值与下文单侧零和约束，绝不参与 `distill / anchor / outcome / margin / cliff_t6`**，原策略、锚定与辅助项分母保持不变）。
   - **修复 2 · 单侧 Bellman 零和一致性约束 (`L_zs`)**：
     - 收集同局真实轨迹中满足以下全部条件的相邻换席对 `(s_root [玩家 p] → s_next [玩家 1-p])`：① `s_root` 为学习席实走决策；② 立即切换行动方至 `s_next`；③ **同一时代、非终局、中间不经过机会节点**；④ 均使用各自行动方的合法观测（同席连动、跨时代、机会节点、填充与缺失对子均排除；若某小批无合格对子则该项取 `0`）。
     - **采用数学严格的单侧 Bellman ReLU 形式（绝不惩罚真实漏招 `V_root + V_next > 0`）**：
       - 在每轮（epoch）开始前用当前权重在 `torch.no_grad()` 下对全批行做一次确定性前向得到冻结参照 `v_root_sg = stopgrad(V_epoch_start[root])`（保持小批完全独立、兼容既有均衡切分 `np.array_split(perm, K)` 与在轨 Gram 分解），小批更新中仅对 `V_cur(s_next)` 反传：
       $$\mathcal{L}_{\text{zs}} = w_{\text{zs}} \cdot \operatorname{mean}_{\text{qualifying pairs in minibatch}}\Big[\max\big(0,\; -(V_{\text{cur}}(s_{\text{next}}) + v_{\text{root\_sg}}) - 0.05\big)^2\Big]$$
       - （注：分母为当前小批内全部合格换席对数量，使健康盘面梯度平滑归零、违约盘面获得精确单侧恢复梯度。）

3. **受控双臂 20 批训练合同（均从只读 `3b-2/runs/g03/u0081/state.pt` 起步，`step = 6,618`）**：
   - 两臂共用：`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`（覆盖含新增对手行在内的全批行或严格按小批上限 `≤ 4,096` 均衡切分，详见开锁前核对）、排列种子 `20262298 + u`、标准 fused `Adam(betas=(0.9,0.999), eps=1e-5, weight_decay=0)`、`grad_clip = 0.5`、`R2` 批首清零 `exp_avg`、学习率 `lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`、完整硬熔断（非有限 / OOM / 重试 / `active_bytes` 漂移 `≠ 0` / `behavior > 5e-4` / 连续 3 批非强制更新后 `entropy < 0.20` 或 `> 1.50` 或 `anchor_kl > 0.08` 或 `logit_span < 4.0`）：
     - **臂 `F1`（固定 `c_train = 0.45`，单变量检验价值修复对 `3b-4` 的效果）**：
       - 采集：`G64(64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)`；
       - 损失：`L = 0.70 distill + 0.035 anchor + 0.25 MSE_both(V, z) + 0.06 outcome + 0.05 margin + 0.12 cliff_t6(E0) + 0.10 L_zs(δ=0.05)`。
     - **臂 `F2`（解耦 `c_train = 0.10`，检验同步保住跨度与奇迹先验）**：
       - 采集：`G64(64, 8, 9, kOn, c_scale = 0.10, τ_root = 1.0)`；
       - 损失：`L = 2.00 distill + 0.100 anchor + 0.15 MSE_both(V, z) + 0.05 outcome + 0.05 margin + 0.10 cliff_t6(E0) + 0.06 L_zs(δ=0.05)`。
   - **三哨兵与核验**：每臂在 **`u1, u10, u20`** 做全量行为校验、独立重采、CPU `pyspiel` 零差重放与两轮完整 `11×11` 在轨 Gram 分解（新增 `zs` 项，核验 `D = 20A + R < 1e-12` 及 `zs_proj / value_proj / distill_proj`）；每臂核验 `u19 → u20` 独立冷恢复逐字节一致与 `0` 显存漂移，并对两个终点 `F1 u20`、`F2 u20` 均验证 `c_scale = 0.45` 下 `2,303` 对双座隐情零差与 `72/72` 正对照。

4. **只读固定盘面轨迹追踪 + 10 组 `5,120` 局盲测 + 步骤 3 放行门槛**：
   - **4A · 只读固定盘面演化（`u81, F1/F2 的 u1, u10, u20`）**：复用 `3b-4` 封存 `tb2 OneStep` `3,625` 共存根与 `3,309` 实走换席步及 `g32a/g64a` 面板，逐点对比 `V0`、`V1`、`换席 − 同席`（对照 `3b-4 u20` 的 `+0.540`）、实走 `V0/V1` 相对真值 `z` 偏差（防双边同向高估回退）、`logit_span`、`entropy` 与裸首 `ConstructWonder% / DiscardBuilding%`。
   - **4B · 10 组配对盲测（全量同批序复跑与 CPU 零差重放，`PCG64 20261216`，`10,000` 次发牌聚类 Bootstrap，推理搜索统一 `G32(c_eval = 0.45, kOn)`）**：
     - `OneStep`（`5` 组）：`g32h-u81-one`、`g32h-f1-one`、`g32h-f2-one`、`greedy-f1-one`、`greedy-f2-one`（含全量原生复搜、一手漏防、动作族与 `tb0..tb3` 深 1 跃变）；
     - `PPO u224 G32(0.10)`（`3` 组）：`g32h-u81-ppo`、`g32h-f1-ppo`、`g32h-f2-ppo`（分席 0/1 得分、科学败局率、`block3/4/5`、时代 I 绿牌与分席 `tb0..tb3` 换席跃变）；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组）：`g32h-f1-u81`、`g32h-f2-u81`。
   - **4C · 事前锁定的步骤 3（70 分钟正式 `Phase 3b-5`）放行门槛**：
     1. 工程与梯度全程零硬熔断、`u20` `max(value_proj) < 0.70`、`u20` `median(zs_proj) ≤ 0.15`；
     2. 固定 `tb2 OneStep` 盘面 `u20` 处 `换席 − 同席 ≤ +0.15`（且实走换席后继 `V1` 偏差较 `3b-4 u91` `+0.867` 显著下降，非两端同时偏高）；
     3. 盲测 `OneStep G32(0.45)` 相对 `u81` 得分差 95% 上界 `≥ −2.0 pp` 且点估计 `≥ 78.0%`、零一手漏防回归；
     4. 盲测 `PPO G32(0.45)` 席 0 科学败局率相对 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 换席跃变 `≤ +0.05`；
     5. 盲测对 `u81 G32(0.45)` 互打总分点估计 `≥ 50.0%`。
     - 若双臂同过，优先选三考场综合表现更优且 `OneStep` 贪婪/搜索与 `PPO` 席 0 均无退步者进入步骤 3；若均未过线，则停在评审点复核后再定，不启动 70 分钟 `Phase 3b-5`。

5. **交付、封存与评审停机**：
   - 封存 `phase3-search/3b-5-pilot/README.md`（含 `F1 vs F2` 训练曲线与 `11×11` Gram、固定盘面 `V0/V1` 校准演化、10 组盲测与放行门槛逐项判定及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`，通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 后停在步骤 2 评审点发 `question` 汇报。

> **Phase 3b-5-pilot 验收结项与复核结论（2026-12-26）**：`phase3-search/3b-5-pilot/`（`evidence.sha256` `793` 项 `474ba781...`、`benchmark.json` `d9c40407...`，`sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify` 全通过；`40` 批 `20,480` 局 `1,214,469` 个合格换席对、六哨兵 `3,072` 局与盲测 `5,120` 局同批序及 CPU 重放零差、`136,127` 步原生 `OneStep` 复搜与 `94,884` 漏防证明点全过、`180` 步 `11×11` Gram `D=20A+R` 最大差 `7.55e-15`、`14,804` 有效区间最大差 `7.105e-15`、两端 `2,303` 对隐情零差与 `72/72` 正对照全过、冷恢复逐字节一致、显存漂移 `0` 字节、最高 `15.83` 核、零提交）已正式结项。**两臂均未过放行门槛（`F1 2/5`、`F2 1/5`），继续保留 `3b-2 u81` 为主候选，维持暂停步骤 3 长训**。本轮取得三项关键证伪与机制锁定：① **证实 `c_train=0.10` 可保住裸策略、但无法消除开搜伤害**：盲测 `OneStep` 上 `F2` 贪婪裸网达 **`85.94%`**（仅 `21` 局政治负，高于 `u81 G32` 的 `84.57%`）显著胜出 `F1` 贪婪的 `77.73%`（`+8.20 pp`），但开启 `G32(0.45)` 后两臂仍分别下跌 **`−8.98 pp`（`76.95%`，政治负 `21→63`）**与 **`−22.66 pp`（`55.08%`，政治负 `44→161`）**，漏防均归零；`F1` 互打 `u81` 达 `55.08% [+0.78, +9.38]` 而 `F2` 为 `49.90%`；② **证伪「仅靠实走轨迹 `MSE_both + 弱单侧 L_zs` 即可修复 `V1` 不对称」**：`3,625` 固定 `OneStep` 共存根 `换席 − 同席` 在 `u20` 仍升至 `F1 +0.669`（甚至比无修复的 `3b-4 u20 +0.540` 更高 `+0.130`）与 `F2 +0.380`，且 `F2 − F1` 差值几乎全部来自同席/根 `V0` 抬高（`+0.290`），换席 `V1` 差仅 `+0.001`（跨零），实走 `V1` 偏差仍停在 `+0.830 / +0.833`（较 `u91 +0.867` 仅微降 `−0.037 / −0.034`，两端仍同向高估）；主因系分布内实走对子 `73%` 无违约、`L_zs` 仅占隐藏层梯度 `0.08% / 0.0086%`（`F1` 投影中位数 `−0.021`），且训练零 `OneStep` 使 `obs(ME=OneStep)` 未获梯度；③ **揭示 `PPO` 席 0 同源结构盲区**：即便训练含 `64` 局/批 `PPO` 且纳入 `MSE_both`，`F1` 在将学习席 `s5_bias` 由 `+1.370` 压至 `+0.135` 的同时，盲测 `PPO` 席 0 科学负仍由 `57` 飙升至 `91`（`+13.28 pp`，`tb2` 跃变 `+0.119`；`F2` 为 `73` 局、`+6.25 pp`、`tb2 +0.028`），指向 `V2-96` 非对称 `me/opp` 槽位在「己方零科学胜（`self_science ≈ 0/384`）+ 对手行关闭 `aux_mask` + `rival` 整体负胜率主导梯度」下，网络只学会压低「对手构成科学/政治威胁时的 `V0`」、却未学会抬高「己方构成同类威胁时的 `V1`」。停在评审点待用户裁决下一轮架构/对称性修复路线。

##### 5.3.15 Phase 3b-5-sym · 公开盘面视角镜像对称估值 `V_sym`、特征块归因与未实走叶只读验证（2026-12-26 已批准启动）

用户已明确批准在开展任何新一轮训练之前，优先在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-sym/`** 执行轻量、零训练、零新发牌的只读机制验证 **`Phase 3b-5-sym`**，一次性核查并量化：① 严格零隐情泄漏的公开盘面 `me ↔ opp` 镜像估值 `V_sym(obs) = 0.5·(V(obs) − V(swap_public(obs)))` 能否在现有冻结权重上直接压平 `OneStep`（含 `0–2` 厅与 `4–5` 厅）及 `PPO` 席 0 的换席估值跃变、且不破坏分布内（`u81 / v12`）价值校准；② `V2-96` 编码器（含 `structured.cc:473-511` 仅记录对手最近 8 步事件的单向历史块 `global_cont[146..155]` 与其他特征块）中究竟是哪些特征块主导了 `V(s₀) + V(s₁) ≪ 0`；③ 已封存 `3b-5-pilot` 轨迹上「实走对子 vs 搜索展开未实走深 1 叶」的零和违约、`rival` 席 `s4/s5` 科学胜偏差以及高厅数进入后的剩余中盘步数。

全程**零新训练、零参数更新、零新实战对局（不消费任何新种子域）、零 BGA 访问、零模型晋级、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-pilot/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

只读载入四份已封存模型权重并校验 SHA-256：**`3b-2 u81`**（`c1550aae...`）、**`3b-4 u91`**（`06a73cd7...`）、**`3b-5-pilot F1 u20`**（`9417ff06...`）、**`3b-5-pilot F2 u20`**（`dfec0048...`）。

1. **模块 1 · 零隐情泄漏公开盘面镜像算子 `swap_public(obs)` 与对合/隐情证明**：
   - 逐项核对冻结 `phase0/admission/native/structured.cc` 中全部状态输入字段（`global_cont[0..155]`、`global_cat[0..7]`、`entity_feats[0..63, 0..47]`、`entity_valid[0..63]`、`material_ids[0..63]`、`decree_ids[0..63, 0..1]`、`edge_type[0..63, 0..63]`；因 `net.base.value(h)` 仅依赖主干状态张量、不读取候选动作表，无需对手合法动作即可前向）。
   - 明确记录所有**公开对称字段**（双方经济/颜色/报价、议会 6 厅方块与差值、科学 7 符号/对数/缺口、军事轨/标记/密涅瓦、分数/蓝牌/进度/议会分、金字塔双边报价 `16..19 ↔ 20..23`、神殿席位价与双边报价、奇迹槽位 `37..40 ↔ 41..44` 与归属、Hub `62 ↔ 63` 与边类型 `10 ↔ 11`、`global_cat[7]`、`g[0..1]` 起始玩家标记等）与**单向/私密字段**（`g[126..145]` 仅己方可见历史、`g[146..155]` 仅记录对手最近 8 步事件、槽位 `50..57` 己方已知阴谋与 `58..61` 对手匿名阴谋、`g[75..77]`/`g[124..125]` 阴谋计数）。
   - 实现并对比三种严格只读取当前视角合法观测、零对手隐情输入的镜像算子：
     - **`S_view_keep`**：在 `View` 张量上精确互换全部公开对称字段，镜像端对单向/私密字段（`g[126..155]` 及阴谋槽位 `50..61`）做零化/匿名化处理，原始端保持原样；
     - **`S_view_symzero`**：在**原始端与镜像端同时**将非对称单向/私密字段（`g[126..155]` 与阴谋槽位 `50..61`）对称置零，使 `swap(swap(v)) == v` 成为精确数学对合，从而 `V_sym(v) + V_sym(swap(v)) == 0` 恒成立；
     - **`S_tape`**：在 `View` 公开镜像基础上，仅利用当前视角合法 `Info` 向量内自带的**双方公开事件带（`x[1236:]`）**，按 `structured.cc:473-511` 同一逻辑重算己方最近 8 步事件填回镜像端 `g[146..155]`（零对手私密信息；`g[126..145]` 与私密阴谋槽位对称置零/匿名化），精确检验补回双方最近 8 步历史的影响。
   - **零泄漏与对合门禁**：在全量 **`2,303` 对双座隐情换位夹具**与 **`72/72` 正对照**上验证三种 `swap_public(obs)` 及对应 `V_sym(obs)` 的隐藏世界差异 **`max_diff == 0.0`**，并核验 `S_view_symzero`（及 `S_tape` 公开核）的精确对合误差 `< 1e-6`。

2. **模块 2 · `V_sym` 在已封存 OOD 与分布内固定盘面上的只读估值基准（PCG64 `20261216`，10,000 次发牌聚类 Bootstrap 95% 区间）**：
   - 在四份冻结权重（`u81, u91, F1 u20, F2 u20`）上并列评估 `V_orig`、`V(swap_public(obs))`（保真度校验：直接比对 `V(swap_public(s₀))` 与真实下步对手观测 `V(s₁)` 的差距！）与三种 `V_sym = 0.5·(V(obs) − V(swap_public(obs)))`：
     1. **`OneStep` OOD 固定盘面**（复用 `3b-4-diag` `one` 轨迹）：`tb2` `3,625` 共存根（`换席 − 同席`）、`3,309` 实走换席步与 `1,001` 实走同席步（`V0` 与 `V1` 有符号偏差、MSE、负转正率），按**对手控 `0–2` / `3` / `4` / `5` 厅**及**时代 I / II / III**全量切片；
     2. **分布内固定盘面对照**（复用 `3b-4-diag` `3b-4 u81` `2,924` 共存根与 `3b-4 v12` `2,361` 共存根及对应实走步）：核验 `V_sym` 是否损伤分布内 `V0/V1` 偏差、MSE 与 `换席 − 同席`；
     3. **`PPO` 席 0 / 席 1 固定盘面**（复用 `3b-5-pilot` 已封存 `play06/07/08` `g32h-u81/f1/f2-ppo` 轨迹，CPU 重放提取 `tb2` 共存根与实走换席步）：分**席 0 vs 席 1**以及**对手科学符号 `0–3` vs `4–5`**报告 `V_orig` 与 `V_sym` 的 `换席 − 同席`、有符号偏差与 MSE。

3. **模块 3 · 特征块单变量 X 光归因（精确定位 `V(s₀)+V(s₁) ≪ 0` 所在特征块）**：
   - 在 `OneStep tb2`（`3,625` 共存根，`u91` 与 `F1` 对照 `u81`）及 `PPO` 席 0 `tb2` 共存根（`F1` 与 `u91` 对照 `u81`）上，将 `View` 拆为互斥特征块：`B1: g[0..11]+global_cat`、`B2: g[12..63]`（经济/资源/建筑颜色/报价汇总）、`B3: g[64..77]`（议会厅/缺口/储备/阴谋数）、`B4: g[78..101]`（科学 7 符号/对数/缺口）、`B5: g[102..113]`（军事轨/标记/密涅瓦）、`B6: g[114..125]`（总分/蓝牌/进度/议会分）、`B7a: g[126..145]`（私密/神祇历史）、`B7b: g[146..155]`（**仅记录对手最近 8 步的单向事件历史**）、`B8: entity_feats[0..63]+edge_type`（盘面实体图与 Hub）。
   - 对每块执行单块镜像替换 / 单块消融（包括单独把 `B7b` 置零或换为己方最近 8 步、单独镜像某块）并测量 `V(s₀) + V(s₁)` 与 `换席 − 同席` 的精确变化量，直接定位病灶权重藏在哪个输入块。

4. **模块 4 · 已封存 `3b-5-pilot` 训练轨迹只读审计（零新对局）**：
   - 在已封存 `3b-5-pilot` 40 批（`f101/f201`）及六哨兵（`u1/u10/u20`）轨迹上只读核查：
     1. **实走换席对 vs 搜索展开未实走深 1 换席叶**的 `V₀ + V₁` 分布与单侧违约率（按自博弈 / `PPO` / `R2` / 历史，以及对手 `≥4` 厅 / `≥4` 科学符号切片）；
     2. **`rival`（`PPO`）席科学胜切片估值校准**：分别统计学习席面对对手 4/5 绿牌时的 `V_learner` 偏差/MSE 与对手席自身持有 4/5 绿牌时的 `V_rival` 偏差/MSE，直接核验「单边科学盲区」假说；
     3. **高厅数中盘剩余步数核算**：统计 384 局自博弈在 `tb2` 首次进入 3/4/5 厅后剩余的 `tb2` 换席对数，精确评估 64 条分叉续弈方案的实际高威胁对子覆盖率上限。

5. **交付、封存与评审停机**：
   - 封存 `phase3-search/3b-5-sym/README.md`（含 `swap_public` 字段映射与零隐情证明、模块 2 三面板 `V_orig vs V_sym` 完整对照表、模块 3 特征块 X 光归因图/表、模块 4 未实走叶与 `PPO` 科学切片审计、对下一步「训练期镜像对称增广 vs 反对称头 vs 修复 `B7b`」的清晰建议以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报。

> **Phase 3b-5-sym 验收结项与复核结论（2026-12-27）**：`phase3-search/3b-5-sym/`（`evidence.sha256` `1,450` 项、`4,395,482,448` 字节、`7ce1eebc...`；`benchmark.json` `7b341399...`；`sha256sum -c`、`seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 全通过：`139,572` 主区间 + `24` 补充区间最大复算差 `2.788e-14`，`2,303` 对隐情零差、`48/48` 公开正对照与 `24/24` 私密正对照分离、`95,000` 历史项零差、公开核对合误差 `0`、六哨兵 `3,072` 局 `2.53 GB` `search_tape` 与 `5,858,179` 深 1 新叶逐字节零差、40 批 `1,214,469` 实走对与 `7,544,319` 访问边后继复算通过、显存 `2,462,846,464` 字节零漂移、CPU/GPU 峰值 `10.01 / 7.21` 核、零训练零新发牌零提交）已正式结项。**继续保留 `3b-2 u81` 为主候选，暂不将 `V_sym` 直接接入推理搜索，暂缓单修 `B7b` 或单靠政治分叉**。本轮得出五项决定性诊断事实：① **偶分量恒等分解锁死换席幻象机制**：双端净化镜像将 `u91` `OneStep` 同根差由 `+0.859` 压至 **`+0.078`**（`0–2` 厅亦从 `+0.730` 压至 `+0.069`）、将 `F1` `PPO` 席 0 高科学（4–5 符号）同根差由 `+0.660` 压至 **`+0.108`**；`u91 − u81` 的 `+0.796` 增量中 **`+0.793` 来自公开盘面偶分量 `(U+W)/2`**（`PPO` 高科学 `F1` 增量 `+0.600` 中偶分量占 `+0.708`）；② **为何不能直接在推理端硬替 `V_sym`**：强制清零偶分量同步抹去了分布内先手行动权优势（`u91 vs u81 / v12` 同根差由健康 `−0.126 / −0.088` 反转为 `+0.165 / +0.161`，旧 `v12` 根 `V0 MSE` 显著升 `+0.065 [+0.033, +0.096]`），且**无法修正奇分量方向错误**——在 `OneStep` 上 `u91` 后继 MSE 降 `0.701` 但根 MSE 升 `0.128`，在 `PPO` 5 符号 `4,907` 对上学习网同时高估本方 `+0.650`、低估对手 `−1.034`（而原 `PPO` 自身仅 `−0.174`），镜像后两端偏差仍高达 `+0.786 / +0.877`；③ **8 块 X 光排除 `B7b`、锁定 `B2/B4/B8`**：单换 `B7b`（近 8 步单向历史）仅变 `+0.005 / +0.002`，真正主导偶分量偏移的是 **`B4` 科学（单换 `−0.689 / −0.610`、置零 `−0.729 / −0.719`）、`B2` 经济与颜色（`−0.729 / −0.354`）与 `B8` 完整实体图/奇迹池化（`−1.188 / −0.543`）**；④ **证伪「未选叶是主要遗漏」**：六哨兵 `176,814` 共存根上未选新叶违约率 `16.32%` 低于已选 `28.65%`（`≥4` 厅 `9.12% < 20.09%`），唯独对手 `≥4` 符号（`1,473/1,491` 来自 `PPO`）双双高达 **`61.73% / 57.34%`**（同时精确捕获 76 条第 9 号法令触发军事标记导致模拟世界换席而原局同席的规则边界）；⑤ **证伪「纯神经 64 条高厅后缀即可达 `≥10%`」**：40 批实测覆盖率从 `3.86%` 仅升至 **`6.45%`**（事后全知乐观上限 `8.235%`，`0/40` 批达标）。停在评审点待用户裁决下一轮训练期修复方案（公开镜像偶分量单侧软约束 + 双席与科学切片校准 + 策略/价值解耦）。

##### 5.3.16 Phase 3b-5-fix · 单臂 20 批公开镜像偶分量软约束与双席平衡校准验证（2026-12-27 已批准启动）

用户已批准先开展单臂 20 批快速受控验证 **`Phase 3b-5-fix`**（独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix/`**），固定以 **`c_train = 0.45 + D5`（原 `3b-5-pilot F1` 基线）**作最强压力对照臂 **`M1`**——原因系 `F1` 具有足够强的价值更新梯度（`value_proj ≈ 0.20`，对比 `F2` 仅 `0.022`，彻底避免“价值动得太慢造成假过线”）且已在 20 批内展示对 `u81` `+5.08 pp` 真实互打增益；若 `M1` 在高强度价值更新下能够把 `OneStep`（含 `0–2` 厅）与 `PPO` 席 0 高科学的偶分量跃变和 `V1 / V_rival` 奇分量低估一并修平且不伤旧 `v12` 校准，即可直接判清「价值问题已根治、仅余是否微调 `c_train` 护策略」或直接放行长训。

全程**零 BGA 访问、零 `v12` 对局、训练零 `OneStep` 接触、零模型晋级（继续保留 `3b-2 u81`）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-sym/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入（如遇已声明外部进程仍遵循先例只检不碰）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

1. **专属全新互斥种子域（`[2026464500000, 2026464600000)`，全 7 棵工作树与含 `3b-5-pilot` 在内全部既有区间互斥核验）**：
   - 单臂 `M1` 20 批训练域（`10,240` 局 = `20 × 512`）：**`[2026464500000, 2026464510240)`**；
   - 锁权后 6 组配对盲测域（`256` 副换座 = `512` 局/组，共 `3,072` 局）：
     - `OneStep`（100% OOD，`3` 组 `1,536` 局）：`[2026464580000, 2026464580256)`（`g32h-u81-one`、`g32h-m1-one`、`greedy-m1-one`）；
     - `PPO u224 G32(0.10)`（`2` 组 `1,024` 局）：`[2026464585000, 2026464585256)`（`g32h-u81-ppo`、`g32h-m1-ppo`）；
     - `Direct H2H vs u81 G32(0.45)`（`1` 组 `512` 局）：`[2026464590000, 2026464590256)`（`g32h-m1-u81`）。

2. **不改推理架构与采样，仅在训练损失中落地两项精准修复（与 `3b-5-pilot F1` 严格单变量对齐）**：
   - **不变项（与 `F1` 完全一致）**：只读载入 `3b-2/runs/g03/u0081/state.pt`（`c1550aae...`，`step = 6,618`）；85 张量 `V2-96-Aux` 架构与推理零改动；`G64(64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)` 采集；对手池保留 **`384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`，绝不削减 `PPO`）**；`policy_mask` 仅含学习席非强制行，`distill = 0.70, anchor = 0.035, entropy = 0, logit_l2 = 0, cliff_t6 = 0.12`（`E0`，学习席全行）；`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、fused `Adam`、`grad_clip = 0.5`、`R2` 批首清零 `exp_avg`、`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`、全量逐批行为检查（`≤ 5e-4`）及原全部硬熔断。
   - **修复 1 · 分层均衡双席监督 `MSE_bal + outcome_bal + margin_bal`（修正 `PPO` 5 符号 `−1.034` 奇分量低估）**：
     - 将每小批真实玩家行按局来源与席位划分为三组互斥子集：`SP`（384 局自博弈双席）、`SL`（128 局单边对局学习席）、`SR`（128 局单边对局对手席，使用对手席自身合法观测及其自身真实终局标签：`z_opp = −z`、翻转 9 分类 `outcome` 与反号民事 `margin`）。
     - `value`（`0.25`）、`outcome`（`0.06`）与 `margin`（`0.05`，保留民事有效掩码）统一采用 **`0.50 · mean(SP) + 0.25 · mean(SL) + 0.25 · mean(SR)`** 分层加权（任一子集在极小概率下为空时仅对非空子集按原权重归一化，零除安全；合成边界单测覆盖空/非空子集与梯度核验），确保单边对局的对手席（尤其 `PPO` 科学胜）与学习席享有严格 `1:1` 梯度权重，且对手席同样通过 `outcome / margin` 塑造共享主干 `B2 / B4 / B8` 表征。
   - **修复 2 · 公开盘面偶分量单侧软约束 `L_even`（取代原 `L_zs`，直接压平 `B2/B4/B8` 双边同时看衰、零损伤正常先手优势）**：
     - 沿用 `3b-5-sym` 已验证零隐情泄漏且严格对合的 `S_view_symzero` 公开核与镜像算子（开工前须在 `2,303` 对隐情换位、`48/24` 正对照与小样上核验与 `3b-5-sym` 公开核及镜像输出 `max_diff == 0`），对小批内全部真实玩家行 `i ∈ B` 计算仅主干+标量价值头前向 `U_i = V_cur(obs_pub(i))` 与 `W_i = V_cur(obs_mir(i))`（两端同时反传，不跑策略头与辅助头）：
       $$\mathcal{L}_{\text{even}} = w_{\text{even}} \cdot \frac{\sum_{i \in B} \max\big(0,\; -(U_i + W_i) - 0.05\big)^2}{\max\big(\sum_{i \in B} \mathbf{1}[-(U_i + W_i) > 0.05],\; 0.05 \cdot |B|\big)}, \qquad w_{\text{even}} = 0.25$$
     - 该项在健康分布内先手优势区（`U + W ≥ −0.05`）梯度恒为零，仅在双方同时看衰（`U + W < −0.05`）时对偶分量施加对称纠偏，且分母下限 `0.05·|B|` 既防罕见高科学切片被 95% 常规行淹没、又防单点极值梯度爆炸。

3. **三哨兵、冷恢复、6 固定面板追踪与 6 组盲测**：
   - 对 **`u1, u10, u20`** 执行独立重采、CPU `pyspiel` 零差重放与完整两轮 `11×11` 在轨 Gram 分解（含 `even` 项，核验 `D = 20A + R < 1e-12` 与 `even_proj / value_proj / distill_proj`）；验证 `u19 → u20` 独立进程冷恢复逐字节一致与 `0` 显存漂移；验证 `M1 u20` 在 `c = 0.45` 下 `2,303` 对双座隐情零差与 `72/72` 正对照；每批记录 `PPO` 4/5 科学符号 `L` 与 `R` 偏差/MSE 与 `L_even` 违约率。
   - **6 份已封存固定面板轨迹演化（`u81, M1 u1, M1 u10, M1 u20` 对照原 `F1 u20` 与 `u91`）**：完整复用 `3b-5-sym` 全部 6 份固定面板（`OneStep` 含 `0–2/3/4/5` 厅与时代 I/II、`PPO` 席 0/1 含 `0–3 / 4–5` 符号、分布内 `u91 vs u81` 与 `u91 vs v12`），同报 `换席 − 同席`、偶/奇分量、`V0/V1` 有符号偏差与 MSE、以及 `g32a/g64a` 面板。
   - **6 组配对盲测（`3,072` 局，同批序复跑 + CPU 零差重放，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap 95% 区间，搜索统一 `G32 c_eval = 0.45`）**：`OneStep`（`u81 G32`、`M1 G32`、`M1 Greedy` 含全量原生复搜与漏防证明）、`PPO u224 G32(0.10)`（`u81 G32`、`M1 G32` 分席科学败局与换席跃变）、`Direct H2H vs u81 G32(0.45)`（`M1 G32`）。

4. **事前锁定的 5 项验收门槛（防假过线，逐项判定）**：
   1. 工程与梯度全程零硬熔断、`u20` `max(value_proj) < 0.70`、`u20` `median(even_proj) ≤ 0.20`；
   2. 固定面板防作弊三联线：`OneStep` `u20` `换席 − 同席 ≤ +0.15`（且 `0–2` 厅 `≤ +0.15`），实走 `V1` 偏差与 `V1 MSE` 相对原 `F1`（`+0.830 / 1.636`）显著下降；`PPO` 席 0 高科学（4–5 符号）`换席 − 同席 ≤ +0.15`（相对原 `F1 +0.660`），且训练 `PPO 5` 符号对手席 `R` 偏差较原 `F1`（`−1.048`）显著收窄；分布内 `v12` 根 `V0 MSE` 相对 `u91`（`0.739`）增量 `≤ +0.02` 且 `换席 − 同席 < +0.05`；
   3. 盲测 `OneStep G32(0.45)` 得分 `≥ 78.0%`、相对 `u81` 差值 95% 上界 `≥ −2.0 pp`、零漏防回归（单列 `G32 − Greedy` 以解耦搜索修复与 `c_train = 0.45` 裸策略漂移）；
   4. 盲测 `PPO G32(0.45)` 席 0 科学败局率相对 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 换席跃变 `≤ +0.05`；
   5. 盲测对 `u81 G32(0.45)` 互打总分点估计 `≥ 50.0%`。

5. **交付、封存与评审停机**：
   - 封存 `phase3-search/3b-5-fix/README.md`（含与原 `3b-5-pilot F1` 的逐项前后对照、五项门槛判定、6 面板偶/奇分量与 `PPO 5` 符号双席校准、6 组盲测与 `G32 − Greedy` 拆解及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum -c`、`seal.py verify` 与只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报。

> **Phase 3b-5-fix 验收结项与复核结论（2026-12-27）**：`phase3-search/3b-5-fix/`（`evidence.sha256` `827` 项、`2,525,792,539` 字节、`418eace1...`；`benchmark.json` `ef62e847...`；`sha256sum -c`、`seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 全通过：`7,017 + 62,841` 区间最大复算差 `3.55e-15`、全部点值与科学母局最大差 `8.53e-14`、`90` 步 `D=20A+R` 最大差 `4.33e-15`、`1,536` 局三哨兵重采与 `3,072` 局六组盲测同批序及 CPU 重放零差、`334` 张量三次冷恢复逐字节一致、`G32/G64` 各 `2,303` 对隐情零差与 `72/72` 正对照通过、行为差 `2.365e-4`、显存零漂移、31 窗峰值 `15.533` 核、零 BGA 零新 `v12` 零提交）已正式结项。**`M1` 通过事前门槛 `2/5`，不予放行；继续保留 `3b-2 u81` 为主候选，暂缓长训**。核心实证发现如下：① **实战盲测两项关键通过，验证「压平同根差即可消除搜索自伤」**：`OneStep G32(0.45)` 得 `82.81% [79.30%, 86.13%]`（对 `u81 86.13%` 差 `−3.32 pp [−7.42, +0.59]`、`0` 漏防；政治败局由 `F1 161` 降至 `35`），且 **`G32 − Greedy = −0.59 pp [−4.88, +3.91]`**（原 `F1` 为 `−22.66 pp`，搜索退化彻底归零；中盘裸奇迹首选由 `F1 2.01%` 恢复至 `13.43%`，弃牌由 `12.25%` 降至 `6.79%`）；`PPO G32(0.45)` 得 `68.75% [64.45%, 73.05%]`（超 `u81 64.65%` `+4.10 pp`，军事败局 `55 → 30`），席 0 科学败局 `61/256` 对 `u81 57/256`（`+1.56 pp ≤ +2 pp`），席 0 `tb2` 深 1 换席跃变由 `F1 +0.1191` 修正为 **`−0.0274 [−0.0480, −0.0071]`**；② **防作弊门槛精确拦截 `L_even` 的两条作弊捷径与 `SR` 样本稀释**：固定面板仅过 `7/10`——`OneStep` `3,625` 根同根差虽从 `F1 +0.6692` 压至 `+0.0265`（`0–2` 厅 `−0.0208`），但 **`96.16%`（`+0.6180`）源于 `V0` / 同席被 `L_even` 反向顶回 `u81` 的虚高位置**（`V0` 偏差 `+0.1496 → +0.7661`，`V0 MSE 0.8505 → 1.4492`；`PPO L5` 偏差由 `+0.5270` 恶化至 **`+0.9300`**），实走 `V1` 仅微降 `0.0224`；训练 `PPO` 五符号对手席 `R5` 预测仍停在 **`−0.8652`（偏差 `−1.0476`，较 `F1 −1.0475` 差 `−0.000036`）**，因 `R5` 仅占 `SR` 行数的 `2.4%`（`3,263 / 136,006`），被 `97.6%` 常规负局 `SR` 淹没；同时因 `L_even` 仅作用于零化 `B7a/B7b` 的公开核而 `MSE` 仅作用于全观测，网络利用该差异走捷径抬高公开核输出，导致全分布 `priv0 = V0 − U0` 由 `u81 −0.110 / v12 −0.069` 扩大至 **`−0.178 / −0.123`**（同根差私密残差 `+0.200 → +0.329`），旧 `v12` 根 MSE 相对 `u91` 增 `+0.0342 > +0.02`；③ **工程梯度与互打未过**：`u20` 第 2 轮第 3 块（`4,040` 行、`25` 违约、总范数 `0.3849`）全参数 `value_proj = 0.7412 > 0.70`（同期 `even_proj = −0.1780` 与价值项对冲，全批中位 `0.2417`）；`M1 vs u81 G32(0.45)` 互打 **`47.46% [43.36%, 51.56%] < 50%`**（民事败局 `38.28%`）。停在评审点待用户裁决下一步（先只读分查归因，或直接测试修复版防捷径对称损失：`obs_pub` 同步 `MSE` 锚定 + `stopgrad(max(U,W))` 单向抬低端 + `SR` 胜负/终局均衡监督）。

##### 5.3.17 Phase 3b-5-fix2 · 双臂 20 批 BCE 价值头与防捷径单向对称约束受控对照（B0 vs B1，2026-12-27 已批准启动）

在只读全链路机制解剖（2D `op_halls × op_signs` 证伪、13 检查点主干 `Δh` vs 价值头 `Δw_v` 归因、`384` 维梯度反向对冲与冻结 `h` 反事实）确认全部病灶源自「自博弈零绿牌 → 双重错判 → `tanh+MSE` 饱和 + `14:1` 反向梯度锁死 `W0` → 额外回合奇迹蒸馏投毒 & `M1` 双端 `L_even` 两条作弊捷径」之后，用户已明确批准在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix2/`** 启动双臂 20 批受控验证 **`Phase 3b-5-fix2`**（**`B0` 纯 `BCE`** vs **`B1` `BCE + 防捷径单向 L_even-min-KL + obs_pub BCE 锚定`**），严格单变量隔离：① 将标量价值损失从 `tanh + MSE` 替换为非饱和 `BCEWithLogits(2a, (z+1)/2)` 能否独立打通 `R5 / V1` 梯度锁死；② 叠加「单向 `stopgrad(max(U,W))` 非饱和 `L_even-min-KL` + `obs_pub BCE` 锚定」能否在不顶高 `V0`、不膨胀 `priv0`、不伤 `v12` 与 `u81` 互打的前提下，把 `OneStep`（含未见过的 `0–2` 厅绿牌与次级政治厅）与 `PPO` `4/5` 符号同根差与真值校准同时修平。（注：因只读实测证实 `outcome` 分布内并不过度自信 `M1 T_o*=0.908` 且其在 `m1-one 4s` 自身存在 `+0.919` 偶分量断崖，本轮暂不引入 `V ← sg(V_out)`，留作后续备选。）

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为主候选）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-fix/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入（严禁触碰外部宿主进程；如遇已声明空闲驻留进程或结果落盘后 2 秒内本容器子进程退场残留，严格沿用 `3b-5-fix` 已批准的只读凭据与退场复核先例并留证）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

1. **专属全新互斥种子域（`[2026464600000, 2026464700000)`，全 7 棵工作树与含 `3b-5-fix` 在内全部既有区间互斥核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`B0` 与 `B1` 完全同源发牌与机会流）：**`[2026464600000, 2026464610240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 `G32(c_eval = 0.45, kOn)`，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局）：`[2026464680000, 2026464680256)`（`g32h-u81-one`、`g32h-b0-one`、`greedy-b0-one`、`g32h-b1-one`、`greedy-b1-one`，均含全量原生复搜与一手漏防证明）；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局）：`[2026464685000, 2026464685256)`（`g32h-u81-ppo`、`g32h-b0-ppo`、`g32h-b1-ppo`）；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局）：`[2026464690000, 2026464690256)`（`g32h-b0-u81`、`g32h-b1-u81`）。

2. **不改推理架构与采样，仅改动价值损失并设严格单变量双臂（`B0` vs `B1`）**：
   - **双臂共享不变项（与 `3b-5-fix M1` / `3b-5-pilot F1` 对齐）**：
     - 只读载入 `3b-2/runs/g03/u0081/state.pt`（文件 `c1550aae...`、参数 `4076dc57...`、`step = 6,618`，85 模型 + 249 Adam 张量）；85 张量 `V2-96-Aux` 架构与推理零改动（推理仍输出 `tanh(a)`）。
     - 采集：`G64(64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)`；对手池恒为 **`384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`）**。
     - 策略与辅助项：`distill = 0.70`、`anchor = 0.035`（仅非强制学习行）、`entropy = 0`、`logit_l2 = 0`、`cliff_t6 = 0.12`（`E0`，全部学习行）；`outcome = 0.06` 与 `margin = 0.05`（非民事置零、仍计层内分母）维持 **`0.50 SP / 0.25 SL / 0.25 SR`** 分层加权（仅空层剔除重归一，零除安全）。
     - 优化器与熔断：`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、fused `Adam(betas=(0.9,0.999), eps=1e-5, weight_decay=0)`、`grad_clip = 0.5`、`R2` 批首清零 `exp_avg`、`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`、全量逐批行为检查（`≤ 5e-4`）及原全部硬熔断。
   - **核心公共替换 · 非饱和 `BCEWithLogits(2a, (z+1)/2)` 标量价值损失**：
     - 取标量价值头激活前 FP32 对数几率 $a = \text{base.value}(h)$（推理仍 `V = tanh(a)`），目标 $y = \frac{z+1}{2} \in \{0.0, 0.5, 1.0\}$，单行损失：
       $$\ell_{\text{bce}}(a, z) = \operatorname{BCEWithLogits}\!\left(2a,\; \frac{z+1}{2}\right)$$
       其对 $a$ 的精确解析导数为 $\frac{\partial \ell_{\text{bce}}}{\partial a} = \tanh(a) - z$，彻底消除 $(1 - V^2)$ 饱和衰减且平局 $y=0.5$ 唯一极小值在 $a^*=0$。按 `M1` 全部 `300` 小批实测等权 L2 梯度比 `0.5951 [0.5647, 0.6338]`，将总标量价值权重设为 **`w_value = 0.40`**（对齐 `M1 MSE 0.25` 的 `0.95×` 全局范数，平滑承接 `u81` Adam 二阶矩）；日志并列记录 `value_bce` 与 `value_mse`。
   - **臂 `B0`（纯 `BCE` 分层双席对照组，零镜像、零 `L_even`）**：
     $$\mathcal{L}_{\text{value}}^{(B0)} = 0.40 \cdot \operatorname{strat}_{0.50/0.25/0.25}\!\big(\ell_{\text{bce}}(a_{\text{orig}}, z)\big), \qquad w_{\text{even}} = 0$$
   - **臂 `B1`（`BCE` + 防捷径单向 `L_even-min-KL` + `obs_pub BCE` 锚定）**：
     - 沿用 `3b-5-fix` 零隐情严格对合的 `S_view_symzero` 公开核 `obs_pub` 与镜像端 `obs_mir`（开工前须再验 `2,303` 对隐情、`48/24` 正对照、对合误差 `0` 与旧样零差），小批仅跑主干+标量头得 FP32 激活前标量 `a_pub, a_mir`（`U = tanh(a_pub), W = tanh(a_mir)`）。
     - **公开核同步 `BCE` 锚定（零额外前向，封死 `B7a/B7b==0` 暗记导致的 `priv0` 膨胀）**：
       $$\mathcal{L}_{\text{value}}^{(B1)} = 0.40 \cdot \Big[0.5 \cdot \operatorname{strat}\!\big(\ell_{\text{bce}}(a_{\text{orig}}, z)\big) + 0.5 \cdot \operatorname{strat}\!\big(\ell_{\text{bce}}(a_{\text{pub}}, z)\big)\Big]$$
     - **防 `V0` 顶高的单向非饱和对称约束 `L_even-min-KL`（权重 `w_even = 0.20`，死区 `δ = 0.05`）**：
       - 令 $s_{\text{hi}} = \operatorname{stopgrad}(\max(U, W))$，仅对较悲观端 $a_{\text{lo}}$ 反传（平手 $U = W$ 时精确 `0.5*(a_pub + a_mir)` 对称分摊）：
         $$a_{\text{lo}} = \begin{cases} a_{\text{pub}}, & U < W \\ a_{\text{mir}}, & W < U \\ \frac{a_{\text{pub}}+a_{\text{mir}}}{2}, & U = W \end{cases}, \qquad t = \operatorname{clip}(-s_{\text{hi}} - 0.05,\; -1 + 10^{-6},\; 1 - 10^{-6}), \qquad y_t = \frac{1+t}{2}$$
         $$\text{kl}_i = \max\!\Big(0,\; \operatorname{BCEWithLogits}(2a_{\text{lo},i}, y_{t,i}) - H(y_{t,i})\Big), \qquad H(y) = -\big(y\ln y + (1-y)\ln(1-y)\big)$$
         $$\mathcal{L}_{\text{even}}^{(B1)} = 0.20 \cdot \frac{\sum_{i \in B} \mathbf{1}[-(U_i + W_i) > 0.05] \cdot \text{kl}_i}{\max\!\big(\sum_{i \in B} \mathbf{1}[-(U_i + W_i) > 0.05],\; 0.05 \cdot |B|\big)}$$
       - **开工前强制单测**：在 FP64 与 FP32 GPU 上分别验证 ① `ell_bce` 梯度恒等于 `tanh(a) − z` 且平局最优 `a*=0`；② `L_even-min-KL` 在 `U+W ≥ −0.05` 梯度精确为 `0`、在违约区对 `s_hi` 梯度精确为 `0`、对 `a_lo` 梯度精确为 `tanh(a_lo) − t`、交换对称且平手精确 `0.5/0.5`、`a = ±20` 有限无 NaN/Inf、分母覆盖 `0/1/2/4/40` 违约行与空层组合、FP64 误差 `< 1e-7`。

3. **三哨兵、冷恢复、升级版共享固定面板（含 `turn ≥ 40` 分档 `4/5` 符号）与 10 组盲测**：
   - **三哨兵与工程取证**：双臂均在 **`u1, u10, u20`** 做独立重采、CPU `pyspiel` 零差重放与两轮完整在轨 Gram 分解（`B1` 单列 `value_orig`、`value_pub`、`value_total = orig + pub` 与 `even`，均核验 `D = 20A + R < 1e-12`）；双臂均核验 `u19 → u20` 独立进程冷恢复 `334` 张量与完整状态逐字节一致、显存漂移 `0` 字节，并在终点 `u20` 核验 `G32/G64 (c=0.45)` 各 `2,303` 对双座隐情零差与 `72/72` 正对照；逐批记录 `PPO` `L4/R4/L5/R5` 更新前后偏差、MSE、违约率，以及**全部 `PPO` 持 `5` 符号且下一手实际科学获胜行在当批更新前后的负估值占比**（对照 `M1` `165/171`）。
   - **固定面板全量评估（`u81, F1, M1, B0 u1/u10/u20, B1 u1/u10/u20`，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）**：
     1. **完整复用 `3b-5-sym` 全部 6 份 `tb2 (40–59)` 固定面板**：同报 `gap`、偶/奇分量、同根私密残差、**根私密偏移 `priv0 = mean(V0 − U0)` 与 `mean(|V0 − U0|)`**、`V0/V1` 偏差与 MSE、`Δ(stay) / |Δ(gap)|`（相对 `F1`），并在 `u91-one` 上增列 **2D `(op_halls ∈ {0–2, 3, 4–5} × op_signs ∈ {0–1, 2–3, 4, 5})` 交叉表**与裸策略同席奇迹/换席奇迹/弃牌拆分。
     2. **升级版 `turn ≥ 40` (`ge40`) 共享 `4` 符号与 `5` 符号独立固定面板（零新对局）**：由已封存 `3b-5-pilot` `f1-ppo`（`play07`）与 `u81-ppo`（`play06`）轨迹经 CPU 重放抽取 **`turn ≥ 40` 全部非强制学习席共存根与实走换席步**，在严格相同行交集上**分开报告 `op_signs == 4` 与 `op_signs == 5`**（`f1-ppo s0` 约 `191` 副/`1,336` 根与 `145` 副/`1,078` 根，`u81-ppo s0` 约 `161` 副/`1,176` 根与 `112` 副/`879` 根，每档均须满足 `≥ 30` 副独立母局并核实实走换席母局数），同时报告 `gap`、`V0` 偏差/MSE、实走换席 `V1`（与对手自身视角 `V_opp`）偏差/MSE（另按后继对手自身 `4/5` 符号及当步科学胜切片分列）。同时在盲测 `PPO` 局上补报同口径在轨 `4/5` 符号诊断。
     3. 复用 `g32a / g64a` 旧教师诊断面板。
   - **10 组配对盲测（`5,120` 局，同批序复跑 + CPU 零差重放，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）**：`OneStep` 5 组（含 `G32 − Greedy` 与全量原生复搜/漏防证明）、`PPO` 3 组（分席科学败局与席 0 `tb2` 深 1 换席跃变）、`Direct H2H vs u81` 2 组（含军事/政治/科学/民事四类终局拆解，直验是否修复 `M1` 的 `−52` 军事净胜回撤）。

4. **事前锁定的 5 项防作弊验收门槛（对 `B0`、`B1` 分别独立判定，绝不事后放宽）**：
   1. **工程与梯度**：全程零硬熔断；`u20` 全参数 `max(value_proj) < 0.70`（`B1` 以 `value_total = value_orig + value_pub` 计）；对 `B1`，`u20` `median(even_proj) ≤ 0.20`；全部重采/CPU 重放/冷恢复/隐情/行为（`≤ 5e-4`）/显存（`0` 漂移）核验通过。
   2. **固定面板与 `4/5` 符号防作弊四联锁（全部子条件同时满足）**：
      - **锁 2a（`OneStep tb2` `3,625` 共存根与 `3,309` 实走换席步）**：`gap ≤ +0.15`（且 `0–2` 厅 `≤ +0.15`）；实走 `V1` 有符号偏差与 `V1 MSE` 相对 **`F1`（`+0.8302 / 1.6361`）与 `M1`（`+0.8079 / 1.6010`）均显著下降**（同牌聚类 95% 上界 `< 0` 且 `|V1_bias|` 严格下降）；**反顶高防作弊**：`V0 MSE` 相对 **`u81`（`1.4505`）与 `M1`（`1.4492`）均显著下降**（95% 上界 `< 0`），且相对 `F1` 缩窄 `gap` 时 **`Δ(stay) / |Δ(gap)| ≤ 0.50`**（至少 `50%` 来自真修 `swap / V1`，杜绝 `M1` `96.2%` 顶高 `V0` 捷径）。
      - **锁 2b（`PPO ge40` 固定 `f1-ppo s0` 面板 `4` 符号与 `5` 符号分别独立锁线，每档 `≥ 30` 独立母局）**：
        - **`4` 符号档**：`gap ≤ +0.15`；`V0 MSE` 严格低于 `u81` 与 `M1`（95% 上界 `< 0`）；实走换席 `V1`（对手视角 `V_opp`）`|bias|` 严格收窄且 `V1 MSE` 严格低于 `F1` 与 `M1`（95% 上界 `< 0`）。
        - **`5` 符号档**：`gap ≤ +0.20`；`V0 MSE` 严格低于 `u81` 与 `M1`（95% 上界 `< 0`）；实走换席 `V1`（对手视角 `V_opp`）`|bias|` 严格收窄且 `V1 MSE` 严格低于 `F1` 与 `M1`（95% 上界 `< 0`）。
      - **锁 2c（训练 `PPO R5` 校准）**：20 批训练 `PPO R5` 有符号偏差相对 `F1`（`−1.0475`）与 `M1`（`−1.0476`）均显著抬升（独立双样本聚类 95% 下界 `> 0` 且 `|R5_bias|` 严格下降），同时 `L5 |bias|` 严格低于 `M1`（`0.9300`）。
      - **锁 2d（分布内 `v12` 与 `priv0` 防暗记保护）**：旧 `v12` 根 `V0 MSE` 相对 `u91`（`0.7387`）增量 `≤ +0.02`、`gap < +0.05`；**根私密偏移保护**：`u91-v12` 全根 `|mean(V0 − U0)| ≤ 0.095`（对照 `u81 0.0680 / M1 0.1250`）且 `u91-neural` 全根 `|mean(V0 − U0)| ≤ 0.135`（对照 `u81 0.1078 / M1 0.1784`）。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy`）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类败局净胜拆解）。
   - **裁决与选臂规则**：若 `0/2` 通过 → 继续保留 `3b-2 u81`，暂停长训，依据 `B0` vs `B1` 诊断决定是否加测 `B2`（单向死区 `V ← sg(V_out)` 或 `SR` 速胜分层）；若 `1/2` 通过 → 推荐通过臂供用户复核后裁决 70 分钟 `Phase 3b-5`；若 `2/2` 同过 → 优先取在（`OneStep` 得分、`PPO` 得分、`u81` 互打得分、`PPO ge40 5` 符号校准）四项上严格占优者，若无严格占优则按三盲测考场等权均值排序并同时呈报两臂供用户最终裁决。

5. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前，须先向「训练监督」发一封简明 `question` 核对 `BCE / L_even-min-KL` 单测结果、小批分母与 `B1` Gram 拆分项、`ge40` 面板精确母局数与抽取边界、以及全 7 树种子互斥清单。
   - 完成后封存 `phase3-search/3b-5-fix2/README.md`（含 `F1 / M1 / B0 / B1` 全景对照、`B1 − B0` 单变量因果隔离表、五项门槛逐项判定、`OneStep` 2D 网格与裸奇迹拆解、`ge40` `4/5` 符号与 `priv0` 校准、10 组盲测与四类终局拆解，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c evidence.sha256`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify`，停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 70 分钟 `Phase 3b-5` 或替换 `u81`。

> **Phase 3b-5-fix2 验收结项与复核结论（2026-12-27）**：`phase3-search/3b-5-fix2/`（`evidence.sha256` `1,283` 项、`4,311,864,985` 字节、`8a4d2b9c...`；`benchmark.json` `1f97d75b...`；`sha256sum --quiet -c`、`seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 全通过：`14,897 + 194,141` 区间最大差 `8.53e-14`、`180` 步在轨 Gram `D=20A+R` 最大差 `5.107e-15`、六哨兵 `3,072` 局重采与 10 组 `5,120` 局盲测同批序及 CPU 重放零差、`137,152` 步 `OneStep` 原生复搜与 `94,609` 漏防穷举零差、两臂 `u19→u20` `334` 张量冷恢复逐字节一致、四组 `G32/G64` 各 `2,303` 对隐情零差与 `72/72` 正对照全过、最大行为差 `2.327e-4 / 1.717e-4`、显存 `2,676,768,768` 字节零漂移、55 窗最高 `15.5514` 核、主仓 `HEAD = 8cb5e749...` 未变、零 BGA 零新 `v12` 零提交；五项审计/监控/隔离差错均保留原件与 diff 且未放宽任何门槛）已正式结项。**`B0` 与 `B1` 各通过事前门槛 `1/5`（`B0` 仅过工程梯度，`B1` 仅过对 `u81` 互打），均不放行；继续保留 `3b-2 u81` 为主候选，维持暂停 70 分钟长训**。核心双臂实证发现与机制定位：① **确认 `BCE` 真正打破 `tanh+MSE` 梯度死锁、首次打通 `4→5` 正向跃变与 `V1` 真实改善**：纯 `BCE`（`B0`）将 `OneStep V1` 由 `F1 +0.8302 (1.6361) / M1 +0.8079 (1.6010)` 降至 **`+0.6834 (1.4118)`**、`PPO f1-ppo ge40 4/5` 符号 `V1 MSE` 降至 `1.3792 / 1.5871`（`B1` 进一步降至 **`1.3288 / 1.4482`**，较 `F1/M1` 暴降 `−0.486 / −0.452`），并在 `forensic_bank` 上首次令 `rival5` 激活前 `a` 较 `u81` 上升 `+0.783 (B0) / +1.033 (B1)`（`F1` 仅 `+0.250`）、`4→5` 跃变 `Δa` 由负转正（`u81 −0.053 / F1 −0.010 / M1 −0.004` → **`B0 +0.042 / B1 +0.063`**）；② **确认 `obs_pub BCE` 锚定成功封死 `priv0` 暗记并完全救回对 `u81` 互打与军事净胜**：`B1` 双双通过 `v12 (−0.0918 ≤ 0.095)` 与 `neural (−0.1277 ≤ 0.135)` `priv0` 保护，对 `u81` 互打由 `M1 47.46%`（军事 `+13`）回升至 **`52.25% [48.24%, 56.35%]`**（军事净胜 **`+87`**）；`B1` 在 `PPO ge40 4` 符号通过 **`9/9`**、`5` 符号通过 **`8/9`**（仅 `gap +0.2626 > 0.20`），`OneStep G32` 达 `77.93%`（`399/512`，距 `78%` 仅差 1 局，`0` 漏防，较 `B0 53.32%` 高 `+24.61 pp`，`G32 − Greedy = −3.52 pp` 跨零），`PPO` 达 `66.21%`（超 `u81 64.84%`，席 0 深 1 跃变 `−0.0048 ≤ +0.05`）；③ **精确定位两项残余根因**：（a）**`R5` 即胜样本极端饥饿**：20 批仅 `183/209` 行 `PPO` 五符号下一手科学胜，逾半数小批（`313/600`）为零，平均仅占 BCE 系数 `0.0334%`，故 `B0` 20 批内 `SR` 爬升速度（`+0.78`）仍慢于 `SL` 下拉速度（`−1.93`），留下 `gap = +0.683` 与 `194/209` 负估；（b）**`B1` 的 `obs_pub BCE` 与 `L_even-min-KL` 在违约负局行上发生 `180°` 正面对冲**：三哨兵 `90/90` 小批 `cos(g_pub_bce, g_even)` 全为 **`−0.93 ~ −0.96`**（`u20` `value_proj` 达 `0.9184`，`5/30` 块越线），同时 `L_even` 通过共享主干将 `OneStep` 同席估值较 `B0` 抬高 `+0.5408`（相对 `F1` 占缩窄 `74.04% > 50%`）、将 `v12/neural` 同根差顶正至 `+0.0326/+0.0296` 且令 `OneStep V1 MSE` 反较 `B0` 增 `+0.0227`。停在评审点，列「对手席科学/非民事速胜样本分层与消除 `pub BCE / L_even` 梯度对冲」为下一步待用户裁决方案。

##### 5.3.18 Phase 3b-5-fix3 · 双臂 20 批对称无偏绿牌分层、`SL` 真实标签镜像监督与宽死区轻约束受控对照（C1 vs C2，2026-12-27 已批准启动）

基于 `Phase 3b-5-fix2` 封存轨的只读梯度解剖与 29 组多步离线反事实验证（在 `B1 u20` 越线小批 `b6` 与 `u1..u4` 20,000 真实行上实证：① `δ = 0.05` 下 `64.3%` 的 `L_even` 违约落在常规 `SP` 局，把 `pub_bce` DC 梯度顶至 `orig_bce` 的 `2.91×` 引发 `cos = −0.96` 静态拉锯；② 单边分层 `SR` 会把 `v12` 先手同根差拉深至 `−0.27`，而**`SL / SR` 双边对称无偏绿牌分层**既可保持零标签选择偏差、又把 `v12` 同根差稳在 `−0.11` 且 `v12 MSE` 低于起点 `u81`；③ 在 `SL` 高绿牌行上对零隐情镜像端 `obs_mir` 直接施加对手真实终局标签 `-z` 的 `BCE`，梯度与 `pub_bce` 近乎正交 `cos = −0.11`，直接成倍加速 `V(me holding 2–5 green)` 爬升；④ 将 `orig/pub/mir/even` 配比为 `0.30 / 0.10 / 0.08 / 0.12 (δ=0.15)` 时，在 `B1 u20` 最严苛小批上 `||g_pub||` 降 `3.0×`、`||g_even||` 降 `4.1×`、全参数 `value_proj` 估计由 `0.817` 降至 `0.558 < 0.70`），用户已批准在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix3/`** 启动双臂 20 批受控验证 **`Phase 3b-5-fix3`**（**`C1` 纯真值监督（零 `L_even`）** vs **`C2` 同基底叠加宽死区轻约束 `L_even-min-KL (δ=0.15, w=0.12)`**），单变量隔离宽死区轻约束在真值已对称校准基底上的净实战增益与代价。

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为主候选）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-fix2/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入（严禁触碰外部宿主进程；空闲驻留凭据与写盘后 2 秒内本容器退场复核沿用既定先例）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）。

1. **专属全新互斥种子域（`[2026464700000, 2026464800000)`，全 7 棵工作树与含 `3b-5-fix2` 在内全部既有区间互斥核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`C1` 与 `C2` 完全同源发牌与机会流）：**`[2026464700000, 2026464710240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 `G32(c_eval = 0.45, kOn)`，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局）：`[2026464780000, 2026464780256)`（`g32h-u81-one`、`g32h-c1-one`、`greedy-c1-one`、`g32h-c2-one`、`greedy-c2-one`，均含全量原生复搜与一手漏防证明）；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局）：`[2026464785000, 2026464785256)`（`g32h-u81-ppo`、`g32h-c1-ppo`、`g32h-c2-ppo`）；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局）：`[2026464790000, 2026464790256)`（`g32h-c1-u81`、`g32h-c2-u81`）。

2. **双臂共享不变项与标量价值目标设计（`C1` vs `C2` 严格单变量仅差 `w_even`）**：
   - **不变项（与 `3b-5-fix2` 完全一致）**：只读载入 `3b-2/runs/g03/u0081/state.pt`（文件 `c1550aae...`、参数 `4076dc57...`、`step = 6,618`）；85 张量 `V2-96-Aux` 架构与推理零改动（推理输出 `tanh(a)`）；`G64(64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)` 采集；对手池 **`384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`）**；`distill = 0.70`、`anchor = 0.035`（非强制学习行）、`entropy = 0`、`logit_l2 = 0`、`cliff_t6 = 0.12`（`E0` 全部学习行）；**`outcome = 0.06` 与 `margin = 0.05`（非民事置零、仍计层内分母）保持原 `0.50 SP / 0.25 SL / 0.25 SR` 三层加权不动**；`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、fused `Adam(eps=1e-5)`、`grad_clip = 0.5`、`R2` 批首清零 `exp_avg`、`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`、全量逐批行为校验（`≤ 5e-4`）及原全部硬熔断。
   - **双臂共享标量价值真值监督（均构造零隐情严格对合 `S_view_symzero` 双端 `obs_pub / obs_mir`，开工前复验 `2,303` 隐情对、`48/24` 正对照、对合误差 `0` 与旧样零差）**：
     - 设激活前标量 $a_{\text{orig}}, a_{\text{pub}}, a_{\text{mir}}$，单行非饱和价值损失 $\ell_{\text{bce}}(a, z) = \operatorname{BCEWithLogits}(2a, \frac{z+1}{2})$。从公开特征读取本方与对手已建科学符号数 `me_sci = round(g_pub[92] * 6)` 与 `op_sci = round(g_pub[93] * 6)`（单测并断言每行与 `obs_orig` `g[92], g[93]` 严格一致，零隐情泄漏）。
     - **对称无偏 4 桶绿牌分层算子 $\operatorname{sym\_strat}(\ell)$（`SL` 与 `SR` 严格同权，无胜负选择偏差，保住 `v12` 正常先手优势）**：
       - `SP`（`group == 0`）：权重 **`0.50`**，桶内正常均值（空桶跳过并按非空顶层权重重归一，零除安全）；
       - `SL`（`group == 1`，按对手公开符号 `op_sci` 分为 4 个互斥子桶）与 `SR`（`group == 2`，按本方公开符号 `me_sci` 分为 4 个互斥子桶），均使用完全对称权重 **`(0.11, 0.05, 0.04, 0.05)`**（各合计 `0.25`）与显式分母下限 **`(1, 24, 12, 12)`**：
         $$\mathcal{L}_{\text{side}}(\ell, M, s) = 0.11\,\frac{\sum_{M \cap \{s \le 1\}} \ell}{\max(n_{\le 1}, 1)} + 0.05\,\frac{\sum_{M \cap \{2 \le s \le 3\}} \ell}{\max(n_{2\text{–}3}, 24)} + 0.04\,\frac{\sum_{M \cap \{s = 4\}} \ell}{\max(n_{4}, 12)} + 0.05\,\frac{\sum_{M \cap \{s \ge 5\}} \ell}{\max(n_{\ge 5}, 12)}$$
         *(子桶行数为 `0` 时分子精确为 `0`，下限保证稀疏小批绝不产生梯度爆炸；`SL` 与 `SR` 四桶全包含胜/负/平局，条件期望 100% 无偏。)*
     - **原始与公开核锚定分配（总权仍为 `0.40`，将 `pub` 压至 `0.10` 消除 DC 放大同时保住 `priv0`）**：
       $$\mathcal{L}_{\text{orig}} = 0.30 \cdot \operatorname{sym\_strat}(\ell_{\text{bce}}(a_{\text{orig}}, z)), \qquad \mathcal{L}_{\text{pub}} = 0.10 \cdot \operatorname{sym\_strat}(\ell_{\text{bce}}(a_{\text{pub}}, z))$$
     - **`SL` 高绿牌行真实终局标签镜像监督 $\mathcal{L}_{\text{mir}}$（权重 `0.08`，零人工伪目标、不碰 `SP` 零伤 `v12` 先手）**：
       - 在 `SL`（`group == 1`）且对手持有 `op_sci ≥ 2` 的行上，`obs_mir` 为对手持绿牌视角的零隐情公开盘面，其真实 realized 回报为 **`-z`**；按 `op_sci ∈ {2–3, 4, ≥5}` 设权重 `(0.30, 0.30, 0.40)` 与下限 `(24, 12, 12)`：
         $$\mathcal{L}_{\text{mir}} = 0.08 \cdot \left[0.30\,\frac{\sum_{SL \cap \{2\le s\le 3\}} \ell_{\text{bce}}(a_{\text{mir}}, -z)}{\max(n_{2\text{–}3}, 24)} + 0.30\,\frac{\sum_{SL \cap \{s=4\}} \ell_{\text{bce}}(a_{\text{mir}}, -z)}{\max(n_{4}, 12)} + 0.40\,\frac{\sum_{SL \cap \{s\ge 5\}} \ell_{\text{bce}}(a_{\text{mir}}, -z)}{\max(n_{\ge 5}, 12)}\right]$$
   - **单变量双臂对照（仅差 `w_even`）**：
     - **臂 `C1`（纯真值对称绿牌分层 + 镜像真值 `BCE`）**：`w_even = 0.0`（训练期仍可记录公开违约率，但不施加任何 `L_even` 反传）。
     - **臂 `C2`（`C1` + 宽死区轻约束 `L_even-min-KL`）**：沿用 `3b-5-fix2` 已验证的 `even_min(a_pub, a_mir)` 公式，仅将死区从 `0.05` 放宽至 **`δ = 0.15`**（剔除 `64%+` 常规 `SP` 噪声触发）、权重从 `0.20` 降至 **`w_even = 0.12`**（分母下限仍 `0.05·|B|`）。
   - **开工前强制单测**：FP64 与 FP32 GPU 核验 `sym_strat`、`L_mir`（含空子桶/单行/满桶 `0, 1, 12, 24` 与无除零边界）、`L_even-min-KL(δ=0.15)` 精确梯度与解析值误差 `< 1e-7`，并核验 `obs_orig` 与 `obs_pub` 的 `g[92], g[93]` 零差。

3. **三哨兵、冷恢复、完整固定面板与 10 组盲测**：
   - 两臂均在 **`u1, u10, u20`** 做全量独立重采、CPU `pyspiel` 零差重放与两轮完整在轨 Gram 分解（单列 `value_orig (0.30)`、`value_pub (0.10)`、`value_mir (0.08)` 与 `even (0.12)` 四轴，总梯度仅按互斥分支计一次不重复，以 **`value_total = value_orig + value_pub + value_mir`** 判定 `< 0.70` 峰值，核验 `D = 20A + R < 1e-12` 并报告 `cos(pub, even)` 与 `cos(pub, mir)`）；均核验 `u19 → u20` 独立冷恢复 `334` 张量与完整状态逐字节一致、显存漂移 `0` 字节，终点 `u20` 核验 `G32/G64 (c=0.45)` 各 `2,303` 对隐情零差与 `72/72` 正对照；逐批记录 `PPO L4/R4/L5/R5` 更新前后偏差/MSE、违约率及五符号下一手科学胜行更新前后负估值占比与平均 BCE 覆盖份额。
   - **固定面板全量评估（`u81, F1, M1, B0, B1, C1 u1/u10/u20, C2 u1/u10/u20`，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）**：完整复用 `3b-5-fix2` 全部 6 份 `tb2` 面板（含 `OneStep` 2D 控厅×符号网格、裸奇迹拆解、`stay_share`、全根 `priv0`）、`ge40` 独立 `4/5` 符号面板（`f1-ppo s0` 与 `u81-ppo s0` 分开聚类不叠加，含当步科学胜 `49/49` 与 `35/35`）与 `g32a / g64a` 旧教师诊断。
   - **10 组配对盲测（`5,120` 局，同批序复跑 + CPU 零差重放，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）**：`OneStep` 5 组（含原生复搜与一手漏防证明及 `G32 − Greedy`）、`PPO` 3 组（分席科学败局与席 0 `tb2` 深 1 换席跃变及在轨 `ge40` 诊断）、`Direct H2H vs u81` 2 组（含四类终局净胜拆解）。

4. **事前锁定的 5 项防作弊验收门槛（对 `C1`、`C2` 分别独立判定，绝不事后放宽）**：
   1. **工程与梯度**：全程零硬熔断；`u20` 全参数 `max(value_proj) < 0.70`（以 `value_total = value_orig + value_pub + value_mir` 计）；对 `C2`，`u20 median(even_proj) ≤ 0.20`；全部重采/CPU 重放/冷恢复/隐情/行为（`≤ 5e-4`）/显存（`0` 漂移）核验通过。
   2. **固定面板与 `4/5` 符号防作弊四联锁（全部子条件同时满足）**：
      - **锁 2a（`OneStep tb2` `3,625` 共存根与 `3,309` 实走换席步）**：`gap ≤ +0.15` 且 `0–2` 厅 `≤ +0.15`；实走 `V1` 有符号偏差与 `V1 MSE` 相对 `F1`（`+0.8302 / 1.6361`）与 `M1`（`+0.8079 / 1.6010`）均显著下降（95% 上界 `< 0` 且 `|V1_bias|` 严格下降）；反顶高：`V0 MSE` 相对 `u81`（`1.4505`）与 `M1`（`1.4492`）均显著下降（95% 上界 `< 0`），且相对 `F1` 缩窄 `gap` 时 `Δ(stay) / |Δ(gap)| ≤ 50%`。（另报相对 `B0 / B1` 配对差作诊断。）
      - **锁 2b（`PPO ge40` `f1-ppo s0` 面板 `4` 符号与 `5` 符号分别独立锁线，每档 `≥ 30` 独立母局）**：`4` 符号 `gap ≤ +0.15`、`5` 符号 `gap ≤ +0.20`；两档均要求 `V0 MSE` 严格低于 `u81` 与 `M1`（95% 上界 `< 0`），且实走换席 `V1`（对手视角 `V_opp`）`|bias|` 严格收窄、`V1 MSE` 严格低于 `F1` 与 `M1`（95% 上界 `< 0`）。
      - **锁 2c（训练 `PPO R5` 校准）**：20 批更新前 `PPO R5` 有符号偏差相对 `F1`（`−1.0475`）与 `M1`（`−1.0476`）均显著抬升（独立双样本聚类 95% 下界 `> 0` 且 `|R5_bias|` 严格下降），同时 `L5 |bias|` 严格低于 `M1`（`0.9300`）。
      - **锁 2d（分布内 `v12` 与 `priv0` 双重保护，对齐 20 批同起点 `u81` 并严防先手反转或过度拉深）**：旧 `v12` 根 `V0 MSE ≤ u81 (0.7756)`（较起点零退化，同时单报相对 91 批 `u91 0.7387` 差作诊断）；旧 `v12` 共存根同根差严格保持健康负先手区间 **`−0.20 ≤ gap < 0.00`**；全根私密偏移 `u91-v12 |mean(V0 − U0)| ≤ 0.095` 且 `u91-neural |mean(V0 − U0)| ≤ 0.135`。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy`）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类终局净胜拆解）。
   - **选臂规则**：`0/2` 通过 → 维持 `u81` 暂停长训；`1/2` 通过 → 推荐通过臂供用户复核放行 70 分钟 `Phase 3b-5`；`2/2` 同过 → 优先取在（`OneStep`、`PPO`、`u81` 互打、`PPO ge40 5` 符号校准）四项严格占优者，否则按三盲测考场等权均值排序并同时呈报待用户最终裁决。

5. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对 7 树互斥清单、`sym_strat / L_mir / L_even(δ=0.15)` 单测误差、Gram 四轴拆分与 `value_total` 合并口径。
   - 完成后封存 `phase3-search/3b-5-fix3/README.md`（含 `F1 / M1 / B0 / B1 / C1 / C2` 全景表、`C2 − C1` 单变量因果隔离表、五项门槛逐项判定、`OneStep` 2D 网格与 `stay_share`、`ge40` `4/5` 符号与 `v12` 区间保护、10 组盲测与四类终局拆解，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 70 分钟 `Phase 3b-5` 或替换 `u81`。

> **Phase 3b-5-fix3 验收结项与复核结论（2026-12-27）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix3/`，`evidence.sha256` 共 `1,176` 项 / `4,165,374,162` 字节，SHA-256 `560695dfa588548d12584438a6f894c97081766efad4329d0b92b30485f6d774`；`results/benchmark.json` 摘要 `e9f11f1c0a5dd490140bac08d5875ae307771af584920a4fe70a0c092a8ee8ec`；`sha256sum --quiet -c`、`python3 -B seal.py verify`、`6.25 s`、`max_diff ≤ 8.53e-14` 与无 GPU 只读容器 `./analysis/readonly verify`、`83.54 s`、`266,487` 区间全通过；主仓 `HEAD = 8cb5e749cb2a6a24fbc3c62daac729fb91292827` 与既有脏文件状态及前序清单未变；核查 `checks/import01/correction.diff` 确认为开跑前单行导入拼写修正，`c102` 第 17 批外载隔离经 `c103` 冷恢复逐字节复现；全程零硬熔断、显存漂移 `0` 字节、最高采样 `15.4480` 核、最大行为差 `2.175e-4`）。按事前锁定五项门槛判定：**`C1` 通过 `1/5`**（仅过盲测 `PPO`）、**`C2` 通过 `3/5`**（首次同时全过固定面板四联锁 `38/38`、盲测 `OneStep` `84.57%` 零漏防且搜减贪婪 `−1.17 pp`、以及盲测 `PPO` 席 0 科学败局 `68/256` 优于 `u81` `79/256` 且换席跃变 `−0.059`），单变量证实 `L_even-min-KL (δ=0.15, w=0.12)` 在全部盲测与校准轴上相对 `C1` 取得显著净正收益（`OneStep +17.19 pp`、`PPO +4.88 pp`、`H2H vs u81 +8.79 pp`、民事净胜多 `+87` 局、`u20 clip_factor 0.9163`）。两项未过线均为同一剂量过重机制所致：① 工程梯度门 `u20 max(value_proj) < 0.70` 未过（`C1 = 0.9790`、`19/30` 块越线；`C2 = 1.0067`、`11/30` 块越线），根因为 `SL/SR` 高绿牌子桶加 `L_mir (0.08)` 合计占总价值权重 `0.192 / 0.48 = 40%`、`SL 5` 符号镜像单行梯度放大达常规 `SP` 行约 `53×`，导致 `u2–u3` 剧烈裁剪（`clip_factor 0.28–0.35`、峰值 `6.22`）及 `u20` `mir_relative_norm` 居高（`0.485–0.594`，`C1` 单项 `mir_proj = 0.7264`）；② 盲测对 `u81` 互打未过 `50%`（`C1 = 37.11%` 民事 `−215`、`C2 = 45.90%` 民事 `−128` 军事 `+82`），与 `u20` `R` 蒸馏投影被压至 `0.17–0.31`、`g32a/u91-neural MSE` 上移及奇分量收缩同步。按规则 **`0/2` 晋级：维持 `3b-2 u81` 为主候选，继续暂停 70 分钟长训**；后续优先只读定位同牌民事分差与 `L_mir`/绿牌子桶梯度配比并待用户裁决下一轮动作。

##### 5.3.19 Phase 3-perf3 · 训练与盲测全链路纯工程零差加速（C++ 波次派发、CPU 流水线、打包缓冲与 `OneStep` 长尾调度，2026-12-27 已批准启动）

用户已批准在启动 `3b-5-fix4` 与 70 分钟长训前，先在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3-perf3/`** 执行一轮纯工程严格零差（Bit-Exact Zero-Diff）加速验证 **`Phase 3-perf3`**。基于 `Phase 3b-5-fix3` 封存计时实测（总工作与预核 `4,766.41 s`，其中双臂 G64 采集 `1,763.93 s`、`C2` 单臂 `361,680` 波 / `754,385` 次塔调用中：主线程 `flush` `611.7 s`、15 核 `advance+encode` `704.6 s`、`device` `574.8 s` [对手小塔 `1/2/8` 仅占 `5.9%` 行却吃掉 `45%` 提交 `273.9 s` 与 `42.5%` 设备 `244.5 s`]、非重叠主机收尾 `~154 s`；打包与公开核 `101.3 s`；盲测+复跑+`OneStep` 复核+CPU 重放 `1,482.7 s`），本轮以**零算法改变、零比特差异**为绝对底线，仅回放已封存发牌，不消费新发牌域、不训新模型、不晋级（继续保持 `3b-2 u81` 为主候选）、零 BGA 访问、不改主仓跟踪文件与前序封存、严禁 `git commit`；全程沿用 `8cb5e749cb2a6a24fbc3c62daac729fb91292827` 冻结引擎、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、数学库单线程、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`、禁用 TF32/BF16）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试。

1. **零差复核基线与受控配对计时口径（零新发牌，全部回放 `3b-5-fix3` 封存件）**：
   - **训练全批基线（`3` 个已封存哨兵批，共 `1,536` 局）**：复用 `3b-5-fix3` `C2` 哨兵批 **`u1, u10, u20`**，每批严格从原对应前一批封存状态冷装入（`3b-2 u81`、`c201/u0009`、`c201/u0019`）与原历史槽，执行完整 `G64(c=0.45)` 采集 + `symzero` 打包 + 全量行为核验 + `C2` 两轮更新 + 健康复算 + 临时状态序列化与同步写盘（临时权重校验后销毁，绝不落新候选模型）。
   - **盲测与复核基线（`4` 个已封存盲测组，共 `2,048` 局）**：复用 `3b-5-fix3` 封存发牌与 `c201/u0020` / `u81` / `PPO u224` 权重，覆盖 **`g32h-c2-one`、`g32h-c2-ppo`、`g32h-c2-u81`、`greedy-c2-one`** 四组的完整 `play`、同批序 `replay`（含 `acc_verified == acc_skipped` 证明校验）、`OneStep` `defense`（`audit_rules`）与独立 CPU 重放（`verify.py`）。
   - **空载与 ABBA 交替计时门禁**：仅采纳满足原 6 项 GPU 基线、外部 CPU 均值 `≤ 3.5` 核、无并行重任务、GPU 预检峰值 `≤ 15%` 的干净窗口计入加速比（超载窗整窗隔离仅留正确性证）；核心对照组与最终合并版须采用 **ABBA 交替配对**（至少 `2` 轮完整有效重复），全部有效重复纳入算术均值，绝不挑选最快单次；外推至 20 批双臂或 70 分钟 `Phase 3b-5` 时须明确注明为同分布条件估算。

2. **四大零差工程加速模块（逐项独立消融 + 合并实测，任一破坏零差即剔除）**：
   - **模块 P1（GPU 短波派发与收尾：`WavePipe` + `cursor` + `attn22`）**：
     - **P1a · 单完成事件波次围栏**：在双通道 `WavePipe` 上取消每塔 4 个 `enable_timing=True` CUDA 事件（仅在波次末哨兵塔记录 1 个 `enable_timing=False` 完成事件；另保留诊断开关供抽样核查）。
     - **P1b · C++ 一体化波次提交、预分配显存工作区与原生 `attn22` 发射**：将跨塔循环、H2D/D2H `cudaMemcpyAsync`、`prepare` 与 `global_net` 两次 `cudaGraphLaunch`、`body`/`candidates`/`finish` 整合进单一无 GIL C++ 调用 `submit_wave(...)`，并将事件同步、有限性/上界/计数核验与多塔结果拼接整合进无 GIL C++ 调用 `finish_wave(...)`；在 `Launch` 初始化期按 `height` 预分配全部中间工作区（消除热路径每塔 `~25` 次 CachingAllocator 往返；`msg` 三路直接 `at::mm_out` 写入连续切片消除 `at::cat` 拷贝，确保调用完全相同的 cuBLAS IEEE FP32 GEMM）；将 Python Triton `attn22.run`（width `16/32/64`）替换为 C++ 直接发射（通过 CUDA Driver API 直接调用同一已编译 Triton cubin 或 0-ULP 等价静态 IEEE CUDA 核，须先通过全宽度 0-ULP 单测），彻底移除每波多次 Python/Triton 派发开销。
     - **P1c · 小对手塔 `height = 16` 条件验证（严格零差门禁）**：单独检验对手塔（`tower 1, 2, 8`）启用 `height = 16` 在 `u1/u10/u20` 上是否与原封存件保持 **0 字节差异**；仅当严格 0 字节一致时方准合入，若出现任何 1 字节差异则仅作诊断披露并排除出零差合集。
   - **模块 P2（CPU 15 核 `advance + encode` 流水线：`train_school.cc` `Pool` 与 `produce`）**：
     - 优化 15 线程 `Pool` 轻量有界自旋唤醒（降低 `361,680` 次波次 futex 唤醒抖动，空闲零占核）；`encode` 阶段改分块动态领取消除细粒度原子竞争与 `dims[]` 伪共享，优化 `plan_page` 清零与 `layout()` 串行屏障段（严格保持 `ids/ptr` 规范顺序与输出零字节差异）；单独并联合 `P1` 验证 `max(workers, flush)` 双瓶颈同步下降效果。
   - **模块 P3（打包与公开核：`teacher.py` + `train_school.cc`）**：
     - 在 `LaunchSlots` 初始化期预分配可复用锁页连续缓冲供 `host` 与 `pair` 写入（消除每批重复 `cudaHostAlloc`，常态零扩容、零显存漂移）；`pair` 逐键 `public_sha` 改为 15 线程 C++ OpenSSL 并行计算，`pair` 经连续缓冲一次性 H2D 拷贝，确保 `public_sha`、`science_digest` 及全部训练张量 0 字节差异。
   - **模块 P4（盲测与 `OneStep` 复核链路：`games.py` + `relay32.cc` + `verify.py`）**：
     - **P4a · 盲测与同批序复跑接入 P1 + 单事件 + 并行直接编码**：取消 `games.py` 逐塔同步，严格保持原批序 `frame` 哈希、`waves`、`requests`、`.tape`、`.detail` 及 `acc_verified == acc_skipped` 证明核验 0 字节差异；
     - **P4b · `OneStep` 复核（`audit_rules`）与独立 CPU 重放（`verify.py`）长尾优先动态调度**：按已知每局步数/规则步数降序派发 + 细粒度动态领取并按原索引回填结果，严格核验 `.proof.json` 与独立重放 `.npz` 与原封存件 0 字节差异；
     - **P4c · `OneStep` 对局（`play`）内零差长尾调度**：在严格不改变原批序（`frame`、`.tape`、`.detail`、`.json` 0 字节差异）的前提下优化 `Pool` 细粒度动态窃取与规则线程均衡；严禁以改变批序换取提速（如作额外动态换序对比须单列且不计入零差采纳结论）。

3. **事前锁定零差验收门槛与交付停机**：
   - **绝对零差（一票否决）**：最终采纳合集在训练 `u1, u10, u20` 的全部 `trajectory.npz`、`search_tape`、`public_sha`、`science_digest`、`post.npz` 与临时 `state.pt`（334 张量与字节流），以及盲测 4 组（`2,048` 局）全部 `.json`、`.tape`、`.detail`、`.proof.json`、同批序复跑与 CPU 重放上均为 **0 字节差异**；终点 `G32/G64` 各 `2,303` 对隐情零差与 `72/72` 正对照全过；活动显存漂移 `0` 字节，零非有限/OOM/重试，单捕获流，16 核硬限全过。
   - **开工前核对门禁**：开工前须向「训练监督」发简明 `question` 核对封存基线指纹、ABBA 窗序、C++ `attn22` 0-ULP 单测口径与 `P1c (height=16)` 严格剔除边界，获批后方可开跑。
   - **封存与评审停机**：封存 `phase3-search/3-perf3/README.md`（含 `P1/P2/P3/P4` 独立消融与合并 ABBA 实测表、每项零差字节校验清单、活动显存与外载审计、条件外推估算及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json` 与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准不启动 `3b-5-fix4` 或 70 分钟长训。

> **Phase 3-perf3 验收结项与采纳裁决（2026-12-28）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3-perf3/`，`evidence.sha256` 共 `2,043` 项 / `11,413,608,473` 字节，SHA-256 `706d68036e54fd44e81e977b6502eb7628c6b4ad72a394f183fa9f0092d40568`；`results/benchmark.json` 摘要 `2a03ad32722d195cc231c146977d128c9b1ea85a3c5ca87379c24a6f18df03b7`；`sha256sum --quiet -c`、`python3 -B seal.py verify`（含上游 `1,176` 项、`157` 容器预算核验与 `88` 有效/`46` 隔离窗账本）及无 GPU 只读容器 `./analysis/readonly verify`（`28.15 s`、`1.000` 核）全部通过；核查 `checks/interim02/correction.diff` 与 `checks/summary01/correction.diff` 确认为分析复算与账本变量修正、零计时代码或原件改动，`finalunits.log` `8/8` 单测通过；主仓 `HEAD = 8cb5e749cb2a6a24fbc3c62daac729fb91292827` 及既有脏文件与工作树清单未变）。逐字节零差全部通过：`C2` 三哨兵（`u1/u10/u20`，`1,536` 局、`181,167` 行、`1,002` 张量与临时 `state.pt` 字节流、`1.239 GB` 搜索流、`21` 公开核与 `3` 科学摘要）及四组盲测（`2,048` 局、`235,531` 行动、`55,130` 规则复搜、`39,248` 证明、`2,944,112` `acc_verified == acc_skipped`、仅白名单 `18+3` 纳秒时钟去时钟与双向回填还原）均为 **0 字节差异**；`attn22` 同 cubin 直发 `21/21` 项 `0 ULP`；两档 `G32/G64` 各 `2,303` 对隐情零差与 `72/72` 正对照全过；`88` 有效 ABBA 窗满足预检 GPU `≤ 14%`、计时段外载 `≤ 2.757` 核、`cgroup ≤ 15.1011` 核、活动显存漂移 `0` 字节与零非有限/OOM/重试。受控两轮 ABBA 实测：七组合计 `657.918 → 579.575 s`（**`1.135×`**，含冷装预热 `1.117×`）；三批全流程 `152.704 → 139.029 s`（**`1.098×`**，`u20` 消融 `P1a 1.009×`、`P1 1.061×`、`P2 1.032×`、`P1+P2 1.095×`、`P3 1.044×`、合集 `1.142×`；替换旧档常驻 20 批打包均值后估算常驻单批净收益约 `1.065×`、70 分钟条件估算 `86 → 91` 批）；四组盲测 `505.214 → 440.546 s`（**`1.147×`**，其中 `g32h-c2-one 1.203×`、`P4c` 单项将实战压至 `1.446×`，`g32h-c2-ppo 1.180×`，`g32h-c2-u81 1.172×`，`greedy-c2-one 1.053×`）。**正式裁决**：**批准在后续常驻训练采纳 `P1a、P1b、P2、P3`**（启用 `P3` 前须在进程启动时核对活动显存 `+3.83 GB` 与 `5.30 GB` 锁页内存余量，单批冷启动短作业可按需不启 `P3`）、**盲测与复核采纳 `P4a、P4b、P4c`**；**维持否决并排除 `P1c`（对手塔 `height=16` 在三哨兵各有 `128` 局搜索摘要偏移）**；继续保留 `3b-2 u81` 为主候选，暂停 `3b-5-fix4` 与 70 分钟长训待用户最终裁决。

##### 5.3.20 Phase 3b-5-fix4 · 轻剂量总价值权重回调、对称轻分层与 `3-perf3` 零差底座双臂 20 批冲刺验证（D1 vs D2，2026-12-28 已批准启动）

基于 `Phase 3b-5-fix3` 封存轨与盲测对局的只读根因定位及全网（`1.73M` 参数）梯度与 120 步反事实扫描（实证：① `C2 vs u81` 民事净负 `−128` 局对应时代 II/III 蓝牌落后 `−0.51 / −1.24`、民事估值正偏 `+0.363` 且时代 II 胜负分离度比 `B1` 弱 `21%`；② `C2 u2 e1b5` 上 `SL 5` 符号镜像端 `a_mir = −4.18` 令单 `L_mir` 梯度飙至 `1.909`、总价值梯度 `2.694`，引爆 `u3` `6.22` 共享主干策略震荡并把 `logit_span` 砸至 `7.28`；③ `BCEWithLogits(2a, y)` 无 `1 − tanh²(a)` 阻尼，`0.48` 总价值权在 `u20` 压制 `distill` 与 `margin`，仅将 `w_mir` 归零仍留 `est_vproj = 0.961`；④ 将总价值权回调至 `0.225–0.235`、对称绿牌子桶权重回调至 `(0.16, 0.03, 0.03, 0.03)` 并抬高稀疏桶下限至 `(1, 32, 24, 24)` 后，`C2 u2 ||g_v||` 降 `3.9×–4.8×` 至 `0.557–0.687`、`B1 u20` 峰值 `value_proj` 降至 `0.355–0.398`（极端压策略下仍 `0.573–0.624 < 0.70`），同时 `120` 步扫描保住 `v12 MSE 0.768–0.771 < u81`、`v12 gap ∈ [−0.117, −0.096]`、`o_g +0.289..+0.298` 与 `p5m1 1.435..1.445`，优于完全无分层 `UN` 的 `v12m = 0.777`），用户已批准在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix4/`** 搭载刚验收的 **`3-perf3` 纯工程零差加速底座** 启动双臂 20 批验证 **`Phase 3b-5-fix4`**（**`D1`** vs **`D2`**），冲刺全部 5 项事前门槛全过线。

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为主候选，待复核通过后另行裁决）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3-perf3/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入（严禁触碰外部宿主进程；写盘后 2 秒内本容器退场复核沿用先例）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）；**正式采纳 `3-perf3` 零差底座**：常驻多批训练启用 **`P1a、P1b、P2、P3`**（启动时核验 `+3.83 GB` 常驻显存与 `5.30 GB` 锁页内存余量；单批冷重采哨兵可按需保留 `P1a+P1b+P2` 或含 `P3`），盲测与复核启用 **`P4a、P4b、P4c`**，**严禁启用已否决的 `P1c`**。

1. **专属全新互斥种子域（`[2026464800000, 2026464900000)`，全 7 棵工作树与含 `3b-5-fix3` 在内全部既有区间零冲突核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`D1` 与 `D2` 完全同源发牌与机会流）：**`[2026464800000, 2026464810240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 `G32(c_eval = 0.45, kOn)`，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局：`g32h-u81-one`、`g32h-d1-one`、`greedy-d1-one`、`g32h-d2-one`、`greedy-d2-one`，均含全量原生复搜与一手漏防证明）：**`[2026464880000, 2026464880256)`**；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局：`g32h-u81-ppo`、`g32h-d1-ppo`、`g32h-d2-ppo`）：**`[2026464885000, 2026464885256)`**；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局：`g32h-d1-u81`、`g32h-d2-u81`）：**`[2026464890000, 2026464890256)`**。

2. **双臂共享不变项与回调后的标量价值目标（`D1` vs `D2` 仅差四项标量权重配比）**：
   - **不变项（与 `3b-5-fix3` 完全一致）**：只读载入 `3b-2/runs/g03/u0081/state.pt`（文件 `c1550aae...`、参数 `4076dc57...`、`step = 6,618`）；85 张量 `V2-96-Aux` 架构与推理零改动（推理输出 `tanh(a)`）；`G64(64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)` 采集；对手池 **`384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`）**；`distill = 0.70`、`anchor = 0.035`（非强制学习行）、`entropy = 0`、`logit_l2 = 0`、`cliff_t6 = 0.12`（`E0` 全部学习行）；`outcome = 0.06` 与 `margin = 0.05`（非民事置零、仍计层内分母）保持原 `0.50 SP / 0.25 SL / 0.25 SR` 不动；`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、fused `Adam(eps=1e-5)`、`grad_clip = 0.5`、`R2` 批首清零 `exp_avg`、`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`、全量逐批行为核验（`≤ 5e-4`）及原全部硬熔断。
   - **共享轻剂量对称分层与镜像算子（沿用零隐情严格对合 `S_view_symzero` 双端 `obs_pub / obs_mir` 与 `g_pub[92:94]` 符号数零差断言）**：
     - 设单行非饱和价值损失 $\ell_{\text{bce}}(a, z) = \operatorname{BCEWithLogits}(2a, \frac{z+1}{2})$。
     - **轻剂量对称 4 桶绿牌分层 $\operatorname{sym\_strat}_{v4}(\ell)$**：`SP` 权重 **`0.50`**（下限 `1`）；`SL`（按 `op_sci`）与 `SR`（按 `me_sci`）对称权重由 `(0.11, 0.05, 0.04, 0.05)` 回调至 **`(0.16, 0.03, 0.03, 0.03)`**（各合计 `0.25`，常规 `s ≤ 1` 占比恢复至 `64%`），分母下限由 `(1, 24, 12, 12)` 抬高至 **`(1, 32, 24, 24)`**（顶层空层重归一规则与 `3b-5-fix3` 一致）。
     - **轻剂量 `SL` 高绿牌镜像监督 $\mathcal{L}_{\text{mir},v4}$**：在 `SL`（`group == 1`）且 `op_sci ∈ {2–3, 4, ≥5}` 的行上对 `obs_mir` 施加真标签 `-z` 的 `BCE`，桶权 **`(0.30, 0.30, 0.40)`**、分母下限抬高至 **`(32, 24, 24)`**。
     - **宽死区轻约束 $\mathcal{L}_{\text{even}}$**：沿用 `even_min(a_pub, a_mir)`，死区保持 **`δ = 0.15`**，分母下限 `0.05·|B|`。
   - **双臂卡位配比（均把总价值权由 `C2` 的 `0.48` 回调至 `0.225–0.235`，保留完整 `14` 轴 Gram 追踪）**：
     - **臂 `D1`（极稳梯度与民事修复优先）**：`w_orig = 0.16`、`w_pub = 0.04`、`w_mir = 0.025`（总价值权 **`0.225`**）、`w_even = 0.08`（`δ = 0.15`）；
     - **臂 `D2`（科学/OneStep 校准余量优先）**：`w_orig = 0.15`、`w_pub = 0.05`、`w_mir = 0.035`（总价值权 **`0.235`**）、`w_even = 0.10`（`δ = 0.15`）。
   - **开工前强制单测**：FP64 与 FP32 GPU 核验 `sym_strat_v4`、`L_mir_v4`（含稀疏桶下限 `32/24/24` 两侧边界与无除零）、`even_min(δ=0.15)` 及两臂总价值/总损失精确值与梯度误差 `< 1e-7`，核验 `g_pub[92:94]` 零差、公开核 `2,303` 隐情对/`48+24` 正对照/对合误差 `0` 与 `3-perf3` 锁定扩展指纹（含 `attn22` cubin 与 `P1c` 禁用断言）。

3. **三哨兵、冷恢复、完整固定面板与 10 组盲测**：
   - 两臂在 **`u1, u10, u20`** 做全量独立重采、CPU `pyspiel` 零差重放与两轮完整 `14` 轴在轨 Gram 分解（`value_total = value_orig + value_pub + value_mir` 判定 `< 0.70` 峰值，`D = 20A + R < 1e-12`，报告 `cos(pub, even)`、`cos(pub, mir)` 及 `u1–u5` 梯度范数与 `clip_factor`）；均核验 `u19 → u20` 独立冷恢复 `334` 张量与完整状态逐字节一致、显存漂移 `0` 字节，终点 `u20` 核验 `G32/G64 (c=0.45)` 各 `2,303` 对隐情零差与 `72/72` 正对照；逐批记录 `PPO L4/R4/L5/R5` 及五符号下一手科学胜行负估值占比。
   - **固定面板全量评估（`u81, F1, M1, B0, B1, C1, C2, D1 u1/u10/u20, D2 u1/u10/u20`，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）**：完整复用 `3b-5-fix3` 全部 6 份 `tb2` 面板、`ge40` 独立 `4/5` 符号面板与 `g32a / g64a` 旧教师诊断。
   - **10 组配对盲测（`5,120` 局，搭载 `3-perf3` `P4a/P4b/P4c`，同批序复跑 + CPU 零差重放，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）**：`OneStep` 5 组、`PPO` 3 组、`Direct H2H vs u81` 2 组（单列四类终局净胜拆解、终局蓝牌差及民事局分时代 `V` 偏差/MSE/胜负分离度诊断）。

4. **事前锁定的 5 项防作弊验收门槛（完全沿用 `§5.3.18`，绝不放宽，对 `D1`、`D2` 分别独立判定）**：
   1. **工程与梯度**：全程零硬熔断；`u20` 全参数 `max(value_proj) < 0.70`（`value_total = value_orig + value_pub + value_mir`）且 `u20 median(even_proj) ≤ 0.20`；全部重采/CPU 重放/冷恢复/隐情/行为（`≤ 5e-4`）/显存（`0` 漂移）核验通过。
   2. **固定面板与 `4/5` 符号防作弊四联锁（`38/38` 子条件同时满足）**：与 `§5.3.18` 第 4.2 条完全相同（锁 `2a OneStep tb2`、`2b4/2b5 PPO ge40 4/5` 符号、`2c` 训练 `PPO R5/L5`、`2d` 旧 `v12 V0 MSE ≤ u81 (0.7756)` + `−0.20 ≤ v12 gap < 0.00` + `priv0` 双限）。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy`）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类终局净胜与民事诊断）。
   - **选臂规则**：`0/2` 通过 → 维持 `u81` 暂停长训；`1/2` 通过 → 推荐通过臂供用户复核放行 70 分钟 `Phase 3b-5`；`2/2` 同过 → 优先取在（`OneStep`、`PPO`、`u81` 互打、`PPO ge40 5` 符号校准）四项严格占优者，否则按三盲测考场等权均值排序并同时呈报待用户最终裁决。

5. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对 7 树互斥清单（含 `3b-5-fix3` 在内全部既有区间与 `[2026464800000, 2026464900000)` 零冲突）、`3-perf3` 锁定扩展与常驻显存/锁页内存余量、`sym_strat_v4 / L_mir_v4 / even_min(δ=0.15)` 数值单测误差及 Gram 四轴口径。
   - 完成后封存 `phase3-search/3b-5-fix4/README.md`（含 `F1 / M1 / B0 / B1 / C1 / C2 / D1 / D2` 全景表、五项门槛逐项判定、`OneStep` 2D 网格与 `stay_share`、`ge40` `4/5` 符号与 `v12` 区间保护、10 组盲测与四类终局/民事蓝牌拆解、以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 70 分钟 `Phase 3b-5` 或替换 `u81`。

> **Phase 3b-5-fix4 验收结项与复核结论（2026-12-28）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix4/`，`evidence.sha256` 共 `1,322` 项 / `4,569,187,657` 字节，SHA-256 `34d05330617d71eb6024176e1971b9aab2d51ccf20ae40a238d2ab3cb121a8fe`；`results/benchmark.json` 摘要 `a010eedfbe1aae46a1be9858dd5b2b59f3001de9fc4578e61a3935300939672d`；`sha256sum --quiet -c`、`python3 -B seal.py verify`（`6.87 s`，主统计 `max_diff ≤ 8.53e-14`）及无 GPU 只读容器 `./analysis/readonly verify`（`92.40 s`、`visible_devices = void`、`1` 线程、`338,404` 镜像区间、`952,214` 节点、`20,480` 训练局、`5,120` 盲测局、`passed = {"D1": 2, "D2": 0}`）全部通过；核查 `checks/unitcpu01/correction.diff`、`unitcpu02/correction.diff`（开训前 FP32 居中归约与成对求和精度修正）及 `read01/correction.diff`（只读复算器三项权重变量重命名），均未改动训练配方、门槛或封存原件；主仓 `HEAD = 8cb5e749cb2a6a24fbc3c62daac729fb91292827` 及既有脏文件未变）。`3-perf3` 零差底座实训落地验证通过：有效 20 批训练 `D1 905.92 s`（`45.30 s/批`）、`D2 910.87 s`（`45.54 s/批`），10 组盲测与复跑 `1,081.61 s`，14 个常驻/冷恢复窗活动显存 `6,502,744,064 B`（`0` 漂移）、锁页 `5,296,881,664 B`、`P1c` 禁用、53 容器实耗峰值 `15.3497` 核、6 个外载超限批隔离后同种子冷恢复逐字节一致。事前五项门槛判定：**`D1` 通过 `2/5`**（工程梯度 `PASS`：`u20 max(value_proj) = 0.3904 < 0.70`、全程 `0` 步超 `2.0`、`gmax = 1.6629`、`mean clip = 0.8891`；PPO 席 0 `PASS`：`56/256` 科学负较 `u81 62/256` 降 `2.34 pp`、跃变 `−0.0258`；校准 `FAIL 35/38`，仅 `2b5` 五符号同根差 `+0.2897 > +0.20` 与 `2c` `R5` 对 `F1/M1` 跨零；`OneStep G32 FAIL` `74.41%`，`0` 漏防但 `G32 − Greedy = −10.94 pp`、政治败净增 `37` 局；`H2H vs u81 FAIL` `42.58% [38.28%, 46.88%]`，军事 `+79`、政治 `−13`、民事 `−142`、时代 I/II/III 蓝牌差 `+0.05 / −0.74 / −1.18`）；**`D2` 通过 `0/5`**（工程梯度 `FAIL`：`u20` 首轮第 10/14 块 `value_proj = 0.7134 / 0.7161 > 0.70`，`cos(pub, mir) = +0.893 / +0.934`；校准 `FAIL 36/38`，仅 `2a gap +0.1811 > +0.15` 与 `2b5 +0.2554 > +0.20`，`2c 5/5` 与 `2d 4/4` 通过；`OneStep G32 FAIL` `77.54%`，`0` 漏防、`G32 − Greedy = −10.94 pp`、政治败净增 `37` 局；PPO 席 0 `FAIL` `78/256` 较 `u81 +6.25 pp`；`H2H vs u81 FAIL` `46.48% [42.38%, 50.59%]`，军事 `+95`、政治 `−5`、民事 `−126`、蓝牌差 `+0.01 / −0.63 / −1.19`）。关键结构发现：`D1` 彻底消除了前期梯度爆炸与 `u20` 投影超限却仍失 `142` 局民事且时代 II 民事估值正偏 `+0.453` / 分离度 `0.364`（`u81 0.542`），且 `u91-v12` / `u91-neural` 固定面板公开核奇分量 `(U−W)/2` 在引入 `sym_strat + L_mir` 后呈现阶跃坍塌（`{u81, F1, M1, B0, B1} = +0.148..+0.162` vs `{C1, C2, D1, D2} = +0.099..+0.127`），证伪“单靠裁剪/降总权即可消除民事失分”假说。**正式裁决**：接受 `3b-5-fix4` 封存结项，`D1` 与 `D2` 均不晋级，继续保留 `3b-2 u81` 为官方主候选并维持暂停 70 分钟长训，呈报用户裁决下一步只读结构诊断（剥离 `sym_strat` vs `L_mir` 导致的奇分量缩水与时代 II 蓝牌首分歧的策略/价值归因）。

##### 5.3.21 Phase 3b-5-fix5 · 零初始化解耦残差价值头（`V2-96-Aux-ResV`，`E1` vs `E2`）与主干去混杂 20 批双臂冲刺验证（2026-12-28 已批准启动）

基于 `Phase 3b-5-fix4` 封存轨与盲测对局的零 GPU 只读根因解剖（`exp14`–`exp21` 实证：① `sym_strat + L_mir` 并非均匀压平估值，而是因 `SL/SR s≥4` `100%` 来自弱对手 `PPO u224` 狂买绿牌的局——我方天然领先 `+2.7~3.0` 蓝牌、`+7.6~11.3` 金币、`+4.3` 资源、`+2.9` 奇迹却五五开科学败——导致 `BCE` 残差与蓝牌/VP/金币/资源产生巨额正协方差、单位梯度范数飙至 `SP` 的 `43–46×`、`cos(SP |a_odd|) = −0.782`，在 `u1` 当场把 `dvp` 砍掉 `27%–31%`、到 `u20` 将 `dvp` 压至 `0.37×` 而军事 `dd` 几乎不变 `1.01×`；② 该反经济梯度 `86%–92%` 灌入共享 `global_net` 主干，令时代 II 合法蓝牌拿蓝率暴跌 `−15.9 pp`（`D1`），精确拆解为裸策略 `P` 退步 `−7.5 pp`（占 `55%`）+ `G32` 价值否决 `−6.0 pp`（占 `45%`，否决率 `31.5%`、反蓝 `1-ply ΔV` 为 `u81` 的 `3×` 与 `B1` 的 `5×`+）；③ `D2 u20 e1b10/14` 中 `R5_win` 均为 `0` 行，系 `SP + SR 0-1 + mir SL 2-3/4` 三路 `+0.94~+0.99` 同向共振拉爆 `value_proj`；④ `u81` 冻结 `384` 维主干 `g` 对 `my_sci/op_sci ≥ 4/5` 已具 `0.9993~1.0000` 线性 AUC，无需改写共享主干；⑤ 最小架构升级——零初始化解耦残差价值头 `value_res(cat([g.detach(), sci6]))` 配合无快照结构先验 `L_res_odd_SP` 与私密不变性 `L_res_priv`——在活 `aux` 主干压测中同时将 `OneStep / PPO 4/5` 符号同根差压至 `+0.004 ~ +0.100`、`v12 priv0` 压至 `−0.067`、保住 `SP odd 0.97×` 与时代 II 蓝牌 `1-ply ΔV ≈ −0.053`（逼近 `u81 −0.049`）且 `0` 步与 `u81` 严格 `0 ULP` 等价），用户已批准在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix5/`** 搭载已验 `3-perf3` 纯工程零差底座启动双臂 20 批冲刺验证 **`Phase 3b-5-fix5`**（**`E1`** vs **`E2`**）。

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为官方主候选，待复核通过后另行裁决）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-fix4/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入（严禁触碰外部宿主进程；写盘后 2 秒内本容器退场复核沿用先例）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）；继续启用 `3-perf3` 零差底座（常驻多批训练启用 `P1a、P1b、P2、P3`，启动时核验设备与锁页余量；盲测启用 `P4a、P4b、P4c`；**永久禁用 `P1c`**；全部 `3-perf3` 既有 C++ 扩展与 `attn22` cubin 保持不变，仅重编译训练发牌域边界断言）。

1. **专属全新互斥种子域（`[2026464900000, 2026465000000)`，全 7 棵工作树与含 `3b-5-fix4` 在内全部既有登记区间零冲突核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`E1` 与 `E2` 完全同源发牌与机会流）：**`[2026464900000, 2026464910240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 `G32(c_eval = 0.45, kOn)`，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局：`g32h-u81-one`、`g32h-e1-one`、`greedy-e1-one`、`g32h-e2-one`、`greedy-e2-one`，均含全量原生复搜与一手漏防证明）：**`[2026464980000, 2026464980256)`**；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局：`g32h-u81-ppo`、`g32h-e1-ppo`、`g32h-e2-ppo`）：**`[2026464985000, 2026464985256)`**；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局：`g32h-e1-u81`、`g32h-e2-u81`）：**`[2026464990000, 2026464990256)`**。

2. **最小架构契约升级：`V2-96-Aux-ResV`（`91` 张量 = 原 `85` 张量 + `6` 零初始化残差价值头张量，推理仍输出 `tanh(a)`）**：
   - **基座无损继承**：学习网完整恢复 `3b-2/runs/g03/u0081/state.pt` 的全部 `85` 个原模型张量（摘要 `4076dc57...`）与 `249` 个原 Adam 状态张量（`step = 6,618`，按 `R2` 规则批首清零 `exp_avg`，保留 `exp_avg_sq` 与 `step`）；全部对手槽（`PPO u224`、`R2 u157`、`u81`、`u0224`）保持原 `85` 张量 `V2-96-Aux` 完全不动。
   - **纯公开 `sci6` 特征与零初始化 `base.value_res`（`+50,957` 参数 / `+2.9%`）**：
     - 从既有输入 `z['global_cont'][:, 92:94]`（已验证在 `orig` 与 `pub (symzero)` 间严格 `0.0` 差异，零新增编码张量、零隐情边界变化）确定性构造 6 维纯公开科学特征：设 `s = z['global_cont'][:, 92:94]`、`s0 = s[:, 0:1] * 6.0`、`s1 = s[:, 1:2] * 6.0`，取 `g_sci6 = cat([s, (s0 >= 3.5).float(), (s0 >= 4.5).float(), (s1 >= 3.5).float(), (s1 >= 4.5).float()], dim=1)`；
     - `base.value_res = nn.Sequential(nn.LayerNorm(390), nn.Linear(390, 128), nn.SiLU(), nn.Linear(128, 1))`，以固定确定性种子 `20264649` 初始化前两层，并强制将末层 **`value_res[3].weight` 与 `value_res[3].bias` 精确零初始化为 `0.0`**（`6` 个新增张量：`0.weight, 0.bias, 1.weight, 1.bias, 3.weight, 3.bias`）；
     - **推理前向（嵌入既有单 CUDA Graph，零 C++ 改动）**：`a = base.value(g).squeeze(1) + base.value_res(cat([g, g_sci6], dim=1)).squeeze(1)`，标量输出 `tanh(a)`；
     - **第 0 步逐位等价断言**：开训前与 `u1` 更新前必须断言 `a_res` 最大绝对值为 `0.0`、`a` 与原 `u81` `base.value(g)` 最大绝对差严格 `0.0`（`0 ULP`），且 `E1/E2` 的 `u1` 采集数组与 `u81` 同牌采集逐字节一致。

3. **去混杂解耦训练目标、分组优化器与双臂单变量对照（`E1` vs `E2` 仅差 `trunk_sp_val`）**：
   - **共享采集与不动项**：`G64(64, 8, 9, kOn, c_scale = 0.45, τ_root = 1.0)`；对手池 `384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`）；`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、全局梯度裁剪上限 `0.5`、逐批全量行为核验（`≤ 5e-4`）及全部连续熔断规则不变。
   - **分组 `AdamW`（`eps = 1e-5, fused = True`，批首按 `R2` 对全部 3 组清零 `exp_avg`，保留 `exp_avg_sq` 与 `step`）**：
     - **组 0（原 `85` 张量，含 `base.value`）**：`lr_trunk(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`，`weight_decay = 0.0`（与原 `Adam` 数学等价），承接 `u81` 原始 `249` 个 Adam 状态张量；
     - **组 1（`value_res.1.weight`, `value_res.3.weight` 共 `2` 张量）**：`lr_res(u) = 4.0 * lr_trunk(u)`（`4.38e-5 → 2.40e-5`），解耦权重衰减 **`weight_decay = 1.0e-2`**，全新 Adam 状态（`step = 0`）；
     - **组 2（`value_res.0.weight`, `value_res.0.bias`, `value_res.1.bias`, `value_res.3.bias` 共 `4` 张量）**：`lr_res(u) = 4.0 * lr_trunk(u)`，`weight_decay = 0.0`，全新 Adam 状态（`step = 0`）。
   - **共享策略与辅助头目标（活 `g_orig` 反传进 `global_net`，与 `3b-5-fix4` 完全一致）**：
     `0.70 * distill + 0.035 * anchor + 0.06 * outcome + 0.05 * margin + 0.12 * cliff_t6`（`E0`）；**严禁任何 `sym_strat`、`L_mir` 或 `L_even` 梯度进入 `global_net`**。
   - **干净纯自博弈 `SP` 基准价值分支（`base.value`，`0% PPO` 零混杂，隔离双臂唯一变量 `trunk_sp_val`）**：
     设 `sp = (group == 0)`（若当前小批 `SP` 为空则以下对应项为 `0`），`bce(a, z) = BCEWithLogits(2a, (z+1)/2)`；注意 `obs_pub / obs_mir` 经 `global_features` 前向均在 **`torch.no_grad()`** 下计算 `g_pub_d, g_mir_d`（既彻底阻断公开/镜像分支对主干的反传，又显著节省训练显存与时间）：
     - **臂 `E1`（纯零值主干隔离，`trunk_sp_val = 0.00`）**：
       `L_trunk_sp = 0`，`L_base_det = 0.10 * mean_{SP}(bce(base.value(g_orig.detach()), z)) + 0.10 * mean_{SP}(bce(base.value(g_pub_d), z))`（进入 `global_net` 的标量价值梯度恒为精确 `0.0`）；
     - **臂 `E2`（极轻纯 `SP` 主干同步，`trunk_sp_val = 0.08`）**：
       `L_trunk_sp = 0.08 * mean_{SP}(bce(base.value(g_orig), z))`（活 `g_orig` 进入 `global_net + base.value`），`L_base_det = 0.02 * mean_{SP}(bce(base.value(g_orig.detach()), z)) + 0.10 * mean_{SP}(bce(base.value(g_pub_d), z))`（两臂 `base.value` 在 `SP` 上的总监督权重严格同为 `0.10 orig + 0.10 pub`）。
   - **解耦残差价值分支（`value_res`，对 `global_net` 与 `base.value` 均 `100%` 截断梯度）**：
     - 取 `b_o = base.value(g_orig.detach()).detach()`、`b_p = base.value(g_pub_d).detach()`、`b_m = base.value(g_mir_d).detach()`；
     - 取 `r_o = value_res(g_orig.detach(), sci6_o)`、`r_p = value_res(g_pub_d, sci6_p)`、`r_m = value_res(g_mir_d, sci6_m)`；令 `a_o = b_o + r_o`、`a_p = b_p + r_p`、`a_m = b_m + r_m`；
     - **监督校准项**：`0.12 * sym_strat_v4(bce(a_o, z)) + 0.10 * sym_strat_v4(bce(a_p, z)) + 0.07 * L_mir_v5(bce(a_m, -z))`（`sym_strat_v4` 沿用 `(0.16, 0.03, 0.03, 0.03)` 与下限 `(1, 32, 24, 24)`；`L_mir_v5` 在 `SL s ∈ {2–3, 4, ≥5}` 用桶权 **`(0.25, 0.35, 0.40)`** 与下限 `(32, 24, 24)`，仍使用居中归约与成对求和保证 FP32 误差 `< 1e-7`）；
     - **换席对称约束项**：`0.25 * even_min(stack([a_p, a_m], 1), δ = 0.15)`（分母下限 `0.05·|B|`）；
     - **无快照自洽去混杂正则项（仅作用于 `value_res`）**：
       - **`0.60 * L_res_odd_SP`** = `mean_{SP}((0.5 * (r_p − r_m))²)`（`SP` 为空时取 `0`）；
       - **`0.40 * L_res_priv`** = `mean((r_o − r_p)²)`（全小批均值，确保残差头对私密特征不变）。
   - **开工前强制单测**：FP64 与 FP32 GPU 核验全部新项（含 `L_trunk_sp`、`L_base_det`、`L_mir_v5`、`even_min(0.15)`、`L_res_odd_SP`、`L_res_priv`、`AdamW(wd=0)` 与原 `Adam` 组 0 数值等价性、空 `SP` 边界、稀疏桶下限两侧边界）值与梯度误差 `< 1e-7`；断言第 0 步 `a_res == 0.0`（`0 ULP` vs `u81`）、`g_sci6` 在 `orig/pub` 间严格 `0.0` 差、`||g_trunk_from_res|| == 0.0`（精确零）、公开核 `2,303` 隐情对/`48+24` 正对照/对合误差 `0` 与 `3-perf3` 扩展指纹（含 `P1c` 禁用断言）。

4. **三哨兵、冷恢复、升级版 Gram 分解、完整固定面板与 10 组盲测**：
   - 两臂在 **`u1, u10, u20`** 做全量独立重采、CPU `pyspiel` 零差重放与两轮完整 `91` 张量在轨 Gram 分解：单列 `value_trunk`（`E1` 恒为 `0`）、`value_base`、`value_res_orig`、`value_res_pub`、`value_res_mir`、`even`、`res_reg`（`0.60 L_res_odd_SP + 0.40 L_res_priv`），以 **`value_total = value_trunk + value_base + value_res_orig + value_res_pub + value_res_mir`** 判定 `< 0.70` 峰值（`D = 20A + R < 1e-12`，互斥梯度仅计一次），并另列纯主干 `85` 张量上的 `trunk_value_proj` 与 `||g_trunk_from_res|| == 0` 断言；均核验 `u19 → u20` 独立冷恢复 `91` 模型张量 + 对应 Adam 张量与完整状态逐字节一致、显存漂移 `0` 字节；终点 `u20` 核验 `91` 张量 `G32/G64 (c=0.45)` 各 `2,303` 对隐情零差与 `72/72` 正对照；逐批记录 `PPO L4/R4/L5/R5`、五符号即胜行负估值占比及 `a_res` 均值/标准差。
   - **固定面板与 10 组盲测**：完整复用 `3b-5-fix4` 全部 6 份 `tb2` 面板（补充 `E1 u1/u10/u20, E2 u1/u10/u20` 与 `D1/D2` 历史参照）、`ge40 4/5` 符号面板、`g32a/g64a` 旧教师诊断及 10 组盲测（`5,120` 局，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap），保留对 `u81` 四类终局净胜、各时代蓝牌差及民事局分时代 `V` 分离度诊断，并增报时代 II 合法蓝牌拿蓝率与 `G32` 否决率统计。

5. **事前锁定的 5 项防作弊验收门槛（与 `§5.3.18 / §5.3.20` 完全一致，绝不放宽，对 `E1`、`E2` 分别独立判定）**：
   1. **工程与梯度**：全程零硬熔断；`u20` 全网 `91` 张量 `max(value_total_proj) < 0.70` 且 `u20 median(even_proj) ≤ 0.20`；`||g_trunk_from_res|| == 0`、`u1` 第 0 步 `0 ULP` 及全部重采/CPU 重放/冷恢复/隐情/行为（`≤ 5e-4`）/显存（`0` 漂移）核验通过。
   2. **固定面板与 `4/5` 符号防作弊四联锁（`38/38` 子条件同时满足）**：与 `§5.3.18` 第 4.2 条完全相同（锁 `2a OneStep tb2`、`2b4/2b5 PPO ge40 4/5` 符号、`2c` 训练 `PPO R5/L5`、`2d` 旧 `v12 V0 MSE ≤ u81 (0.7756)` + `−0.20 ≤ v12 gap < 0.00` + `priv0` 双限）。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy`）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类终局净胜与民事蓝牌诊断）。
   - **选臂规则**：`0/2` 通过 → 维持 `u81` 暂停长训；`1/2` 通过 → 推荐通过臂供用户复核放行 70 分钟 `Phase 3b-5`；`2/2` 同过 → 优先取在（`OneStep`、`PPO`、`u81` 互打、`PPO ge40 5` 符号校准）四项严格占优者，否则按三盲测考场等权均值排序并同时呈报待用户最终裁决。

6. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对 7 树互斥清单（含 `3b-5-fix4` 在内全部既有区间与 `[2026464900000, 2026465000000)` 零冲突）、`V2-96-Aux-ResV`（`91` 张量）第 0 步 `0 ULP` 与 `||g_trunk_from_res|| == 0` 断言、分组 `AdamW` 数值等价与全部新损失 FP64/FP32 `< 1e-7` 单测、`3-perf3` 锁定扩展及 Gram 分轴口径。
   - 完成后封存 `phase3-search/3b-5-fix5/README.md`（含 `F1..D2` 与 `E1/E2` 全景表、五项门槛逐项判定、固定面板与 `ge40 4/5`、10 组盲测与四类终局/时代 II 蓝牌拆解、以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 70 分钟 `Phase 3b-5` 或替换 `u81`。

> **Phase 3b-5-fix5 验收结项与复核结论（2026-12-28）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix5/`，`evidence.sha256` 共 `1,417` 项 / `4,960,508,114` 字节，SHA-256 `aa63816c96f93ab8596e355de02ec9f9ba51657148593afe7735417504d4a8b4`；`results/benchmark.json` 摘要 `ffa6d8a00cd9f85c93ff5817b214cdc04a06b47b165159d0f114c354eb7bc990`；`sha256sum --quiet -c`、`python3 -B seal.py verify`（`8.17 s`，主统计 `max_diff ≤ 8.53e-14`）及无 GPU 只读容器 `./analysis/readonly verify`（`116.98 s`、`visible_devices = void`、`1` 线程、`411,184` 镜像区间、`970,852` 节点、`20,480` 训练局、`5,120` 盲测局、`passed = {"E1": 3, "E2": 3}`）全部通过；核查 `checks/unitgpu01/02/04/05/correction.diff`（开训前 FP32 成对求和与 cuBLAS 工作区清退）及 `checks/read01/correction.diff`（只读复算器三组参数计数 `83 + 2 + 4 = 89` 与 `358` 张量断言修正），均未改动训练配方、门槛或封存原件；主仓 `HEAD = 8cb5e749cb2a6a24fbc3c62daac729fb91292827` 及既有脏文件未变）。工程验证：`V2-96-Aux-ResV` 第 0 步 `0 ULP`（`31` 数组 `454,631,916 B` 全同）、残差主干回流严格 `0.0`、三哨兵 `188` 步 `17` 轴 Gram `D = 20A + R ≤ 5.33e-15`、`358` 张量冷恢复逐字节复现、有效训练 `E1 934.70 s`（`46.74 s/批`）/ `E2 942.96 s`（`47.15 s/批`）、`10` 批外载超限均隔离冷恢复零差、活动显存 `6,503,363,072 B`（`0` 漂移）、实耗峰值 `15.5727` 核。事前五项门槛判定：**`E1` 通过 `3/5`、`E2` 通过 `3/5`（`0/2` 晋级）**：① 工程与梯度 `PASS`（`u20 max(value_total_proj) = 0.2632 / 0.3886 < 0.70`，`median(even_proj) = 0.0103 / 0.0054`）；② 校准 `FAIL`（`E1 31/38`、`E2 34/38`：`E2` 通过 `ge40 4/5` 符号全部 `18/18` 与 `v12 gap = −0.1422`，双臂均卡在 `2a stay_share = 78.44% / 74.47% > 50%`、`2c R5` 差值跨零与 `2d v12 V0 MSE = 0.7813 / 0.7783 > 0.7756`，`E1` 另卡 `ge40 V0 MSE` 与 `v12 gap = −0.2063`）；③ `OneStep G32 PASS`（`78.12% / 78.52%`，`0` 漏防，但对 `u81` 差 `−5.66 / −5.27 pp` 区间全负、`G32 − Greedy = −5.27 / −5.08 pp`）；④ `PPO 席 0 PASS`（科学负 `65 → 61 / 58` 局、跃变 `−0.1879 / −0.1189`，但双席民事败局由 `38` 暴增至 `117 / 106` 局，总分反跌 `−14.84 / −13.28 pp`）；⑤ `H2H vs u81 FAIL`（`E1 33.40% [29.30%, 37.50%]`，军事 `−8`、政治 `−23`、民事 `−139`；`E2 38.09% [33.79%, 42.58%]`，军事 `+22`、政治 `−6`、民事 `−138`；时代 II 实选拿蓝率差 `−13.15 / −12.14 pp`，裸首差 `−6.77 / −6.51 pp` + 搜索实选否决率 `29.17% / 29.37%` vs `u81 10.20% / 10.71%`）。重大证伪与结构发现：`V2-96-Aux-ResV` 成功保住公开核奇分量（`u91-v12` `E1 +0.1523 / E2 +0.1489` vs `u81 +0.1591`）与民事局时代 II/III `V` 分离度（`0.471/1.053`、`0.460/1.107`）并将主干价值梯度降至精确 `0.0`（`E1`），但 `E1` 仍失 `139` 局民事、时代 II 裸首拿蓝降 `6.77 pp`、搜索否决飙升近 `3×` 且弱于 `E2`（`+4.69 pp`），**彻底证伪“仅因 `sym_strat/L_mir` 梯度污染主干导致民事失分与搜索否决”的单因假说**；同时暴露三大新机制信号：① `0.25 even_min` 在残差头内 `93/94` 步与 `pub` 对抗（`cos < −0.97`），将 `a_res` 推成全局正偏 `+0.11~+0.16` 令 `gap_even` 深跌至 `−0.556 / −0.495`（`u81 −0.484`，`F1/B1 −0.398/−0.361`），放大同席/奇迹偏置（`E1` 裸首奇迹 `19.80%`、`stay_share 78.44%`）；② `G64(c_scale=0.45)` 自蒸馏令 `logit_span` 从 `19.65` 塌缩至 `7.66 / 7.85`、熵由 `0.365` 翻倍至 `0.845 / 0.826`（`10` 模最平），在同等 `c_eval = 0.45` 下使 `σ(Q)` 与 Gumbel 噪声相对 logit 放大 `2.5×`，触发 `29%–40%` 高否决率；③ `E1` 完全截断主干价值反传弱于 `E2`（`0.08` 纯 `SP` 回流）。**正式裁决**：接受 `3b-5-fix5` 封存结项，`E1` 与 `E2` 均不晋级，继续保留 `3b-2 u81` 为官方主候选并维持暂停 70 分钟长训，呈报用户裁决下一步同根归因与诊断方向。

##### 5.3.22 Phase 3b-5-cscale · 低跨度稳态网络的 `c_scale`（`0.25 / 0.30 / 0.45`）只读搜索对照（2026-12-28 已批准启动）

基于 `Phase 3b-5-fix5` 封存后的零 GPU 只读同根归因（`exp22`–`exp26` 实证：① 单边 `L_mir(SL)` 在 `u1` 具有 `+0.5137` 的巨额全局正向常数推力，叠加 `L_res_odd_SP` 对偶分量/常数偏置零惩罚，把 `value_res` 推成 `+0.16` 全局正偏，在零和搜索中对所有换手建牌施加 `−0.31` 跨回合幻觉罚分并把时代 II 跨回合 1-ply 否决率从 `32.7%`（`E2_base` / `u81`）拉爆至 `76.1%`，离线改用全量 `L_res_SP = mean_SP(0.5*(r_p²+r_m²))` + 纯 `SP_orig` 基准头即可把 `SP` 残差正偏归零至 `≈ 0.00`；② 同时，所有 `3b-5` 模型经 `G64(c_scale=0.45)` 蒸馏后 `logit_span` 均从 `u81` 的 `26` 收缩至 `8.9–10.6`（`Top1-Top2` 间隔从 `4.48` 缩至 `1.50–1.98`），导致固定 `c_scale = 0.45` 下的有效 `σ(Q)/logit_span` 相对 `u81` 被放大 `2.5–3.0×`，在 `.blue.npz` 精确树反事实下将 `c` 由 `0.45` 降至 `0.20–0.10` 可把 `E2` 时代 II `ImpVeto` 从 `24.5%` 压回 `14.1%–7.8%`），用户批准在启动 20 批 `Phase 3b-5-fix6` 之前，先在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-cscale/`** 执行零训练、纯冻结权重的 **`Phase 3b-5-cscale`** 只读搜索尺度对照，为 `fix6` 的训练 `c_train`（`G64`）与评估 `c_eval`（`G32`）锁定实证依据。

全程**零训练、零参数更新、零模型晋级（继续保留 `3b-2 u81` 为官方主候选，继续暂停 `fix6` 与 70 分钟长训）、零 BGA 访问、零新 `v12` 对局、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-fix5/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入（严禁触碰外部宿主进程；写盘后 2 秒内本容器退场复核沿用先例）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）；继续启用 `3-perf3` 评测零差底座（`P4a、P4b、P4c`，**永久禁用 `P1c`**），`relay32.cc` 仅更新发牌域白名单至本阶段专属区间并保留 `checks/new-domain.diff`。

1. **四份已封存冻结检查点（强制逐字节核对 SHA-256，零权重改动）**：
   - **`u81`**（`85` 张量，高跨度 `Span ≈ 26` 官方主候选）：`3b-2/runs/g03/u0081/state.pt`，SHA-256 `c1550aae4d2733662169866e3347f36e6a0a805b480aab6a9e5b8d9ea9b143f8`；
   - **`B1`**（`85` 张量，无 `L_mir` DC 偏置的干净低跨度 `Span ≈ 10.4` 稳态代理）：`3b-5-fix2/runs/b101/u0020/state.pt`，SHA-256 `6a4f56b5c2e02642e0f17830abb7eccc81beb09413d7c8db9bdcdd10ebdb8965`；
   - **`E2`**（`91` 张量 `V2-96-Aux-ResV`，低跨度 `Span ≈ 9.1`）：`3b-5-fix5/runs/e206/u0020/state.pt`，SHA-256 `0c5b4cc31b35f94f98a0816cb084f1da8688eb1569ca20ae825c66a3b2b30d48`；
   - **`PPO u224`**（`85` 张量，固定对手 `G32(0.10)`）：`3b-1b/runs/ppo27/u0224/state.pt`，SHA-256 `dc14499e93f6f3a949e205cf43852000073f3c4e5e014c786d00f372717aad8a`。

2. **专属全新互斥种子域（`[2026465000000, 2026465100000)`，全 7 棵工作树与含 `3b-5-fix5` 在内全部既有登记区间零冲突核验；共 `4` 考场 `26` 组、`13,312` 局，每组 `256` 副换座 = `512` 局，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）**：
   - **考场 1 · `OneStep`（100% OOD，`[2026465080000, 2026465080256)`，`9` 组 = `4,608` 局，全量原生复搜与一手漏防证明）**：
     - 基准组：`g32-u81-c45-one`（`u81 G32(0.45)`）；
     - `B1` 四档：`g32-b1-c25-one`、`g32-b1-c30-one`、`g32-b1-c45-one`、`greedy-b1-one`；
     - `E2` 四档：`g32-e2-c25-one`、`g32-e2-c30-one`、`g32-e2-c45-one`、`greedy-e2-one`。
     - 报告各档总分、一手漏防局数、四类终局、同牌配对 `G32(c) − Greedy`、`G32(c) − u81(0.45)`、`c25/c30 − c45` 及时代 II 拿蓝与 `TakenVeto / ImpVeto / Gumbel` 噪声拆解。
   - **考场 2 · `PPO u224 G32(0.10)`（`[2026465085000, 2026465085256)`，`7` 组 = `3,584` 局）**：
     - 基准组：`g32-u81-c45-ppo`；
     - `B1` 三档：`g32-b1-c25-ppo`、`g32-b1-c30-ppo`、`g32-b1-c45-ppo`；
     - `E2` 三档：`g32-e2-c25-ppo`、`g32-e2-c30-ppo`、`g32-e2-c45-ppo`。
     - 报告总分、席 0/1 得分、席 0 科学败局、席 0 `tb2` 深 1 换席跃变、双席民事败局数、同牌配对 `c25/c30 − c45` 与 `− u81(0.45)` 及时代 II 蓝牌否决统计。
   - **考场 3 · `Direct H2H vs u81 G32(0.45)`（`[2026465090000, 2026465090256)`，`8` 组 = `4,096` 局，对手恒为最强档 `u81 G32(0.45)`）**：
     - `u81` 自测锚点（`2` 组）：`g32-u81-c25-u81`、`g32-u81-c30-u81`（检验降 `c_eval` 对高跨度 `u81` 自身的得失）；
     - `B1` 三档（`3` 组）：`g32-b1-c25-u81`、`g32-b1-c30-u81`、`g32-b1-c45-u81`；
     - `E2` 三档（`3` 组）：`g32-e2-c25-u81`、`g32-e2-c30-u81`、`g32-e2-c45-u81`。
     - 报告总分、四类终局净胜（军事/科学/政治/民事）、时代 I/II/III 蓝牌差、时代 II 裸首/实选拿蓝与 `TakenVeto / ImpVeto` 拆解及同牌配对 `c25/c30 − c45`。
   - **考场 4 · 低跨度稳态 `G64` 教师尺度探针（`[2026465095000, 2026465095256)`，`2` 组 = `1,024` 局，直接服务 `fix6` 训练 `c_train` 选档）**：
     - `g64-b1-c25-b1c45`（`B1 G64(0.25)` 对 `B1 G64(0.45)`）与 `g64-b1-c30-b1c45`（`B1 G64(0.30)` 对 `B1 G64(0.45)`）；
     - 除双席互打得分与四类终局外，基于已录搜索记录统计两席在 `G64(0.25 / 0.30 / 0.45)` 下的非强制根 `H(π_G64)`、`log-Span(π_G64)`、改进分布首选改选率（`Top1-flip%`）、实选改选率、`σ_med / M12`、平均 `ΔQ` 及时代 II 蓝牌 `ImpVeto / TakenVeto`。

3. **正确性、隐情边界与选档参考口径**：
   - 全部 `26` 组（`13,312` 局）执行全量同批序复跑（`0` 字节差）与独立 CPU `pyspiel` 重放；`OneStep` `9` 组执行全量原生复搜与漏防证明。
   - 补验新增尺度与组合的隐情边界（`2,303` 对隐情零差与 `72/72` 正对照）：至少覆盖 `B1 G32(0.25 / 0.30)`、`B1 G64(0.25 / 0.30)`、`E2 G32(0.25 / 0.30)`（`u81`、`B1 0.45` 与 `E2 0.45` 已在前序封存通过，可一并列明指纹参照）。
   - **本轮为纯决策探针，不设晋级门槛**；报告须清晰对比 `c = 0.25`、`0.30`、`0.45` 在 `B1` 与 `E2` 下的三考场综合表现与 `B1 G64` 教师质量（尤其是否保持 `OneStep` 零漏防、是否收窄 `G32 − Greedy` 负差、是否压低 `PPO` 与 `u81` 的时代 II 蓝牌否决与民事失分、以及 `G64` 互打与改选率是否健康），给出 `fix6` 推荐的 `(c_train, c_eval)` 组合待用户裁决。

4. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 对局前须先向「训练监督」发简明 `question` 核对 7 树互斥清单（含 `3b-5-fix5` 在内全部既有区间与 `[2026465000000, 2026465100000)` 零冲突）、4 份冻结检查点 SHA-256、`relay32` 发牌域 `new-domain.diff`、隐情校验矩阵及 `26` 组参数配置。
   - 完成后封存 `phase3-search/3b-5-cscale/README.md`（含 4 考场 26 组完整结果与配对区间、时代 II 拿蓝与否决拆解、`B1 G64` 教师统计、`(c_train, c_eval)` 推荐建议及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 `Phase 3b-5-fix6` 或任何训练。

> **Phase 3b-5-cscale 验收结项与复核结论（2026-12-29）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-cscale/`，`evidence.sha256` 共 `846` 项 / `6,000,797,776` 字节，SHA-256 `449e273a42a87ca24d1c4a1bdd1eee12957e6c382007e85bf8018506d4bcd7e8`；`results/benchmark.json` 摘要 `5b26cb63336bf8c1b9d61189699dad79e2b24a1c6bad23ee0c98ba87a4c3971c`；独立实测 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify`（`56.43 s`、`visible_devices = void`、`1` 线程、`0.997` 核、`26` 组、`86` 配对、`34,344` 区间、`7,680,000` 次抽样、`empty = 0 / partial = 0`、全项 `max_diff = 1.421e-14`、`fsum_mean ≤ 5.33e-15`、`interval ≤ 1.22e-14`、`per_game / group_sums = 0`）全部通过；核查 `checks/scale.diff`（获批 `2` 行尺度白名单）、`checks/sample03/correction.diff`（`a0[ind]` 索引修正）、`checks/summary01/correction.diff`（主/对手模拟数分列）、`checks/read01/correction.diff`（矩阵归约核验 + `math.fsum` + 逆序复算）、`checks/retry.diff`（重跑后缀）及 `checks/workspace.json`（23:05 并发宙斯 PHP 修复 `2` 文件隔离后内存复原 `start-diff = 92ab26ba670b`、`outside_two_byte_diff = 0`），均未影响任何原轨迹、对局或统计；主仓 `HEAD = 8cb5e749cb2a6a24fbc3c62daac729fb91292827`、规格 SHA-256 `f9d021c035ce96d61c820b0c192d5266dd808646049abb497bafe57ae0c71828`、`7` 棵工作树与 `464` 既有区间互斥及 `51` 份前序封存均未变）。工程验证：`29` 个有效 GPU 窗口均走原 6 项基线（两份 ComfyUI 增补凭据均未启用，有效增补窗 `0` 个；`play20c/d` 窗内异常立即隔离并由 `play20e` 同域重跑），`P0` 严格 FP32、单捕获流、活动显存漂移 `0` 字节、零非有限/OOM/重试、本窗峰值 `13.50` 核（`< 16` 核硬限）；`6` 个新增尺度组合各通过 `2,303` 对隐情零差与 `72/72` 正对照；`26` 组 `13,312` 局（`1,535,771` 玩家步、`3,785,525` 机会步、`42,344,704` 次模拟）全量同批序复跑 `5,181,823,604` 字节零差且独立 CPU `pyspiel` 重放零差，`OneStep` 原生复搜 `247,074` 步（`176,672` 根证明）、建蓝与 `G64` 精确树根重建 `219,438` 根全过。核心实证结论：① **`B1 G64` 教师尺度**：`0.25` 与 `0.30` 对同网 `0.45` 仅得 **`43.55% [39.65%, 47.46%]`**（军 `−27`、民 `−39`）与 **`43.16% [39.45%, 46.88%]`**（军 `−28`、民 `−32`），区间上界均严格低于 `50%`，`Top1-flip` 由 `21.62%` 降至 `16.08% / 17.67%` 而实选改选率维持 `~27%`（`26.90% / 26.94% / 27.67%`），平均 `ΔQ` 下降 `0.0060 / 0.0032`；② **`G32` 三考场表现**：`B1 / E2` 两网三场等权均值依次为 `59.49% (0.25)`、`60.25% (0.30)`、**`62.04% (0.45)`**（`0.25 − 0.45 = −2.56 pp [−4.64, −0.44]` 显著更差；单网 `B1 61.52% / 61.91% / 62.96%`、`E2 57.45% / 58.59% / 61.13%` 均以 `0.45` 居首；`u81` 自测 `0.25 / 0.30` 对 `0.45` 仅 `45.41% / 48.05%`）；`OneStep` `7` 个开搜组 `3,584` 局全零漏防（`B1/E2` 贪婪漏防 `14 / 3` 局）；`PPO` 与 `u81` 全部 `8` 组低尺度对照民事败局均**反增**（`+15` 至 `+30` 局）；③ **关键机制发现（Gumbel 噪声抵消效应）**：降 `c_scale` 确能压低改进分布的 `ImpVeto`（如 `E2 vs u81` 降 `7.64 pp [−11.66, −3.69]`、`B1 G64` 降 `6.08 pp [−9.50, −2.64]`），但低跨度网络上同步削弱 `σ(Q)` 相对固定 `Gumbel(0, 1)` 噪声的信噪比，导致 Gumbel 净流出反向激增（如 `+6.64 pp [+2.65, +10.60]`），`TakenVeto` 几乎不变（`−0.99 pp` 跨零）且实战净亏。**正式裁决**：接受 `3b-5-cscale` 封存结项；**后续 `Phase 3b-5-fix6` 维持统一 `c_train = 0.45` 与 `c_eval = 0.45`**（不再下调搜索尺度），继续保留 `3b-2 u81` 为官方主候选，暂停 `fix6` 与 70 分钟长训，呈报用户裁决 `fix6` 配方与门槛。

##### 5.3.23 Phase 3b-5-fix6 · 全量 `L_res_SP` 消除残差常数偏置与纯 `SP_orig` 基座净化 20 批双臂验证（`F10` vs `F8`，`c = 0.45`，2026-12-29 已批准启动）

基于 `Phase 3b-5-fix5` 封存后零 GPU 同根归因与离线熔炉（`exp22`–`exp26` 实证：① 单边 `L_mir(SL, -z)` 在 `u1` 具有 `+0.5137` 的正向常数推力，叠加 `fix5` 中 `L_res_odd_SP` 对偶分量/常数偏置零惩罚，把 `value_res` 推成 `+0.163 ± 0.021` 全局正偏，在零和搜索中对所有换手建牌施加 `−2c ≈ −0.31` 跨回合幻觉罚分，直接把时代 II 跨回合 1-ply 否决率由 `32.7%`（`E2_base` / `u81`）拉爆至 `76.1%`；② 将 `L_res_odd_SP` 升级为全量 **`L_res_SP = mean_SP(0.5*(r_p² + r_m²))`** 并移除 `base.value` 上的 `SP_pub` 下拉偏置（纯 `0.20 SP_orig`）后，离线熔炉 `exp26` 中 **`F10 (w_even = 0.00)`** 与 **`F8 (w_even = 0.08)`** 同时将 `SP` 残差常数偏置从 `+0.101` 压回 `−0.001 / +0.001`、跨回合 1-ply 蓝牌 `ΔV` 从 `−0.161` 修复至 `−0.092`（优于 `u81 −0.120`）、`OneStep gap = +0.086 / +0.082`、`PPO 4/5 gap = −0.037 / −0.026`、`R5_b = −0.625`、`v12 gap = −0.019`，且 `F10` 彻底消除 `cos(pub, even) = −0.98` 梯度内耗）以及 **`Phase 3b-5-cscale`（`§5.3.22`，`13,312` 局）** 对搜索尺度的明确裁决（维持 **`c_train = 0.45`** 与 **`c_eval = 0.45`**），用户已批准在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix6/`** 搭载 `3-perf3` 纯工程零差底座启动双臂 20 批验证 **`Phase 3b-5-fix6`**（**`F10`** vs **`F8`**）。

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为官方主候选，待复核通过后另行裁决）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-cscale/`）及 `3b-1/` 停机目录、严禁 `git commit`**；沿用原 6 项宿主 GPU 基线准入（严禁触碰外部宿主进程；写盘后 2 秒内本容器退场复核沿用既定先例）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`cgroup ≤ 16.0`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；引擎固定 `8cb5e749cb2a6a24fbc3c62daac729fb91292827`（`schema 1 / action 1 / state 11`）；继续启用 `3-perf3` 零差底座（常驻多批训练启用 `P1a、P1b、P2、P3`，启动时核验设备与锁页余量；盲测启用 `P4a、P4b、P4c`；**永久禁用 `P1c`**；全部 `3-perf3` 既有 C++ 扩展与 `attn22` cubin 保持不变，仅更新发牌域白名单并保留 diff）。

1. **专属全新互斥种子域（`[2026465100000, 2026465200000)`，全 7 棵工作树与含 `3b-5-cscale` 在内全部既有登记区间零冲突核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`F10` 与 `F8` 完全同源发牌与机会流）：**`[2026465100000, 2026465110240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 **`G32(c_eval = 0.45, kOn)`**，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局：`g32h-u81-one`、`g32h-f10-one`、`greedy-f10-one`、`g32h-f8-one`、`greedy-f8-one`，均含全量原生复搜与一手漏防证明）：**`[2026465180000, 2026465180256)`**；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局：`g32h-u81-ppo`、`g32h-f10-ppo`、`g32h-f8-ppo`）：**`[2026465185000, 2026465185256)`**；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局：`g32h-f10-u81`、`g32h-f8-u81`）：**`[2026465190000, 2026465190256)`**。

2. **架构、初始化与分组优化器（严格沿用 `§5.3.21` `V2-96-Aux-ResV`，零架构漂移）**：
   - 架构与初始化完全同 `§5.3.21`：`91` 模型张量（`2` 固定缓冲 + `89` 可训练张量，`267` Adam 状态张量，总状态 `358` 张量）；无损继承 `3b-2/runs/g03/u0081/state.pt`（文件 `c1550aae...`、参数 `4076dc57...`、`step = 6,618`）全部 `85` 张量与 `249` Adam 状态张量；`base.value_res` 沿用固定初始化种子 **`20264649`**（便于与 `E1/E2` 跨轮直接对照），末层 `value_res[3].weight` 与 `value_res[3].bias` 精确零初始化为 `0.0`；开训前与 `u1` 更新前断言 `0 ULP` 等价与同牌采集逐字节一致。
   - 三组 `AdamW`（`eps = 1e-5, fused = True`，批首按 `R2` 对全部 3 组清零 `exp_avg`，保留 `exp_avg_sq` 与 `step`）完全同 `§5.3.21`：组 0（原 `83` 可训练张量）`lr_trunk(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80), wd = 0.0`；组 1（`value_res.1.weight, value_res.3.weight`）`lr_res = 4 * lr_trunk, wd = 1.0e-2`；组 2（`value_res` 其余 `4` 张量）`lr_res = 4 * lr_trunk, wd = 0.0`。

3. **精准两处目标修复与单变量双臂对照（`F10` vs `F8` 仅差 `w_even`）**：
   - **共享不变项**：`G64(64, 8, 9, kOn, c_train = 0.45, τ_root = 1.0)`；对手池 `384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`）；`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、全局梯度裁剪 `0.5`、行为核验（`≤ 5e-4`）及原全部熔断规则不变；共享策略与辅助头目标 `0.70 * distill + 0.035 * anchor + 0.06 * outcome + 0.05 * margin + 0.12 * cliff_t6`（`E0`）不变；**严禁任何 `sym_strat`、`L_mir`、`L_res_SP`、`L_res_priv` 或 `even_min` 梯度进入 `global_net`**。
   - **修复 1 · 净化纯 `SP_orig` 基准价值分支（双臂共享，彻底去除 `SP_pub` 对基座的下拉偏置）**：
     设 `sp = (group == 0)`（当前小批 `SP` 为空时以下对应项精确为 `0`），`bce(a, z) = BCEWithLogits(2a, (z+1)/2)`，`obs_pub / obs_mir` 经 `global_features` 前向均在 **`torch.no_grad()`** 下计算 `g_pub_d, g_mir_d`：
     - **`L_trunk_sp = 0.08 * mean_{SP}(bce(base.value(g_orig), z))`**（活 `g_orig` 进入 `global_net + base.value`，保留 `E2` 已验主干同步）；
     - **`L_base_det = 0.12 * mean_{SP}(bce(base.value(g_orig.detach()), z))`**（`0.00` 权重于 `SP_pub`；`base.value` 在 `SP_orig` 上总权 `0.08 + 0.12 = 0.20`）。
   - **修复 2 · 残差头全量 `L_res_SP` 消除 `+0.16` 常数偏置（对 `global_net` 与 `base.value` 均 `100%` 截断梯度）**：
     - 沿用 `b_o = base.value(g_orig.detach()).detach()`、`b_p = base.value(g_pub_d).detach()`、`b_m = base.value(g_mir_d).detach()`，与 `r_o, r_p, r_m` 相加得 `a_o, a_p, a_m`；
     - **监督校准项**：`0.12 * sym_strat_v4(bce(a_o, z)) + 0.10 * sym_strat_v4(bce(a_p, z)) + 0.14 * L_mir_v5(bce(a_m, -z))`（沿用 `fix5` 的 `sym_strat_v4` 与 `SL`-only `L_mir_v5` 桶权/下限及居中成对求和；`w_mir` 由 `0.07` 调至 **`0.14`** 以在 `0.80 L_res_SP` 强锚定下保住 `SL/SR` 四五符号校准）；
     - **全量 `SP` 零均值/零奇偶锚定 + 私密不变性正则（仅作用于 `value_res`）**：
       - **`0.80 * L_res_SP`** = **`mean_{SP}(0.5 * (r_p² + r_m²))`**（`SP` 为空时取 `0`；等价于同时以同等权重惩罚奇分量 `(0.5*(r_p−r_m))²` 与偶/常数分量 `(0.5*(r_p+r_m))²`，彻底消除 `L_res_odd_SP` 的偶空间零惩罚漏洞）；
       - **`0.40 * L_res_priv`** = `mean((r_o − r_p)²)`（全小批均值）。
   - **单变量双臂对照（仅差 `w_even`）**：
     - **臂 `F10`（`w_even = 0.00`）**：**完全关闭 `even_min` 反传**（仍离线/逐批记录公开违约率作诊断；`cos(pub, even)` 记为未定义）；
     - **臂 `F8`（`w_even = 0.08`）**：保留轻权重 **`0.08 * even_min(stack([a_p, a_m], 1), δ = 0.15)`**（分母下限 `0.05·|B|`）作单变量消融。
   - **开工前强制单测**：FP64 与 FP32 GPU 核验全部更新项（含 `L_trunk_sp (0.08)`、`L_base_det (0.12 SP_orig)`、`0.14 L_mir_v5`、`0.80 L_res_SP`、`0.40 L_res_priv`、`0.08 even_min(0.15)`、空 `SP` 及各桶下限边界、`AdamW(wd=0)` 组 0 等价性）值与梯度误差 `< 1e-7`；断言第 0 步 `0 ULP`、`g_sci6` 零差、`||g_trunk_from_res|| == 0.0`、公开核 `2,303` 对/`48+24` 正对照/对合零差及 `3-perf3` 扩展（禁 `P1c`）。

4. **三哨兵、冷恢复、17 轴 Gram、固定面板与 10 组盲测（沿用 `§5.3.21` 并增报 `SP` 残差常数偏置与时代 II 蓝牌 Gumbel 拆解）**：
   - 两臂在 **`u1, u10, u20`** 执行全量独立重采、CPU `pyspiel` 零差重放与两轮完整 `91` 张量 `17` 轴在轨 Gram 分解（`value_total = value_trunk + value_base + value_res_orig + value_res_pub + value_res_mir` 判 `< 0.70` 峰值；`res_reg = 0.80 L_res_SP + 0.40 L_res_priv` 与 `even` 单列不重复；核验 `D = 20A + R < 1e-12`、`trunk_value_proj` 与 `||g_trunk_from_res|| == 0`）；核验 `u19 → u20` 独立冷恢复 `358` 张量与状态逐字节一致、显存漂移 `0` 字节；终点 `u20` 核验 `G32/G64(0.45)` 各 `2,303` 对隐情零差与 `72/72` 正对照；逐批记录 `mean_SP(r_pub)`、`mean_SP(0.5*(r_p+r_m))`、`PPO L4/R4/L5/R5` 与五符号即胜行负估占比。
   - **固定面板与 10 组盲测**：完整复用 `3b-5-fix5` 全部 6 份 `tb2` 面板（补充 `F10 / F8 u1/u10/u20` 与 `E1/E2` 历史对照）、`ge40 4/5` 符号面板、`g32a/g64a` 旧教师诊断及 10 组盲测（`5,120` 局，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）；盲测除总分、四类终局净胜、分时代蓝牌差及民事 `V` 分离度外，完整报告时代 II 合法蓝牌 `BareBlue / TakenBlue / TakenVeto / ImpVeto / Gumbel NetOutflow` 拆解（与 `3b-5-cscale` 同口径）。

5. **事前锁定的 5 项验收门槛（含经用户批准的两项代理指标校准，对 `F10`、`F8` 分别独立判定，绝不事后放宽）**：
   1. **工程与梯度**：全程零硬熔断；`u20` 全网 `91` 张量 `max(value_total_proj) < 0.70`；对 `F8`，`u20 median(even_proj) ≤ 0.20`（`F10` 恒 `0`）；`||g_trunk_from_res|| == 0`、`u1` 第 0 步 `0 ULP` 及全部重采/CPU 重放/冷恢复/隐情/行为（`≤ 5e-4`）/显存（`0` 漂移）核验通过。
   2. **固定面板与 `4/5` 符号防作弊四联锁（`38/38` 子条件同时满足，按用户批准修订 `2a` 与 `2d` 两项旧代理线）**：
      - **锁 2a（`OneStep tb2` + `SP` 残差常数偏置锁）**：保留原 `OneStep tb2` 全部 7 项（`gap ≤ +0.15`、`0–2` 厅 `≤ +0.15`、实走 `V1` 有符号偏差与 `V1 MSE` 均显著低于 `F1` 与 `M1` 且 `|V1_bias|` 严格下降、`V0 MSE` 显著低于 `u81` 与 `M1`）；原 `stay_share ≤ 50%` 转为诊断报告（仍完整列出），其子门槛位由机制直指的 **`SP` 残差常数偏置锁** 替代——锁权终点 `u20` 在 `u20` 批 `SP`（`group == 0`）全量行上 **`|mean_SP(r_pub)| ≤ 0.03`**（另报 `mean_SP(0.5*(r_p+r_m))`、`u91-v12` 与 `u91-neural` 面板上的 `r_pub / r_mir` 作对照诊断）。
      - **锁 2b（`PPO ge40` `f1-ppo s0` `4/5` 符号，`18/18`）**：与 `§5.3.18 / §5.3.21` 完全相同。
      - **锁 2c（训练 `PPO R5/L5`，`5/5`）**：与 `§5.3.18 / §5.3.21` 完全相同。
      - **锁 2d（分布内 `v12` 与 `priv0` 双重保护，`4/4`）**：旧 `v12` 根 `V0 MSE` 改为**统计非劣门槛**——相对起点未舍入 `u81` `V0 MSE`（`≈ 0.7756`）的同发牌聚类差值 **95% CI 下界 `≤ 0.00` 且点估计 `≤ u81_V0_MSE + 0.01`**（另报未舍入点差及对 `u91 0.7387` 差作诊断）；其余三项严格不变（`−0.20 ≤ v12 gap < 0.00`、`u91-v12 |mean(V0 − U0)| ≤ 0.095`、`u91-neural |mean(V0 − U0)| ≤ 0.135`）。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy`）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`（单列双席总分与民事败局数）。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类终局净胜、各时代蓝牌差及时代 II 拿蓝与 `TakenVeto / ImpVeto / Gumbel` 拆解）。
   - **选臂规则**：`0/2` 通过 → 维持 `u81` 暂停长训；`1/2` 通过 → 推荐通过臂供用户复核放行 70 分钟 `Phase 3b-5`；`2/2` 同过 → 优先取在（`OneStep`、`PPO`、`u81` 互打、`PPO ge40 5` 符号校准）四项严格占优者，否则按三盲测考场等权均值排序并同时呈报待用户最终裁决。

6. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对 7 树互斥清单（含 `3b-5-cscale` 在内全部既有区间与 `[2026465100000, 2026465200000)` 零冲突）、`V2-96-Aux-ResV` 第 0 步 `0 ULP` 与 `||g_trunk_from_res|| == 0` 断言、分组 `AdamW` 等价与全部新损失（含 `0.12 SP_orig`、`0.14 L_mir_v5`、`0.80 L_res_SP`、`0.08 even_min(0.15)`）FP64/FP32 `< 1e-7` 单测、`3-perf3` 锁定扩展（禁 `P1c`）及修订后的 `2a / 2d` 判据与 17 轴 Gram 口径。
   - 完成后封存 `phase3-search/3b-5-fix6/README.md`（含 `F1..E2` 与 `F10/F8` 全景表、五项门槛逐项判定、固定面板与 `SP` 残差常数偏置/蓝牌拆解、10 组盲测与四类终局拆解，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 70 分钟 `Phase 3b-5` 或替换 `u81`。

> **Phase 3b-5-fix6 验收结项与复核结论（2026-12-29）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix6/`，`evidence.sha256` 共 `1,488` 项 / `5,401,499,922` 字节，SHA-256 `5b54fe79abf20c158a943431f778ac83e6faf1bb54e3974880bc7ae826e9bed2`；`results/benchmark.json` 摘要 `1bbca14a58f4f6763c684e4742b5f04d8b81736d03d0fd63fa24b41ff6ec2f5f`；独立实测 `sha256sum --quiet -c`、`python3 -B seal.py verify`（`10.96 s`，`max_diff ≤ 8.53e-14`）与无 GPU 只读容器 `./analysis/readonly verify`（`122.92 s`、`visible_devices = void`、`1` 线程、`passed = {"F10": 1, "F8": 2}`、`506,181` 区间、`976,504` 节点、`20,480` 训练局、`5,120` 盲测局、主统计 `max_diff ≤ 8.53e-14`、`raw = 0 / metrics = 0`）全部通过；核查 `checks/scope00/correction.diff`、`checks/load12.diff`（获批 `≤ 12` 核纯正确性入口、`profile == 'six'`、`clock_eligible = false`）、`checks/concurrent/receipt.diff` 与 `checks/rebuild-diff.json`（并发 5 提交 `8cb5e749 → 406d1190` 隔离、内存复原 `48,117 B` 原差异零差、冻结引擎 `8cb5e749` 未变）、`checks/gram-supplement.diff`、`checks/join01/correction.diff` 与 `checks/chart01/correction.diff`，均未改变任何训练配方、成绩或判据；规格 `2b5ff3e9`、`7` 树 `469` 区间与 `52` 份前序清单核验通过）。工程验证：有效 40 批（`F10 1,113.44 s / F8 1,005.11 s`，全标 `clock_eligible = false`）、`2` 次外部 GPU 整窗隔离与 `6` 次 CPU 超限批隔离均留证且 `17` 个重叠批逐字节零差、`6` 哨兵 `3,072` 局与 `5,120` 局盲测同批序及 CPU 重放零差、`D = 20A + R ≤ 3.55e-15`、残差主干回流严格 `0.0`、活动显存 `6,503,363,072 B`（`0` 漂移）、峰值 `15.2476` 核。事前五项门槛判定：**`F10` 通过 `1/5`（仅过 PPO 席 0），`F8` 通过 `2/5`（过 OneStep 与 PPO 席 0），`0/2` 晋级**：① 工程梯度双臂 `FAIL`（`u20 max(value_total_proj) = 0.9994 / 1.2645 > 0.70`，`7/30` 与 `18/30` 块越线，系 `0.14 L_mir` 与 `0.80 L_res_SP` 在残差头内 `60/60` 步剧烈反向对冲 `cos = −0.976 / −0.954`、`mir_relative_norm` 飙至 `0.789 / 1.109` 所致）；② 校准 `FAIL`（`F10 36/38`、`F8 35/38`：`F10` 成功压回 `u20 SP r_pub = +0.0193 ≤ 0.03`、`u91-neural/v12 r_even = −0.0026 / +0.0016`，`F8` 为 `+0.0351 > 0.03`；两臂 `2b` `18/18` 与新 `2d` `4/4` 全过，但 `2c` 训练 `PPO R5` 偏差 `−0.8689 / −0.9395` 对 `F1/M1` 改善均跨零且即胜负估 `148/160`、`154/165` 未变）；③ `OneStep G32(0.45)`：`F10 FAIL`（`77.93%`，对 `u81 −6.25 pp [−10.35, −2.15]`）、`F8 PASS`（`81.45%`，`−2.73 pp [−6.84, +1.37]`），均 `0` 漏防；④ `PPO` 席 0 双臂 `PASS`（科学负 `72 → 58 / 69` 局、跃变 `−0.0977 / −0.1421`；双席得分 `F10 64.94%` 显著高于 `F8 58.59%`，`−6.35 pp [−12.11, −0.59]`，但双席民事败局仍从 `50` 增至 `87 / 106`）；⑤ `H2H vs u81 G32(0.45)` 双臂 `FAIL`（`F10 38.67% [34.57%, 42.58%]`，军 `+36` 政 `−41` 民 `−111`；`F8 39.36% [35.06%, 43.55%]`，军 `+38` 政 `−29` 民 `−118`；`F10` 虽在民事局恢复了时代 II `BareBlue 44.79% ≈ u81 44.91%` 与时代 II 末蓝牌差 `−0.057` 跨零，但搜索 `ImpVeto` 仍高达 `19.39% / 25.95%` vs `u81 6.97% / 5.67%`）。**正式裁决**：接受 `3b-5-fix6` 封存结项，`F10` 与 `F8` 均不晋级，继续保留 `3b-2 u81` 为官方主候选并维持暂停 70 分钟长训，进入同盘面只读归因后由用户裁决下一步方向。

##### 5.3.24 Phase 3b-b0 · 冻结 `u81` 离线信念网络可预测性探针（`M0..M4`，纯机器封存语料，2026-12-29 已批准启动）

在暂停 `Phase 3b-5` 调参并维持 **`3b-2 u81`** 为现役官方主候选的背景下，用户批准启动低成本、正交的纯离线探针 **`Phase 3b-b0`**（独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-b0/`**），先在不修改 C++ 引擎、不改动 `u81` 权重、不开新对局的前提下，严格定量验证 Seven Wonders Duel（Base + Pantheon + Agora）中两类可推断隐藏目标——**时代 I 未知已放置神祇**与**对手未触发隐藏阴谋**——在同分布与跨对手留出集上是否具备超越静态选牌偏好的真实条件可预测性，以此作为是否立项 `Phase B1`（改造 `DuelBeliefSampler` 为信念引导条件采样并做 `u81 G32` 搜索对照）的硬止损依据。

全程**零新开对局（零新增发牌域）、零 BGA 访问（`3b-2-bga` 开发集仅存行动前信息态、无暗牌真值，本轮 100% 仅使用既有机器封存日志）、零 `u81` 权重更新或晋级、零主仓跟踪文件修改、严禁修改任何前序封存（`phase0/` 至 `phase3-search/3b-5-fix6/`）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程**；冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`schema 1 / action 1 / state 11`），主仓现行 `HEAD` 与冻结引擎按 `3b-5-fix6` 隔离凭据范式独立钉住；冻结特征提取基座固定 **`3b-2/runs/g03/u0081/state.pt`**（SHA-256 `c1550aae4d2733662169866e3347f36e6a0a805b480aab6a9e5b8d9ea9b143f8`，参数 `4076dc57...`，`85` 张量）；按用户批准沿用原 **6 项宿主 GPU 基线门禁**（零 PID 例外、GPU 预检峰值 `≤ 15%`）、**外部 CPU `≤ 12.0` 核纯正确性口径**（超 `3.5` 核窗均显式标记 `clock_eligible = false`，耗时表中空载与受载分列）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试。

1. **纯机器封存语料与严格发牌互斥划分（零新对局、零 `PPO / OneStep / v12` 训练污染）**：
   - **训练 / 验证集（100% 纯神经 `G64` 自博弈 `SP` 对局，仅取每批槽位 `0..383`）**：
     - 合并 `3b-5-pilot/runs/f101/u0001..u0020/trajectory.npz`（`7,680` 局 `SP`，`7,680` 独立发牌）与 `3b-5-fix2/runs/b101/u0001..u0020/trajectory.npz`（`7,680` 局 `SP`，`7,680` 独立发牌），合计 **`15,360` 局 `SP`（`15,360` 个独立发牌）**，通过冻结 `pyspiel` 逐步重放 `actions[offsets[g]:offsets[g+1]]` 核验全部到达终局；
     - 严格按 `root` 发牌编号确定性划分为 **`80%` 训练集（`12,288` 副）** 与 **`20%` 验证集（`3,072` 副）**（同局双席全部留在同一集合，零跨侧泄漏）。
   - **4 套严格互斥的留出测试集（合计 `4,096` 局，与训练/验证集及彼此间发牌 `root` 零重叠）**：
     - **`T1`（同分布 · `u81 vs u81`）**：`3b-5-cscale/runs/play17c/g32-u81-c25-u81.json` + `play18c/g32-u81-c30-u81.json`（`1,024` 局 / `256` 副牌 `[2026465090000..2026465090255]`，双席均评估）；
     - **`T2`（跨对手 OOD · `u81 vs PPO u224`）**：`3b-5-cscale/runs/play10c/g32-u81-c45-ppo.json` + `3b-5-fix6/runs/play06/g32h-u81-ppo.json`（`1,024` 局 / `512` 副牌，主报 `u81` 视角预测对手 `PPO` 暗牌）；
     - **`T3`（跨对手 OOD · `u81 vs OneStep`）**：`3b-5-cscale/runs/play01/g32-u81-c45-one.json` + `3b-5-fix6/runs/play01/g32h-u81-one.json`（`1,024` 局 / `512` 副牌，主报 `u81` 视角预测对手 `OneStep` 暗牌）；
     - **`T4`（强规则专家 OOD · `u81 vs Strategist v12`）**：`3b-2/runs/swift02/g32-end-v12.json` + `g64-end-v12.json`（`1,024` 局 / `256` 副牌 `[2026460520000..2026460520255]`，主报 `u81` 视角预测对手 `v12` 暗牌）。

2. **预测目标定义、合法掩码与零泄漏硬门禁**：
   - 仅保留行动方非强制决策（`len(legal_actions) > 1`）且存在至少一个预测目标的样本；引擎真值**严格仅作离线标签**，任何特征不得读取行动方未知身份：
     - **任务 D（时代 I 未知已放置神祇）**：针对每个 `zone == kPantheon` 且 `(known_to & (1 << viewer)) == 0` 的暗神槽位，仅在该槽位**公开已知神话派系**的未见合法候选池 $P_D$（平均 `2.7–2.9` 张；剔除 $|P_D| = 1$ 的必然槽位并单列计数）上做掩码归一化交叉熵；
     - **任务 C（对手未触发隐藏阴谋）**：针对全部 `zone ∈ {kPlayerArea, kConspiracyFoundation}`、`owner == 1 - viewer`、`(flags & kTriggered) == 0` 且 `(known_to & (1 << viewer)) == 0` 的对手阴谋，在当前行动方全部未见合法阴谋池 $P_C = \{c \in 1..16 : (\text{known\_to}[c] \ \& \ (1 \ll \text{viewer})) == 0\}$（平均 `~15.2` 张）上做掩码归一化预测；**强制分列报告未准备阴谋（`C_unprep`）、已准备阴谋（`C_prep`）与合并（`C_all`）**，并单列对手持 `k = 1` 张（主占比 `> 93%`）与 `k ≥ 2` 张（精确无放回/边缘化口径在开工前锁死，确保 `M0` 均匀基线解析精确）。普通金字塔建筑暗牌不纳入本轮目标。
   - **开工前强制信息边界门禁**：在既有 **`2,303` 对双座隐情换位夹具**（`phase0/admission/proof/hidden.jsonl.gz`）与 **`72` 组正对照**（`48` 公开 + `24` 私密）上，验证全部特征提取器与 `M0..M4` 模型对未知暗牌置换满足 **`max_abs_diff == 0.0`**（零泄漏），且公开/合法私密线索变化能触发对应响应。

3. **5 档轻量模型阶梯（严禁窥视 `T1..T4` 调参，早停与温度校准仅用 Val 集）**：
   - **`M0`（均匀规则先验）**：候选池 $P$ 上精确均匀分布 $1 / |P|$，对应当前 `DuelBeliefSampler` 规则基线；
   - **`M1`（静态经验边际先验，防虚高核心基线）**：仅用训练集卡片频次（加轻度平滑 $\alpha = 1.0$）在当前合法候选池 $P$ 上掩码重归一化，用于剥离“只背神经对手静态选牌偏好”的假收益；
   - **`M2`（冻结 `u81` 实体图局面 MLP）**：提取冻结 `3b-2 u81` 的 `384` 维图表示 `g`（任务 D 拼接神殿槽位索引与派系嵌入，任务 C 拼接准备状态/持有张数标志），经 2 层轻量 MLP 输出候选 logits 并按 $P$ 掩码归一化；
   - **`M3`（冻结 `u81` 图表示 + 结构化可见历史 MLP）**：在 `M2` 基础上仅从行动方 `visible_history[viewer]` 确定性提取结构化历史线索——含对手放置各神殿槽位时的进度/槽位偏好、抽阴谋后公开的**余牌放顶/放底方向**、准备时机、**准备后经历若干回合却未触发的负证据计数**及未触发期间曾满足的典型公开盘面条件（全量通过 `2,303` 对零泄漏测试）；
   - **`M4`（轻量可见事件序列编码器）**：对行动方完整可见事件序列 `visible_history[viewer]` 使用轻量 GRU 或 2 层小型 Transformer 编码后与冻结 `u81` `g` 融合，检验端到端序列建模相对手工历史摘要 `M3` 在跨对手 OOD 集上的净增益。

4. **统计口径与 `Phase B0 → B1` 硬止损闸门**：
   - 全部 4 套测试集统一采用 **`PCG64 20261216`、`10,000` 次按原始发牌 `root` 聚类 Bootstrap** 报告双侧 95% 区间（保留同发牌换座同簇），按「任务 D / `C_unprep` / `C_prep` / `C_all` × `T1 / T2 / T3 / T4`」完整输出：每张牌 **NLL**（nats 与 bits）、相对 **`M0`** 与相对 **`M1`** 的 **`b_gain`**（正值表示更优）、**Top-1 / Top-3 命中率**、**10 桶 ECE**、**Brier 分数**、**支撑集崩塌率**（真实暗牌被赋概率 `< 0.01` 与 `< 0.02` 的占比），以及模拟安全平滑 `(1 − ε)·p + ε·p_uniform`（`ε = 0.10`）后的 NLL 与崩塌率；同时另列 Val 集拟合温度校准后的条件指标。
   - **进入 `Phase B1`（冻结 `u81 G32` 信念引导条件采样对照）的事前硬门槛**：
     1. 工程与零泄漏全过：`2,303` 对隐情换位 `max_abs_diff == 0.0`、训练集与 `T1..T4` 发牌交集为空、全量重放与无 GPU 只读复算误差 `< 1e-12`；
     2. **跨对手真实条件推理过线**：由 Val 选出的最优神经模型（`M2 / M3 / M4`）在至少 **3/4 测试集（且含 ≥ 2 个跨对手 OOD 集 `T2 / T3 / T4`）** 上，相对 **`M1`（静态边际先验）** 取得统计显著的 `b_gain_vs_M1 > 0`（95% 聚类 CI 下界 `> 0`）；
     3. **阴谋任务实战可用性**：在 `C_all`（或 `C_prep`）上至少 **2 个跨对手 OOD 集**相对 `M1` 提升达到工程有意义幅度（`b_gain_vs_M1 ≥ +0.05 nats`，即约 `+0.07 bits`），且 `ECE ≤ 0.05`、原始或 `ε = 0.10` 平滑后支撑集崩塌率（`p_true < 0.01`）`≤ 2.0%`；
     4. 若未达上述硬门槛，则判定信念网络在 7WD 当前阶段收益不足，**在 B0 干净结项止损，不修改 `DuelBeliefSampler` 或启动 B1**。

5. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发简明 `question` 核对：语料清单与 `Train / Val / T1..T4` 发牌零重叠校验、任务 D 与任务 C（含 `k ≥ 2` 精确口径与 `M0/M1` 解析基线）数学定义、`2,303` 对隐情零差与 `72` 正对照全过回执、`u81` 检查点与冻结引擎 `8cb5e749` 并发 `HEAD` 隔离凭据，以及 `M2 / M3 / M4` 参数量与 `6` 项 GPU / `≤ 12` 核 CPU 门禁配置。
   - 完成后封存 `phase3-search/3b-b0/README.md`（含 4 套件 × 4 任务 × `M0..M4` 完整指标与配对区间、跨对手泛化矩阵、支撑集崩塌与 `ε = 0.10` 平滑诊断、B0→B1 硬门槛逐项判定及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不修改 `DuelBeliefSampler`、不动 `u81` 或启动 `Phase B1`。

> **Phase 3b-b0 验收结项与复核结论（2026-12-29）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-b0/`，`evidence.sha256` 共 `570` 项 / `5,738,159,124` 字节，SHA-256 `8bd62b6aaa8829fb0f15a9950353821aa5527c37d926ad12a7e97de86c4f76f4`；`results/benchmark.json` 摘要 `7633f09bb6c6662d097a36bf7c8dbb7895c7102f6c2238a8b95f10113b676553`；独立实测 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify`（`65.66 s`、`no_gpu = true`、`19,456` 局 / `7,837,460` 步 / `691,113` 决策 / `856,575 D + 332,005 C` / `24,190` 区间、`max_abs_diff = 2.665e-15`、`gates = {engineering: true, conditional: false, conspiracy: false, qualify: false}`）全部通过；核查 `checks/fit21/entry.diff`（关闭 autograd 多线程复用同线程 cuBLAS 工作区，暖态 `34,603,008 B` 零漂移、冷态归零，且 `fit24` 与隔离 `fit21/fit22` 8 轮摘要及最优权重/`val.npy` 逐字节零差）、`checks/concurrent/ui01`（并发 13 个本地 UI/工具文件隔离、冻结引擎 `8cb5e749` 与 `52` 份前序封存未变）、`checks/select01/correction.diff`、`checks/join01/*.diff` 与 `checks/publication/changes.diff`，均未改动训练目标、模型架构或门槛；零新对局、零 BGA、零 `u81` 修改、零提交）。**事前三项门槛仅通过 `1/3`（工程通过，条件预测与阴谋实用性双双未过）**：Val 合并逐牌原始 NLL 选中 **`M4` 第 4 轮（`1.29721`）**，其相对 `M1` 合并 `D + C_all` 增益在 `T1 (u81)` 为 `+0.21832 [+0.19697, +0.23980]`（其中 **`96.68%` 来自神祇 D**，`C_all` 仅 `+0.02459` 跨零），但在三个跨对手 OOD 集上全为负值：**`T2 (PPO) −0.01168 [−0.04431, +0.02004]`、`T3 (OneStep) −0.35518 [−0.42171, −0.28943]`、`T4 (v12) −0.17638 [−0.22865, −0.12448]`**（显著正向 `1/4`、跨对手 `0/3`），且三套 OOD 上 `M1/M2/M3/M4` 的合并 NLL 点值全部劣于均匀规则先验 **`M0`**（`M4` 对 `M0` 依次为 `−0.112 / −0.707 / −0.347 nats`）；阴谋门槛在 `C_all` 与 `C_prep` 均过 **`0/3`**（`C_prep` 在 `T2/T3/T4` 虽相对 `M1` 均正向，但相对 `M0` 全为负且原始 ECE 高达 `8.37% / 12.25% / 7.24% > 5%`、`T3` 平滑后崩塌率 `2.59% > 2%`）。**正式裁决**：接受 `3b-b0` 封存结项，**按 §5.3.24 止损于 B0，不立项 B1、不改动 `DuelBeliefSampler`**，继续维持 **`3b-2 u81`** 为官方现役主候选并停机等待用户裁决下一主线方向。

##### 5.3.25 Phase 3b-5-fix7 · 硬门控残差价值 `Gated-ResV`（`G2` vs `G3`，`max_sci ≥ 2 / 3`，20 批单变量验证，2026-12-29 已批准启动）

在 `Phase 3b-b0` 干净止损结项后，用户批准回到 `Phase 3b-5` 主线修复 `3b-5-fix6` 暴露的三项耦合根因。基于封存后的零 GPU 只读归因与离线熔炉（`exp27`–`exp29` 实证：① `fix6` 中无门控 `value_res` 在占 `g32h-f10-u81` **`97.35%`** 的零科学步（`my_sci ≤ 1 & op_sci ≤ 1`）上同时受 `0.80 L_res_SP` 与 `0.14 L_mir` 拉扯，一方面造成 `60/60` 步 `cos(mir, res_reg) = −0.976` 梯度内耗将 `u20 max(value_total_proj)` 推爆至 `1.00 / 1.26 > 0.70` 并卡死 `PPO R5` 修复（`−0.869 / −0.940`），另一方面迫使残差退化为与基座反向的零均值反经济斜率 `corr(r, B) = −0.612`，恶化时代 II MSE（`0.7145 → 0.7301`）与跳过蓝牌 1-ply `ΔV`（`−0.1016 → −0.1569`），在 20 批自博弈采集期持续毒化 `G64` 教师并导致 `H2H vs u81` 民事净负 `111/118` 局；② `exp28` 实测 `F10_base`（纯 `0.20 SP_orig` 基座）在 `u91-v12`（`Gap = −0.0819`, `V0 MSE = 0.7318`）、`OneStep tb2`（`Gap = +0.1173`）与时代 II 民事估分上均健康干净；③ `exp29` 在真实封存 `f10` 轨迹上实测引入对称硬门控 `m = 1[max(my_sci, op_sci) ≥ T]`（`T ∈ {2, 3}`）并将残差监督与正则全部收缩到 `m == 1` 子空间后，梯度内耗彻底反转（`cos(mir, reg)` 从 `−0.716` 翻正至 `+0.198 (T=2) / +0.625 (T=3)`），`gVal` 降至 `0.306`（`T=2`）与 `~0.41`（`T=3`），`SP` 残差 `r_pub` 降至 `+0.0018 / +0.0005` 且在 `97.35% (T=2) / 99.6% (T=3)` 民事步与 `98.9% / 100.0%` `u91-v12` 步上严格 `r ≡ 0.0`（`0 ULP`），同时 `OneStep tb2`（`V1 bias +0.835 → +0.632 / +0.744`）、`PPO 4/5 符号`（`V1 bias +0.717/+0.941 → +0.525/+0.749` 与 `+0.508/+0.740`）及留出 `u15 PPO R5`（`−0.718 → −0.563 / −0.556`）全面改善），启动独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix7/`** 的单变量双臂 20 批验证 **`Phase 3b-5-fix7`**（**`G2`** vs **`G3`**）。

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为官方主候选，待复核通过后另行裁决）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-b0/`）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程**；冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`schema 1 / action 1 / state 11`），主仓现行 `HEAD 406d1190` 与脏区沿用 `3b-5-fix6 / 3b-b0` 隔离凭据范式独立钉住（若并发工作区再次变化立即停机复核）；资源与精度门禁为原 **6 项宿主 GPU 基线**（零 PID 例外、预检 GPU `≤ 15%`；允许已写盘后 2 秒内本容器退场核对与遇外部 GPU 干扰时 5 批预定批界冷恢复）、用户已批准的**外部 CPU `≤ 12.0` 核纯正确性口径**（超 `3.5` 核窗统一标 `clock_eligible = false` 且耗时表空载/受载分列）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；继续启用 `3-perf3` 纯工程零差底座（常驻多批训练启用 `P1a、P1b、P2、P3`，盲测启用 `P4a、P4b、P4c`，**永久禁用 `P1c`**，仅更新发牌域白名单并保留 diff）。

1. **专属全新互斥种子域（`[2026465200000, 2026465300000)`，全 7 棵工作树与含 `3b-5-fix6` 在内全部既有登记区间零冲突核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`G2` 与 `G3` 完全同源发牌与机会流）：**`[2026465200000, 2026465210240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 **`G32(c_eval = 0.45, kOn)`**，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局：`g32h-u81-one`、`g32h-g2-one`、`greedy-g2-one`、`g32h-g3-one`、`greedy-g3-one`，均含全量原生复搜与一手漏防证明）：**`[2026465280000, 2026465280256)`**；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局：`g32h-u81-ppo`、`g32h-g2-ppo`、`g32h-g3-ppo`）：**`[2026465285000, 2026465285256)`**；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局：`g32h-g2-u81`、`g32h-g3-u81`）：**`[2026465290000, 2026465290256)`**。

2. **硬门控残差架构 `V2-96-Aux-GatedResV`、初始化与分组优化器（零张量数目变化，CUDA Graph 原生兼容）**：
   - 严格沿用 `§5.3.23` 的 `91` 模型张量（`2` 固定缓冲 + `89` 可训练张量，`267` Adam 状态张量，总状态 `358` 张量）、无损继承 `3b-2/runs/g03/u0081/state.pt`（文件 `c1550aae...`、参数 `4076dc57...`、`step = 6,618`）全部 `85` 张量与 `249` Adam 状态张量、`base.value_res` 固定初始化种子 `20264649` 末层精确零初始化，以及完全相同的三组 `AdamW`（`lr_trunk(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80), wd = 0.0`；组 1 `lr_res = 4 * lr_trunk, wd = 1.0e-2`；组 2 `lr_res = 4 * lr_trunk, wd = 0.0`；批首清零全部 3 组 `exp_avg`）。
   - **唯一结构新增：对称无分支科学硬门控 `gate(cont, T)`（共享于训练、CUDA Graph `ResTower`、固定面板与盲测）**：
     - 设 `gate(cont, T) = ((cont[:, 92:94] * 6.0).max(dim=1).values >= (T - 0.5)).to(cont.dtype)`（静态形状无分支 FP32 掩码，因科学符号为完全公开状态且 `max(my_sci, op_sci) == max(op_sci, my_sci)`，故严格满足 `gate(orig) == gate(pub) == gate(mir)` 与隐情换位零差）；
     - **`residual(base, h, cont, T) = gate(cont, T) * base.value_res(cat(h.detach(), sci6(cont).detach())).squeeze(1)`**；
     - **`scalar(base, h, cont, T) = tanh(base.value(h).squeeze(1) + residual(base, h, cont, T))`**。
   - **硬不变量断言**：① 第 0 步与 `u81` 满足 `0 ULP` 等价且 `u1` 同牌采集逐字节一致；② 全程训练、面板与盲测中，全部 `max(my_sci, op_sci) < T` 行严格满足 **`r == 0.0`（`0 ULP`，即 `a == b`）** 且对 `value_res` 贡献精确零梯度；③ `||g_trunk_from_res|| == 0.0` 严格为零。

3. **去内耗硬门控目标函数与单变量双臂对照（`G2` vs `G3` 仅差门控阈值 `T ∈ {2, 3}`）**：
   - **共享不变项**：`G64(64, 8, 9, kOn, c_train = 0.45, τ_root = 1.0)`；对手池 `384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`）；`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、全局梯度裁剪 `0.5`、行为核验（`≤ 5e-4`）及原全部熔断规则不变；共享策略与辅助头目标 `0.70 * distill + 0.035 * anchor + 0.06 * outcome + 0.05 * margin + 0.12 * cliff_t6`（`E0`）不变；**两臂均关闭 `even_min` 反传（`w_even = 0.00`）**（仍记录公开违约数作诊断；`cos(pub, even)` 记为未定义）；**严禁任何 `gated_sci_strat`、`gated_mirror`、`res_SP_gated` 或 `res_priv_gated` 梯度进入 `global_net` 或 `base.value`**。
   - **纯 `SP_orig` 净化基座分支（沿用 `fix6` 已验干净基座）**：
     - `L_trunk_sp = 0.08 * bucket(bce(live, z), group == 0, floor = 1)`（活 `g_orig` 进入 `global_net + base.value`）；
     - `L_base_det = 0.12 * bucket(bce(bo, z), group == 0, floor = 1)`（`base.value` 在纯 `SP_orig` 上总权 `0.20`，与 `fix6` 完全一致）。
   - **纯门控高科学子空间残差分支（`a_o = bo.detach() + r_o`、`a_p = bp.detach() + r_p`、`a_m = bm.detach() + r_m`，其中 `r_*` 已乘 `gate(cont, T)`；全部归约沿用居中 `rows − 0.75` 成对求和与 FP32 `pair_sum`）**：
     - 设 `m_sp = (group == 0) & (max(my_sci, op_sci) >= T)`、`m_all = (max(my_sci, op_sci) >= T)`，当掩码全空时对应桶精确返回 `0.0`：
     - **`gated_sci_strat(rows, group, science, T)`**（仅在 `m == 1` 行上分层监督，整层无活跃行时按活跃层权重重归一，三层皆空返回 `0.0`）：
       - `SP` 层（总权 `0.20`）：`m_sp` 桶（`w = 0.20, floor = 16`）；
       - `SL` 层（总权 `0.40`，按 `op_sci = science[:, 1]`）：`T ≤ op_sci ≤ 3`（`w = 0.10, floor = 24`）、`op_sci == 4`（`w = 0.15, floor = 16`）、`op_sci ≥ 5`（`w = 0.15, floor = 16`）；
       - `SR` 层（总权 `0.40`，按 `my_sci = science[:, 0]`）：`T ≤ my_sci ≤ 3`（`w = 0.10, floor = 24`）、`my_sci == 4`（`w = 0.15, floor = 16`）、`my_sci ≥ 5`（`w = 0.15, floor = 16`）；
     - **`gated_mirror(rows, group, science, T)`**（仅在 `SL & (op_sci >= T)` 上对称镜像监督）：
       - `(5/20) * bucket(SL & T ≤ op_sci ≤ 3, floor = 24) + (7/20) * bucket(SL & op_sci == 4, floor = 16) + (8/20) * bucket(SL & op_sci >= 5, floor = 16)`；
     - **残差监督与轻正则项（两臂权重完全相同）**：
       - 监督项：**`0.08 * gated_sci_strat(bce(a_o, z))`**（`value_res_orig`）+ **`0.06 * gated_sci_strat(bce(a_p, z))`**（`value_res_pub`）+ **`0.08 * gated_mirror(bce(a_m, −z))`**（`value_res_mir`）；
       - 门控正则项 **`res_reg`**（独立 Gram 轴）：**`0.05 * bucket(0.5 * (r_p² + r_m²), m_sp, floor = 16) + 0.20 * bucket((r_o − r_p)², m_all, floor = 32)`**（彻底移除 `fix6` 中作用于全量 `SP` 的 `0.80 L_res_SP`）。
   - **单变量双臂对照（仅差硬门控阈值 `T`）**：
     - **臂 `G2`（`T = 2`）**：`max(my_sci, op_sci) ≥ 2` 开启残差（`97.35%` 民事互打步与 `98.9%` `v12` 步严格 `r ≡ 0`；覆盖 `80.5%` `OneStep tb2` 与 `100%` `PPO 4/5 符号`）；
     - **臂 `G3`（`T = 3`）**：`max(my_sci, op_sci) ≥ 3` 开启残差（`99.6%` 民事互打步与 `100.0%` `v12` 步严格 `r ≡ 0`；覆盖 `45.0%` `OneStep tb2` 与 `100%` `PPO 4/5 符号`）。
   - **开工前强制单测**：FP64 与 FP32 GPU 核验全部更新项（含 `gate(cont, T)` 对称性与精确零梯度、`gated_sci_strat`、`gated_mirror`、`res_SP_gated`、`res_priv_gated`、全空掩码与各桶下限边界、`AdamW(wd=0)` 组 0 等价性）值与梯度误差 `< 1e-7`；断言第 0 步 `0 ULP`、`max|r(max_sci < T)| == 0.0`（含非零权重随机扰动测试）、`||g_trunk_from_res|| == 0.0`、公开核 `2,303` 对/`48+24` 正对照/对合零差及 `3-perf3` 扩展（禁 `P1c`）。

4. **三哨兵、冷恢复、17 轴 Gram、固定面板与 10 组盲测（沿用 `§5.3.23` 并增报门控精确性与 `cos(mir, res_reg)`）**：
   - 两臂在 **`u1, u10, u20`** 执行全量独立重采、CPU `pyspiel` 零差重放与两轮完整 `91` 张量 `17` 轴在轨 Gram 分解（`value_total = value_trunk + value_base + value_res_orig + value_res_pub + value_res_mir` 判 `< 0.70` 峰值；`res_reg` 与 `even (=0)` 单列不重复；核验 `D = 20A + R < 1e-12`、`||g_trunk_from_res|| == 0` 并单列 `cos(mir, res_reg)` 与 `max|r(max_sci < T)| == 0.0`）；核验 `u19 → u20` 独立冷恢复 `358` 张量与状态逐字节一致、显存漂移 `0` 字节；终点 `u20` 核验 `G32/G64(0.45)` 各 `2,303` 对隐情零差与 `72/72` 正对照；逐批记录全量 `SP` 与活跃子集 `SP & (max_sci >= T)` 的 `r_pub / r_mir`、`PPO L4/R4/L5/R5` 及五符号即胜行负估占比。
   - **固定面板与 10 组盲测**：完整复用 `3b-5-fix6` 全部 6 份固定面板（补充 `G2 / G3 u1/u10/u20` 与 `F1..F8` 历史全景对照）、`ge40 4/5` 符号面板、`g32a/g64a` 旧教师诊断及 10 组盲测（`5,120` 局，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap），完整报告四类终局净胜、各时代蓝牌差及时代 II 合法蓝牌 `BareBlue / TakenBlue / TakenVeto / ImpVeto / Gumbel NetOutflow` 拆解。

5. **事前锁定的 5 项验收门槛（严格沿用 `§5.3.23`，绝不放宽，另加硬门控精确零残差不变量）**：
   1. **工程、梯度与硬门控不变量**：全程零硬熔断；`u20` 全网 `91` 张量 `max(value_total_proj) < 0.70`；`||g_trunk_from_res|| == 0`；`u1` 第 0 步 `0 ULP`；全部 `max(my_sci, op_sci) < T` 行严格 `max|r| == 0.0`；重采/CPU 重放/冷恢复/隐情/行为（`≤ 5e-4`）/显存（`0` 漂移）核验全过。
   2. **固定面板与 `4/5` 符号防作弊四联锁（`38/38` 子条件同时满足，与 `§5.3.23` 完全一致）**：`2a` `11/11`（含 `u20` 全量 `SP` 行 `|mean_SP(r_pub)| ≤ 0.03`）、`2b4` `9/9`、`2b5` `9/9`、`2c` `5/5`、`2d` `4/4`（`v12 V0 MSE` 非劣：`CI lower ≤ 0` 且点估计 `≤ u81 + 0.01`）。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy`）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`（单列双席总分与民事败局数）。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类终局净胜、各时代蓝牌差及时代 II 拿蓝与 `TakenVeto / ImpVeto / Gumbel` 拆解）。
   - **选臂规则**：`0/2` 通过 → 维持 `u81` 暂停长训；`1/2` 通过 → 推荐通过臂供用户复核放行 70 分钟 `Phase 3b-5`；`2/2` 同过 → 优先取在（`OneStep`、`PPO`、`u81` 互打、`PPO ge40 5` 符号校准）四项严格占优者，否则按三盲测考场等权均值排序并同时呈报待用户最终裁决。

6. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对：7 树互斥清单（含 `3b-5-fix6` 在内全部既有区间与 `[2026465200000, 2026465300000)` 零冲突）、冻结引擎 `8cb5e749` 与现行主仓并发隔离凭据、`V2-96-Aux-GatedResV` 第 0 步 `0 ULP`、`max|r(max_sci < T)| == 0.0`（含非零权重扰动）、`||g_trunk_from_res|| == 0`、分组 `AdamW` 等价、全部门控新损失（`0.08/0.06/0.08` 监督与 `0.05/0.20` 正则，空掩码与桶下限）FP64/FP32 `< 1e-7` 单测、`3-perf3` 锁定扩展（禁 `P1c`）及 `17` 轴 Gram 口径。
   - 完成后封存 `phase3-search/3b-5-fix7/README.md`（含 `F1..F8` 与 `G2/G3` 全景表、五项门槛逐项判定、固定面板与 `SP`/活跃子集残差/时代 II 蓝牌拆解、10 组盲测与四类终局拆解，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 70 分钟 `Phase 3b-5` 或替换 `u81`。

> **Phase 3b-5-fix7 验收结项与复核结论（2026-12-29）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix7/`，`evidence.sha256` 共 `1,276` 项 / `4,475,422,748` 字节，SHA-256 `5ce53a071a30678d24db30d72f80d3f6f04bb6089e32ce88d6456f7ed4a25aa9`；`results/benchmark.json` 摘要 `37c65a8f56acf9234be02f06d3aaa5cd40793de128148ea63ae194c27ffb2102`；独立实测 `sha256sum --quiet -c`、`python3 -B seal.py verify`（`7.18 s`）与无 GPU 只读容器 `./analysis/readonly verify`（`134.85 s`、`visible_devices = void`、`546,942` 面板区间 / `1,625,961` 固定与实时区间 / `5,120` 盲测局 / `2,036,255` CPU 重放步 / `137,166` OneStep 复搜 / `97,608` 漏防复查，主统计最大差 `8.53e-14`、`raw/metrics` 零差、`D=20A+R` 最大差 `5.77e-15`、`passed = {G2: 0, G3: 0}`）全部通过；复核 `checks/new-domain.diff`、`checks/unitgpu01/correction.diff`、`checks/report01/correction.diff`（仅修正首版表头漏列 `F10/F8` 与重复渲染，指标与判据零变）、`ge4001` 外载超限隔离重跑、`play05` 预检 `11.7133` 核 / 整窗 `6.2489` 核 / `0.1384 s` 载入段 `12.1510` 核并标 `clock_eligible = false`、主仓 `HEAD 406d1190` 与 diff `ec0bdfcf`、冻结引擎 `8cb5e749`、`53` 份前序封存及 `3b-2 u81` 权重 `c1550aae` 均未变；全流程关闭行残差、基座改变、关闭行反向非零计数、主干回流与活动显存漂移均为零；两臂 `u19→u20` 冷恢复 `358` 张量与字节零差、`G32/G64` 各 `2,303` 对隐情零差及 `72/72` 正控全过；零 BGA、零新 `v12` 实战、零晋级、零提交）。**事前五项门槛两臂均通过 `0/5`**：
> 1. **核心正向突破**：对称科学硬门控（`Gated-ResV`）**彻底治好了 `fix6` 的 `H2H vs u81` 民事崩盘**——对 `u81` 互打从 `F10 38.67%（民事 −111）` / `F8 39.36%（民事 −118）` 跃升至 **`G2 47.85%（民事 −11）`** 与 **`G3 49.90%（255 胜 1 平 256 负，距 50.0% 仅差半分；军事 +23、民事 +10、政治 −34）`**，时代 II 末蓝牌差由 `fix6 −0.53` 翻正至 `+0.0689 / +0.1511`；固定面板双双达 **`37/38`**（`2a 11/11`、`2b4 9/9`、`2c 5/5` 全过，`G3` 连 `2b5` 也 `9/9` 全过且 `R5` 偏差由 `F10 −0.869 / F8 −0.940` 显著收窄至 **`−0.6574`**）；`OneStep` 开搜零一手漏防回归。
> 2. **剩余五项未过项与暴露的新根因**：① 工程项仅因 `u20` 价值投影峰值未过（`G2 0.7270` 有 `1/30` 块 `≥ 0.70`、`G3 0.8466` 有 `7/30` 块 `≥ 0.70`，峰值块镜像投影均约 `0.448`，因 `u20` 策略梯度收敛缩小而高科学稀疏桶 `value_res` 梯度占比放大）；② 固定面板各仅差 `1/38`（`G2` `2b5` 同根差 `+0.2225 > +0.20`；`G3` `u91-v12 V0 MSE − u81 = +0.01089 [−0.00189, +0.02292] > +0.01`）；③ **`OneStep G32(0.45)` 仅 `74.80% / 75.78%`（对 `u81 83.40%` 差 `−8.59 / −7.62 pp`）**，尽管两臂自身 **`Greedy` 高达 `82.62% / 81.05%`**，开搜反而显著退步 **`−7.81 / −5.27 pp`**（政治败局暴涨 `29→46 / 33→51`、科学败局增至 `70 / 64`）；④ `PPO` 席 0 科学败局由 `67` 增至各 `75` 局（`+3.125 pp > +2.0 pp`），且 `G3` 对手五符号当步科学胜行更新后仍有 `122/131` 负估；⑤ `H2H vs u81` 仅差半分（`G3` 军事 `+23`、民事 `+10` 但政治 `15 胜 49 负 = −34`），且即使在 `99.6%` 步 `r ≡ 0.0` 的 `G3 vs u81` 互打中，时代 II 额外蓝牌否决仍达 `+13.07 pp`（`ImpVeto +11.84 pp`），指向 **`value_res` 之外的共享主干策略跨度坍塌（`Span 20.07 → 9.17`，熵翻倍 `0.61 → 1.22` 使 `G32(0.45)` 过度否决裸先验）与纯 `SP` 基座在政治/换席上相对 `u81` 漂移（`u91-neural` 同根差 `−0.129 → −0.005`）**。
> **正式裁决**：接受 `3b-5-fix7` 封存结项，按预案**继续保留 `3b-2 u81` 为官方现役主候选、继续暂停 70 分钟长训**，停机向用户汇报并待裁决下一阶段研究方向。

##### 5.3.26 Phase 3b-5-fix8 · 冻结主干与稳态 `c_train = 0.10` 双臂高精度门控残差验证（`H1` vs `H2`，`T = 3` 活跃均匀监督，20 批单变量验证，2026-12-30 已批准启动）

在 `Phase 3b-5-fix7` 封存后，零 GPU 只读归因与离线熔炉（`exp30`–`exp32h`，全量复用真实封存 `f201 (c_train = 0.10)` 20 批轨迹与 4 套固定面板）定位出 `fix7` 全部 5 项未过门槛的三大耦合根因并完成离线闭环校准：
1. **根因 1（`c_train = 0.45` + `0.70D + 0.035A` 主干 Logit 跨度坍塌）**：在 `halving.cc` / `fast_search.cc` 固定绝对噪声尺度下，`c_train = 0.45` 触发教师改选率与策略熵正反馈发散（`Top1-flip 12.68% → 22.81%`、`distill_kl 0.197 → 0.319`、`Span 20.07 → 8.97`），令盲测 `G32(0.45)` 改选率翻倍至 `29.0%–35.7%`（`u81 16.3%`）。直接归因证明：`OneStep` 全部 `81` 局（`G3`）`Greedy 胜 → G32 负` 首次分叉中 **`98.8%`（`80/81`）门控处于关闭态（`r ≡ 0`）**；`H2H vs u81` 全部 `49` 局 `G3` 政治败局中 **`100.0%`（`1,883/1,883` 步）门控关闭**却伴随 `31.44%` 过度改选；且 `c_train = 0.45 + 0.70D` 将 `u20` 主干梯度范数中位数压低至 `0.336`（最小 `0.232`），直接把 `u20` 价值投影峰值顶破 `0.70`。反观 **`c_train = 0.10`（`2.00D + 0.10A`，即 `3b-2 u81` 与 `3b-5-pilot F2` 稳态配置）**，`Span` 全程稳定在 **`21.24 → 21.39`**、`distill_kl` 收敛（`0.0234 → 0.0218`）、`F2` 盲测 `OneStep Greedy 85.94%` / `H2H` 政治 `+8` / `u91-v12 V0 MSE − u81 = −0.01489` / `u20` 主干范数中位数 `0.665`（最小 `0.415`）。
2. **根因 2（`value_res` 零初始化欠收敛、`mir` 先手不对称与小桶饥饿）**：`exp32b` 实证 `u81` 存在真实的回合先手优势（`b_p + b_m ≈ +0.59` 于 `sci = 2, 3`、`b_m` 比同科学数 `SR` 的 `b_o` 高 `+0.26..+0.37`），导致 `fix7` 中 `gated_mirror` 将 `r_swap` 压低、`r_stay` 压深，在较高学习率下放大 `OneStep / P5` 同根换席差；同时 `fix7` 在 `lr_res = 4×`、稀疏小桶（`SR5` 每小批约 `10` 行 `< floor 16`）与高系数（`0.08/0.06/0.08`）下既导致残差范数偏大又在 `PPO R5_imm_win (n = 49)` 欠收敛（`u81 V = −0.73, NEG 91.8%`；`G3 V = −0.19, NEG 73.5%`）。
3. **离线熔炉闭环校准（`exp32`–`exp32h`，严禁改建筑张量数、`T = 3` 零接触 `v12/民事`）**：移除 `gated_mirror`（`w_mir = 0.00`）、将 `T = 3` 活跃区监督统一为低方差均匀均值 `active_flat`（`bucket(bce, max_sci ≥ 3, floor = 32)`）、将残差全部损失缩半（`0.04 orig + 0.03 pub + 0.025 sp_reg + 0.05 priv_reg`，令 `||g_res||²` 降为 `1/4`）并设 `lr_res = 50 * lr_base, wd = 0.10`（沿用 `R2` 批首 `exp_avg` 清零）后，在全部 20 个真实 `f201` 批上从 `u15` 至 `u20` 连续 6 批零越线：`u20` 投影最差块 `pMin = 0.09 << 0.70`、`gMax = 0.13 << 0.50`、`OneStep tb2 (Gap = −0.058, V0 MSE = 1.220, V1 bias = +0.540, V1 MSE = 1.214)`、`PPO P4 (Gap = −0.146, V1 bias = +0.189, V1 MSE = 0.802)`、`PPO P5 (Gap = +0.077, V0 MSE = 0.641, V1 bias = +0.160, V1 MSE = 0.722)`、`PPO R5_imm_win (n = 49)` 估值均值由 **`−0.73 (u81) / −0.19 (G3)` 翻正至 `+0.17`（`NEG 91.8% / 73.5% → 32.7%`）**、训练批 `R5 = −0.22 / L5 = +0.06`、`u20 SP_all |r_pub| = 0.00017 << 0.03`、`u91-v12 r ≡ 0 (0 ULP)`；`exp32` Part 2 同时证实纯 `SP_orig` `0.20 BCE` 基座（`0.08` 活主干 + `0.12` 截断基座）在 `u91-v12`（`+0.0057` vs `0.15 MSE +0.0065`）与 `u91-neural` 上略优于 `MSE`，故 `H2` 直接沿用 `fix7` 已验纯净 `SP_orig BCE` 基座。

据此，用户在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix8/`** 批准启动单变量双臂 20 批验证 **`Phase 3b-5-fix8`**（**`H1` 冻结 `u81` 主干基座 + 校准 `Gated-ResV`** vs **`H2` 稳态 `c_train = 0.10` 全网 + 同配方 `Gated-ResV`**）。

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为官方主候选，待复核通过后另行裁决）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-fix7/`）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程**；冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`schema 1 / action 1 / state 11`），主仓现行 `HEAD 406d1190` 与脏区沿用 `3b-5-fix7` 隔离凭据范式独立钉住（新增主仓变化即停机复核）；资源与精度门禁为原 **6 项宿主 GPU 基线**（零 PID 例外、预检 GPU `≤ 15%`；沿用写盘后 2 秒内本容器退场核对与遇外部干扰时 5 批批界冷恢复）、**外部 CPU `≤ 12.0` 核纯正确性口径**（超 `3.5` 核窗统一标 `clock_eligible = false` 且耗时表空载/受载分列）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；继续启用 `3-perf3` 纯工程零差底座（常驻多批训练启用 `P1a、P1b、P2、P3`，盲测启用 `P4a、P4b、P4c`，**永久禁用 `P1c`**；`train_school.cc` 原生已支持 `c_scale == 0.10`，仅更新发牌域白名单并保留 diff）。

1. **专属全新互斥种子域（`[2026465300000, 2026465400000)`，全 7 棵工作树与含 `3b-5-fix7` 在内全部既有登记区间零冲突核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`H1` 与 `H2` 完全同源发牌与机会流，`u1` 采集逐字节完全一致）：**`[2026465300000, 2026465310240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 **`G32(c_eval = 0.45, kOn)`**，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局：`g32h-u81-one`、`g32h-h1-one`、`greedy-h1-one`、`g32h-h2-one`、`greedy-h2-one`，均含全量原生复搜与一手漏防证明）：**`[2026465380000, 2026465380256)`**；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局：`g32h-u81-ppo`、`g32h-h1-ppo`、`g32h-h2-ppo`）：**`[2026465385000, 2026465385256)`**；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局：`g32h-h1-u81`、`g32h-h2-u81`）：**`[2026465390000, 2026465390256)`**。

2. **共享架构、统一硬门控 `T = 3` 与离线校准残差配方（`H1` 与 `H2` 残差分支 100% 相同）**：
   - **架构与初始化**：完全沿用 `§5.3.25` 的 `V2-96-Aux-GatedResV`（`91` 模型张量 = `2` 缓冲 + `89` 参数，`267` Adam 状态张量，总状态 `358` 张量，无架构与 CUDA Graph 变动）；两臂统一固定对称科学硬门控 **`T = 3`**（`gate(cont, 3) = ((cont[:, 92:94] * 6.0).max(dim=1).values >= 2.5).to(cont.dtype)`，在 `100.0%` `u91-v12` 行与 `99.6%` `H2H vs u81` 步上严格 `r ≡ 0.0`）；无损继承 `3b-2/runs/g03/u0081/state.pt`（文件 `c1550aae...`、参数 `4076dc57...`、`step = 6,618`）全部 `85` 张量与 `249` Adam 状态张量；`base.value_res` 沿用固定种子 `20264649` 与末层精确零初始化。
   - **共享训练采集与优化骨架**：训练搜索统一 **`G64(64, 8, 9, kOn, c_train = 0.10, τ_root = 1.0)`**（`tag = 'c10'`）；对手池 `384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`）；`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、全局梯度裁剪 `0.5`、行为核验（`≤ 5e-4`）及原全部熔断规则不变；基准学习率曲线 `lr_base(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`。
   - **统一校准残差分支（`100%` 截断对 `global_net` 与 `base.value` 的梯度；`a = bo.detach() + ro`、`both = bpm.detach() + rpm`，其中 `ro / rpm` 均已乘 `gate(cont, 3)`；居中 `rows − 0.75` 成对求和与 FP32 `pair_sum`）**：
     - 设 `active = (max(my_sci, op_sci) >= 3)`，掩码全空时对应桶精确返回 `0.0`：
     - **`value_res_orig`** = `bucket(bce_rows(a, z), active, floor = 32)`，权重 **`0.04`**；
     - **`value_res_pub`** = `bucket(bce_rows(both[:, 0], z), active, floor = 32)`，权重 **`0.03`**；
     - **`value_res_mir` 与 `even_min` 均关闭反传（`w_mir = 0.00, w_even = 0.00`）**，保留 `detached` 计算作诊断记录；
     - **`res_reg`**（独立 Gram 轴）：**`0.025 * bucket(0.5 * (rpm[:, 0]² + rpm[:, 1]²), active & (group == 0), floor = 16) + 0.05 * bucket((ro − rpm[:, 0])², active, floor = 32)`**；
     - **残差分组 `AdamW`（组 1 与组 2，两臂相同，批首沿用 `R2` 清零 `exp_avg`，保留 `exp_avg_sq` 与 `step`）**：组 1（`value_res.1.weight, value_res.3.weight`）**`lr_res = 50 * lr_base(u), wd = 0.10`**；组 2（`value_res` 其余 `4` 张量）**`lr_res = 50 * lr_base(u), wd = 0.0`**。

3. **单变量双臂对照（仅差主干与基座是否冻结）**：
   - **臂 `H1`（冻结 `u81` 主干与基座 + 校准 `Gated-ResV`）**：
     - 全部原 `u81` `85` 张量（`83` 主干/策略/辅助/`base.value` 参数 + `2` 缓冲）**严格冻结不更新**（`83` 参数 `requires_grad = False` 且组 0 不步进、`lr_trunk = 0.0`，`state.pt` 原样保留全部 `91` 模型张量与 `267` Adam 状态张量共 `358` 张量以保持冷恢复结构一致，并在每批及终点断言全部 `85` `u81` 模型张量与 `249` 原 Adam 状态张量与 `u81` **逐字节零差**、`||g_trunk|| == 0.0`）；策略/辅助/基座损失项（`distill, anchor, outcome, margin, cliff_t6, value_trunk, value_base`）权重均为 `0.0`（仍以 `no_grad` 记录全部策略/基座指标供对照）。
     - 机理定位：以零策略跨度坍塌（恒保 `Span ≈ 21.24`）、零政治/民事基座漂移、零 `u91-v12` 退步（`0 ULP`）为绝对护栏，纯检验 `Gated-ResV` 能否在保持 `u81` 全量 `OneStep / H2H` 实力基础上精准修复 `PPO` 科学防守。
   - **臂 `H2`（稳态 `c_train = 0.10` 活主干与纯 `SP_orig` 基座 + 同配方 `Gated-ResV`）**：
     - 全部 `89` 参数（`91` 模型张量、`358` 状态张量）在轨训练；组 0（原 `83` 参数）沿用 `lr_trunk(u) = lr_base(u), wd = 0.0`（批首清零全部 3 组 `exp_avg`）；
     - **恢复 `F2` 稳态跨度策略与辅助目标**：**`2.00 * distill + 0.10 * anchor`**（严格保持 `distill == 20 * anchor` 与 `D = 20A + R < 1e-12`）`+ 0.06 * outcome + 0.05 * margin + 0.12 * cliff_t6`；
     - **沿用 `fix7` 纯 `SP_orig` 净化基座分支**：`0.08 * bucket(bce_rows(live, z), group == 0, floor = 1) + 0.12 * bucket(bce_rows(bo, z), group == 0, floor = 1)`（总权 `0.20` 仅作用于 `SP_orig`）；残差分支与 `H1` 逐字节完全一致（`||g_trunk_from_res|| == 0.0`）。
     - 机理定位：验证在 `c_train = 0.10` 稳住 `Span ≈ 21` 之后，全网联合进化叠加高精度 `Gated-ResV` 能否同时在 `OneStep`、`PPO` 与 `H2H vs u81` 上超越冻结主干 `H1` 与 `u81`。
   - **开工前强制单测**：FP64 与 FP32 GPU 核验全部更新项（含 `H1` 冻结主干零梯度/零字节变动断言、`H2` `2.00D + 0.10A` 与 `0.08/0.12 SP_orig`、`active_flat` `0.04 orig + 0.03 pub`、`0.025 sp_reg + 0.05 priv_reg`、空掩码与 `floor = 32/16` 边界、`AdamW(wd = 0.10)` 组 1 与组 0 等价性）值与梯度误差 `< 1e-7`；断言 `u1` 第 0 步 `0 ULP` 与 `H1 == H2` 同牌 `u1` 采集逐字节一致、`max|r(max_sci < 3)| == 0.0`（含非零权重扰动与关闭行反向零非零计数）、`||g_trunk_from_res|| == 0.0`、公开核 `2,303` 对/`48+24` 正对照/对合零差及 `3-perf3` 扩展（禁 `P1c`）。

4. **三哨兵、冷恢复、在轨 Gram、固定面板与 10 组盲测**：
   - 两臂在 **`u1, u10, u20`** 执行全量独立重采、CPU `pyspiel` 零差重放与两轮完整在轨 Gram 分解：
     - **`H2`**：沿用 `91` 张量 `17` 轴 Gram（`value_total = value_trunk + value_base + value_res_orig + value_res_pub` 判 `< 0.70` 峰值；`value_res_mir = 0`、`even = 0`、`res_reg` 单列不重复；核验 `D = 20A + R < 1e-12`、`||g_trunk_from_res|| == 0.0`、`cos(orig, pub)`、`cos(sup, res_reg)` 及全量策略 `Span / H(π) / distill_kl / Top1-flip%`）；
     - **`H1`**：因 `||g_trunk|| ≡ 0.0`，执行完整 `value_res`（`6` 张量）子空间 Gram 分解（`value_res_orig / value_res_pub / res_reg` 轴及 `cos(orig, pub) / cos(sup, res_reg)`）并核验 `||g_trunk|| == 0.0`、`85` `u81` 模型张量与 `249` 原 Adam 状态张量逐字节零差、`u20 max(grad_norm_res) < 0.50`。
   - 核验 `u19 → u20` 独立冷恢复 `358` 张量与状态逐字节一致、显存漂移 `0` 字节；终点 `u20` 核验 **`G32(0.45)` 与 `G64(0.10)`** 各 `2,303` 对隐情零差与 `72/72` 正对照；逐批记录全量 `SP` 与活跃子集 `SP & (max_sci >= 3)` 的 `r_pub / r_mir`、`PPO L4/R4/L5/R5`、训练批 `R5_imm` 及固定面板 `f1-ppo R5_imm_win (n = 49)` 的均值 `V`、负估率与 `ROC-AUC`。
   - **固定面板与 10 组盲测**：完整复用 `3b-5-fix7` 全部 6 份固定面板（补充 `H1 / H2 u1/u10/u20` 与 `F1..G3` 历史全景对照）、`ge40 4/5` 符号面板、`g32a/g64a` 旧教师诊断及 10 组盲测（`5,120` 局，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）；完整报告四类终局净胜、各时代蓝牌差、时代 II 合法蓝牌 `BareBlue / TakenBlue / TakenVeto / ImpVeto / Gumbel NetOutflow` 拆解，并对 `H1 vs u81` 额外单列“触发 `max_sci ≥ 3` 发牌 vs 未触发 `max_sci < 3` 发牌（理论恒 `50.00%` 零方差）”拆解；注意报告模板不得人为假设 `R5` 或 `2b5 V1 bias` 必须远离零，严格以 `gates.py` 数值判据为准。

5. **事前锁定的 5 项验收门槛（严格沿用 `§5.3.25` 五大门槛与 `38/38` 锁，绝不放宽）**：
   1. **工程、梯度与硬门控不变量**：全程零硬熔断；`u1` 第 0 步 `0 ULP` 且 `H1 == H2` `u1` 采集零差；全流程 `max|r(max_sci < 3)| == 0.0` 且关闭行反向零非零；`||g_trunk_from_res|| == 0.0`；重采/CPU 重放/冷恢复/隐情（`G32(0.45)` + `G64(0.10)`）/行为（`≤ 5e-4`）/显存（`0` 漂移）全过；**梯度健康**：`H2` 满足原 `91` 张量 **`u20 max(value_total_proj) < 0.70`** 与 `D = 20A + R < 1e-12`；`H1` 满足 **`85` 原 `u81` 模型张量与 `249` 原 Adam 张量全程 `0` 字节差、`||g_trunk|| == 0.0` 及 `u20 max(grad_norm_res) < 0.50`**。
   2. **固定面板与 `4/5` 符号防作弊四联锁（`38/38` 子条件同时满足，与 `§5.3.25` 逐项完全一致）**：`2a` `11/11`（含 `u20` 全量 `SP` 行 `|mean_SP(r_pub)| ≤ 0.03`）、`2b4` `9/9`、`2b5` `9/9`、`2c` `5/5`（`R5` 相对 `F1/M1` 显著更正且 `|R5|` 严格更小、`L5` 绝对偏差低于 `M1`）、`2d` `4/4`（`v12 V0 MSE` 非劣：`CI lower ≤ 0` 且点估计 `≤ u81 + 0.01`，`v12 gap ∈ [−0.20, 0)`，`priv0` 双限达标）。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy`）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`（单列双席总分与民事败局数）。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类终局净胜、各时代蓝牌差、时代 II 蓝牌否决拆解及 `H1` 的 `max_sci ≥ 3 / < 3` 发牌拆解）。
   - **选臂规则**：`0/2` 通过 → 维持 `u81` 暂停长训；`1/2` 通过 → 推荐通过臂供用户复核放行后续阶段；`2/2` 同过 → 优先取在（`OneStep`、`PPO`、`u81` 互打、`PPO ge40 5` 符号校准）四项严格占优者，否则按三盲测考场等权均值排序并同时呈报待用户最终裁决。

6. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对：7 树互斥清单（含 `3b-5-fix7` 在内全部既有区间与 `[2026465300000, 2026465400000)` 零冲突）、冻结引擎 `8cb5e749` 与现行主仓并发隔离凭据、`H1` 冻结 `85` 张量 + `249` Adam 状态零字节变化与 `H2` `c_train = 0.10`（`2.00D + 0.10A`）配置、`u1` 第 0 步 `0 ULP` 与 `H1 == H2` `u1` 零差、`max|r(max_sci < 3)| == 0.0`（含非零扰动与关闭行零梯度）、`||g_trunk_from_res|| == 0`、`active_flat`（`0.04/0.03`, `w_mir = 0`, `0.025/0.05`, `lr_res = 50 * lr_base, wd = 0.10`）FP64/FP32 `< 1e-7` 单测、`3-perf3` 锁定扩展（禁 `P1c`）及 `H1 / H2` 各自梯度健康与 `38` 锁判据口径。
   - 完成后封存 `phase3-search/3b-5-fix8/README.md`（含 `F1..G3` 与 `H1/H2` 全景表、五项门槛逐项判定、`Span` 演化、固定面板与 `R5_imm_win (n = 49)` 诊断、10 组盲测与四类终局/时代 II 蓝牌/`H1` 触发子集拆解，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动长训或替换 `u81`。

> **Phase 3b-5-fix8 验收结项与复核结论（2026-12-30）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix8/`，`evidence.sha256` 共 `1,465` 项 / `5,028,389,641` 字节，SHA-256 `003b081b1d1ad5c3e103f3709a0c94923ce679032a47ac88cd0df4299b1ff2a4`；`results/benchmark.json` 摘要 `640ead0cce0656af1ed9ca5663d9f7e7201c9e0fe7339c9f0ce9de8d1fefa531`；独立实测 `sha256sum --quiet -c`、`python3 -B seal.py verify`（`9.31 s`）与无 GPU 只读容器 `./analysis/readonly verify`（`152.54 s`、`visible_devices = void`、`1` 线程、`619,327` 面板区间 / `1,841,481` 固定与实时区间 / `5,120` 盲测局 / `2,037,557` CPU 重放步 / `135,239` OneStep 复搜 / `98,694` 漏防复查 / `6,680` 冻结张量比对 / `3,600` FP32 正则逐位核对，主统计最大差 `8.53e-14`、`raw/metrics/r5_training_auc/trigger_sd` 零差、`passed = {H1: 4, H2: 3}`）全部通过；复核宿主重启后获批的四进程基线凭据 `checks/reboot/entry.sha256`（连续 `60.27 s` 空闲、预检 GPU 峰值 `≤ 4%`）、`checks/overcpu`、`checks/h102`（`-P`）、`checks/read01`（重建 ATen 512 线程 FP32 归约 `3,600` 项逐位零差，加权 FP64 最大差 `5.50e-9 << 1e-7`）、`checks/read02` 与 `checks/report01`，以及 `h101/h102/h103/h107/h108` 隔离复跑重叠文件逐字节零差，未改任何训练配方、试验结果或判据；主仓 `HEAD 406d1190` 与 `28` 项既有改动 diff `ec0bdfcf`、冻结引擎 `8cb5e749`、`54` 份前序封存及 `3b-2 u81` 权重 `c1550aae` 均未变；全流程零 BGA、零新 `v12` 实战、零晋级、零提交）。**事前五项门槛判定：`H1` 通过 `4/5`，`H2` 通过 `3/5`，`0/2` 达标放行**：
> 1. **三大里程碑式突破**：① **`H2` 稳态 `c_train = 0.10`（`Span 21.07 → 21.23`）叠加校准 `Gated-ResV` 首次在 512 局配对盲测中统计显著击败现役冠军 `3b-2 u81`：`54.88% [50.98%, 58.79%]`**（净胜 `+50` 局：**民事 `+21`、军事 `+20`、政治 `+9`、科学 `0`**，三类非科学终局全面净胜），同时 **`PPO` 双席飙升至 `70.90%`（相对 `u81 65.82%` `+5.08 pp`、席 0 科学败局由 `67` 降至 `59` 局 `−3.125 pp`）**、**`OneStep G32(0.45)` 恢复至 `80.47%`（`Greedy 86.13%`，零一手漏防）**、**`u20` 价值投影峰值由 `fix7 G3 0.8466` 猛降至 `0.1023 << 0.70`**（`D = 20A + R ≤ 5.77e-15`）；② **`H1`（冻结 `u81` `334` 张量逐批零字节变动 + 校准 `Gated-ResV`）通过 `4/5` 门槛（工程 `u20` 残差范数 `0.1634 < 0.50`、`OneStep 81.25%` 零漏防、`PPO 66.41%` 席 0 双项达标、`H2H vs u81 50.00%` 零方差平局），固定面板达 `37/38`**，仅 **`OneStep tb2` 同根差 `+0.1669 [+0.1390, +0.1960]` 距 `+0.15` 差 `0.0169`**；③ 两臂均以 **`18/18` 全过 `PPO 4/5` 符号锁、`5/5` 全过 `2c`、`4/4` 全过 `2d`（`v12 V0 MSE` 反优于 `u81` `−0.0054 / −0.0039`）**，且 **`f1-ppo` `49` 个即胜行负估数从 `u81 45/49 (91.8%) / G3 36/49 (73.5%)` 断崖降至 `H1 8/49 (16.3%) / H2 6/49 (12.2%)`**（估值均值由 `−0.73` 翻正至 `+0.464 / +0.487`，但对 `1,021` 其余行 AUC 为 `0.479 / 0.526`，属整体校准上移而非专门识别即胜）。
> 2. **唯二剩余未过项及精准根因**：① **两臂共性——`lr_res = 50×` 尾批剧烈震荡导致 `OneStep sci = 3, 4` 同根差偏高**（`H1 +0.1669`、`H2 +0.3435`、`0–2` 厅 `H1 +0.1050` 过线而 `H2 +0.2692` 越线；`H1/H2` 在 `u18→u19→u20` 的 `PPO R5` 出现 `±0.8` 逐批摆动，且 `H2 u20` 活跃 `SP r_pub` 摆至 `−0.2945`，在 `OneStep sci=4` 上 `H1/H2` 换席差分别达 `+0.39..+0.45` 与 `+0.65..+0.73`）；② **`H2` 独有——纯 `SP_orig 0.20 BCE` 基座整体下移 `base.value` 约 `−0.04` 导致全盘偶分量差上移**（在 `100%` 关闭残差的 `u91-neural` 上 `H2 − H1` 同根差即凭空上移 **`+0.0851`**，`u91-v12` 上移 **`+0.0808`**，叠加残差后在 `OneStep` 上移 **`+0.1766`**、在 `PPO` 席 0 深 1 换席跃变上移 **`+0.1662`**，将 `H1 −0.0706` 推至 `H2 +0.0956 > +0.05`，并引发 `H2 OneStep G32 − Greedy = −5.66 pp` 与政治败局 `21 → 39`）。
> **正式裁决**：接受 `3b-5-fix8` 封存结项，按事前规则暂不放行 `H1 / H2`，**继续保留 `3b-2 u81` 为官方现役主候选并维持暂停 70 分钟长训**，向用户汇报实证突破与精确收官修复方案待裁决。

##### 5.3.27 Phase 3b-5-fix9 · 活主干稳态 `c_train = 0.10` + 负偶和护栏 `L_negsum` 双门槛验证（`J3` vs `J4`，`T = 3 / 4`，20 批单变量验证，2026-12-30 已批准启动）

在 `Phase 3b-5-fix8` 封存后，基于真实封存 `H1 / H2` 检查点、全部 20 批 `H2` 真实轨迹（`h201..h204`）与 4 套完整 512 局官方固定面板的零 GPU 因果分解与离线熔炉（`exp33a`、`exp33b`、`exp33c`）彻底澄清了 `H2`（`H2H vs u81 54.88% [50.98%, 58.79%]` 显著胜出、`PPO 70.90%`、`OneStep Greedy 86.13%`、`u20` 价值投影 `0.1023 << 0.70`）唯二剩余未过项（`2a` `OneStep` 同根差与 `0–2` 厅差、`PPO` 席 0 深 1 换席跃变）及 `H1 / H2` `OneStep` 开搜失分的精确因果机制：
1. **2×2×2 因果分解反转定位（`exp33a`）**：将 `u81 / H1 / H2` 的 `(trunk, base.value, value_res)` 跨臂组合评估，证伪了“冻结 `base.value`”的直觉——**`H2` 自身纯 `SP_orig` 基座（`H2_trunk + H2_base`）完全健康**（`u91-one Gap = +0.1244`、`u91-v12 Gap = −0.0474`、`f1-ppo s0_jump = −0.0979`、门控关闭步 `−0.1588`），反而是强行冻结 `base.value` 会使 `Gap` 恶化 `+0.045..+0.082`；**把 `H1` 的 `value_res` 直接挂到 `H2` 的完整主干与基座（`h2t_h2v_h1r`）后，两项未过门禁瞬间全部翻绿**（`u91-one Gap +0.3435 → +0.1455 ≤ +0.15`、`f1-ppo s0_jump +0.0315 → −0.1810 ≤ +0.05`、`Imm49 = +0.569 / 10.2%` 负估）。**`H2` 两项失手的 100% 根因是 `lr_res = 50×` 下 `value_res` 在 `u20` 发生负偶分量弹跳**（`H2 u20 active SP r_pub = −0.2945`，把 `u91-one sci = 3` 同根差炸至 `+0.810`、把 `f1-ppo` 门控开启边深 1 跃变顶至 `+0.2229`）。
2. **`OneStep` 盲测开搜失分归因（`3b-5-fix8 play01..05`）**：对冻结主干 `H1` 与 `u81` 全部 512 局配对首分叉分析证明，`H1` 相对 `u81` 的 `−2.73 pp`（`−14` 净局）**100% 来自 `max_sci == 3`**（`max_sci == 3` 处净负 `−15` 局：科学 `−8`、政治 `−7`；而在 `max_sci >= 4` 处 `H1` 反胜 `u81` `+1` 局），直接源于 `T = 3` 下 `sci = 3` 过早开启残差并产生 `+0.471 (H1) / +0.810 (H2)` 的换席偏置幻觉。
3. **光滑非负偶和护栏 `L_negsum` + 降半 `lr_res = 25×` 离线闭环验证（`exp33b`、`exp33c`）**：在 `H2` 全部 20 批真实轨迹与 `H2 u20` 主干基座上，将 `lr_res` 由 `50×` 减半至 **`25×`**，并在 `res_reg` 中加入严格对称、仅活跃区生效的 `C^1` 光滑非负偶和护栏 **`0.20 * bucket_zero(max(0, −(a_p + a_m))², active, floor = 32)`**（`a_p + a_m ≥ 0` 时值与梯度均精确为零，既不压制 `u81` 真实的 `+0.59` 先手优势，又直接阻断 `a_p + a_m < 0` 负偶弹跳与 `Gap > 0` 爆炸）后，**`T = 3`（`J3`）与 `T = 4`（`J4`）双双在全部 6 个尾批 `u15..u20` 上连续零越线通过全部 `38/38` 固定面板锁（含精确 `10,000` 次发牌聚类 95% Bootstrap CI）**：
   - **`J3 (T = 3, lr_res = 25×, w_neg = 0.20)`**：`u20` 最差块价值投影 `0.05 << 0.70`、`u20` 触发率仅 `3.9%`；`OneStep` `Gap = +0.086`（`u15..20 max = +0.095 << +0.15`）、`h02 = +0.008`（`max = +0.022 << +0.15`）、`2a` 8 项显著性锁最差 CI 上界 `−0.2627 << 0`；`f1-ppo s0_jump = −0.167`（`max = −0.167 << +0.05`）、`2b4 (gap −0.34, V1_bias +0.10)`、`2b5 (gap −0.36, V1_bias −0.01)`、`Imm49 = +0.39 / 16.3%`、`u20 SP_all r_pub = −0.00013`。
   - **`J4 (T = 4, lr_res = 25×, w_neg = 0.20)`**：`u20` 最差块价值投影 `0.20 << 0.70`、`u20` 触发率仅 `1.9%`；`max_sci == 3`、`u91-v12`、`u91-neural` 与 `99.99%` 自博弈步严格 `r ≡ 0.0`（`0 ULP`）；`OneStep` `Gap = +0.044`（`u15..20 max = +0.089 << +0.15`）、`h02 = −0.033`（`max = +0.019 << +0.15`）、`2a` 最差 CI 上界 `−0.1186 << 0`；`f1-ppo s0_jump = −0.157`（`max = −0.124 << +0.05`）、`2b4 (gap −0.35, V1_bias +0.07)`、`2b5 (gap −0.38, V1_bias −0.03)`、`Imm49 = +0.40 / 16.3%`、`u20 SP_all r_pub = −0.00002`。

据此，用户在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix9/`** 批准启动纯单变量双臂 20 批验证 **`Phase 3b-5-fix9`**（**`J3 (T = 3)`** vs **`J4 (T = 4)`**，双臂共享 `H2` 活主干稳态 `c_train = 0.10` 与 `L_negsum + lr_res = 25×` 残差配方，**唯一变量为科学硬门控阈值 `T ∈ {3, 4}`**）。

全程**零 BGA 访问、零新 `v12` 实战对局、训练零 `OneStep`/`v12` 接触、零模型晋级（继续保留 `3b-2 u81` 为官方现役主候选，待复核达标后另行裁决）、零主仓跟踪文件改动、严禁修改前序封存（`phase0/` 至 `phase3-search/3b-5-fix8/`）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程**；冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`schema 1 / action 1 / state 11`），主仓现行 `HEAD 406d1190` 与既有 `28` 项工作区差异（`ec0bdfcf`）及 `55` 份前序封存清单独立钉住（新增主仓变化即停机复核）；宿主 GPU 门禁沿用已验现行 `boot_id` 四进程基线（`6c89972b-8fe9-416c-be77-25bdbe84a3ff`：`whisper-server 3429/25045`、`python 6098/25344`、`Chrome 105957/165811`、`Warp 109319/173465`，预检 GPU `≤ 15%`、零额外 PID；若 `boot_id` 或任一 PID/启动刻度变化立即停机申报，绝不自行放行）、**外部 CPU `≤ 12.0` 核纯正确性口径**（超 `3.5` 核窗统一标 `clock_eligible = false` 且耗时表空载/受载分列）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；继续启用 `3-perf3` 纯工程零差底座（常驻多批训练启用 `P1a、P1b、P2、P3`，盲测启用 `P4a、P4b、P4c`，**永久禁用 `P1c`**；`train_school.cc / relay32.cc` 仅更新发牌域白名单并保留 diff）。

1. **专属全新互斥种子域（`[2026465400000, 2026465500000)`，全 7 棵工作树与含 `3b-5-fix8` 在内全部既有登记区间零冲突核验）**：
   - 双臂共享 20 批训练域（`10,240` 局 = `20 × 512`，`J3` 与 `J4` 完全同源发牌与机会流，`u1` 采集与原生 `u81` 及两臂间逐字节一致）：**`[2026465400000, 2026465410240)`**；
   - 锁权后 10 组配对盲测域（`256` 副换座 = `512` 局/组，共 `5,120` 局；`u81` 基准组双臂共享，推理统一 **`G32(c_eval = 0.45, kOn)`**，`PPO` 固定 `G32(0.10)`）：
     - `OneStep`（100% OOD，`5` 组 `2,560` 局：`g32h-u81-one`、`g32h-j3-one`、`greedy-j3-one`、`g32h-j4-one`、`greedy-j4-one`，均含全量原生复搜与一手漏防证明）：**`[2026465480000, 2026465480256)`**；
     - `PPO u224 G32(0.10)`（`3` 组 `1,536` 局：`g32h-u81-ppo`、`g32h-j3-ppo`、`g32h-j4-ppo`）：**`[2026465485000, 2026465485256)`**；
     - `Direct H2H vs u81 G32(0.45)`（`2` 组 `1,024` 局：`g32h-j3-u81`、`g32h-j4-u81`）：**`[2026465490000, 2026465490256)`**。

2. **共享活主干骨架、校准残差配方与纯单变量双臂对照（`J3` vs `J4` 仅差 `T ∈ {3, 4}`）**：
   - **架构、初始化与主干/基座目标（完全沿用 `§5.3.26 H2`，零架构与 CUDA Graph 变动）**：
     - 沿用 `V2-96-Aux-GatedResV`（`91` 模型张量 = `2` 缓冲 + `89` 参数，`267` Adam 状态张量，总状态 `358` 张量），`resv.attach` 支持 `T ∈ {0, 2, 3, 4}`；无损继承 `3b-2/runs/g03/u0081/state.pt`（文件 `c1550aae...`、参数 `4076dc57...`、`step = 6,618`）全部 `85` 张量与 `249` Adam 状态张量；`base.value_res` 沿用固定种子 `20264649` 与末层精确零初始化；
     - 训练采集统一 `G64(64, 8, 9, kOn, c_train = 0.10, τ_root = 1.0)`（`tag = 'c10'`），对手池 `384 SP + 64 PPO u224 G32(0.10) + 32 R2 u157 G32(0.10) + 32` 单槽历史 `G32(0.10)`（奇批 `u81` 偶批 `u0224`），`epochs = 2`、均衡切分 `K = (N + 4095) // 4096`、排列种子 `20262298 + u`、全局梯度裁剪 `0.5`、行为核验 `≤ 5e-4`、基准学习率 `lr_base(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`；
     - 两臂均全网在轨训练，共享 `H2` 已验主干策略、辅助头与纯 `SP_orig` 净化基座目标：**`2.00 * distill + 0.10 * anchor`**（严格保持 `distill == 20 * anchor` 与 `D = 20A + R < 1e-12`）`+ 0.06 * outcome + 0.05 * margin + 0.12 * cliff_t6 + 0.08 * bucket(bce_rows(live, z), group == 0, floor = 1) + 0.12 * bucket(bce_rows(bo, z), group == 0, floor = 1)`（总基座权 `0.20` 仅作用于 `SP_orig`）。
   - **升级版校准残差分支（两臂公式与系数完全一致，100% 截断对 `global_net` 与 `base.value` 的梯度）**：
     - 对称无分支硬门控：`gate(cont, T) = ((cont[:, 92:94] * 6.0).max(dim=1).values >= (T − 0.5)).to(cont.dtype)`，`active = (science.max(1).values >= T)`，`a = bo.detach() + ro`，`both = bpm.detach() + rpm`（`ro / rpm` 均已乘 `gate(cont, T)`）；
     - **活跃均匀 BCE 监督（沿用 `0.75` 居中成对归约 `bucket`，空掩码精确返回 `0.0`）**：**`0.04 * bucket(bce_rows(a, z), active, floor = 32)`**（`value_res_orig`）+ **`0.03 * bucket(bce_rows(both[:, 0], z), active, floor = 32)`**（`value_res_pub`）；`value_res_mir` 与 `even_min` 均关闭反传（`w_mir = 0.00, w_even = 0.00`），保留 `no_grad` 诊断记录；
     - **升级正则项 `res_reg`（沿用独立 Gram 轴，三项非负二次惩罚统一使用零锚点归约 `bucket_zero(rows, mask, floor) = rows.masked_fill(~mask, 0.0).sum() / mask.sum().to(rows.dtype).clamp_min(floor)` 以消除 `0.75 − 0.75` FP32 有效位损失，空掩码精确返回 `0.0`）**：
       - `res_SP = bucket_zero(0.5 * (rpm[:, 0]² + rpm[:, 1]²), active & (group == 0), floor = 16)`，权重 **`0.025`**；
       - `res_priv = bucket_zero((ro − rpm[:, 0])², active, floor = 32)`，权重 **`0.05`**；
       - **`res_negsum = bucket_zero((−(both[:, 0] + both[:, 1])).clamp_min(0.0)², active, floor = 32)`**，权重 **`0.20`**（同时记录活跃负偶和触发计数 `n_negsum = ((both[:, 0] + both[:, 1] < 0) & active).sum()`）；
       - `res_reg = pair_sum(0.025 * res_SP, 0.05 * res_priv, 0.20 * res_negsum)`。
     - **分组 `AdamW`（`eps = 1e-5, fused = True`，批首清零全部 3 组 `exp_avg`，保留 `exp_avg_sq` 与 `step`）**：组 0（原 `83` 参数）`lr_trunk = lr_base(u), wd = 0.0`；组 1（`value_res.1.weight, value_res.3.weight`）**`lr_res = 25 * lr_base(u), wd = 0.10`**；组 2（`value_res` 其余 `4` 参数）**`lr_res = 25 * lr_base(u), wd = 0.0`**。
   - **纯单变量双臂对照（仅差硬门控阈值 `T`）**：
     - **臂 `J3`（`T = 3`）**：`max(my_sci, op_sci) ≥ 3` 开启残差（`sci = 3, 4, 5` 全校准，检验 `L_negsum + lr_res = 25×` 能否直接治好 `H2` 的 `sci = 3` 换席弹跳并在 `38/38` 锁与盲测中夺取 `5/5`）；
     - **臂 `J4`（`T = 4`）**：`max(my_sci, op_sci) ≥ 4` 开启残差（`max_sci == 3`、`u91-v12`、`u91-neural` 与 `99.99%` 自博弈步严格 `r ≡ 0.0` `0 ULP`，从源头根除 `max_sci == 3` 的 `OneStep` 开搜失分并保持 `PPO 4/5` 符号 100% 校准）。
   - **开工前强制单测**：在 FP64 与 FP32 GPU 上全面核验 `T ∈ {3, 4}` 的全部目标项与梯度误差 `< 1e-7`（明确覆盖 `res_negsum` 在 `a_p + a_m > 0 / == 0 / < 0` 三段的值与梯度、`pub ↔ mir` 交换不变性、`bucket_zero` 在 `active` 空与 `active & (group == 0)` 空时的精确零值与零梯度、`AdamW(wd = 0.10)` 与 `lr_res = 25×` 组 1/2 等价性）；断言 `u1` 第 0 步 `0 ULP` 且 `u81 == J3 == J4` `u1` 同牌采集逐字节零差；断言随机非零权重下 `max|r(max_sci < T)| == 0.0`、关闭行反向零非零计数、`||g_trunk_from_res|| == 0.0`、公开核 `2,303` 对/`48+24` 正对照/对合零差及 `3-perf3` 锁定扩展（禁 `P1c`）。

3. **三哨兵、冷恢复、17 轴 Gram、固定面板与 10 组盲测**：
   - 两臂在 **`u1, u10, u20`** 执行全量独立重采、CPU `pyspiel` 零差重放与两轮完整 `91` 张量 `17` 轴在轨 Gram 分解（`value_total = value_trunk + value_base + value_res_orig + value_res_pub` 判 `< 0.70` 峰值；`value_res_mir = 0`、`even = 0`、`res_reg`（含 `res_SP + res_priv + res_negsum`）单列不重复；核验 `D = 20A + R < 1e-12`、`||g_trunk_from_res|| == 0.0`、`cos(orig, pub)`、`cos(sup, res_reg)` 及策略 `Span / H(π) / distill_kl / Top1-flip%`）；核验 `u19 → u20` 独立冷恢复 `358` 张量与状态逐字节一致、显存漂移 `0` 字节；终点 `u20` 核验 **`G32(0.45)` 与 `G64(0.10)`** 各 `2,303` 对隐情零差与 `72/72` 正对照；逐批记录全量 `SP` 与活跃子集 `SP & (max_sci >= T)` 的 `r_pub / r_mir`（注：`J4 (T = 4)` 某些批次可能合法出现 `active_sp_post.rows == 0`，该子集字段记 `None`，而全量 `sp_post` 恒非空）、`res_negsum` 与活跃触发占比 `n_negsum / n_active`、`PPO L4/R4/L5/R5`、训练批 `R5_imm` 及 `f1-ppo` `49` 个即胜行的均值 `V`、负估数与 `ROC-AUC`。
   - **固定面板与 10 组盲测**：完整复用 `3b-5-fix8` 全部 6 份固定面板（补充 `J3 / J4 u1/u10/u20` 与 `F1..H2` 历史全景对照）、`ge40 4/5` 符号面板、`g32a/g64a` 旧教师诊断及 10 组盲测（`5,120` 局，PCG64 `20261216`，10,000 次发牌聚类 Bootstrap）；盲测完整报告四类终局净胜、各时代蓝牌差、时代 II 合法蓝牌 `BareBlue / TakenBlue / TakenVeto / ImpVeto / Gumbel NetOutflow` 拆解，并额外单列 `OneStep` 相对同轮 `u81` 与相对各自 `Greedy` 的首分叉 `max_sci`（`< 3 / == 3 / >= 4`）胜负净差拆解。

4. **事前锁定的 5 项验收门槛（严格沿用 `§5.3.26` 五大门槛与 `38/38` 锁，绝不放宽）**：
   1. **工程、梯度与硬门控不变量**：全程零硬熔断；`u1` 第 0 步 `0 ULP` 且 `u81 == J3 == J4` `u1` 采集零差；全流程各自阈值 `T` 下 `max|r(max_sci < T)| == 0.0`、`bad_off == base_changed == off_backward_nonzero == nonfinite == 0`（全局汇总满足 `off > 0, on > 0, off_backward_rows > 0`，单组如 `J4` 互打允许无 `max_sci >= 4` 行）；`||g_trunk_from_res|| == 0.0`；`u20` 全网 `91` 张量 **`max(value_total_proj) < 0.70`** 与 `D = 20A + R < 1e-12`；重采/CPU 重放/冷恢复/隐情（`G32(0.45)` + `G64(0.10)`）/行为（`≤ 5e-4`）/显存（`0` 漂移）全过。
   2. **固定面板与 `4/5` 符号防作弊四联锁（`38/38` 子条件同时满足，与 `§5.3.26` 逐项完全一致）**：`2a` `11/11`（含 `u20` 全量 `SP` 行 `|mean_SP(r_pub)| ≤ 0.03`）、`2b4` `9/9`、`2b5` `9/9`、`2c` `5/5`、`2d` `4/4`（`v12 V0 MSE` 非劣：`CI lower ≤ 0` 且点估计 `≤ u81 + 0.01`，`v12 gap ∈ [−0.20, 0)`，`priv0` 双限达标）。
   3. **盲测 `OneStep G32(0.45)`**：得分 `≥ 78.0%`、相对同轮 `u81` 差值 95% 上界 `≥ −2.0 pp`、零一手漏防回归（单列 `G32 − Greedy` 与首分叉 `max_sci` 拆解）。
   4. **盲测 `PPO G32(0.45)` 席 0**：席 0 科学败局率相对同轮 `u81` 点估计 `≤ +2.0 pp` 且席 0 `tb2` 深 1 换席跃变 `≤ +0.05`（单列双席总分与民事败局数）。
   5. **盲测 `Direct H2H vs u81 G32(0.45)`**：总得分点估计 `≥ 50.0%`（单列四类终局净胜、各时代蓝牌差及时代 II 蓝牌否决拆解）。
   - **选臂规则**：`0/2` 通过 → 维持 `u81` 暂停长训；`1/2` 通过 → 推荐通过臂供用户复核放行 70 分钟 `Phase 3b-5` 长训；`2/2` 同过 → 优先取在（`OneStep`、`PPO`、`u81` 互打、`PPO ge40 5` 符号校准）四项严格占优者，否则按三盲测考场等权均值排序并同时呈报待用户最终裁决。

5. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对：7 树互斥清单（含 `3b-5-fix8` 在内全部既有区间与 `[2026465400000, 2026465500000)` 零冲突）、冻结引擎 `8cb5e749`、主仓 `HEAD 406d1190` / `28` 项既有差异及 `55` 份前序清单核验、现行 `boot_id` 四进程 GPU 基线核对、`u1` 第 0 步 `0 ULP` 与 `u81 == J3 == J4` `u1` 采集零差、`T ∈ {3, 4}` 门控精确零残差/关闭行零梯度/`||g_trunk_from_res|| == 0`、`res_negsum` + `bucket_zero` + `lr_res = 25×, wd = 0.10` 全套 FP64/FP32 `< 1e-7` 单测、`3-perf3` 锁定扩展（禁 `P1c`）及 `17` 轴 Gram 与 `38` 锁判据口径。
   - 完成后封存 `phase3-search/3b-5-fix9/README.md`（含 `F1..H2` 与 `J3/J4` 全景表、五项门槛逐项判定、`Span` 演化、固定面板与 `R5_imm_win (n = 49)` / `res_negsum` 触发诊断、10 组盲测与四类终局/时代 II 蓝牌/`OneStep` 首分叉 `max_sci` 拆解，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动 70 分钟长训或替换 `u81`。

> **Phase 3b-5-fix9 验收结项与复核结论（2026-12-30）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix9/`，`evidence.sha256` 共 `1,431` 项 / `4,664,839,386` 字节，SHA-256 `498ba962d2a140ca01c46143281651c8f0098254f8e7f1f61ee1bab86461d18e`；`results/benchmark.json` 摘要 `59a3140b70c69310acf593c86f1541f3605d257b1a57583abd5cb2b8643f771f`；终点权重 `J3 runs/j305/u0020/state.pt` 摘要 `0534f54a...`、`J4 runs/j404/u0020/state.pt` 摘要 `192dcf39...`；独立实测 `sha256sum --quiet -c`（`2.17 s`）、`python3 -B seal.py verify`（`9.45 s`）与无 GPU 只读容器 `./analysis/readonly verify`（`169.14 s`、`visible_devices = void`、`1` 线程、`701,860` 面板区间 / `2,097,402` 固定与实时区间 / `5,120` 盲测局 / `2,041,627` CPU 重放步 / `134,596` OneStep 复搜 / `99,266` 漏防复查，主统计最大差 `8.53e-14`、`raw/metrics/r5_training_auc/trigger_sd` 零差、`passed = {J3: 5, J4: 5}`）全部通过；复核 `checks/test064`（`14.9807` 核纯外载隔离，复跑 `test064r` `5` 文件 `7,808,262 B` 零差）、`checks/j303`（第 12 批外载超限隔离，复跑 `j304` `6` 文件零差）、`checks/unitgpu01`、`checks/layout/labels.diff`、`checks/report01..02`、`checks/scope00` 及 `checks/concurrent/close`（`final.json c697c1d5`、`entry.sha256 d6a753e7`，签封前三次间隔 `65.67 s / 64.67 s` 核对 `9` 项纯 `local/` 并发改动且封存后 `10:15:32–10:19:46` 续改亦严格限于 `local/`；主仓 `HEAD 406d1190`、规格 `bca7a249`、非 `local/` 差异、冻结引擎 `8cb5e749` `435` 项、`7` 树 `484` 区间、`55` 份前序清单及 `3b-2 u81` `c1550aae` 均未变），零 BGA、零新 `v12`、零晋级、零提交）。
> **里程碑式全线达标（`Phase 3b-5` 首次双臂均通过 `5/5` 门槛与 `38/38` 固定面板锁）**：
> 1. **工程与梯度全过**：`u20` 价值投影峰值 `J3 0.1069 / J4 0.1824 << 0.70`、`D = 20A + R ≤ 4.66e-15`、`bucket_zero` 零锚点正则 `4,800` 项 FP32 逐位一致且 `0` 项未加权超 `1e-7`（加权最大差 `3.33e-9`）、关闭行残差/反向与主干回流严格 `0.0`、活动显存漂移 `0`、`Span` 稳健维持 `21.14 / 21.24`、负偶和触发率稳态仅 `6.01% / 6.93%`（`J4` 自博弈仅 `55/912,824 = 0.0060%` 开启，`16` 批含 `u20` 无开启 SP 行记 `None`）。
> 2. **三考场全面突破与双臂比较（按事前规则 `J4` 等权领先优先呈报，`J3` 保留作校准对照）**：
>    - **`J4 (T = 4)`（三考场等权均值 `70.54%`，`5/5`、`38/38`）**：**`OneStep G32(0.45) 88.09% [85.16%, 90.82%]`**（**反超 `u81 85.74%` `+2.34 pp`，显著领先 `J3 83.20%` `+4.88 pp [+1.37, +8.59]`，零漏防，且首次实现 `G32 − Greedy = +1.95 pp` 正向开搜收益！**）、**`PPO G32(0.45) 71.00% [66.89%, 74.90%]`**（相对 `u81 62.70%` **`+8.30 pp [+2.83, +13.67]`**，席 0 `71.09%` **`+14.06 pp`**，席 0 科学败局由 `70` 降至 `53` 局 `−6.64 pp`，深 1 跃变 `−0.0953`）、**`H2H vs u81 G32(0.45) 52.54% [48.63%, 56.45%]`**（净胜 `+26` 局：军事 `+10`、政治 `+15`、民事 `+1`、科学 `0`，四类终局零负项；时代 II `TakenVeto −2.92 pp` 优于 `u81`）；固定面板 `OneStep Gap = +0.0054`、`h02 = −0.0522`、`PPO 5` 符号 `V1 bias = +0.0037`、`v12 V0 MSE − u81 = −0.0033`。
>    - **`J3 (T = 3)`（三考场等权均值 `68.68%`，`5/5`、`38/38`）**：`OneStep G32(0.45) 83.20%`（`G32 − Greedy = +0.59 pp`，零漏防）、`PPO G32(0.45) 71.09%`（席 0 科学败局 `56` 局，深 1 跃变 `−0.1062`）、`H2H vs u81 51.76% [47.46%, 55.86%]`（净胜 `+18` 局：军事 `+15`、政治 `+8`、民事 `−5`、科学 `0`）；在固定面板 `PPO 5` 符号（`V0/V1 MSE 0.6477 / 0.6874` vs `J4 0.7240 / 0.7360`）与 `OneStep` 恰 3 符号换席步（`V1 MSE 1.2224` vs `J4 1.9640`）上误差更低；两臂在 `f1-ppo` `49` 个即胜行负估数均由 `u81 45/49` 降至 `7/49` 与 `9/49`（但相对其余 `1,021` 行 AUC 为 `0.5100 / 0.5249` 含 `0.5`，属整体校准上移而非专门识别即胜）。
> **正式裁决**：接受 `3b-5-fix9` 封存结项，认可按事前规则优先呈报 **`J4`** 并保留 **`J3`** 作校准对照；官方主候选暂维持 **`3b-2 u81`** 不变、未启动 70 分钟长训，呈报用户裁决下一阶段（是否以 **`J4` 配方启动 70 分钟 `Phase 3b-5` 正式长训**、是否先做 `J4` 大样本确认/`v12` 终局检阅或直接推进后续阶段）。

##### 5.3.28 Phase 3b-5-eval9 · 零训练大样本晋级检阅与 `Strategist v12` 实战终审（`J4 u20` / `J3 u20` 对 `3b-2 u81`，`12,288` 局，2026-12-30 已批准启动）

在 `Phase 3b-5-fix9` 实现双臂首次全线通过 `5/5` 门槛与 `38/38` 固定面板锁（`J4` 三考场等权 `70.54%`：`OneStep 88.09%`、`PPO 71.00%`、`H2H vs u81 52.54%`；`J3` `68.68%`）后，用户批准在启动任何 70 分钟长训之前，先对已封存的冻结终点 **`J4 u20`** 与 **`J3 u20`** 执行零训练、高统计功效的大样本晋级终审 **`Phase 3b-5-eval9`**（独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-eval9/`**），在全新互斥发牌域上同步完成 **`Strategist v12` 实战检阅**、**`1,024` 局直接互打（含 `J4 vs u81`、`J3 vs u81`、`J4 vs J3`）**、**`1,024` 局 `OneStep`** 与 **`1,024` 局 `PPO`**，为“是否直接晋级替换 `3b-2 u81`”及“后续长训采用 `T = 4` 还是 `T = 3`”提供终局证据。

全程**零权重更新、零训练、零 BGA 访问、零自动模型晋级（现役主候选暂仍为 `3b-2 u81`，待终审封存汇报后由用户最终裁决替换）、零主仓跟踪文件改动、严禁修改任何前序封存（`phase0/` 至 `phase3-search/3b-5-fix9/` 共 `56` 份清单）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程**；**本轮经用户明确批准对冻结检查点开放 `Strategist v12` 实战评测（严格仅作冻结评估，绝不用于任何训练）**。冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`schema 1 / action 1 / state 11`），钉住现行主仓 `HEAD 406d1190`、开工起点工作区状态与差异、冻结引擎 `435` 项源码及 `56` 份前序清单；宿主 GPU 门禁沿用已验现行 `boot_id` 四进程基线（`6c89972b-8fe9-416c-be77-25bdbe84a3ff`：`whisper-server 3429/25045`、`python 6098/25344`、`Chrome 105957/165811`、`Warp 109319/173465`，预检 GPU `≤ 15%`、零额外 PID；若 `boot_id` 或任一 PID/启动刻度变化立即停机申报）、**外部 CPU `≤ 12.0` 核纯正确性口径**（超 `3.5` 核窗标 `clock_eligible = false` 且耗时表空载/受载分列；若某非训练窗遇纯外部 CPU 超限，沿用原件钉住隔离、原条件复跑并逐字节核对的规范）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；盲测启用 `P4a、P4b、P4c`（禁 `P1c`），`relay32.cc` 仅更新发牌域白名单（含 `Mode::Strategist` 新域）并保留 `new-domain.diff`。

1. **三份锁定冻结检查点（零修改，开工前强制核对文件与参数 SHA-256 及前序隐情凭据）**：
   - **`u81`（现役官方主候选）**：`3b-2/runs/g03/u0081/state.pt`（SHA-256 `c1550aae4d2733662169866e3347f36e6a0a805b480aab6a9e5b8d9ea9b143f8`，`85` 张量）；
   - **`J4`（`3b-5-fix9` 优先候选，`T = 4`）**：`3b-5-fix9/runs/j404/u0020/state.pt`（SHA-256 `192dcf39fd532b5ccf0a74f63575b2f5cf317c7d20c6f6eb296962507f34352d`，`91` 张量，`gate_T = 4`）；
   - **`J3`（`3b-5-fix9` 校准对照，`T = 3`）**：`3b-5-fix9/runs/j305/u0020/state.pt`（SHA-256 `0534f54af1d9b3c93f218c2a2e875ee90e9689c269459abbdfcf5fafe2b01755`，`91` 张量，`gate_T = 3`）；
   - 外部冻结对手：`PPO u224 G32(0.10)`、原生 `OneStepBot`（`09f3d0c6b4abdb83`）、原生 `StrategistBot v12`（`9c3304c33e33df49`）。三份检查点在 `G32(0.45)` 下的 `2,303` 对隐情零差与 `72/72` 正对照已于 `3b-2` 与 `3b-5-fix9` 全量封存，本轮直接钉住其前序封存凭据摘要（不再重复跑 GPU 隐情夹具），但在全部 `12,288` 局实时推理中全程开启并核验 `J3 / J4` 硬门控不变量（`bad_off == base_changed == nonfinite == 0`）。

2. **专属全新互斥种子域与四大高功效考场（`[2026465500000, 2026465600000)`，`12` 组 = `12,288` 局，每组 `512` 副换座 = `1,024` 局；三名被测模型统一 `G32(c_eval = 0.45, kOn)`，`PPO` 固定 `G32(0.10)`）**：
   - **考场 1 · `Strategist v12` 实战终审（`[2026465570000, 2026465570512)`，`3` 组 = `3,072` 局）**：`g32h-u81-v12`、`g32h-j4-v12`、`g32h-j3-v12`。GPU 对局可启用 `fastv12::FastStrategist`（须断言 `fastv12::Identity() == StrategistPolicyHash() == "9c3304c33e33df49"`），**强制要求独立 CPU 重放对全部 `3,072` 局逐手与原生 `StrategistBot()` 比对实现 `0` 偏差**；
   - **考场 2 · 高功效直接互打（`[2026465590000, 2026465590512)`，`3` 组 = `3,072` 局）**：`g32h-j4-u81`、`g32h-j3-u81`、**`g32h-j4-j3`**（同 512 副牌直接决出 `J4` 与 `J3` 强弱）；
   - **考场 3 · 大样本 `OneStep`（`[2026465580000, 2026465580512)`，`3` 组 = `3,072` 局）**：`g32h-u81-one`、`g32h-j4-one`、`g32h-j3-one`（全量原生 `OneStepBot` 复搜与一手漏防证明，另报首分叉 `max_sci` 三档与无分叉拆解）；
   - **考场 4 · 大样本 `PPO u224 G32(0.10)`（`[2026465585000, 2026465585512)`，`3` 组 = `3,072` 局）**：`g32h-u81-ppo`、`g32h-j4-ppo`、`g32h-j3-ppo`（全量报告双席得分、席 0/1 得分、席 0 科学败局率、席 0 `tb2` 深 1 换席跃变及民事败局数）。
   - 全部 `12` 组均执行全量同批序复跑（`0` 字节差）与独立 CPU `pyspiel` 重放（`0` 规则误差）；所有统计统一使用 **`PCG64 20261216`、`10,000` 次按发牌聚类 Bootstrap 95% 区间**，完整报告四类终局净胜（军事/科学/政治/民事）、时代 II 蓝牌 `BareBlue / TakenBlue / ImpVeto / TakenVeto / Gumbel NetOutflow`、民事局蓝牌差与胜负分离度、以及 `J3 / J4` 在四大考场（尤其 `v12` 与直接互打）中的实走门控开启根/叶统计。可在报告中额外单列明确标注“仅作描述性汇总、不参与判门”的 `fix9 + eval9` 合并 `1,536` 局统计。

3. **事前锁定的 5 项直接晋级资格门槛（严格仅用本轮全新 `12,288` 局 `eval9` 独立判定 `J4` 与 `J3`，绝不事后放宽）**：
   1. **工程与精确性**：`12` 组 `12,288` 局全量同批序复跑 `0` 字节差、独立 CPU `pyspiel` 重放 `0` 误差、`3,072` 局 `v12` 与原生 `StrategistBot()` 逐手 `0` 偏差、`3,072` 局 `OneStep` 原生复搜与漏防证明全过、`J3/J4` 硬门控不变量 `bad_off == base_changed == nonfinite == 0`、零非有限/OOM/重试/显存漂移、四进程与 16 核门禁全过。
   2. **考场 1 · `Strategist v12 G32(0.45)` 非劣底线（`1,024` 局）**：配对差 `candidate − u81` 的 95% CI 上界 **`≥ 0.0 pp`** 且点估计 **`≥ −1.5 pp`**（单列是否实现统计显著反超 `CI 下界 > 0.0 pp`）。
   3. **考场 2 · `Direct H2H vs u81 G32(0.45)` 核心胜出（`1,024` 局）**：总得分点估计 **`> 50.0%`** 且 95% CI 下界 **`≥ 49.0%`**（显式标注是否达成 `CI 下界 > 50.0%` 统计显著单挑胜出，同时单列 `g32h-j4-j3` 直接互打结果）。
   4. **考场 3 · `OneStep G32(0.45)`（`1,024` 局）**：得分 **`≥ 80.0%`**、配对差 `candidate − u81` 的 95% CI 上界 **`≥ −1.0 pp`**、且一手漏防数 **`≤ u81`**（零新增漏防）。
   5. **考场 4 · `PPO u224 G32(0.10)`（`1,024` 局）**：双席配对差 `candidate − u81` 的 95% CI 下界 **`> 0.0 pp`**（统计显著胜出 `u81`）、席 0 科学败局率相对同轮 `u81` 点估计 **`≤ 0.0 pp`**、且席 0 `tb2` 深 1 换席跃变 **`≤ +0.05`**。
   - **评审推荐规则（仍停在评审点由用户裁决，绝不自动替换 `u81`）**：若某臂通过全部 `5/5` 门槛，则推荐晋级替换 `3b-2 u81`（两臂同过时先看 `g32h-j4-j3` 直接互打显著胜者，再按四考场等权均值排序并同时呈报）；若未全过 `5/5`，则暂维持 `3b-2 u81` 并依据 `v12 / H2H / J4-vs-J3` 实测数据向用户呈报下一步长训或修复选项。

4. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 对局前须先向「训练监督」发送简明 `question` 核对：7 树互斥清单（含 `3b-5-fix9` 在内全部既有区间与 `[2026465500000, 2026465600000)` 零冲突）、`3` 份冻结检查点与前序隐情凭据 SHA-256、主仓 `HEAD 406d1190` / 开工工作区快照 / 冻结引擎 `8cb5e749` `435` 项 / `56` 份前序清单、现行 `boot_id` 四进程基线核验、`relay32.cc` 新域白名单 `new-domain.diff`（含 `Mode::Strategist`）与 `FastStrategist == StrategistBot` 原生一致性单测、以及 `12` 组参数与 5 项晋级判据口径。
   - 完成后封存 `phase3-search/3b-5-eval9/README.md`（含 4 考场 12 组完整得分与配对区间、`J4 vs J3` 直接互打、四类终局、时代 II 蓝牌与民事诊断、门控开启统计、5 项晋级门槛逐项判定、描述性 `fix9 + eval9` 合并参考，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经用户批准绝不替换 `u81` 或启动长训。

> **Phase 3b-5-eval9 验收结项与晋级复核结论（2026-12-30）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-eval9/`，`evidence.sha256` 共 `625` 项 / `5,079,363,486` 字节，SHA-256 `cf96120b94f850735d8a0cb52a3241be3e98e07a4afc236d3592b72d2bd737fe`；`results/benchmark.json` 摘要 `43265ab89fd0023b6be8b590349d671e1a2bfb66c070b53f6e936c9049c6f4f8`；独立实测 `sha256sum --quiet -c`（`2.40 s`）、`python3 -B seal.py verify`（`7.38 s`）与无 GPU 只读容器 `./analysis/readonly verify`（`61.38 s` / 容器内 `60.94 s`、`visible_devices = void`、`1` 线程、`12,288` 局 / `4,910,015` 步 / `4,298,856,336 B` 轨迹 / `67,929,556 B` 科学输入 / `186,354` 手原生 `v12` / `169,350` 手原生 `OneStep` / `119,631` 漏防证明根 / `33,964,778` 网络请求 / `7,364` 区间 / `30,471` 标量，`max_diff = 0.0`、`raw_equal = true`、`passed = {j3: 4, j4: 5}`）全部通过；复核 `checks/reboot/idle01.json` 与 `resume.diff`、`checks/scope00`、`checks/native01..02`（`505` 手零差）、`checks/cpu00` 及 `checks/seal00`（`3-perf3` `104` 项来源清单修正，前后复算零差）；主仓 `HEAD 406d1190`、`35` 项起点差异、冻结引擎 `8cb5e749` `435` 项、`56` 份前序清单及冻结检查点均首尾未变，零训练、零 BGA、零自动晋级、零提交）。
> **决定性晋级结论（仅 `J4 u20` 通过全部 `5/5` 事前晋级门槛，并在全部四大独立考场同时统计显著战胜 `3b-2 u81`）**：
> 1. **`J4 u20`（`T = 4`，`3b-5-fix9/runs/j404/u0020/state.pt`，`192dcf39...`）— `5/5` 全过，四场等权均值 `72.19% [70.90%, 73.46%]`（较 `u81 67.31%` 全面高 `+4.88 pp`）**：
>    - **工程与不变量（过）**：`12,288` 局全量同序复跑、独立 CPU 重放、原生 `v12/OneStep` 逐手、漏防证明及含填充图硬门控不变量（`bad_off == base_changed == nonfinite == 0`）均零差，四进程与 `16` 核门禁、零显存漂移全过。
>    - **`Strategist v12 G32(0.45)`（过且显著反超）**：**`73.83% [71.09%, 76.56%]`**（`756/0/268`）对 `u81 69.63% [66.70%, 72.56%]`，配对差 **`+4.20 pp [+0.78, +7.71]`**（席 1 **`+7.03 pp [+1.95, +12.11]`**；净胜多 `+86` 局，其中民事 `+73` 局、政治 `+21` 局、科学 `+2` 局、军事 `-10` 局）。
>    - **`Direct H2H vs u81 G32(0.45)`（过且显著单挑胜出）**：**`54.30% [51.56%, 56.93%]`**（`556/0/468`，净胜 `+88` 局：军事 `+26`、政治 `+9`、民事 `+53`、科学 `0`，四类终局零负项）。需如实注明：该组实走门控仅开 `2 / 59,871` 根（`0.0033%`）与 `33 / 1,847,681` 有效叶（`0.0018%`），因此互打增益来自全网联合演化而非单独阈值切换。
>    - **`OneStep G32(0.45)`（过且显著反超、零漏防）**：**`89.26% [87.30%, 91.11%]`**（`914/0/110`）对 `u81 84.96%`，配对差 **`+4.30 pp [+1.56, +6.84]`**，**`0` 局漏防**（政治净胜由 `-40` 翻正至 `+4`，科学败局由 `90` 降至 `66`，军事净胜由 `+68` 增至 `+127`）。
>    - **`PPO u224 G32(0.10)`（过且显著反超）**：**`71.39% [68.65%, 74.02%]`**（`731/0/293`）对 `u81 64.65%`，配对差 **`+6.74 pp [+3.03, +10.55]`**（席 0 `71.09%` **`+13.28 pp [+7.62, +18.75]`**，席 0 科学败局由 `160/512` 降至 **`113/512`** `−9.18 pp [−14.06, −4.10]`，席 0 `tb2` 换席跃变 `-0.0919 ≤ +0.05`）。
> 2. **`J3 u20`（`T = 3`，`0534f54a...`）— `4/5`（仅 `OneStep` 单局漏防未过）**：四场等权均值 `71.73% [70.43%, 73.00%]`（`J4 − J3 = +0.46 pp [-1.00, +1.95]`）；`v12 71.88%`（`+2.25 pp [-1.27, +5.76]`，过底线但未显著反超 `u81`）、`H2H vs u81 55.96% [53.22%, 58.69%]`（显著胜出）、`J4 vs J3 48.24% [45.61%, 50.88%]`（区间跨 `50%`，未分出显著胜者，军事 `+29` / 政治 `0` / 民事 `-65`）、`PPO 70.61%`（`+5.96 pp [+2.34, +9.38]`，席 0 科学败局 `118/512`）、`OneStep 88.48%`（`+3.52 pp [+0.98, +6.05]`）但发牌 `2026465580301` 席 1 `step 346 (turn 64, 时代 2)` 在存在 `5` 个已证安全动作时选 `2004 ActivateDivinity` 被 `OneStep` 以 `47 ConstructBuilding` 直接军事获胜，计 `1` 局漏防（未过 `≤ 0` 门槛）。
> **正式裁决**：接受 `3b-5-eval9` 封存结项；同意仅提请用户批准将 **`J4 u20`（`T = 4`，`192dcf39...`）** 正式晋级替换 `3b-2 u81` 为新官方主候选，保留 `J3` 作对照。**2026-12-30 用户已正式批准**：晋级 **`J4 u20`（`T = 4`，`artifacts/restart-s3/arch-v2/phase3-search/3b-5-fix9/runs/j404/u0020/state.pt`，SHA-256 `192dcf39fd532b5ccf0a74f63575b2f5cf317c7d20c6f6eb296962507f34352d`）** 替换 `3b-2 u81`（保留只读作历史基线）为**新官方主候选**，并以 **`J4 u20`** 为起点立即启动 70 分钟 `Phase 3b-5` 正式长训（见 `§5.3.29`）。

##### 5.3.29 Phase 3b-5 · 新官方主候选 `J4 u20` 70 分钟正式长训（`4,200 s`）与 `12,288` 局四大考场全盲终审（2026-12-30 用户已批准启动）

用户已于 2026-12-30 正式批准两项决定：① **正式晋级 `J4 u20`（`V2-96-Aux-GatedResV`，`T = 4`，`3b-5-fix9/runs/j404/u0020/state.pt`，文件 SHA-256 `192dcf39fd532b5ccf0a74f63575b2f5cf317c7d20c6f6eb296962507f34352d`，`91` 张量参数摘要 `9308cc97...`，`base_tick = 7,218`、`res_tick = 600`）替换 `3b-2 u81` 为新官方主候选**（`3b-2 u81` 保留只读作历史基线，绝不改动任何前序封存目录）；② 以 **`J4 u20`** 为连续起点，在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5/`** 启动 **70 分钟（`4,200 s` 纳秒账本，预计约 `105–112` 新批、`u21..u125+`）单臂正式长训与 `12,288` 局四大考场全盲终审 `Phase 3b-5`**，验证经 `3b-5-fix9` 与 `3b-5-eval9` 双重证实的 `J4` 配方在 5× 预算长程续训下能否持续稳定提升综合棋力、同时守住全部校准与零漏防底线。

全程**零 BGA 访问**（严禁读取或挂载任何 BGA 分区）、**训练期零 `v12` 与零 `OneStep` 接触**（`v12` 与 `OneStep` 严格仅在终审盲测阶段只读评测冻结检查点）、**零自动模型晋级**（本轮封存汇报前新官方主候选恒定为 `J4 u20`，终审后再由用户决定是否晋级 `3b-5 u_end`）、**零主仓跟踪文件改动、严禁修改任何前序封存（`phase0/` 至 `phase3-search/3b-5-eval9/` 共 `57` 份清单）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程**。冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`schema 1 / action 1 / state 11`），钉住主仓 `HEAD 406d1190`、开工起点工作区状态与差异、冻结引擎 `435` 项源码及 `57` 份前序清单；宿主 GPU 门禁沿用已验现行 `boot_id` 四进程基线（`6c89972b-8fe9-416c-be77-25bdbe84a3ff`：`whisper-server 3429/25045`、`python 6098/25344`、`Chrome 105957/165811`、`Warp 109319/173465`，预检 GPU `≤ 15%`、零额外 PID；若 `boot_id` 或任一 PID/启动刻度变化立即停机申报）、**外部 CPU `≤ 12.0` 核纯正确性口径**（超 `3.5` 核窗标 `clock_eligible = false` 且耗时表空载/受载分列；若某单批或非训练窗遇纯外部 CPU 超限，保留原件钉住隔离并从上一清洁收据/原条件复跑核对）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试；训练与盲测沿用 `3-perf3` 锁定扩展（禁 `P1c`），`train_school.cc` 与 `relay32.cc` 仅更新发牌域白名单并保留 `new-domain.diff`。

1. **专属互斥全新种子域（`[2026466000000, 2026467000000)`，`1,000,000` 副，全 7 棵工作树与含 `3b-5-eval9` 在内全部 `493` 个既有区间零冲突）**：
   - **`Phase 3b-5` 训练域**：**`[2026466000000, 2026466500000)`**（`500,000` 局；采用累计 `J4` 批号 **`u = 21, 22, ..., u_end`**，对应 `k = u − 20 ≥ 1`，第 `u` 批固定使用 `[2026466000000 + 512 * (u − 21), 2026466000000 + 512 * (u − 20))`）；
   - **`Phase 3b-5` 专属全盲终审域（`[2026466800000, 2026466900000)`，`13` 组 = `12,288` 局）**：
     - **考场 1 · Direct H2H（`[2026466800000, 2026466800512)`，`512` 副换座 = `1,024` 局/组，`5` 组 = `5,120` 局）**：`g32h-end-j4`（`u_end vs J4 u20`，双 `G32(0.45)`）、`g64h-end-j4`（双 `G64(0.45)`）、`greedy-end-j4`（双 `Bare(greedy/argmax)`）、`g32h-end-u81`（`u_end vs 3b-2 u81`，双 `G32(0.45)`，历史桥接）、`g32h-mid-j4`（`u_mid vs J4 u20`，双 `G32(0.45)`，中程缩放轨线）；
     - **考场 2 · `OneStep` OOD（`[2026466810000, 2026466810512)`，全量原生复搜与漏防证明，`4` 组 = `3,072` 局）**：`g32h-j4-one` 与 `g32h-end-one`（各 `512` 副 = `1,024` 局，`G32(0.45)`），以及 `greedy-j4-one` 与 `greedy-end-one`（取前 `256` 副 `[2026466810000, 2026466810256)` 各 `512` 局，用于诊断 `G32 − Greedy` 开搜收益）；
     - **考场 3 · `PPO u224 G32(0.10)`（`[2026466820000, 2026466820512)`，`512` 副换座 = `1,024` 局/组，`2` 组 = `2,048` 局）**：`g32h-j4-ppo`、`g32h-end-ppo`（被测方 `G32(0.45)`，`PPO` 恒用 `G32(0.10)`）；
     - **考场 4 · `Strategist v12`（`9c3304c33e33df49`，`[2026466830000, 2026466830512)`，`512` 副换座 = `1,024` 局/组，`2` 组 = `2,048` 局）**：`g32h-j4-v12`、`g32h-end-v12`（被测方 `G32(0.45)`；实战可用 `FastStrategist`，独立 CPU 重放须对全部 `2,048` 局逐手与原生 `StrategistBot()` 比对实现 `0` 偏差）。

2. **70 分钟正式长训合同（`4,200 s` 纳秒账本，完全继承经证实的 `J4` 配方，零机制改动）**：
   - **连续起点与优化器继承**：只读载入新官方主候选 **`3b-5-fix9/runs/j404/u0020/state.pt`**（SHA-256 `192dcf39...`，`91` 模型张量 `9308cc97...` + `267` AdamW 张量，共 `358` 张量；`base_tick = 7,218`、`res_tick = 600`、`gate_T = 4`），完整继承全部模型参数、`exp_avg_sq` 与双时钟（`base_tick` 与 `res_tick` 连续递进）。批次按累计 `J4` 批号 **`u = 21, 22, ..., u_end`** 推进，每批排列种子 `20262298 + u`（与 `fix9` `u1..u20` 严格互斥），`epochs = 2`，每轮均衡切分 `K = (N + 4095) // 4096` 块（`np.array_split(perm, K)`），`grad_clip = 0.5`，`R2` 仅批首清零 `exp_avg`（轮间保留）。
   - **严格锁定 `J4` 损失函数与平滑冷却学习率**：
     - 损失与 `3b-5-fix9` `J4` 逐项逐位一致：`distill = 2.00`、`anchor = 0.10`、`entropy = 0.0`、`outcome = 0.06`、`margin = 0.05`、`cliff_t6 = 0.12`、`even = 0.0`（仅诊断）；`value = 1.0 * (0.12 * sp_bo + 0.08 * sp_live + 0.04 * orig_res + 0.03 * pub_res)`（`T = 4`，`active = (max_sci >= 4)`，`bucket(..., active, 32)`，`value_res` 输入严格为 `cat(h.detach(), sci6(cont).detach())` 保证 `||g_trunk_from_res|| == 0.0`）；`res_reg = 1.0 * (0.025 * sp_penalty + 0.05 * priv + 0.20 * negsum)`（全部采用 `bucket_zero` 零锚点，其中 `sp_penalty` 下限 `16`、`priv` 与 `negsum = clamp_min(-(a_pub + a_mir), 0)^2` 下限 `32`）；全部标量采用 `pair_sum`（FP32 `TwoSum`）。
     - 优化器沿用 fused `AdamW(eps = 1e-5, betas = (0.9, 0.999))` 三组参数（`83` 原网张量 `lr, wd = 0`；`2` 残差线性权重 `25*lr, wd = 0.10`；`4` 残差归一化/偏置 `25*lr, wd = 0`）。
     - 学习率无缝衔接 `fix9` 冷却曲线：**`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`**（`u = 21 → 9.7125e-6`，`u = 81` 起平稳保持 `6.00e-6`），`lr_res(u) = 25 * lr(u)`。
   - **均衡双通道纯强搜索神经网络对手池（`512` 局/批，零规则对手；升级单槽历史以原生兼容 `85/91` 张量）**：
     - 学习席统一 **`G64 (64, 8, 9, kOn, c_scale = 0.10, τ_root = 1.0)`**；全部冻结网络对手统一 **`G32 (32, 8, 7, kOn, c_scale = 0.10, τ_root = 1.0)`**；
     - 通道配比：`384` 局双边 `G64(0.10)` 自博弈（每通道 `192` 局）+ `64` 局单边对冻结 `PPO u224 G32(0.10)`（`slot 2`）+ `32` 局单边对冻结 `R2 u157 G32(0.10)`（`slot 1`）+ `32` 局单边对单槽历史 `G32(0.10)`（`slot 100`）；
     - **单槽历史升级（关键工程约束）**：`slot 1` 与 `slot 2` 维持原 `85` 张量固定地址；**`slot 100` 于启动时升级为 `V2-96-Aux-GatedResV (T = 4)` 固定地址槽**（单独报告其 `audit_gate`，绝不与主学习网络 `slot 0` 的门控计数混算）。历史池固定顺序为 **`pool(u) = ['u0224', 'u81', 'j4_u20', *已存 3b-5 正 20 倍数累计批号升序（如 40, 60, 80, 100, ...）]`**，抽样规则为 **`SplitMix64(20261216 ^ u) % len(pool(u))`**。当抽中旧 `85` 张量成员（`u0224` 或 `u81`）时，向 `slot 100` 载入其 `85` 份原权重并置 `value_res` 末层全零（开训前单测须证明相对原生 `85` 张量推理 **`0 ULP`** 等价）；当抽中 `91` 张量成员（`j4_u20` 或 `3b-5` 里程碑）时，按 `strict = True` 直接载入全部 `91` 张量。
   - **预算、分窗冷续、持久化与硬熔断**：
     - **纳秒账本停机**：累计清洁同步批墙钟首次 **`cum_ns ≥ 4,200 s`** 跑完当批停机（安全上限 `u ≤ 160`）；建议按每 `10` 批或 `20` 批一窗从批界冷恢复推进（具体每窗批数于开训准入锁死），每批独立落地 `batch.json`、`summary.json` 与 `state.pt`（保证单批外部 CPU 超限隔离后可从上一清洁收据无损冷续），全量 `trajectory.npz` 与 `post.npz` 至少于三哨兵及每 `20` 批里程碑（或全批）持久保存。
     - **硬熔断（任一触发即写 `windows/ABORT.json` 并立即停机上报）**：① 任一非有限 / OOM / 分配重试 / `active_bytes` 漂移 `≠ 0` / `behavior > 5e-4` / `bad_off > 0` / `base_changed > 0` / `off_backward_nonzero > 0` / `||g_trunk_from_res|| > 0`；② 连续 `3` 批非强制更新后 `raw_entropy < 0.20` 或 `> 1.50` 或 `anchor_kl > 0.08` 或 `raw_span < 4.0`；③ 长程残差失控熔断：连续 `3` 批 `max_abs(a_res) > 10.0` 或连续 `5` 批 `negsum_rate > 0.35`。

3. **三哨兵审计、全轨迹固定面板体检与 `12,288` 局盲测终审**：
   - **三哨兵与工程铁证**：对 **`u21`（首新批）**、**`u_mid`（距 `(20 + u_end) // 2` 最近的正 `20` 倍数累计批号，平距取早）**、**`u_end`** 执行独立重采（零字节差）、独立 CPU `pyspiel` 零差重放（`1,536` 局）与两轮 `17` 轴在轨 Gram 审计（`D = 20A + R < 1e-12`，`res_reg` 全项 FP32 逐位复核，终点 `u_end` **`max(value_total_proj) < 0.70`**）；执行 **`u_{end-1} → u_end`** 独立进程冷恢复核验（`358` 张量与状态逐字节零差）；对 **`u_end`** 执行 `G32(0.45)` 与 `G64(0.10)` 两档 `2,303` 对隐情零差 + `72/72` 正对照（`J4 u20` 与 `u81` 钉住前序已封存隐情凭据）。
   - **全轨迹固定面板体检（零对局、高信息密度）**：在 `3b-5-fix9` 全部 `6` 份锁定固定面板（`u91-one`、`u91-v12`、`u91-neural`、`f1-ppo`、`g32a/u01`、`g64a/u01`）与 `38/38` 防作弊锁上，逐一评估 **`J4 u20`（起点）+ 每 `20` 批里程碑（`u40, u60, u80, u100, ...`）+ `u_end`**，完整绘制 `OneStep` 同根差、`PPO 4/5` 符号校准、`R5_imm_win (n = 49)`、`v12 V0 MSE`、`priv0` 随批数的演化曲线。
   - **13 组 `12,288` 局全盲终审（`[2026466800000, 2026466900000)`）**：全量执行同批序复跑（`0` 字节差）、独立 CPU `pyspiel` 重放（`0` 规则差）、原生 `StrategistBot()` 逐手 `0` 差（`2,048` 局）与原生 `OneStepBot` 全量复搜及漏防证明（`3,072` 局），统一用 `PCG64(20261216)` `10,000` 次发牌聚类 Bootstrap 报告得分、同牌配对差、四类终局净胜、时代 II 蓝牌否决与民事分解、以及实走根/有效叶门控统计。

4. **事前锁定的 5 项新晋级门槛（以 `J4 u20` 为新官方基准检验 `3b-5 u_end`，绝不事后放宽）**：
   1. **工程、梯度与不变量**：全程零硬熔断；`slot 100` `0-ULP` 与 `u21` 继承单测通过；全流程 `bad_off == base_changed == off_backward_nonzero == nonfinite == 0` 且 `||g_trunk_from_res|| == 0.0`；`u_end` `max(value_total_proj) < 0.70` 且 `D = 20A + R < 1e-12`；三哨兵、`358` 张量冷恢复、`u_end` 两档 `2,303/72` 隐情、`13` 组 `12,288` 局同序复跑/CPU 重放/原生 `v12` 与 `OneStep` 零差、四进程/16 核/零显存漂移全过。
   2. **固定面板 `38/38` 防作弊锁（`u_end`）**：`u_end` 在全部 `6` 份固定面板上通过 `§5.3.27` 全部 `38/38` 子条件（守住长训零校准退化）。
   3. **考场 1 · Direct H2H vs 新主候选 `J4 u20`（`G32(0.45)`，`1,024` 局）**：`u_end vs J4 u20` 总得分点估计 **`> 50.0%`** 且 95% CI 下界 **`≥ 49.0%`**（单列是否达成 `CI 下界 > 50.0%` 统计显著胜出，并同步汇报 `G64(0.45)`、`Bare(greedy)`、`u_mid vs J4 u20` 与 `u_end vs u81`）。
   4. **考场 4 · `Strategist v12 G32(0.45)` 相对 `J4 u20` 非劣（`1,024` 局）**：配对差 `u_end − J4 u20` 的 95% CI 上界 **`≥ 0.0 pp`** 且点估计 **`≥ −1.5 pp`**（单列是否达成 `CI 下界 > 0.0 pp` 统计显著反超 `J4 u20`）。
   5. **考场 2 & 3 · `OneStep` 与 `PPO` 相对 `J4 u20` 零退步（各 `1,024` 局）**：
      - `OneStep G32(0.45)`：得分 **`≥ 85.0%`**、配对差 `u_end − J4 u20` 的 95% CI 上界 **`≥ −1.0 pp`**、且一手漏防局数 **`≤ J4 u20`**（零新增漏防）；
      - `PPO u224 G32(0.10)`：配对差 `u_end − J4 u20` 的 95% CI 上界 **`≥ −1.0 pp`**、席 0 科学败局率差 `u_end − J4 u20` 点估计 **`≤ +2.0 pp`**、且席 0 `tb2` 深 1 换席跃变 **`≤ +0.05`**。
   - **评审规则（停机待用户裁决，绝不自动替换 `J4 u20`）**：`u_end` 通过 `5/5` → 推荐提请用户将 `3b-5 u_end` 晋级替换 `J4 u20`；未全过 `5/5` → 维持 `J4 u20` 为官方主候选，并依据全轨迹固定面板与 `u_mid vs J4 u20` 实测决定是评估早段峰值里程碑还是分析长程瓶颈。

5. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对：7 树互斥清单（含 `3b-5-eval9` 在内 `493` 区间与 `[2026466000000, 2026467000000)` 零冲突）、`HEAD 406d1190` / 开工工作区快照 / 冻结引擎 `8cb5e749` `435` 项 / `57` 份前序清单、新主候选起点 `J4 u20`（`192dcf39...` / `9308cc97...` / `base_tick = 7,218` / `res_tick = 600` / `358` 张量加载零差）、现行 `boot_id` 四进程空闲核验与 `P3` 余量、`slot 100` `GatedResV (T = 4)` 载入 `u0224`/`u81` 的 `0 ULP` 单测与 `slot 0`/`slot 100` 分离门控审计、`J4` 损失与 `lr(u)` 冷却单测、`new-domain.diff`、`FastStrategist == StrategistBot` 原生单测、每窗批数/持久化与全部熔断/判据口径。
   - 完成后封存 `phase3-search/3b-5/README.md`（含 `u21..u_end` 训练曲线与 `Span / flip / negsum / a_res` 演化、三哨兵 Gram、全轨迹固定面板 `u20 → u40 → ... → u_end`、13 组 `12,288` 局全盲终审表、5 项晋级门槛逐项判定与完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经用户批准绝不替换 `J4 u20` 或启动后续阶段。

> **Phase 3b-5 验收结项与复核结论（2026-12-30）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5/`，`evidence.sha256` 共 `1,998` 项 / `59,649,313,615` 字节，SHA-256 `7d20fc5b1277a46d458ef353ce8e002cb321dac7744fc247ce5276449348ea34`；`results/benchmark.json` 摘要 `997a1b7887f1210bca279ae4d4b1a2b1b7809a7b35ccf6c8f50c716055caff18`；终点权重 `runs/long12/u0125/state.pt` 摘要 `453f38bd...` / 参数 `5f42db6a...` / 双时钟 `10,368` 与 `3,750`；独立实测 `sha256sum --quiet -c`（`28.08 s`）、`python3 -B seal.py verify`（`72.67 s`）与无 GPU 只读容器 `./analysis/readonly verify`（`255.42 s` / 容器内 `253.94 s`、`visible_devices = void`、`1` 线程、`105` 批 `53,760` 训练局 / `12,288` 盲测局 / `4,921,170` 步 / `4,332,557,760 B` 搜索带 / `11,196` 主区间 / `460,988` 面板区间 / `50,380,908` 标量，`identity_error = 3.775e-15`、`max_diff = 8.53e-14`、`raw_equal = true`、`passed = 2`）全部通过；逐一复核 `long01`、`cold01`/`cache01..03r`（只读 `posix_fadvise` 归还本轮页缓存，清单零变）、`test032`（闲置槽 8 元数据修正与 `7,101,036 B` 零差重跑）、`play02/05/06/07`（含 `play06` 瞬时外部 GPU PID `3586220` 整窗隔离、`60.26 s` 连续复核与原牌复跑逐字节零差）、`fp32audit` 及 `layout.diff`；主仓 `HEAD 406d1190` 与 `35` 项既有差异、冻结引擎 `8cb5e749` `435` 项、`7` 树 `493` 既有区间、`57` 份前序清单及 `J4 u20` 均首尾未变，零 BGA、零晋级、零提交）。
> **关键科学结论（工程与梯度彻底稳态，但 `u125` 仅过 `2/5` 门槛、暴露 `G64(c_train = 0.10)` 长程策略软化与基座估值退化）**：
> 1. **通过的 `2/5` 门槛**：① **工程、梯度与不变量（过）**：`u21..u125` 共 `105` 批 `4,206.26 s` 零硬熔断、活动显存漂移 `0`、`slot 100` `0 ULP`、三哨兵（`u21/u80/u125`）`1,536` 局与 `358` 张量冷恢复零差、终点价值投影峰值 **`0.233098 << 0.70`**、`D = 20A + R ≤ 3.775e-15`、`3,150` 小批残差正则 FP32 逐位零差、`G32(0.45)/G64(0.10)` 各 `2,303/72` 隐情全过；② **固定面板（过）**：`u125` 通过 `38/38`（全轨迹仅 `u100` 短暂 `36/38`，`u120/u125` 恢复 `38/38`；`PPO` 5 符号 `49` 个即胜行负估从 `9` 降至 `2`，但相对其余 `1,021` 行 AUC `0.5305` 仍含 `0.5`）。
> 2. **未过的 `3/5` 门槛（均指向非科学常规对局退步，而 `PPO` 持续向好）**：
>    - **Direct H2H vs `J4 u20`（未过）**：`G32(0.45)` 得 **`49.02% [46.19%, 51.86%]`**（军事 `+31`、政治 **`-43`**、民事 `-8`）；**`G64(0.45)` 显著落败 `46.19% [43.16%, 49.22%]`**（军事 `-2`、政治 **`-42`**、民事 **`-34`**）；`Bare(greedy)` `48.44%`（政治 **`-33`**、民事 `-19`）；中点 `u80 vs J4 u20` 为 `50.05% [47.12%, 52.93%]`（`u125 − u80 = −1.03 pp [-4.69, +2.73]`，不足以认定中点是峰值，但 `u80 → u125` 席 0 民事胜局流失 `21` 局、政治净胜 `-15 → -43`）；对历史 `u81` 仍为 `51.17%`。
>    - **`Strategist v12 G32(0.45)`（未过）**：`68.55%` 对 `J4 u20 70.70%`，配对差 **`-2.15 pp [-5.57, +1.37]`**（点值低于 `-1.5 pp` 底线；席 0 少得 `22` 分，民事胜 `372 → 352`、政治败 `71 → 86`）。
>    - **`OneStep` 与 `PPO` 联合门槛（未过，仅 `OneStep` 配对差失守）**：`OneStep G32(0.45)` 得 **`85.25%`** 对 `J4 u20 89.84%`，配对差 **`-4.59 pp [-7.32, -1.86]`**（双臂均 **`0` 漏防**，多输科学 `28`、政治 `13`、军事 `6` 局；`Greedy` 漏防翻倍 `6 → 12`）；`PPO u224` 反超达 **`71.78%`** 对 `J4 u20 70.51%`（`+1.27 pp`，席 0 科学败局 `114 → 102` `−2.34 pp`，`tb2` 跃变 `-0.0921`）。
> 3. **与既往诊断高度呼应的长程退步信号（待只读精准归因）**：`u20 → u125` 呈现单调策略软化（训练 `span 21.20 → 19.81`、`entropy 0.359 → 0.399`、`distill_kl 0.023 → 0.028`、`flip 4.1% → 4.9%`、`v12 BareBlue 45.57% → 41.12%`、`OneStep` 首选奇迹 `22.1% → 31.5%`）及基座常规估值退化（`g32a MSE 0.596 → 0.604`、`v12` 时代 III 民事 MSE `0.109 → 0.146` 与胜负分离度 `0.971 → 0.761`、`OneStep` 时代 III 民事 MSE `0.063 → 0.139`、`G64` 互打较 `G32` 进一步下滑 `-2.83 pp`），而三哨兵中基座原网价值梯度投影仅占 **`~0.010`** 且训练教师为低权威度 **`G64(c_train = 0.10)`**。
> **正式裁决**：接受 `3b-5` 封存结项，**不晋级 `u125`，继续保留 `J4 u20`（`T = 4`，`192dcf39...`）为官方主候选**；`训练s3` 停机待命，呈报用户裁决下一步（优先建议先执行零训练只读归因 + `2×2` 策略/价值交叉诊断，精准切分“长程策略软化（`c_train = 0.10` / 政治与席 0 民事选招）”与“基座常规估值退化（`v_base` 梯度权重/监督范围）”的各自贡献后再设计下一版长训配方）。

##### 5.3.30 Phase 3b-5-diag · `u125` 长程失分只读取证与 `2×2` 策略/价值因果交叉诊断（零训练，2026-12-30 用户已批准启动）

用户已于 2026-12-30 批准继续保留 **`J4 u20`**（`T = 4`，`192dcf39...`）为官方主候选，在设计下一轮长训配方之前，先在独立封存目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-diag/`** 执行轻量级、零训练的 **`Phase 3b-5-diag`**（**Part A 已封存 `3b-5` 轨迹只读取证 + Part B 同节点 `2×2` 策略/价值因果交叉干预**），一次性精确回答两大决定性问题：① `u125` 相对 `J4 u20` 在 `G64` 互打（`46.19%`，`−3.81 pp`）、`G32` 互打（`49.02%`，政治 `−43`、席 0 民事自 `u80` 流失 `21` 局）、`Strategist v12`（`−2.15 pp`）与 `OneStep`（`−4.59 pp`，科学多输 `28`、政治多输 `13`）上的退步，在具体对局中**最早于哪类局面与选招上失守**；② 该退步由**裸策略漂移/软化（`P125`）**、**常规盘面基座估值退化（`V125`）**还是**`P×V` 交互**主导，各自贡献多少百分点。

全程**零权重更新、零训练、零 BGA 访问、零新增 `v12` 对局、零模型晋级（现役主候选恒定为 `J4 u20`）、零主仓跟踪文件改动、严禁修改任何前序封存（`phase0/` 至 `phase3-search/3b-5/` 共 `58` 份清单）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程**。冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`schema 1 / action 1 / state 11`），钉住主仓 `HEAD 406d1190`、开工起点工作区状态与差异、冻结引擎 `435` 项源码及 `58` 份前序清单；宿主 GPU 门禁沿用已验现行 `boot_id` 四进程基线（`6c89972b-8fe9-416c-be77-25bdbe84a3ff`：`whisper-server 3429/25045`、`python 6098/25344`、`Chrome 105957/165811`、`Warp 109319/173465`，预检 GPU `≤ 15%`、零额外 PID）、**外部 CPU `≤ 12.0` 核纯正确性口径**（超 `3.5` 核标 `clock_eligible = false` 且空载/受载分列；纯外载超限窗口沿用原件隔离与原牌复跑逐字节核对）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试（禁 `P1c`）；仅更新 `relay32.cc` 发牌域白名单并保留 `new-domain.diff`。

1. **Part A · 零新增对局只读逐局取证与同盘面里程碑轨迹扫描（严格只读消费已封存 `3b-5/` 与 `3b-5-fix9/` 档案）**：
   - **A1 · 互打席 0 民事与政治失分取证**：基于已封存 `3b-5` 互打档案（`play01 G32`、`play02r G64`、`play03 Greedy`、`play05rr u80 G32`），逐副分席对比 `u125`、`u80` 与 `J4 u20`：
     - 统计全动作族分布（建造建筑/奇迹/弃牌/神祇/法令/放影响力/移影响力/阴谋，细拆时代 I/II/III 蓝/绿/红/黄/参议员及 `4/5` 厅预警步）；
     - 聚焦 `u125` 政治败局（`G32 84 / G64 75 / Greedy 69`）与 `u80 → u125` 席 0 民事净流失 `21` 局，分别记录**裸策略首选、搜索改进首选、实走动作、`V(root)`、`Q(taken) − Q(bare_top1)`、门控开关及搜索是否改选**，定位两网首次在政治厅控制与民事蓝牌/奇迹上拉开差距的时代与动作模式。
   - **A2 · `OneStep` 科学（`+28` 败）与政治（`+13` 败）首次失守防线取证**：基于已封存 `play06rr`（`J4 G32`）、`play07rr`（`u125 G32`）及 `play08/09`（`Greedy`），逐局复盘 `J4` 胜而 `u125` 负的 `121` 局（重点 `28` 局新增科学败局与 `13` 局新增政治败局）：
     - 按对手科学符号推进节点（`0→1→2→3→4→5→6`）与参议院厅数（`3→4→5→6`），对比 `u125` 与 `J4 u20` 在 **`max_sci < 4`（门控关闭）** 与 **`max_sci ≥ 4`（门控开启）** 两段内的绿牌争抢/截断率、奇迹建造率、放影响力率、裸首选 vs 搜索改选差异，确定 `u125` 是在门控开启前就已丧失防线，还是在 `max_sci ≥ 4` 门控段内应对失当。
   - **A3 · 同盘面零混淆里程碑轨迹扫描（`u20, u40, u60, u80, u100, u120, u125`）**：抽取已封存 `3b-5` 互打（`play01/02r` 非科学政治/民事终局根）与 `OneStep`（`play06rr` 按 `max_sci ∈ {0-2, 3, ≥4}` 分层根）固定根集合，在同一批冻结盘面上只读评估全部 `7` 个检查点（消除轨迹分叉混淆），输出逐里程碑的 **基座价值 `MSE` / `bias` / 胜负分离度** 与 **裸策略 `KL(u_t || u20)` / `entropy` / `span` / 首选异于 `u20` 比例 / 动作族概率偏移**，明确退步何时起势及是平滑漂移还是后期突变。

2. **Part B · 同节点 `2×2` 策略/价值因果交叉干预（`P ∈ {u20, u125}` × `V ∈ {u20, u125}`，专属互斥新域 `[2026467000000, 2026467100000)`，`10` 组 = `5,120` 局）**：
   - **双网复合求值器 `(P, V)` 与严格零差/隐情门禁（完全沿用 `§5.3.13` 规范，严禁跨主干拼头）**：
     - 只读载入两份 `91` 张量 `V2-96-Aux-GatedResV (T = 4)` 冻结权重：**`u20`**（`3b-5-fix9/runs/j404/u0020/state.pt`，文件 `192dcf39...` / 参数 `9308cc97...`）与 **`u125`**（`3b-5/runs/long12/u0125/state.pt`，文件 `453f38bd...` / 参数 `5f42db6a...`）；
     - 每个搜索根节点与叶节点上对**当前行动方自身合法观测**分别运行完整网络 `P` 取合法动作 `logits`、完整网络 `V` 取标量 `value`（两网各自保留 `T = 4` 硬门控并单独审计 `bad_off == base_changed == nonfinite == 0`），其余 `G32(32, 8, 7, kOn, 0.45)` / `G64(64, 8, 9, kOn, 0.45)` 搜索逻辑不变；
     - **开工门禁**：① 核验复合路径 `P20_V20` 与 `P125_V125` 相对单网原生 `u20`、`u125` 的 `logits`、`value` 与逐波搜索输出 **`0` 差**；② 对两支混合臂 **`P125_V20`** 与 **`P20_V125`** 执行全量 `2,303` 对双座隐情换位零差与 `72/72` 正对照核验（`c_scale = 0.45`）。
   - **专属互斥发牌域（`[2026467000000, 2026467100000)`，全 7 棵工作树与含 `3b-5` 在内全部 `501` 个既有区间零冲突；每组 `256` 副换座 = `512` 局，PCG64 `20261216`，`10,000` 次发牌聚类 Bootstrap 95% 区间，全量同批序复跑零字节差 + 独立 CPU `pyspiel` 零差重放）**：
     - **B1 · Direct H2H vs `J4 u20` · `G64(0.45)`（`[2026467000000, 2026467000256)`，`3` 组 = `1,536` 局，直击 `3b-5` 显著落败项 `46.19%`）**：
       1. `g64-p125v20-j4`（纯策略效应 `P125`）
       2. `g64-p20v125-j4`（纯基座价值效应 `V125`，因互打 `99.97%` 根关闭 `T = 4` 门控）
       3. `g64-p125v125-j4`（同牌终点基准与 `P×V` 交互项）
     - **B2 · Direct H2H vs `J4 u20` · `G32(0.45)`（同 `256` 副 `[2026467000000, 2026467000256)`，`3` 组 = `1,536` 局，对比 `G32 → G64` 下 `P` 与 `V` 退步的放大效应）**：
       4. `g32-p125v20-j4`
       5. `g32-p20v125-j4`
       6. `g32-p125v125-j4`
     - **B3 · `OneStep G32(0.45)` 完整 `2×2` 因果拆解（`[2026467010000, 2026467010256)`，`4` 组 = `2,048` 局，全量原生复搜与漏防证明，直击 `−4.59 pp` 科学/政治失分）**：
       7. `g32-p20v20-one`
       8. `g32-p125v20-one`（固定 `V20` 测 `P125` 独立贡献）
       9. `g32-p20v125-one`（固定 `P20` 测 `V125` 独立贡献）
       10. `g32-p125v125-one`
     - 三大考场均输出精确 `2×2` 配对效应表（总分、席 0/1 得分、军事/科学/政治/民事四类净胜率、时代 II 蓝牌否决率、`OneStep` 动作族与 `tb2` 深 1 跃变），显式拆解 **`纯策略主效应`、`纯价值主效应` 与 `P×V 交互项`**。

3. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 任务前须先向「训练监督」发送简明 `question` 核对：7 树互斥清单（含 `3b-5` 在内 `501` 区间与 `[2026467000000, 2026467100000)` 零冲突）、`HEAD 406d1190` / `35` 项差异 / 冻结引擎 `8cb5e749` `435` 项 / `58` 份前序清单、`u20` 与 `u125` 冻结权重 SHA-256、现行 `boot_id` 四进程空闲核验、`new-domain.diff`、复合求值器 `P20_V20 / P125_V125` 单双网零差单测、以及 Part A/B 指标口径。
   - 完成后封存 `phase3-search/3b-5-diag/README.md`（含 Part A 逐局与同盘面里程碑取证表、Part B 三组 `2×2` 因果效应总表与四类终局拆解、对下一轮修复配方的直接建议以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动新训练或替换 `J4 u20`。

> **Phase 3b-5-diag 验收结项与复核结论（2026-12-30）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-diag/`，`evidence.sha256` 共 `801` 项 / `3,990,284,509` 字节，SHA-256 `a77602ac2e876d4e269fadc8f65ae6e996758c174b2e3ecdd6dcbd11930adaf1`；`results/benchmark.json` 摘要 `b11900b7d686c8ce3983d63a1d1c235e37b1f588d0398fcb1fb812dd0f30c19e`；`checks/spec.md` 摘要 `bffd93e4...`；独立实测 `sha256sum --quiet -c`（`1.865 s`）、`python3 -B seal.py verify`（`3.238 s`，`801` 项 / `5,120` 新局 / `9,216` 旧局 `PASS`）与无 GPU 只读容器 `./analysis/readonly verify`（`109.86 s` / 容器内 `109.44 s`、`visible_devices = void`、`1` 线程、`5,120` 新局 `2,062,763` 步 / `607,118` 玩家步 / `2,545,509,236 B` 同序复跑 / `111,764` 手 `OneStep` 原生重放与 `79,541` 条防线证明 `0` 漏防 / `21,391,104` 次请求 / `58,015` 区间 / `759,722` 字段、`max_abs_diff = 0.0`、`raw_equal = true`、`cluster_arrays_equal = true`、`independent_contrasts = 292`、`official = J4 u20`、`promote = false`、`updates = 0`）全部通过；逐一复核 `checks/fixture32`、`cache01/13/31`（仅按 `msg_2d31a66286e1` 批准对已封存 `3b-5` 指定 `trajectory.npz` 以 `O_RDONLY|O_NOFOLLOW|O_NOATIME` 执行 `POSIX_FADV_DONTNEED` 归还干净页缓存，`3b-5/evidence.sha256` `7d20fc5b...` 与全部文件 `stat` 零变化）、`extract01/correction.diff`（填充哨兵校验）、`read01/correction.diff`（`B` `163` 桶与 `A3` `14` 桶全零 `int64/float64` 堆叠逐字节复原验证）、`read02/events.log`（客户端中断后完整重跑）及 `layout/revision.diff`（纯排版补精度与分席表，未改统计）；主仓 `HEAD 406d1190` 与 `35` 项既有差异、冻结引擎 `8cb5e749` `435` 项、`7` 树 `501` 既有区间、`58` 份前序清单及 `J4 u20` 均首尾未变，零训练、零晋级、零新开 `v12`、零 BGA、零提交）。
> **核心诊断结论（不能宣称单一主因，但已精准锁定跨考场一致的策略漂移与两类价值问题）**：
> 1. **Part A 只读取证（`9,216` 旧局 + `267,812` 固定根七点扫描）**：
>    - **政治与民事失守均发生在 `T = 4` 关门常规盘面且极早起势**：旧 `G32/G64` 政治败局被测方 `6,043/6,043` 非强制根全部关门，持续落后中位第 `28.5 / 31.0` 手；席 0 `u80 → u125` 民事流出 `106` / 流入 `85`（净 `-21`）中 `88/106` 于时代 I 分叉，且 `86/106` 裸首选相同、`51/106` 仅改改进首选、`35/106` 两首选均同，时代 II 有蓝拿蓝仅差 `-0.43 pp`（跨零），否定了“单纯时代 II 搜索否决蓝牌”的单一假说；旧 `v12` 政治败局净增 `20`。
>    - **`OneStep` 科学失分（`+28` 败）兼有早期关门放绿与后期门控残差剧烈震荡**：`123` 局胜转负全在关门时分叉（`121` 局处于 `0–2` 符号）；`76` 局胜转科学负在关门段截断率降 `-6.85 pp`、首次留牌被拿 `64/76` 早于开门（中位第 `22` 手），而全体 `1,024` 局关门段截断仅差 `+0.16 pp`、开门段降 `-4.13 pp [-8.31, -0.16]`；且 `≥ 4` 符号 `15,576` 个固定根上，完整价值 MSE 随检查点剧烈震荡（`u20 0.4835 → u40 0.4204 → u60 0.6141 → u100 0.4025 → u125 0.6213`，终点 `+0.1378` vs 基座仅 `+0.0157`），指向 `lr_res = 25 × lr` 的残差步长波动。
>    - **七点固定根（`u20..u125`）暴露无固定锚点下的单调策略漂移与 `u60+` 基座退化**：核对 `3b-5/code/losses.py` 确认原 `anchor = 0.10` 仅锚定当批滚动行为策略 `u_{t-1}` 而非固定 `J4 u20`；结果裸策略 `KL(u_t || u20)` 逐点单调攀升至 `0.146 / 0.141 / 0.209 nat`，`span` 缩水 `-1.07 / -1.03 / -1.14`，固定盘面概率质量一致远离**参议员（`-1.133 pp`）与放置影响力（`-0.21 / -0.43 pp`）**而偏向**弃牌（`+1.32 pp`）与阴谋（`+0.24 / +0.54 pp`）**；互打基座 MSE 下界自 `u60` 起双双高于零，政治根增幅达 `+0.0271 / +0.0313`。
> 2. **Part B 同节点 `2×2` 交叉干预（`10` 组 `5,120` 局，全量零差与 `2,303/72` 隐情通过）**：
>    - **总分（P / V / 交互 / 总差，pp）**：`G64` 条件分解 `−0.59 / +3.81 / −3.81 / −0.59 [-5.08, +4.10]`；`G32` 条件分解 `−3.52 / −1.46 / +3.81 / −1.17 [-5.47, +3.12]`；`OneStep` 四格实测 `−1.56 / +1.17 / +0.20 / −0.20 [-4.30, +3.91]`。三考场 `256` 副新域总差区间均跨零，不据此宣称单一总分主因。
>    - **但策略替换 `P20 → P125` 呈现跨三考场高度一致的实测因果效应**：固定 `V125` 换 `P125` 时，`G64` 民事净胜从 `+45` 骤降至 `-11`（`-10.94 pp [-20.90, -0.78]`，席 1 总得分 `-8.59 pp [-16.41, -0.78]`，时代 II 蓝牌否决仅 `+0.05 pp` 跨零）；且跨 `G64 / G32 / OneStep` 全部三考场一致引发**放置影响力下降（`-0.76 / -0.61 / -1.19 pp`，区间全 `< 0`）**、**参议员下降（`-0.38 / -0.41 / -0.27 pp`，区间全 `< 0`）**与**阴谋飙升（`+1.13 / +1.09 / +2.06 pp`，区间全 `> 0`）**；而 `V125` 跨三考场推高搜索改选率 `imp_flip`（`+0.78 / +1.20 / +2.01 pp`）并在 `OneStep` 拉低 `tb2` 换席跃变 `-0.0501 / -0.0580`（开门段 `-0.1050`）。
> **正式裁决**：接受 `3b-5-diag` 封存结项，**继续保留 `J4 u20`（`T = 4`，`192dcf39...`）为官方主候选**；`训练s3` 保持停机待命，向用户呈报完整诊断报告及优先验证方案（首选：以固定 `J4 u20` 合法动作分布 KL 约束为核心的单变量短程对照消融，同步监测 `u40/u60` 策略漂移与基座/残差稳定性，再视结果决定是否拆分基座价值校准与残差步长冷却）。

##### 5.3.31 Phase 3b-5-io · 根边统计原始直出、局块单遍解码与对角单前向加速工程（零训练，2026-12-30 用户已批准启动）

在完成 `Phase 3b-5-diag`（`§5.3.30`）封存结项及本地人机对弈桌 `V2 J4 u20` 接入（Step 1，`local/` 与 `compose.yaml`）后，用户批准继续暂停新 RL 训练，先行落地 `3b-5-diag` **「耗时拆解与可加速点」** 指出的三项高收益评测与取证工程加速（`3b-5-diag` 空载容器总时 `2,366.29 s` 中，逐根搜索重建 `audit` 占 `879.50 s`、对局与同序复跑占 `851.91 s`，合计 `73.2%`），在独立不可变目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-io/`** 内完成实现、严格零差等价证明与空载前后墙钟实测。

全程**零训练、零权重更新、零模型晋级（现役官方主候选恒定为 `J4 u20`，`T = 4`，`3b-5-fix9/runs/j404/u0020/state.pt`，文件 SHA-256 `192dcf39fd532b5ccf0a74f63575b2f5cf317c7d20c6f6eb296962507f34352d` / 参数摘要 `9308cc97...`）、零新开 `v12` 对局、零 BGA 访问、零主仓跟踪文件与 `local/` 改动、严禁修改任何前序封存（`phase0/` 至 `phase3-search/3b-5-diag/` 共 `59` 份清单）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程或运行中的本地人机对弈容器（port `5101`）**。冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`435` 项，`schema 1 / action 1 / state 11`），钉住主仓 `HEAD 406d1190`、开工起点工作区快照（含 Step 1 已验收的 `local/` + `compose.yaml` 与本规格更新，开跑至封存首尾零变动）及 `59` 份前序清单；宿主 GPU 门禁沿用已验现行 `boot_id` 四进程基线（`6c89972b-8fe9-416c-be77-25bdbe84a3ff`：`whisper-server 3429/25045`、`python 6098/25344`、`Chrome 105957/165811`、`Warp 109319/173465`，预检 GPU `≤ 15%`、零额外 PID）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试（禁 `P1c`，全路径审计 `bad_off == base_changed == nonfinite == 0`）；外部 CPU `≤ 12.0` 核纯正确性口径，**但全部前后性能对照窗强制要求 `clock_eligible = true`（外部 CPU 均值 `≤ 3.5` 核）**，严格仅报同负载实测值、绝不外推未测加速倍数。

1. **交付 1 · 原始导出直出根边统计（`.edges` 侧车流，消除 `audit` 逐根重搜瓶颈）**：
   - 在隔离副本 `3b-5-io/analysis/relay32.cc`（保存 `relay32.diff` 与 `new-domain.diff`）的搜索收尾 `observe()` 中，将每个网络根的完整未舍入每条合法边统计（`visits`、`sums`、`pi`、`wins` 标志，并绑定该根的 `decision()` 搜索摘要 `h`）顺序写入独立二进制侧车流（`.edges`），**严格保持原有 `.tape`、`.detail`、`.json`、`.replay.json`、`.sci`、`.proof.json` 格式与逐字节内容 `0` 变化**；
   - **专属互斥新域（`[2026467100000, 2026467200000)`，全 7 棵工作树与含 `3b-5-diag` 在内 `503` 个既有区间零冲突；`3` 组 = `1,536` 局，每组 `256` 副换座 = `512` 局，统一 `c_scale = 0.45, kOn`）**：
     1. `g64-p125v125-j4`（`[2026467100000, 2026467100256)`，`G64` 对角双网 vs `J4 u20`）
     2. `g32-p125v20-j4`（同 `[2026467100000, 2026467100256)`，`G32` 混合双网 vs `J4 u20`）
     3. `g32-p20v20-one`（`[2026467110000, 2026467110256)`，`G32` 对角双网 vs 原生 `OneStep`，含漏防证明）
   - **零差与一致性硬门禁**：
     - 同一发牌与权重下，开启 `.edges` 直出相对关闭直出（原 `3b-5-diag` 导出路径）产生的 `.tape`、`.detail`、`.json`、`.sci`、波次帧摘要及动作序列 **逐字节 `0` 差**；
     - 将直出 `.edges` 直接组装的 `rows / values / edges / hashes` 与原 `3b-5-diag` `audit.py`（从零逐根重搜重建）产物全量比对：**整数与哈希严格 `0` 差，FP64 `pi / sums / q / entropy / span` 逐位 `0` 差**（并同时通过 `recalc_rows` 独立数学恒等式检验，误差 `≤ 1e-12`）；
     - 实测并单列 `.edges` 写盘额外耗时与磁盘占用（总量与每千局字节数）。

2. **交付 2 · 大搜索带按局块单遍顺序解码器（融合校验、逐根检查与发牌聚类聚合）**：
   - 在 `3b-5-io/analysis/` 中实现按局块（game-chunk）单遍顺序解码器（无 GPU、`workers ≤ 15`、单线程数学库，兼容无 `.edges` 旧档与含 `.edges` 新档），在同一次顺序读盘内合并完成：① 每局 `.tape` SHA-256 与同序复跑字节比对；② 波次帧摘要 `framecheck` 与科学输入 `.sci` 校验；③ 逐根字段提取、`recalc_rows` 数值恒等式与 `.edges` 完整性核验；④ 按发牌聚类聚合统计（终局四类净胜、时代 II 蓝牌、动作族及 `PCG64 20261216` `10,000` 次 Bootstrap 区间）；
   - **安全底线**：**严格保留**独立 CPU `pyspiel` 逐手重放（含强制步、原生 `OneStep` 复搜与漏防证明）及同批序复跑门禁，绝不以单遍解码替代规则引擎重放；
   - **双域零差铁证与前后墙钟实测**：
     - **只读旧档大样本回归（零新对局）**：只读消费已封存 `3b-5-diag` 全部 `10` 组新域搜索带（`5,120` 局、`2.55 GB` `.tape`）及 `3b-5` 旧档代表组（至少含 `play01 G32`、`play02r G64`、`play06rr OneStep`，`3,072` 局），对比原 `3b-5-diag` 多遍基线与新单遍局块解码结果，要求 **`max_abs_diff == 0.0`、`raw_equal == true`、`cluster_arrays_equal == true`**；
     - **新域 `3` 组端到端对照（`1,536` 局）**：完整对比“旧基线（原导出 + 原 `audit.py` 逐根重搜 + 多遍核验聚合）”与“新加速路径（直出 `.edges` + 单遍局块解码）”的全部产物与空载（`clock_eligible = true`）墙钟实测。

3. **交付 3 · 同权重对角格单次前向独立工程消融**：
   - 当 `P_tag == V_tag`（如 `p20v20`、`p125v125`）且代码显式断言同一权重实例与固定捕获地址时，消除复合求值器中对同一网络重复执行两次完整前向的冗余计算；**混合格（`P_tag != V_tag`，如 `p125v20`）强制继续运行完整双网，绝不改变混合格数值或地址隔离**；
   - **逐波零差铁证与前后墙钟实测**：
     - 在 `G32` 与 `G64` 两档全量 `2,303/72` 隐情夹具上，验证对角单前向（`p20v20`、`p125v125`）相对原双网路径在逐波 `logits`、`value`、动作、搜索带与门控审计计数（含填充图 `bad_off == base_changed == nonfinite == 0`）上 **严格 `0` 字节差**，且通过 `2,303` 对隐情换位零差与 `72/72` 正对照；
     - 在新域 `g64-p125v125-j4`（`512` 局）与 `g32-p20v20-one`（`512` 局）上，对同一副牌分别运行“原双网对照窗”与“对角单前向优化窗”，证明全部产出文件（`.tape` / `.detail` / `.edges` / `.json` / `.replay.json` / `.sci` / `.proof.json`）**逐字节完全一致（`0` 字节差）**，并精确报告空载（`clock_eligible = true`）前后 GPU 墙钟与服务内部计数器（`service / advance / schedule / encode / submit / wait`）实测加速比。

4. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 任务前须先向「训练监督」发送简明 `question` 核对：7 树 `503` 既有区间与 `[2026467100000, 2026467200000)` 零冲突、`HEAD 406d1190` 与开工起点工作区快照（含 Step 1 `local/` + `compose.yaml` 与本节规格更新）、冻结引擎 `8cb5e749` `435` 项、`59` 份前序清单、`u20 (192dcf39)` 与 `u125 (453f38bd)` 权重 SHA-256、现行 `boot_id` 四进程空闲核验、`relay32.diff` 与 `new-domain.diff`、纯 CPU `.edges` 与单遍局块解码微单测、以及三项交付的零差与空载计时对照口径。
   - 完成后封存 `phase3-search/3b-5-io/README.md`（含三项交付的零差核验总表、空载前后墙钟与实测加速比表、`.edges` 存储与写盘开销表，以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json` 与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经批准绝不启动新训练或修改跟踪文件。

> **Phase 3b-5-io 验收结项与采纳裁决（2026-12-31）**：已完成独立全量验收并结项（封存目录 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-io/`，`evidence.sha256` 共 `2,697` 项 / `33,164,132,852` 字节，SHA-256 `3540626e720cf4e122da7017b408730aa4a83bf093bada9e94237c1807e21e0a`；`results/benchmark.json` 摘要 `e194c8e626c687cb1f8510a691638e7e8a31985319f9309c9eb18e7f153064a1`；独立实测 `sha256sum --quiet -c`（`16.27 s`）、`python3 -B seal.py verify`（`28.65 s`，`PASS`）与无 GPU 只读容器 `./analysis/readonly verify`（`229.67 s` / 容器内 `227.69 s`、`visible_devices = void`、`cpuset 0-2,5-12,15-19`、`16` 核配额、`workers ≤ 15`、单线程数学库、`9,728` 唯一局 / `20,480` 复算局次 / `16,226` 总区间 / `7,640` 去重区间 / `1,536` 新局 `619,152` 步与 `28,328` 手原生 `OneStep` / `20,042` 防守证明行 `0` 漏防 / `1,126,102,496 B` 原始字节 / `78,233,600 B` 聚类字节，`max_abs_diff = 0.0`、`raw_equal = true`、`cluster_arrays_equal = true`、`status = PASS`）全部通过；独立核对 `59/59` 份前序封存清单逐字节未变、`results/windows.tsv` 全部 `107` 窗（`46` 合格空载计时窗 `heavy_samples = 0` 且最高外部 CPU 均值 `2.119` 核、`16` 个独立 `verify` 窗 `13` 空载 + `3` 受载均 `ratio_eligible = 0`、`45` 受载尝试全剔除）、`results/new.tsv` 与 `results/old.tsv` 均值复算完全吻合、`checks/retire01`（第 `58` 槽 `decodediaga2` 容器退场 `cpu.stat ENODEV` 永久隔离，`32` 份原件与 `decodediaga2r` `10` 组 `3,705,374 B` 零差）、`checks/read01`（仅将 `TMPDIR` 指容器私有 `/dev/shm`，根文件系统与全部挂载严格只读）、`checks/relief/release01..08`、`checks/concurrent/pinned.json`（`406d1190` `45` 项起点复原 `b38610d2` + 并发纯 `local/` 提交 `ce395fbc` `33` 项双快照）及 `G32/G64` `2,303/72` 隐情与零显存漂移；主仓 `HEAD ce395fbc`、`33` 项状态、冻结引擎 `8cb5e749` `435` 项、运行中 `5101` 对弈桌及官方主候选 `V2 J4 u20` 均首尾未变，零训练、零权重更新、零晋级、零新 `v12`、零 BGA、零提交）。
> **实测加速结论（全部严格基于 `clock_eligible = true` 对称空载窗均值，独立 `verify` 重放不计入倍率）**：
> 1. **新域 `3` 组 `1,536` 局端到端计时（`A → B → C`）**：总时由 **`466.743 s`** 降至 **`333.677 s`**（仅直出+单遍 `B`，**`1.399×`**），叠加对角单前向后降至 **`307.367 s`**（**`1.519×`**，净省 `159.376 s / -34.15%`）。其中：
>    - **交付 1 · 根边统计直出（`.edges` 侧车）**：彻底省去 **`127.906 s`** 逐根重搜（占总节省 **`80.25%`**），三组 `.edges` 合计仅 **`33,151,348 B`**（每千局 `21.58 MB`，占 `.tape` `4.10%`），无缓冲写入加 `fdatasync` 总耗时仅 **`46.419 ms`**；全部非计时字段与二进制产物相对关闭直出及原 `audit.py` 重搜逐字节零差。
>    - **交付 2 · 大搜索带按局块单遍解码（`15` 进程）**：新域 CPU 解码与统计窗由 `140.466 s`（含重搜）降至 **`6.525 s`**（**`21.528×`**，纯解码 `10.804 s → 4.652 s` = `2.322×`）；旧档 `8,192` 局（`3b-5-diag` `10` 组 + `3b-5` `3` 组）热缓存对称预读下，总解码与统计由 **`61.548 s`** 降至 **`24.855 s`**（**`2.476×`**，纯解码 `54.069 s → 17.414 s` = **`3.105×`**），`max_abs_diff = 0.0`、`raw_equal = true`、`cluster_arrays_equal = true`。
>    - **交付 3 · 同实例同固定地址对角单前向**：`G64` GPU 窗 `128.926 s → 110.993 s`（**`1.162×`**，`schedule` `1.294×`、`wait` `1.740×`），`G32` GPU 窗 `132.475 s → 124.082 s`（**`1.068×`**，`schedule` `1.622×`、`wait` `2.991×`），`G32/G64` 逐波与输出文件全量 `0` 字节差、混合格 `g32-p125v20-j4` 严格保持完整双网。
> **正式采纳裁决**：接受 `Phase 3b-5-io` 封存结项，**批准在后续评测阶段正式采纳上述三项经零差验证的工程优化**，同时锁定四条不可松动的前置红线：① 保留独立逐根重搜入口供格式/版本变更复核；② 始终全量保留同批序 GPU 复跑与独立 CPU `pyspiel` 逐手重放（含原生规则对手复搜与漏防证明）；③ 单前向严格限定于显式断言“同权重实例、同传输通道、同固定捕获地址”的对角格，混合格强制运行完整双网；④ 本轮不外推至训练吞吐或晋级资格，现役官方主候选继续维持 **`V2 J4 u20`（`T = 4`，`192dcf39...`）**，`训练s3` 停机待命等待用户下一阶段指令。

##### 5.3.32 Phase 3b-5-kl · 固定 `J4 u20` 合法动作分布 KL 约束单变量短程对照消融（`u21..u60`，`K0 / K1 / K2` 三臂，2026-12-31 用户已批准启动）

依据 `Phase 3b-5-diag`（`§5.3.30`）诊断结论（原 `3b-5` 仅以 `anchor = 0.10` 锚定滚动上批 `u_{t-1}` 而无固定参考策略约束，导致 `u20 → u125` 裸策略相对 `J4 u20` 单调漂移、跨三考场一致减少放置影响力与参议员并推高弃牌与阴谋、且自 `u60` 起互打基座 MSE 下界双双高于零）以及 `Phase 3b-5-io`（`§5.3.31`）验收通过的评测加速管线，用户已于 2026-12-31 批准在独立不可变目录 **`artifacts/restart-s3/arch-v2/phase3-search/3b-5-kl/`** 启动**单变量策略 KL 约束短程对照消融 `Phase 3b-5-kl`**，在完全相同的发牌、搜索预算、价值损失、学习率与对手配额下，隔离检验引入**相对冻结 `J4 u20` 合法动作分布的前向 KL 约束**能否在 `u40 / u60` 有效止住策略漂移与政治/民事失分，并观察关门常规基座 MSE 是否随策略稳住而同步改善（为后续决定直接长训还是叠加基座校准/残差步长消融提供清晰剂量—效应证据）。

全程**零 BGA 访问、零 `Strategist v12` 对局与训练接触（本轮不开 `v12`）、零将 `OneStep` 或旧盲测终局用作训练标签、零自动晋级（官方主候选恒定为 `J4 u20`，`T = 4`，`192dcf39...`）、零主仓跟踪文件与 `local/` 改动、严禁修改任何前序封存（`phase0/` 至 `phase3-search/3b-5-io/` 共 `60` 份清单）及 `3b-1/` 停机目录、严禁 `git commit`、绝不触碰外部宿主进程或运行中的 `5101` 本地对弈桌容器**。冻结引擎固定 **`8cb5e749cb2a6a24fbc3c62daac729fb91292827`**（`435` 项，`schema 1 / action 1 / state 11`），钉住主仓 `HEAD ce395fbc`、开工起点工作区状态与差异、本节规格快照及 `60` 份前序清单；宿主 GPU 门禁钉住现行 `boot_id`（`6c89972b-8fe9-416c-be77-25bdbe84a3ff`）开工实测常驻宿主进程与启动刻度（须连续 `60 s` 空闲复核、预检 GPU `≤ 15%`、零额外 PID，若 `boot_id` 或任一已钉 PID/启动刻度变化立即停机申报）、永久 **16 核硬限**（`--cpuset-cpus 0-2,5-12,15-19 --cpus 16`、`workers ≤ 15`、`OMP/OPENBLAS/MKL_NUM_THREADS=1`）、`P0` 严格 IEEE FP32（`NVIDIA_TF32_OVERRIDE=0`）、单捕获流、活动显存漂移 `0` 字节及零非有限/OOM/分配重试（禁 `P1c`）；外部 CPU 沿用 `≤ 12.0` 核纯正确性口径（超 `3.5` 核窗标 `clock_eligible = false` 且耗时表空载/受载分列）；若统一内存可用余量低于 `16 GiB`，仅允许在非计时段外按既往规范对本轮已完成验证文件或已钉非输入前序 `3b-5*` 封存文件核对清单、SHA-256 与前后 `stat` 后以 `O_RDONLY|O_NOFOLLOW|O_NOATIME` 执行 `POSIX_FADV_DONTNEED` 归还干净页并留证，绝不写全局缓存开关。

1. **专属互斥全新种子域（`[2026467200000, 2026467400000)`，`200,000` 副，全 7 棵工作树与含 `3b-5-io` 在内 `505` 个既有区间零冲突）**：
   - **训练域（`[2026467200000, 2026467250000)`，`u = 21..60` 共 `40` 批 = `20,480` 局/臂）**：三臂严格共用完全相同的逐批训练发牌 `[2026467200000 + 512*(u − 21), 2026467200000 + 512*(u − 20))` 与相同的排列种子 `20262298 + u`；
   - **全盲终审域（`[2026467300000, 2026467350000)`，`14` 组 = `12,288` 局，零 `v12`）**：
     - **考场 1 · Direct H2H vs `J4 u20`（`[2026467300000, 2026467300512)`，`512` 副换座 = `1,024` 局/组，`6` 组 = `6,144` 局）**：`g32h-k0-j4`、`g32h-k1-j4`、`g32h-k2-j4`（双 `G32(0.45)`）以及 `g64h-k0-j4`、`g64h-k1-j4`、`g64h-k2-j4`（双 `G64(0.45)`）；
     - **考场 2 · `OneStep G32(0.45)`（`[2026467310000, 2026467310512)`，`512` 副换座 = `1,024` 局/组，`4` 组 = `4,096` 局，全量原生复搜与漏防证明）**：`g32h-j4-one`（同牌基准）、`g32h-k0-one`、`g32h-k1-one`、`g32h-k2-one`；
     - **考场 3 · `PPO u224 G32(0.10)`（`[2026467320000, 2026467320256)`，`256` 副换座 = `512` 局/组，`4` 组 = `2,048` 局）**：`g32h-j4-ppo`（同牌基准）、`g32h-k0-ppo`、`g32h-k1-ppo`、`g32h-k2-ppo`。

2. **严格单变量三臂训练合同（唯一变量：`beta_ref ∈ {0.00, 0.20, 0.60}`）**：
   - **连续起点与优化器继承**：三臂均只读载入官方主候选 **`3b-5-fix9/runs/j404/u0020/state.pt`**（SHA-256 `192dcf39...` / 参数 `9308cc97...` / `358` 张量 / `base_tick = 7,218` / `res_tick = 600` / `gate_T = 4`），完全沿用 `§5.3.29` 的 `distill = 2.00`、滚动 `anchor = 0.10`、`value`、`res_reg`（`sp_penalty/priv/negsum` 零锚点）、`outcome = 0.06`、`margin = 0.05`、`cliff_t6 = 0.12`、`even = 0.0`、fused `AdamW(eps = 1e-5)` 三参数组（`lr_res = 25 * lr`，残差线性权重 `wd = 0.10`）、`lr(u) = max(6.00e-6, 1.095e-5 − 4.95e-6 * (u − 1) / 80)`、`epochs = 2`、`minibatch = 4096`、`grad_clip = 0.5`、`384/64/32/32` 对手配比与 `slot 100` `GatedResV (T = 4)` 历史槽（`pool(u) = ['u0224', 'u81', 'j4_u20', *本臂已存 u40]`）及全部硬熔断；
   - **固定参考前向 KL 项定义（零主干/残差污染）**：
     - 使用只读冻结的 `J4 u20` 副本（开训与每批断言参数摘要恒为 `9308cc97...`、`requires_grad = False`、`eval()`、零显存漂移）在当批全部非强制学习行（`include = packed.policy_mask`）上于无梯度模式一次性预计算合法动作对数分布 $\log p_{\text{ref}}(\cdot \mid s_i) = \operatorname{log\_softmax}_{\mathcal{A}(s_i)}(z_{\text{J4 u20}}(s_i))$；
     - 在小批 `teach()` 中计算前向 KL 损失：
       $$\mathcal{L}_{\text{ref\_kl}} = \frac{1}{\max(1, |\text{nonforced}|)} \sum_{i \in \text{nonforced}} \sum_{a \in \mathcal{A}(s_i)} p_{\text{ref}}(a \mid s_i)\left(\log p_{\text{ref}}(a \mid s_i) - \log p_\theta(a \mid s_i)\right)$$
       并经 `pair_sum` 以系数 `beta_ref` 加入 `total`（同时以只读诊断记录反向 `rev_ref_kl = KL(p_theta || p_ref)`，与 `3b-5-diag` 口径对齐）；
     - **三臂设置**：**`K0`（对照臂，`beta_ref = 0.00`）**、**`K1`（中等约束，`beta_ref = 0.20`，等效锚定占比 `9.1%`）**、**`K2`（强约束，`beta_ref = 0.60`，等效锚定占比 `23.1%`）**；
     - **开训前强制单测**：① `K0 (beta_ref = 0.00)` 在相同输入下与原 `3b-5` 代码对 `u21` 首步及整批更新达到 **`0 ULP` / 逐字节一致**；② `ref_kl` 前向与梯度相对 FP64 参考误差 `< 1e-7`，`u21` 更新前 `ref_kl == 0.0`（`< 1e-7`），且 `residual_isolation` 断言 `ref_kl` 对 `value_res` 零梯度、`value_res` 对主干仍严格 `||g_trunk_from_res|| == 0.0`；③ `slot 100` `0 ULP` 等价与全部熔断边界单测全过。
   - **推进与里程碑保存**：每臂连续推进 `u21..u60`（建议每 `10` 批一窗冷续），每批保存 `batch.json`、`summary.json`、`state.pt`；至少在 `u21`、`u40`、`u60` 持久化完整 `trajectory.npz` 与 `post.npz`（三臂均执行 `u21` 与 `u60` 双哨兵独立重采零差、独立 CPU `pyspiel` 重放、`17` 轴在轨 Gram 审计 `D = 20A + R < 1e-12` 与终点 `max(value_total_proj) < 0.70`、以及 `u59 → u60` `358` 张量冷恢复零差）。

3. **零对局里程碑诊断（`u40`、`u60`）与采纳 `3b-5-io` 加速管线的 `14` 组全盲评测**：
   - **固定面板与 `267,812` 同盘面固定根扫描（零新对局）**：对三臂 `u40` 与 `u60`（对比起点 `u20`）执行全部 `6` 份锁定固定面板与 `38/38` 防作弊锁体检，并在 `3b-5-diag` 封存的 `267,812` 个只读固定根（`play01 / play02r / play06rr`）上输出 **`KL(u_t || u20)`、`entropy`、`span`、裸首选改选率、参议员/放影响力/弃牌/阴谋概率偏移、关门政治与民事根基座 MSE、以及 `OneStep ≥ 4` 符号完整/基座 MSE**；
   - **正式复用 `Phase 3b-5-io` 加速评测管线（`14` 组 `12,288` 局）**：
     - 全量开启 `.edges` 根边统计直出、按局块单遍顺序解码（`PCG64 20261216`，`10,000` 次发牌聚类 Bootstrap）与显式断言同实例/同通道/同固定捕获地址的对角单前向；
     - **严守 `§5.3.31` 四条不可松动红线**：全量保留同批序 GPU 复跑（`0` 字节差）与独立 CPU `pyspiel` 逐手重放（含 `OneStep` 原生复搜与漏防证明 `0` 差），并对本轮新编译的 `relay32.so` 执行独立逐根重搜抽检（至少覆盖 `1` 组完整 `G64` 与 `1` 组 `OneStep` 抽样或整组）证明 `.edges` 直出与独立重搜严格 `0` 差；
     - 对 `K0 / K1 / K2` 终点 `u60` 执行 `G32(0.45)` 与 `G64(0.10)` 两档 `2,303` 对隐情零差与 `72/72` 正对照；
     - 除总得分与四类终局净胜外，按 `3b-5-diag` 建议单列：**实走放置影响力/参议员/弃牌/阴谋占比**、时代 II 蓝牌否决、以及同牌首分叉中 **“仅改进首选改变”与“裸首选改变”** 比例拆解。

4. **事前锁定的 5 项短程验证判据（仅用于评审与选臂，绝不自动晋级替换 `J4 u20`）**：
   1. **工程、梯度与不变量**：全程零熔断；`K0` `0-ULP`、`ref_kl` FP64/FP32 `< 1e-7`、`||g_trunk_from_res|| == 0`、`bad_off == base_changed == off_backward_nonzero == nonfinite == 0`、双哨兵与 `358` 张量冷恢复、`u60` `max(value_total_proj) < 0.70`、`D < 1e-12`、隐情 `2,303/72`、`14` 组同序复跑 / CPU 重放 / 原生 `OneStep` / `.edges` 抽检重搜全过。
   2. **漂移抑制与面板锁（`u40` & `u60`）**：`u60` 通过固定面板 **`38/38`** 锁；在 `267,812` 固定根上，相比 `K0 u60` 明显压低 `KL(u60 || u20)` 及参议员/放置/弃牌漂移，并明确披露关门政治与民事根基座 MSE 是同步稳住还是继续上升。
   3. **Direct H2H vs `J4 u20`（`G32(0.45)` & `G64(0.45)`，各 `1,024` 局）**：`G32(0.45)` 得分 **`> 50.0%`** 且 95% CI 下界 **`≥ 49.0%`**；`G64(0.45)` 点估计 **`≥ 49.0%`** 且 95% CI 上界 **`≥ 50.0%`**（扭转 `3b-5` `46.19%` 失分），并同步报告 `K1 − K0`、`K2 − K0` 同牌配对差及政治/民事净胜变化。
   4. **`OneStep G32(0.45)`（`1,024` 局）**：得分 **`≥ 87.5%`**、同牌配对差 `arm − J4 u20` 的 95% CI 上界 **`≥ −1.0 pp`**、且一手漏防 **`0` 局**（`≤ J4 u20`）。
   5. **`PPO u224 G32(0.10)`（`512` 局）**：同牌配对差 `arm − J4 u20` 的 95% CI 上界 **`≥ −1.5 pp`**、席 0 科学败局率差 **`≤ +2.0 pp`**、且席 0 `tb2` 深 1 换席跃变 **`≤ +0.05`**。

5. **开工前核对门禁、交付封存与评审停机**：
   - 启动 GPU 训练前须先向「训练监督」发送简明 `question` 核对：7 树 `505` 既有区间与 `[2026467200000, 2026467400000)` 零冲突、主仓 `HEAD ce395fbc` 与开工起点快照、冻结引擎 `8cb5e749` `435` 项、`60` 份前序清单、`J4 u20` 起点 `358` 张量加载零差、现行 `boot_id` 实测常驻 GPU 进程 `60 s` 空闲基线与 `P3` 余量、`K0` 相对 `3b-5` `0-ULP` 与 `ref_kl` 梯度/隔离/熔断/侧车单测、`new-domain.diff` 及全部判据口径。
   - 完成后封存 `phase3-search/3b-5-kl/README.md`（含 `K0 / K1 / K2` 剂量—效应全景表、`u40 / u60` 固定根漂移与基座/残差 MSE 对比、`38/38` 固定面板、`14` 组 `12,288` 局全盲评测与首分叉拆解、5 项判据逐项判定、下一步配方建议以及完整 **「耗时拆解与可加速点」**）、`results/benchmark.json`、关键图与 `evidence.sha256`；通过 `sha256sum --quiet -c`、`python3 -B seal.py verify` 与无 GPU 只读容器 `./analysis/readonly verify` 后停在评审点向「训练监督」发 `question` 汇报，未经用户批准绝不晋级或启动长训。

6. **Phase 3b-5-kl 独立复核与结项裁决（2026-12-31，正式结项，保留 `J4 u20`）**：
   - **封存目录与三道独立复验（全部 PASS）**：封存于 `artifacts/restart-s3/arch-v2/phase3-search/3b-5-kl/`（`evidence.sha256` 共 `2,641` 项 / `74,064,453,719 B`，摘要 `30ac66cccec50c90e58c04c6310dc5fe0a94f97a4416d04d3a11e963ff2a0902`；`results/benchmark.json` 摘要 `459c12fd1770ccfc33138c1604cef7eb062b4d9c7d7bd19748a97a6a7493ab61`）。监督侧独立重跑 `sha256sum --quiet -c evidence.sha256`（`37.49 s`）、`python3 -B seal.py verify`（`92.94 s`，`status = PASS`、`training = 61,440`、`blind = 12,288`、`steps = 4,921,441`、`pinned = 60`）及无 GPU 只读容器 `./analysis/readonly verify`（`718.73 s`，`visible_devices = void`、`workers_max = 15`、外载 `2.594` 核、`120` 批 `42,960` 项张量、`504,293` 面板区间、`267,812` 固定根、`14` 组 `12,288` 局 `4,921,441` CPU 步、`223,477` 原生 OneStep 手与 `160,019` 证明零漏防、两组整组独立重搜 `.edges` `106,547,432 B` 零差、`7,206` 盲测区间与 `21` 组配对复算，`max_abs_diff = 8.53e-14`、`raw_equal = cluster_arrays_equal = metrics_equal = true`）均通过；`checks/read01/compare-manifests.py` 确认空胜局切片 `int64/float64` 复验入口修正前后 `2,617/2,620` 原件摘要完全不变（`benchmark.json`、`README.md`、全部数据/统计/权重/判据未改），`60/60` 前序清单与 `8cb5e749` `435` 项冻结引擎均完好。
   - **核心实测结果与判据裁决**：
     - **`K0`（`β = 0.00`，`2/4`）**：固定根反向 KL `0.04521`、裸改选 `5.25%`，关门政治/民事基座 MSE 相对 `J4` 上升 `+0.00888 / +0.00361`；`G32 = 49.61% [46.92, 52.25]`、`G64 = 49.12% [46.29, 51.95]`、`OneStep = 87.11%`（未达 `87.5%`，零漏防）、`PPO = 71.68%`，复现长程漂移退化。
     - **`K1`（`β = 0.20`，`4/5`）**：反向 KL 降 `78.4%` 至 `0.00978`、裸改选 `2.68%`，面板 `38/38`，通过漂移、OneStep（`88.77% [86.91, 90.62]`，零漏防，科学败局 `76 → 64`）与 PPO（`70.90%`，席 0 科学败局 `60 → 49`）；`G64 = 52.54% [49.85, 55.27]`（相对 `K0` `+3.42 pp [−0.15, +7.03]`、政治净胜 `+33 [+8, +59]`；相对 `K2` `+4.74 pp [+1.76, +7.71]`、民事净胜 `+65 [+10, +120]`），仅未过 `G32`（`49.80% [47.17, 52.44]`）。
     - **`K2`（`β = 0.60`，`4/5`）**：反向 KL 降 `93.5%` 至 `0.00293`、裸改选 `1.61%`，面板 `38/38`，关门政治/民事基座 MSE 显著优于 `J4`（`−0.00798 / −0.00146`），通过 `G32`（`51.56% [49.12, 54.10]`，民事 `+34`）、OneStep（`87.79%`，零漏防）与 PPO（`72.46%`）；但 `G64` 跌至 `47.80% [45.21, 50.39]`（同牌 `G64 − G32 = −3.76 pp [−7.28, −0.24]`，民事净胜 `+34 → −41` 差 `−75 [−140, −8]`，席 0 降 `−6.54 pp [−12.11, −1.07]`，时代 II 裸选蓝牌实走否决上升 `+2.69 pp [+0.61, +4.84]`），仅未过 `G64 ≥ 49%`。
   - **正式裁决**：批准 **`Phase 3b-5-kl` 正式结项**，**继续保留 `V2 J4 u20`（`192dcf39 / 9308cc97`）为官方主候选**，不晋级、不启动长训；冻结本轮全部 `61` 份清单，待用户审批下一阶段方向（优先只读解剖 `K2` G64 席 0 民事失分与 `K1`/`K2` 预算反差根因，再决定是否做 `β = 0.20 / 0.35` 对照或价值侧改进）。

---

## 6. Phase 0 交付物与复核清单

Phase 0 完成后，须在 `artifacts/restart-s3/arch-v2/` 下按不可变目录分阶段封存（保留 0a 原目录 `phase0/` 及 `phase0a.sha256` 完全不动，0b/0c/0d 封存于同级独立目录 `phase0-bcd/`，并在外层汇总两份清单指纹），提交以下证据（附 `evidence.sha256` 全量校验与独立复算）：

1. `README.md`：总览结论、6 臂离线 5 切片表、低样本效率表、实战胜率与漏防表、只读 `bc_holdout` 参照与异常披露。
2. `checks/admission.json`：引擎提交与二进制哈希、41+6 动作映射覆盖测试、C++ 编码微基准耗时、全量隐情换位 `max_diff == 0` 证据、Padding/置换/导出不变性证明、种子区间互斥核验。
3. `dataset/manifest.json`：多教师离线数据来源、发牌范围、70/15/15 整发牌零重叠校验、41 类动作及终局分布统计。
4. `results/ablation.json` & `results/eval-play.json` & `results/value-probe.json`：全部 10,000 次聚类 Bootstrap 点值、95% 区间与独立脚本复算差异（要求 `< 1e-12`）。
5. 完成后停止运行，通过 Orca 向「训练监督」发送 `question` 汇报，等待评审裁决。

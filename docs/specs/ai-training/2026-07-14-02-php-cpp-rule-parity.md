# 阶段 2：PHP/C++ 规则差分验证

状态：已通过。验收证据见[阶段 2 报告](../../reports/ai-training/2026-07-15-stage2-validation.md)。

## 路线位置

前置：[C++ OpenSpiel 高速规则引擎](2026-07-14-01-cpp-openspiel-engine.md)

后续：[External-Sampling MCCFR 与信息集验证](2026-07-14-03-mccfr-information-set-validation.md)

## 目标

证明 C++ 训练引擎与当前 PHP/BGA 规则在相同随机事件和动作序列下逐步一致。通过官方规则契约校验后的 PHP 是生产可执行 oracle；C++ 只有通过本阶段全部门槛后才能进入训练。

差分验证只运行在测试路径，不进入 C++ 训练热路径。

本文中的“基础规则 + Pantheon + Agora”始终指两个扩展同时启用的唯一组合，不测试或支持基础、单 Pantheon、单 Agora 等可切换模式。

## 规则裁决顺序

“PHP/C++ 相同”不等于“规则正确”。测试预期按以下顺序确定：

1. Repos Production 发布的基础、Pantheon、Agora 规则和卡牌文字；
2. 规则文字存在歧义时，当前 BGA 生产行为及明确的维护者裁决；
3. 当前 PHP 实现作为可执行回归基线。

三者不一致时先建立最小 PHP 失败用例并记录裁决，修正 PHP 后再要求 C++ 与其零差异；不得为了让差分变绿而复制已知 PHP 错误。

## 当前可复用能力

- `local/php/BgaRuntime.php` 已提供 `bootstrap`、`action` 和按玩家 `view`；
- `local/php/LocalStore.php:126` 集中实现确定性随机数；
- `local/php/BgaFramework.php:388` 集中实现所有 Deck 洗牌；
- 全项目的真实随机规则都通过 Deck `shuffle()`；
- `local/auto-player.mjs` 已记录动作历史并检查双视角私有信息隔离；
- `local/php-runtime.test.mjs` 已有全扩展机制、科学、军事、政治、平民和平局轨迹。

现有 snapshot 是 PHP 的完整内部状态，不能直接规定 C++ 的存储结构。差分 seam 必须是稳定的规则动作、随机事件和规范化规则投影。

当前 material 清单共 183 个 ID：16 Wonder、91 Building、15 Progress Token、16 Divinity、16 Conspiracy、16 Decree、10 Mythology Token 和 3 Offering Token。奇迹是这份清单中的 P0，必须先于其余 167 个 ID 全部通过。

## 差分 interface

PHP adapter 和 C++ adapter 都实现以下测试 interface：

```text
start(chance_tape) -> synchronized_state
current_actor(synchronized_state) -> player | terminal
legal_actions(state) -> CanonicalAction[]
apply_player_action(state, CanonicalAction, chance_tape)
    -> {synchronized_state, consumed_chance_events[]}
canonical_state(state) -> CanonicalState
observe(state, player) -> CanonicalObservation
result(state) -> ongoing | win(player) | draw
```

这是测试 seam，不是第三套规则实现。adapter 只能转换格式、排序和过滤实现细节，不能重新计算费用、合法性、得分或效果。

一个 synchronized state 位于玩家选择或 terminal 边界。PHP 的 `Deck::shuffle()` 一次原子完成整个排列，而 C++ 用多个显式 chance node 表示同一排列；因此 C++ adapter 在内部按一个 `ChanceEvent.outcome` 连续应用全部 chance outcome，直到与 PHP 到达下一个同步边界。两端只在完整语义事件之后比较，不能在 PHP 不存在的 C++ 中间 chance node 上比较 current actor。C++ 中每个中间 chance node 的候选和概率仍由阶段一/三单独验证。

当前 44 个 adapter state 均须映射到 canonical phase；`gameEndDebug` 只标记为测试过渡，`gameEnd` 是唯一 terminal。未知 state 立即失败，不能折叠成通用 player turn。

## Chance tape

### 为什么不能只比较相同 seed

如果 PHP 和 C++ 的洗牌实现消耗随机数的次数或顺序不同，相同 seed 仍可能产生不同牌序；这无法区分“随机实现不同”和“游戏规则不同”。

因此差分测试使用语义级 chance tape。每条记录描述一次真实规则洗牌：

```json
{
  "operation": "shuffle",
  "scope": {
    "deck": "progress_token",
    "location": "box",
    "reason": "great_library"
  },
  "candidates": [3, 6, 8, 11],
  "outcome": [8, 3, 11, 6]
}
```

`candidates` 始终按 material ID 排序，`outcome` 保存最终顺序。PHP record 模式在 `Deck::shuffle()` 完成后记录 scope、候选集合和最终 material ID 顺序。PHP replay 模式直接应用该顺序并验证候选集合完全相同。C++ adapter 在每个显式 chance node 中，先在 `CurrentChanceDescriptor()` 查找 tape 中的 material ID，再应用其对应的局部槽位；不得把 material ID 直接当作 OpenSpiel chance action。

必须满足：

- tape 不记录 `rngState` 或 Fisher-Yates 中间索引；
- 每条记录都验证候选 material ID 集合，不能静默忽略新增或缺失卡；
- PHP tape scope 必须映射到 C++ 的 `semantic_scope_id`，同一 scope 的 `invocation_index` 逐次一致，scope-registry hash 写入失败 artifact；
- C++ adapter 在 `start()` 和每次同步 transition 后从自己的 ledger cursor 读取全部新增 `ChanceInvocation`；候选数为 0/1 的确定性调用也必须与 PHP tape 一一对应后再推进 cursor；
- tape 消耗不足、过量、顺序错误或 location 不同均立即失败；
- 即使候选数为 0 或 1，只要规则调用了 shuffle 也记录并消费该事件；
- 候选数为 0 或 1 时，C++ adapter 校验并消费确定性事件，不制造没有 outcome 的 chance node；
- C++ `ChanceOutcomes()` 的概率来自规则，不从 tape 读取；
- tape 只保存在失败 artifact 或固定测试夹具中，不进入模型输入。

chance 拦截必须覆盖 `GameSetupTrait.php` 的全部初始化洗牌、Great Library 的 box/selection 洗牌、Enki 的 Progress Token 抽取，以及 Obscurantism、Espionage 等会重排牌堆的 Conspiracy 效果。新增随机调用点而未提供稳定 scope 时测试失败。

## CanonicalAction

规范动作采用与第一阶段相同的 `CanonicalAction`，JSON 表示为：

```json
{
  "kind": "construct_wonder",
  "arguments": {
    "buildingId": 42,
    "wonderId": 15
  }
}
```

PHP adapter 将其转换为 `sevenwondersduel.action.php` 的 `action + data`；C++ adapter 通过全局 action registry 转换为上下文无关的 Action ID，并确认该 ID 位于当前 `LegalActions()`。通常两端比较 41 个 PHP controller action family 生成的 4,506 个动作；C++ 另有 6 个 `choose_payment_symbol(resource)` 内部动作，完整 OpenSpiel 动作空间为 4,512。

这 6 个动作只处理 Decree 5–8 与 Economy 的可观察支付歧义：多个方案支付总金币相同，但忽略 Coin 与忽略资源会让对手收到不同贸易金币。当前 PHP 静默选择一个方案，不能作为该分支的正确 oracle。差分 adapter 必须在 PHP 侧的建造动作后检测最低支付方案集合，并在测试 seam 中暴露同名 synthetic payment choice；选择后显式把被忽略费用符号传给 PHP 结算，再比较 canonical state、双方 observation 和下一合法动作。这个 synthetic choice 不加入生产 controller 的 41-family registry，也不改变原 4,506 动作 hash。PHP seam 尚未支持时，该 fixture 必须以 oracle defect 失败，禁止用静默 tie-break、忽略 Economy 金币或跳过该状态来制造零差异。

覆盖范围是 `sevenwondersduel.action.php` 中除 `actionAdminFunction` 外的全部动作，以及上述 synthetic payment choice。每次比较都先比较完整 canonical action 集合；不能只确认测试最终选择的那个动作在两端合法。

PHP 当前只公开 action name，并未为每个状态枚举完整参数域。测试 adapter 因此从 action signature、material ID 和 chamber 等有限类型域生成语法候选，可用生产 `arg...` 数据做无规则计算的预过滤；随后对 snapshot clone 逐个调用真实 PHP action validator。只有被真实 action 接受的候选进入 PHP legal set。adapter 不能自行判断支付、颜色、归属或效果。候选枚举必须有独立的 41 个 action schema 覆盖测试，内部支付还必须有独立的 6/6 synthetic action 覆盖，避免因漏生成参数而制造假一致。

每类动作还要有非法注入用例。PHP 与 C++ 必须给出相同的稳定错误类别，拒绝后 canonical state、双方 observation 和 chance tape cursor 均保持不变。`top=0` 等合法零值参数必须原样保留，不能在 adapter 中按“空值”丢弃。

## CanonicalState

完整裁判投影只用于规则差分，包含：

- 当前阶段、时代、行动玩家和待处理效果栈；
- 两位玩家的金币、资源、已建建筑、奇迹、标记、科学符号和得分分类；
- 军事位置、军事 Token 和 Minerva Token；
- 全部 Deck 中每张 material ID 的规则 location、顺序和公开状态；
- draft pool 的遮挡、可用性和正反面；
- Pantheon 空间、神祇、神话与 Offering Token；
- Agora 议会、影响力、控制权、法令和阴谋状态；
- 所有规则全局值；
- 终局类型、赢家和 `[+1, -1]`/`[-1, +1]`/`[0, 0]`。

所有 map 和集合按稳定 key 排序。PHP card instance ID 若与 material ID 重合只是实现细节；canonical 投影一律使用 material ID 和规则位置。

以下内容明确排除：

- `viewHtml`；
- notifications 的文本、动画和顺序；
- PHP 类名、对象地址和 BGA state 数字；
- `currentPlayerId` 等仅为请求上下文服务的字段；
- 原始 `rngState`；
- 仅用于日志或 UI 的统计。

任何会影响后续合法动作、费用、效果或终局的字段都不能排除。

## CanonicalObservation

每一步分别比较玩家 0 和玩家 1 的观察：

- 当前公开局面；
- 该玩家自己的私有阴谋和私有候选；
- 已公开的牌、神祇、法令与标记；
- 未公开对象的占位符、数量和位置；
- 当前状态的玩家私有参数；
- 对该玩家可用的 canonical actions。

观察比较与完整状态比较分开。完整状态相同不能证明没有泄漏。

例如玩家 0 选择阴谋 7 后：

- 两端完整裁判状态都记录阴谋 7；
- 玩家 0 的观察都包含 7；
- 玩家 1 的观察都只包含背面和位置；
- 两端玩家 1 的 information state 不得因阴谋具体 ID 而改变。

## 逐步执行

```text
PHP record(seed) -> chance tape
PHP replay(tape) + C++ replay(tape)
  -> reach the same player/terminal synchronization boundary
  -> compare consumed semantic chance events
  -> compare both players' observations
  -> compare complete legal-action sets
  -> compare canonical referee state
  -> choose one canonical action with a seeded test policy
  -> apply the same action and internally drain its chance events
  -> repeat until terminal
```

出现首个差异时立即停止，并写出：

- PHP seed；
- chance tape 前缀；
- canonical action 历史；
- 当前玩家与阶段；
- JSON Pointer 形式的首个差异；
- 两端该字段值；
- 可直接重放的单条命令。

失败 artifact 放入未跟踪的 `artifacts/rule-diff/`。测试不得自动更新 golden 文件。

## 静态材料一致性

阶段一的 material 生成器从 `modules/php/Material.php` 导出标量数据。差分测试必须：

- 对每个导出的 material ID 比较名称以外的全部规则标量；
- 验证 C++ 每个特殊效果 ID 都有明确 handler 或明确的通用行为；
- 验证不存在 C++ 独有或 PHP 独有的 material ID；
- 在 PHP material hash 变化而生成文件未更新时失败。

名称与翻译文本不参与规则差分。

## 奇迹效果 P0 门禁

### 门禁定义

每个 contract `W01` 至 `W16` 都必须同时具备：

1. 按规则文字断言的 PHP 定向测试；
2. 使用同一前置状态和预期的 C++ 单元测试；
3. 至少一条从真实可达状态开始的 PHP/C++ 逐动作差分；
4. 表中列出的正常、非法、空目标和交互分支；
5. 构造前后 canonical state、双方 observation、legal actions 和状态栈断言。

纯数值奇迹也不能只比较最终总分：必须分别断言支付、牺牲建筑位置、金币、军事、奇迹得分分类、当前玩家和后续状态。测试夹具只能通过合法 action/chance 前缀到达目标状态；禁止直接篡改快照制造“不可能状态”。

一局只能选出 8 个、最多建造 7 个奇迹，因此“单局触发全部扩展机制”不能替代 16 个隔离 contract。任一 contract 缺失或失败时，阶段二整体失败，C++ 引擎保持“不可用于训练”，后续 MCCFR、Masked PPO、Deep CFR 和候选评测均不得启动。

### 16 项效果矩阵

下表中的费用也属于 contract，资源名和数量必须与 `Material.php` 一致。

| Contract | 奇迹与必须实现的效果 | 必测分支 |
| --- | --- | --- |
| `W01` | The Pyramids：纸草 1、石材 3；9 VP | 精确支付和贸易费用；牺牲牌进入 `wonder1`；Wonder 得分精确 +9；无额外状态；拆除扣回 9，重建再加 9 |
| `W02` | The Colossus：玻璃 1、黏土 3；军事 +2、3 VP | 双方移动方向；逐格处理 Military Token、Minerva 和 Agora Senate 状态；到达首都立即军事胜利；Strategy 不增加奇迹盾；拆除不倒转军事 |
| `W03` | The Great Lighthouse：纸草 2、石材 1、木材 1；永久提供木材/石材/黏土三选一、4 VP | 三种原料分别参与后续最低费用支付且每次最多一个；不能提供纸草/玻璃，也不能支付自身；未建或拆除后失效，重建恢复 |
| `W04` | The Temple of Artemis：纸草/玻璃/石材/木材各 1；金币 +12、额外回合 | 先支付再获得 12；仍有牌时当前玩家继续；时代结束时额外回合丢失；Theology 不叠加；拆除不追回金币 |
| `W05` | The Mausoleum：纸草 1、玻璃 2、黏土 2；2 VP，免费建造弃牌堆一张 Building | 弃牌堆为空时只跳过嵌套选牌，牺牲、2 VP 和通用建造效果仍结算；1 张和多张时合法集准确；非弃牌 ID 原子拒绝；资源、军事即时胜利、科学对子、Politician、Conspirator 的完整嵌套效果且费用为 0 |
| `W06` | The Great Library：纸草 1、玻璃 1、木材 3；4 VP，从 box 随机取 3 个 Progress Token，私下选 1 个并免费获得，其余返回 | box/selection shuffle 都进入 chance tape；候选只对当前玩家可见；非候选 ID 原子拒绝；所选 token 的嵌套效果结算；box 少于 3 个时须由规则裁决锁定结果或证明不可达 |
| `W07` | Piraeus：黏土 1、石材 1、木材 2；永久提供纸草/玻璃二选一、2 VP、额外回合 | 两种制造品分别参与后续支付且每次最多一个；不能提供原料或支付自身；拆除后失效；Theology 不叠加；时代结束丢失额外回合 |
| `W08` | The Hanging Gardens：纸草 1、玻璃 1、木材 2；金币 +6、3 VP、额外回合 | 金币、VP、当前玩家分别断言；时代结束和 Theology 分支；拆除不追回金币，重建重新结算 |
| `W09` | The Statue of Zeus：纸草 2、黏土/木材/石材各 1；军事 +1、3 VP，弃掉对手一张棕色 Building | 仅对手棕色目标合法；错误颜色、非对手和不存在 ID 原子拒绝；无棕色牌时按已裁决 contract 处理目标步骤；正常顺序先弃牌并结算目标状态，再进入军事移动可能插入的 Military Token/Senate 状态；军事即时胜利时不再进入选牌状态 |
| `W10` | The Sphinx：玻璃 2、黏土 1、石材 1；6 VP、额外回合 | VP 和当前玩家分别断言；Theology 不叠加；时代结束丢失；拆除/重建分数 |
| `W11` | The Appian Way：纸草 1、黏土 2、石材 2；己方金币 +3、对手 Treasury 损失至多 3、3 VP、额外回合 | 对手 Treasury 为 0/1/2/3 及以上；Astarte 保护币不损失；损失回银行且己方只固定 +3；Theology 和时代结束 |
| `W12` | Circus Maximus：玻璃 1、木材 1、石材 2；军事 +1、3 VP，弃掉对手一张灰色 Building | 仅对手灰色目标合法；错误颜色、非对手和不存在 ID 原子拒绝；无灰色牌时按已裁决 contract 处理目标步骤；正常顺序先弃牌并结算目标状态，再进入军事移动可能插入的 Military Token/Senate 状态；军事即时胜利短路 |
| `W13` | Curia Julia：选择时抽 2 张 Conspiracy，私下留 1 张并将另一张放牌堆顶或底；建造时五种资源各 1、金币 +6、可选触发一张未准备的 Conspiracy、额外回合 | 选择和建造分成两个 contract 段；项目按开局选择阶段的一致语义裁决为手动选择和每轮自动取得最后奇迹都触发选择效果，Ra/Extortion 转移不触发；非候选拒绝；`top=0/1` 动作向双方公开，但候选和剩余 card ID 只对选择者可见；恢复蛇形 draft；建造时覆盖触发、主动跳过、无可用目标、prepared/triggered 目标排除和完整 Conspiracy 状态链；同一回合可先正常触发一张 prepared Conspiracy，再通过 Curia 触发一张 unprepared Conspiracy；当前 PHP 按 `isUsefulToTrigger()` 自动跳过是否错误仍须按具体 Conspiracy 效果裁决 |
| `W14` | Knossos：选择时可放置 1 Influence；建造时玻璃 2、黏土/木材/石材各 1，3 VP，再依次可放置 1 Influence、可移动 1 Influence | 官方 FAQ 明确 Place 与 Move 都可主动放弃；选择和建造分别测试；chamber 仅 1 至 6；无剩余 cube 时自动跳过 Place；Place 成功、主动跳过或因 reserve 为 0 跳过后，除政治即时胜利已短路外仍进入 Move 步骤；严格 Place → Move，两步分别可跳过；控制权、Decree 和政治即时胜利逐步断言；PHP adapter 可让现有无参 `actionSkipMoveInfluence` 同时表示当前 Influence 步骤的 skip，以保持 41 个 controller action 的固定契约 |
| `W15` | The Sanctuary：纸草 1、玻璃 1、石材 2；己方 Pantheon 激活费用 -2、额外回合 | 六个空间及先后手费用；普通 Divinity、Gate 先翻倍后减 2、Offering Token 叠加；项目裁决为最终费用在 0 截断，折扣不返还金币且绝不能产生负支付；只影响所有者和已建状态；拆除后折扣消失 |
| `W16` | The Divine Theater：纸草 2、玻璃 1、木材 2；2 VP，选择一个 Mythology deck，揭示全部、免费激活一个 Divinity，并按所选顺序放回其余卡 | 官方文字直接要求公开所有候选 Divinity，Enki token 也为 face-up；项目裁决进一步把玩家确定的余牌顺序记入双方公开历史，并只允许选择五种非空 deck；覆盖 1/2/3 张及余牌顺序；非候选 Divinity/reorder ID 原子拒绝；免费且不消耗 Offering Token；15 张 Mythology Divinity 的嵌套效果和即时胜利，Gate 不属于候选；Enki 选中/未选中；修正当前 PHP 隐藏 card/token ID 的行为；空 deck 不能进入无合法动作状态 |

### 跨奇迹规则

以下规则必须各有命名测试，不能只算作“在完整对局中经过”：

- `W-SEVENTH`：全局第七个奇迹建成后，唯一未建的第八个奇迹进入 box，之后不再合法；移除发生在专用选择状态前；
- `W-THEOLOGY`：不自带额外回合的奇迹获得恰好一次；自带额外回合的奇迹不能叠成两次；
- `W-AGE-END`：先完成奇迹插入的私密选择、Conspiracy、Divinity 和 Senate 状态，再在牌阵为空时丢弃额外回合；
- `W-DECREE-14`：任一玩家建造奇迹时，Decree 14 控制者按当前 Age 获得 1/2/3 金币，与建造者是否相同无关；
- `W-IMMEDIATE-VICTORY`：军事、科学或政治即时胜利成立后，尚未执行的奇迹选择状态不能继续；
- `W-REMOVAL`：分别覆盖两种不可混淆的子情形：Anubis 可选择自己或对手已建奇迹，只移除奇迹下压住的 Building，奇迹仍归原玩家所有、回到未建状态并可合法重建，既往即时效果不回滚且重建后再次触发；Sabotage 只能选择对手已建奇迹并将整座奇迹移入 box，不可重建；两者都验证 VP、持续能力、一次性效果和第七奇迹计数，且第八座奇迹不会因移除重新入场；
- `W-SACRIFICE`：牺牲 Building 从牌阵移到对应 wonder location、正确揭牌，且不能同时建造或弃掉；
- `W-DRAFT`：两轮 `A-B-B-A / B-A-A-B`、自动获得每轮最后一个奇迹，以及 Curia Julia/Knossos 插入状态后恢复的玩家顺序；
- `W-PAYMENT-ENTRY`：普通支付、Architecture 折扣、Economy 金币转移、Decree 8 和 Isis 免费建造都进入同一奇迹效果链；
- `W-TRANSFER`：Ra/Extortion 等取得或转移奇迹时不执行 Curia Julia/Knossos 的“选择时”效果；奇迹保持未建状态并进入新所有者的合法建造候选。

第七奇迹在拆除后重建的计数必须以官方规则和完整材料守恒固化 fixture；Anubis、Sabotage、Ra/Extortion 的上述语义来自官方规则书勘误与 FAQ，不得以当前 PHP 行为覆盖。

### PHP oracle 前置修复

源码审计已发现以下 action 边界没有完整服务端校验。它们必须先由规则契约测试变红、再修正 PHP，之后才能作为 C++ oracle：

- Zeus/Circus 未校验目标为 Brown/Grey：`modules/php/States/ChooseOpponentBuildingTrait.php`；
- Great Library 未校验 Progress Token 属于当前 `selection`：`modules/php/States/ChooseProgressTokenFromBoxTrait.php`；
- Curia Julia 未校验 Conspiracy 属于本次候选：`modules/php/States/ConspireTrait.php`；
- Knossos 共用的 Senate 放置入口未限制 chamber 为 1 至 6，且 Place 状态缺少官方允许的主动 skip 路径：`modules/php/Senate.php`、`PlaceInfluenceTrait.php`、`states.inc.php`；复用 `actionSkipMoveInfluence` 时还须修正 `SenateActionsTrait.php` 的状态文案与计数语义，只有通用 SenateActions 流程的 skip 才清零 `VALUE_SENATE_ACTIONS_LEFT`；Knossos Place skip 按已有 state stack 继续，建造链进入 Move，选择链进入 WonderSelected；
- Divine Theater 未校验 deck type/非空，也未校验选择和排序 ID 属于当前候选：`ChooseDivinityDeckTrait.php`、`ChooseDivinityFromDeckTrait.php`；
- Divine Theater 触发 Enki 后，Enki 入口未校验 Progress Token 属于当前候选：`ChooseEnkiProgressTokenTrait.php`；
- Curia Julia 的未准备 Conspiracy 跳过判断还必须排除已触发对象；实际 trigger action 必须拒绝 prepared/triggered 对象，skip action 也必须执行状态 action 校验：`TriggerUnpreparedConspiracyTrait.php`、`PlayerTurnTrait.php`。
- Anubis 的 deconstruct 入口未校验目标奇迹属于任一当前玩家、当前已建且确有压住的 Building；官方勘误明确允许选择自己或对手的奇迹：`DeconstructWonderTrait.php`。

P0 报告必须显示 `16/16 contracts` 和 `10/10 cross-contracts`，不接受百分比四舍五入。Great Library 少于 3 个 box token 与 Curia Julia 的 `isUsefulToTrigger()` 跳过若被证明在合法游戏中不可达或仍需特定裁决，报告必须给出规则证据或经过差分验证的不变量证明，不能省略。Anubis/Sabotage/Ra/Extortion 的奇迹语义和 Divine Theater 候选身份公开由官方规则书与 FAQ 直接锁定；Sanctuary 的 0 费用下限、Divine Theater 余牌顺序公开及空 deck 排除是本项目为保证无负支付、物理可观察历史和非空合法动作而采用的显式裁决，差分报告必须单独标注。

## 测试矩阵

### 每次修改运行

使用现有固定轨迹：

| Profile | 必须终局 |
| --- | --- |
| `scientific` | 科学胜利 |
| `military` | 军事胜利 |
| `political` | 政治胜利 |
| `civilian` | 平民胜利 |
| `draw` | 完全平局 |
| `coverage` | 一局触发全部核心扩展机制后正常终局 |

`coverage` 必须继续观察：

- 阴谋获得、准备和触发；
- 神话标记、神祇放置和激活；
- Offering Token 获得和使用；
- Pantheon 奇迹；
- Senator、影响力和议会控制变化；
- 法令公开和控制；
- Agora 奇迹。

### 扩展运行

- PHP seed 使用闭区间 `[10000, 10255]`；
- 动作选择器 seed 使用 `PHP seed + 100000`；
- 每局在两端比较每一步，不只比较终局；
- 两个座位各运行一次同一策略；
- C++ 额外独立运行 100,000 局随机合法轨迹，root seed 固定为闭区间 `[100000, 199999]`，动作策略 seed 固定为 `root seed + 1000000`，检查内部不变量。

### 效果覆盖

由 material 导出结果生成覆盖清单。每个 Building、Wonder、Progress Token、Divinity、Conspiracy 和 Decree 的特殊效果至少被一个定向规则测试执行。覆盖清单缺项时测试失败，而不是只输出百分比。

执行顺序固定为：先运行奇迹 P0 门禁，再运行其余 material 清单。完整对局覆盖只能补充状态组合，不能替代 16 个奇迹的隔离 contract。

## 验收标准

- 六条固定轨迹逐动作、逐 chance、逐视角零差异；
- 256 个扩展 seed、双座位零差异；
- 两端每一步 canonical legal-action 集合完全相同；
- 44/44 state mapping、41/41 PHP 玩家 action schema 和 6/6 synthetic payment action 全部覆盖；
- 所有 material ID 和特殊效果均有覆盖；
- 奇迹报告为 `16/16 contracts`、`10/10 cross-contracts`，且每项四层测试全部通过；
- 两端五种终局、赢家和 terminal returns 完全相同；
- 所有失败都能通过单条命令确定性重放；
- `npm run check:local`、`npm run test:local`、`npm run smoke:local` 和 C++ `ctest` 全部通过；
- C++ 引擎只有在上述条件同时满足后才解除“不可用于训练”标记。

## 差分验证的边界

差分验证证明 C++ 与 PHP 一致，不证明 PHP 规则本身一定正确。PHP 的现有定向测试、游戏规则案例和 BGA 线上行为仍负责确认规则权威是否正确。

## 非目标

- 不比较 HTML、动画、通知文案和回放日志；
- 不要求 C++ 使用 PHP 的内存结构或状态编号；
- 不让训练进程启动 PHP；
- 不用容差掩盖整数状态、合法动作或可见性差异；
- 不在本阶段训练策略网络。

## 规则资料

- [Repos Production：7 Wonders Duel](https://www.rprod.com/en/press/7-wonders-duel)
- [Repos Production：Pantheon](https://www.rprod.com/en/games/7-wonders-duel/pantheon)
- [Repos Production：Agora](https://www.rprod.com/index.php/en/games/7-wonders-duel/agora)
- [Repos Production：7 Wonders Duel 官方 FAQ](https://www.rprod.com/index.php/en/7-wonders-duel/faq)
- [Pantheon 英文规则书](https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-pantheon/en/7dpa-rules-en-1624535175WPszB.pdf)
- [Agora 英文规则书](https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-agora/en/7dag-rules-en-1624535505VDrdL.pdf)

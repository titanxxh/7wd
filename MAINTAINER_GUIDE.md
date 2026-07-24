# 7 Wonders Duel 维护导读

本文面向第一次接手本仓库的维护者，目标是回答三件事：代码从哪里进入、一次规则动作如何贯穿前后端、修改后怎样验证。

## 先看结论

- 这是 Board Game Arena（BGA）托管运行的双人游戏实现，不是可独立启动的 Web 应用。
- 服务端 PHP 是规则与状态的唯一权威；浏览器端 Dojo 代码负责交互、展示和动画。
- 项目同时包含基础游戏、Pantheon 和 Agora。两个扩展由独立游戏选项控制。
- 核心复杂度不是目录数量，而是同一动作横跨状态表、PHP Trait、HTTP 入口、领域对象、通知、JavaScript 和 CSS。
- 仓库没有 Composer/npm 依赖清单、自动化测试套件或 CI；完整验证必须在 BGA Studio 完成。

建议先按以下顺序阅读：

1. `states.inc.php:23`：理解 BGA 状态声明格式。
2. `sevenwondersduel.game.php:61`：理解主类、状态 Trait 和 Deck 初始化。
3. `modules/php/States/PlayerTurnTrait.php:31`：看一个完整玩家回合。
4. `sevenwondersduel.action.php:28`：看浏览器请求如何进入规则层。
5. `sevenwondersduel.js:132`、`sevenwondersduel.js:575`、`sevenwondersduel.js:713`：看首屏、通知和状态进入。
6. `modules/php/Material.php:59`：最后再看全部卡牌与规则材料。

接手后的前三步：

1. 确认 BGA Studio 项目权限，并从现维护者处取得经过验证的同步、发布和回滚流程。仓库没有这些命令；在流程补齐前，不应操作生产发布。
2. 在 `develop` 基线运行本文“构建与验证”中的 PHP/JavaScript 语法检查。
3. 在 Studio 建立基础、Pantheon、Agora、双扩展四类基线测试桌，保存支付、额外回合、时代切换、胜利和私密信息场景。

## 项目地图

| 位置 | 职责 | 维护时何时进入 |
| --- | --- | --- |
| `sevenwondersduel.game.php` | 主游戏类、状态 Trait 装配、全局值、Deck、新局、全量数据、升级迁移 | 理解生命周期、数据出口或数据库升级 |
| `states.inc.php` | BGA 状态机声明：状态类型、参数、允许动作和转移 | 新增或调整回合步骤 |
| `sevenwondersduel.action.php` | AJAX 适配层：读取并校验参数，然后委托给主游戏类 | 新增玩家动作入口 |
| `modules/php/States/` | 每个状态的 `argX`、`enterStateX`、`actionX` 及跳过逻辑 | 修改具体状态规则 |
| `modules/php/` | 玩家、卡牌、支付、卡阵、军事轨、议会等领域逻辑 | 修改规则计算或持久化 |
| `sevenwondersduel.view.php` | 展开模板 block，构造首屏静态区域 | 调整按玩家或扩展生成的静态结构 |
| `sevenwondersduel_sevenwondersduel.tpl` | 页面骨架与运行时 `jstpl_*` HTML 模板 | 调整 DOM 契约或动态组件结构 |
| `sevenwondersduel.js` | Dojo 客户端、状态交互、请求、通知、布局和大部分动画编排 | 修改任何浏览器行为 |
| `modules/js/` | 金币、影响力方块和军事轨动画器 | 修改三类复用动画 |
| `css/` | 按数字前缀排序的 CSS 源文件 | 修改视觉、状态显隐或响应式布局 |
| `img/` | 1x/2x 精灵图和展示资源 | 修改素材或精灵图坐标 |
| `dbmodel.sql` | 新建游戏使用的项目数据表与玩家扩展字段 | 改表结构 |
| `gameinfos.inc.php` | 人数、颜色、游戏元数据 | 改游戏级配置 |
| `gameoptions.inc.php` | Pantheon、Agora 等游戏选项 | 改变体或扩展开关 |
| `stats.inc.php` | 表级、玩家级统计定义 | 新增统计；已有 ID 不应复用 |
| `version.php` | BGA 发布版本 | 发布时更新 |
| `test.php`、`paymenttester.php` | 支付计划的浏览器手工夹具 | 调试支付组合，不是自动化测试 |
| `_ide_helper.php`、`_bga_ide_helper.php`、`bga-framework.d.ts` | IDE/BGA 类型辅助文件 | 查框架签名，不作为运行代码修改 |
| `misc/` | 不进入部署包的辅助资料 | 查旧状态机图或放维护资料 |

`README.md` 说明了源码和素材的授权背景；图片与名称仍归原版权方。维护代码不等于取得素材的再分发权。

## 运行架构

### 服务端

`SevenWondersDuel extends Table` 是服务端装配根（`sevenwondersduel.game.php:61`）：

- `sevenwondersduel.game.php:41` 注册 `SWD` 到 `modules/php/` 的自动加载。
- `sevenwondersduel.game.php:64` 组合 `modules/php/States/` 下的全部状态 Trait。
- `sevenwondersduel.game.php:115` 起声明状态 ID/名称；状态表通过这些常量引用状态。
- `sevenwondersduel.game.php:391` 初始化 BGA 全局值标签和游戏选项标签。
- `sevenwondersduel.game.php:438` 创建九个 BGA Deck。
- `sevenwondersduel.game.php:532` 的 `setupNewGame()` 初始化玩家、全局值、统计和牌堆。
- `sevenwondersduel.game.php:655` 的 `getAllDatas()` 是打开或刷新页面时的完整快照出口。
- `sevenwondersduel.game.php:948` 的 `upgradeTableDb()` 负责让进行中的旧游戏兼容新表结构。

`sevenwondersduel.action.php` 应保持很薄。标准动作只做四步：

1. `setAjaxMode()`；
2. 用 `getArg()` 做边界参数校验；
3. 调用 `SevenWondersDuel::get()->actionX(...)`；
4. `ajaxResponse()`。

规则校验、扣费、持久化和状态转移都应留在状态 Trait 或领域对象中。

### 状态机

`states.inc.php` 只声明状态契约：

- `type`：`manager`、`game` 或 `activeplayer`；
- `action`：进入状态时由服务端调用的方法；
- `args`：发送给客户端的状态参数方法；
- `possibleactions`：当前状态允许的玩家动作；
- `transitions`：可跳转到的下一状态。

状态实现位于 `modules/php/States/*Trait.php`，约定如下：

- `argX()`：组装发送给客户端的数据；
- `enterStateX()`：进入状态时执行服务端逻辑；
- `actionX()`：处理玩家动作；
- `shouldSkipX()`：可选，决定是否跳过插入状态；
- `preEnterStateX()`：可选，进入前继续插入或中断状态链。

重要：BGA 可能先调用 `argX()`，再调用 `enterStateX()`。源码在 `modules/php/States/PlayerTurnTrait.php:26` 明确提醒，因此 `argX()` 不能依赖本次 `enterStateX()` 刚写入的数据。

基础回合之外的连续效果不是全部硬编码在 `states.inc.php` 中，而是由持久化状态栈调度：

- `modules/php/States/SenateActionsTrait.php:117` 的 `stateStackNextState()` 取出下一状态；
- `modules/php/States/SenateActionsTrait.php:126` 动态调用 `shouldSkipX()`；
- `modules/php/States/SenateActionsTrait.php:135` 动态调用 `preEnterStateX()`；
- `modules/php/States/SenateActionsTrait.php:160` 将新状态前插到队列；
- 队列以 JSON 存在 `global_varchar` 的 ID 36 中。

这个队列的顺序就是规则顺序，而且数据库字段只有 `VARCHAR(255)`。增加长效果链时同时检查压栈顺序、跳过条件和序列化长度。

### 浏览器端

`sevenwondersduel.js` 定义 AMD/Dojo 类 `bgagame.sevenwondersduel`，继承 BGA `gamegui`：

- `setup(gamedatas)`（`sevenwondersduel.js:132`）保存服务端快照、识别扩展、恢复 Cookie 设置并渲染首屏。
- `setupNotifications()`（`sevenwondersduel.js:575`）集中订阅服务端通知；多数通知按同步队列执行。
- `onEnteringState()`（`sevenwondersduel.js:713`）合并状态参数，并按约定调用 `onEnter{StateName}`。
- `onUpdateActionButtons()` 基本为空；主要动作面板已在 TPL 中，由 JavaScript 和状态 CSS 显隐。
- `notif_x()` 处理服务端通知，更新 DOM 并编排动画。

页面结构分两类：

- 静态骨架：`sevenwondersduel.view.php` 展开 `sevenwondersduel_sevenwondersduel.tpl` 中的 block；
- 动态组件：TPL 中的 `jstpl_*` 字符串由 JavaScript 的 `get*Html()`、`update*Situation()` 创建和更新。

根节点 `#swd` 上的 `data-state`、`data-client-state`、`data-pantheon`、`data-agora`、`data-quality` 是 TPL、JS、CSS 的共同契约。重命名 DOM ID、class 或 data 属性时必须搜索三处消费者。

响应式布局主要由 JavaScript 移动真实 DOM，并通过 CSS 变量 `--scale` 缩放；不要把它当成仅靠媒体查询的页面。

## 一次动作如何贯穿项目

以“建造建筑”为例：

```text
用户选卡
  -> sevenwondersduel.js:3078 检查 possibleaction 并发起 ajaxcall
  -> sevenwondersduel.action.php:80 校验 buildingId
  -> modules/php/States/PlayerTurnTrait.php:58 再次校验状态与卡牌可用性
  -> modules/php/Building.php:137 计算支付、移动 Deck 卡、应用效果并发通知
  -> modules/php/States/PlayerTurnTrait.php:80 决定后续插入状态
  -> modules/php/States/SenateActionsTrait.php:117 从状态栈推进
  -> sevenwondersduel.js:593 收到 constructBuilding
  -> sevenwondersduel.js:3117 更新 DOM 并等待动画完成
```

服务端校验不能用客户端的 `checkAction()` 代替。客户端校验只改善交互，真正的权限、状态与规则检查必须在 PHP 中完成。

通知名称和参数结构也是跨层接口：PHP 的 `notifyAllPlayers()` / `notifyPlayer()` 与 JavaScript 的订阅名、`notif_x()`、动画时长必须一致。同步动画结束前没有正确设置 `setSynchronousDuration()` 时，下一通知或状态可能抢先执行。

## 领域与数据模型

### 静态材料

不要混淆两个文件：

- `material.inc.php:35` 只定义木材、石头、金币等资源常量；
- `modules/php/Material.php:59` 才是卡牌、奇迹、进步标记、神祇、阴谋和法令的规则目录。

`Material` 中的固定 ID 会同时影响 Deck 卡 ID、前端素材坐标、状态分支和升级逻辑。不要只改名称或数组位置；先搜索该 ID 的所有 PHP、JavaScript、TPL 和 CSS 使用点。

主要领域对象：

| 对象 | 作用 |
| --- | --- |
| `Item` | 可建造项目的公共支付、金币、得分和军事效果 |
| `Building`、`Wonder`、`ProgressToken` | 基础游戏卡牌与标记行为 |
| `Divinity`、`MythologyToken`、`OfferingToken` | Pantheon 行为 |
| `Conspiracy`、`Decree`、`Senate`、`SenateAction` | Agora 行为 |
| `Player`、`Players` | 玩家读取、资源、卡牌集合、得分和统计 |
| `PaymentPlan`、`Payment` | 支付方案搜索与最终支付结果 |
| `Draftpool` | 各时代卡阵、遮挡关系、可用卡和揭牌 |
| `MilitaryTrack` | 军事位置、军事标记和军事胜利数据 |

单个对象类负责行为，复数类通常是集合或“局面快照”出口，例如 `Wonders::getSituation()`、`ProgressTokens::getSituation()`。

### 持久化

数据分散在四类位置：

1. BGA 标准表：`global`、`stats`、`gamelog`、`player`；
2. 项目 Deck 表：`building`、`wonder`、`progress_token`、`decree`、`conspiracy`、`influence_cube`、`divinity`、`mythology_token`、`offering_token`；
3. `player` 扩展字段：金币、总分和各类别分数；
4. `global_varchar`：可用卡列表与状态栈 JSON。

Deck 的 `card_location` / `card_location_arg` 是大量规则的真实状态，不要另建平行内存状态。

修改数据库时必须同时处理：

- `dbmodel.sql`：新开的游戏；
- `SevenWondersDuel::upgradeTableDb()`：已经进行中的游戏；
- 新局和旧局升级后的 BGA Studio 回归。

### 可见性与玩家身份

私密数据有三条不同出口，不能混用：

- 页面快照：`getAllDatas()` 用 `getCurrentPlayerId()` 筛选私密集合；当前玩家的阴谋见 `sevenwondersduel.game.php:736`；
- 状态参数：按 BGA `_private[playerId]` 结构分别下发，现有范例见 `sevenwondersduel.game.php:742`；
- 实时通知：只发给单个玩家的数据使用 `notifyPlayer()`，不能广播给所有玩家。

修改私密信息时应同时审计这三条出口，以及观战和回放行为。

同时区分：

- current player：当前发起 HTTP 请求的登录用户；
- active player：状态机当前要求行动的玩家；
- spectator：没有玩家身份；
- zombie：掉线后由框架代为推进的玩家。

`zombieTurn()` 中不能读取 current player，见 `sevenwondersduel.game.php:893`。新增状态时必须决定 zombie 如何安全退出或推进。

## 常见修改路径

### 新增或修改一个状态动作

按这条链逐项检查：

1. 在 `sevenwondersduel.game.php` 声明状态 ID/名称，并组合对应 Trait；
2. 在 `states.inc.php` 配置 `type`、`action`、`args`、`possibleactions` 和 `transitions`；
3. 在 `modules/php/States/` 实现 `argX`、`enterStateX`、`actionX`，需要时补 `shouldSkipX` / `preEnterStateX`；
4. 在 `sevenwondersduel.action.php` 添加薄 AJAX 入口并使用正确的 `AT_*` 参数类型；
5. 在 `sevenwondersduel.js` 添加 `onEnterX`、事件处理、`ajaxcall`、通知订阅和 `notif_x`；
6. 需要新 DOM 时同步修改 TPL/view，需要新状态显隐时修改对应编号 CSS；
7. 验证正常动作、非法动作、F5 恢复、观战、回放、zombie 和通知动画顺序。

状态 ID、选项 ID 和统计 ID 都是持久化契约；不要改已有编号来“整理顺序”。

### 修改卡牌、支付或效果

1. 从 `modules/php/Material.php` 找到规则材料；
2. 进入对应 `Building` / `Wonder` / `Divinity` / `Conspiracy` 等对象；
3. 涉及费用时检查 `PaymentPlan`，不要在动作入口重复计算；
4. 涉及连续选择时检查状态栈；
5. 涉及素材时同步检查精灵图坐标和前端模板；
6. 用 `paymenttester.php` 复现支付组合，并在真实游戏中验证结算和回放。

### 修改界面

- 静态页面结构：先看 TPL，再看 `sevenwondersduel.view.php` 的 block 填充；
- 动态卡牌或 Token：看 TPL 的 `jstpl_*`、JS 的 `get*Html()` 与 `update*Situation()`；
- 状态交互：看 `onEnterX`、事件委托、AJAX 和状态 CSS；
- 金币、影响力、军事轨动画：优先复用 `modules/js/` 的三个动画器；
- 布局问题：检查 DOM 是否被 portrait/square/landscape 布局代码移动，以及 `--scale` 是否变化。

### 修改配置或统计

- `gameoptions.inc.php` 的选项 ID 必须与 `initGameStateLabels()` 一致；当前 Pantheon 为 105，Agora 为 110。
- `stats.inc.php` 的 ID 是线上历史统计键；新增可以，已有 ID 不应改号或复用。
- `gameinfos.inc.php`、`stats.inc.php` 的改动需要在 BGA Studio 重新加载相应配置。

## 构建与验证

### 本地可做的检查

仓库当前没有可直接运行的游戏测试套件。最低限度先做语法检查：

```bash
while IFS= read -r file; do
  php -l "$file" >/dev/null || exit 1
done < <(rg --files -g '*.php' -g '!_ide_helper.php' -g '!_bga_ide_helper.php')

node --check sevenwondersduel.js
for file in modules/js/*.js; do
  node --check "$file" || exit 1
done
```

本文编写时的 `f023693` 基线结果：84 个运行时 PHP 文件与 4 个 JavaScript 文件通过语法检查。

两个 IDE helper 不属于运行路径；其中 `_ide_helper.php` 在当前 PHP 8.2 下不能单独通过语法检查，不应把它混入运行代码 lint。

`test.php` 和 `paymenttester.php` 都会加载主游戏类，因此需要能提供 BGA 框架类的环境。`paymenttester.php` 还会写入 `paymenttester_<host>.json` 保存场景；这些 JSON 已被 `.gitignore` 忽略。

### CSS

CSS 文件名的数字前缀就是拼接顺序。大致分区为：

- `000-110`：变量、通用布局和棋盘组件；
- `150-175`：Agora 状态；
- `200-250`：Pantheon 状态；
- `300-320`：基础游戏状态；
- `420-430`：Token；
- `700-900`：终局、辅助区、设置和高清资源。

在 Windows 命令提示符中从仓库根目录运行：

```bat
css\make_css.bat
```

该脚本拼接全部 CSS，再调用 PostCSS/autoprefixer 生成根目录 `sevenwondersduel.css`。产物被忽略，仓库也没有 `package.json` 或锁文件，因此 CSS 工具版本目前不可复现；在确认实际 Node、PostCSS、autoprefixer 版本前，这是可复现发布的交接阻塞。部署前至少确认：

1. `sevenwondersduel.css` 已重新生成；
2. `.browserslistrc` 被当前 PostCSS 工具读取；
3. 基础游戏、两个扩展、1x/2x 素材和三种布局都完成视觉回归。

### BGA Studio 回归矩阵

每次规则改动至少覆盖受影响模式，并优先保存可复现局面：

| 维度 | 场景 |
| --- | --- |
| 游戏模式 | 基础、Pantheon、Agora、双扩展 |
| 生命周期 | 新局、F5 恢复、回放、进行中旧局升级 |
| 玩家身份 | 当前玩家、对手、观战者、zombie |
| 回合边界 | 额外回合、时代结束、最后一张牌 |
| 胜利 | 科学、军事、政治、正常计分、平局 |
| 私密信息 | 阴谋手牌与其他 `_private` 数据不泄漏 |
| 动画 | 同步通知结束后才进入下一通知/状态 |

## 高风险区域

1. **`sevenwondersduel.js` 是 8000 行级单文件。** 精准修改并搜索所有 DOM/通知消费者，不要顺手重排邻近代码。
2. **状态表不是完整业务规则。** `possibleactions`、服务端 `checkAction()`、领域校验和状态栈共同决定合法性。
3. **Material 大量依赖固定 ID。** 改 ID 可能同时破坏 Deck、精灵图、状态分支和存量游戏。
4. **私密数据边界容易被刷新路径绕过。** 同时检查实时通知、`getAllDatas()` 和 `argX()`。
5. **同步通知与动画耦合。** DOM 不存在、动画过早结束或队列时长错误都会造成回放/F5 与实时游戏表现不同。
6. **数据库存在存量局。** 只改 `dbmodel.sql` 不会修复已经创建的游戏。
7. **CSS 构建未锁版本。** 不同机器重新生成的产物可能不同，提交前必须看最终视觉结果。
8. **代码处于 BGA 框架迁移后的混合风格。** 最近代码已使用 `Bga\GameFramework` 命名空间和 `deckFactory`，旧区域仍保留传统 BGA 模板写法；修改时遵循所在文件现有风格。

维护工作的最小闭环应始终是：复现问题，找到服务端根因，做最小修改，验证状态恢复与通知顺序，再验证受影响的扩展组合。

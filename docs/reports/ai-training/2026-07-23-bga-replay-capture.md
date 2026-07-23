# BGA 对局回放抓取与本地重放记录

## 目标与结论

本次以 BGA table `884307674` 验证从已结束对局获取专家示范并在本地 UI 重放的最短链路。浏览器现场确认该桌同时启用 Pantheon 与 Agora；保存文件中的 `ruleset.pantheon`、`ruleset.agora` 也均为 `true`。

最终文件位于主 worktree 的：

`training-games/bga/884307674.json`

它保存了两个玩家视角的初始状态、135 个 move 的公开与双玩家私有频道，以及 58–53 的 civilian 终局。当前文件可作为无损的 BGA 玩家可见示范源，也可直接由本地 UI 打开；它还不能直接输入现有 PPO learner。

## 登录与 Cookie 复用

- 账号只从主 worktree 的 `.env` 读取，变量为 `BGA_ACCOUNT`、`BGA_PASSWORD`；不把值写入日志、报告或回放文件。
- 首次登录后将 Playwright storage state 保存为主 worktree 的 `.scratch/bga-storage-state.json`，文件权限为 `0600`。后续浏览器上下文优先加载该文件，仅在会话失效时重新登录并覆盖保存。
- 主 worktree 的 `.git/info/exclude` 排除了 `.env` 和 `training-games/`；仓库 `.gitignore` 排除了 `.scratch/`。原始页面、原始 JSON、Cookie 和训练样本均不会进入提交。
- 可用以下命令复核保护状态，不要输出文件内容：

```bash
git check-ignore -v \
  .env \
  .scratch/bga-storage-state.json \
  training-games/bga/884307674.json
stat -c '%a %n' .scratch/bga-storage-state.json
```

## 获取过程

1. 使用已保存的 storage state 启动登录态浏览器，打开 `https://boardgamearena.com/table?table=884307674`，确认 Pantheon 与 Agora 均显示 `Yes`。
2. 从桌面进入 archive replay，分别选择两名玩家作为 replay 视角。等待 replay 初始化完成后，在页面运行时读取初始 `gamedatas`（BGA replay 上下文中的 `g_gamedatas`/`gameui.gamedatas`）和 `g_gamelogs`；不要只解析静态 HTML。
3. 原始证据以 `0600` 保存到主 worktree：

   - `.scratch/bga-replay-884307674-player-94242289.html`
   - `.scratch/bga-replay-884307674-player-94242289.json`
   - `.scratch/bga-replay-884307674-player-84140691.json`

4. 两个原始 JSON 均为 `{ playerId, gamedatas, gamelogs }`，各含 403 个 gamelog packet；两份 `gamelogs` 内容一致。第二个视角仍有价值，因为两个初始 `gamedatas` 的 `me_id` 和私有初始状态不同。

原始日志的频道结构为：

| 频道 | packet 数 | 内容 |
| --- | ---: | --- |
| table | 135 | 双方可见的动作和状态变化 |
| player 94242289 | 134 | 该玩家私有通知和私有状态参数 |
| player 84140691 | 134 | 该玩家私有通知和私有状态参数 |

因此，一份 replay 日志已携带公开频道和两个玩家私有频道；为构造双视角初始状态，仍需分别进入两个玩家视角一次。这里的“完整”仅指曾向任一玩家公开的信息，不包括从未被任何玩家看到的牌堆身份与顺序。

## 本地转换与保存 schema

BGA 玩家 ID 被映射到稳定的本地双人 ID：

| BGA `source_id` | 名称 | `local_id` |
| --- | --- | ---: |
| `94242289` | smoula892 | 1 |
| `84140691` | Pechnik | 2 |

`players[].source_id` 保留来源身份；`replay.viewer_id`、`initial_states` 的 key、初始状态中的 `me_id`/玩家 key，以及私有 packet 的 `player_id` 使用本地 `1`、`2`。保存文件为 `seven-wonders-duel-bga-replay` schema version 1：

| 字段 | 用途 |
| --- | --- |
| `source` | 平台、table ID、用户提供的 table URL、抓取时间 |
| `ruleset` | base game、Pantheon、Agora 开关 |
| `players` / `result` | ID 映射、名称、颜色、胜利类型与分数 |
| `replay.initial_states` | 两个本地玩家视角的初始 `gamedatas` |
| `replay.view_html` | 生产模板 HTML，供本地 UI 建桌 |
| `replay.packets` | 按 `packet_id` 排序的 table/player 通知 |
| `training` | 玩家可见 observation/action 语义和能力边界 |
| `integrity` | 原始视角、HTML 与 gamelogs 的 SHA-256 |

本局统计为 403 packets、135 个不同 move、816 条 notification。`training.representation` 为 `bga-player-visible-demonstration-v1`，`perspectives` 为 `[1, 2]`，`chance_tape` 明确为 `null`。

## 本地 UI 导入与逐步重放

`local/index.html:23` 提供 Previous、Next、Open replay 和原生 JSON 文件输入。选择文件后：

1. `parseBgaReplay()` 在 `local/bga-replay.mjs:8` 校验 kind、schema、table、viewer、初始状态、HTML 和 packet 边界。
2. `createReplayFrames()` 在 `local/bga-replay.mjs:39` 按 `packet_id` 排序并按 move 分帧，只保留 table 公开频道和 `viewer_id` 对应的私有频道；对手私有通知不会进入当前 UI 视角。
3. `stateFromNotification()` 在 `local/bga-replay.mjs:73` 将 `gameStateChange` 的私有参数与初始 state registry 合并。
4. `openReplayFile()` 在 `local/boot.js:574` 拒绝超过 64 MiB 或 schema 无效的文件。
5. `showReplayCursor()` 在 `local/boot.js:531` 对单步向前增量派发 notification；后退或跳转时从初始状态重建并重放到目标 cursor，避免实现逆操作。`build(..., { readOnly: true })` 禁止在 archive 状态提交本地动作。
6. `local/boot.js:704` 将两个 Open replay 按钮接到同一个文件输入，并在 `window.localSevenWondersDuelReplay` 暴露 table、cursor、move 与总帧数供浏览器门禁读取。

复现 UI：

```bash
npm run local
```

打开本地 `/local/`，点击 `Open replay`，选择主 worktree 的 `training-games/bga/884307674.json`，使用 Previous/Next 逐 move 查看。初始 move 为 1，因此本局有 134 个可步进 frame。

## 验证证据

本次现场结果：

- Chromium 成功导入文件并前进到 `134 / 134`，终局显示 civilian 58–53；随后回退到 `133 / 134`，页面与日志重建成功，console/page error 为 0。
- 现有双 viewer browser smoke 通过。
- `npm run check:local` 通过。
- `node --test local/bga-replay.test.mjs`：4/4 通过，覆盖频道过滤、私有 state 合并、非法 schema 拒绝和 BGA list args。
- `npm run test:local`：266 tests，257 pass，9 个需独立 runner/性能开关的用例按合同 skip，0 fail。

样本结构可用以下只读命令复核：

```bash
jq '{
  kind,
  schema_version,
  ruleset,
  players,
  result,
  training,
  packet_count: (.replay.packets | length),
  move_count: ([.replay.packets[].move_id] | unique | length)
}' training-games/bga/884307674.json
```

## 训练与隐藏随机性的边界

当前 `tools/ai/train_ppo.py:81` 的 PPO 更新只调用 `collect_game()` 在线生成 OpenSpiel trajectory；`tools/ai/ppo/rollout.py:191` 从初始 state 自行采样 chance node，并为玩家决策生成 information-state tensor、legal-action mask 和 canonical action ID。仓库目前没有读取 `bga-player-visible-demonstration-v1` 的离线 expert loader。

BGA 文件中的 action 是有序 notification，不是 OpenSpiel canonical action ID；它也没有每个决策点的完整 legal mask。`chance_tape: null` 表示 archive 没有暴露从未被观察的洗牌身份与顺序。随机补齐可以生成与玩家观察兼容的可能世界，但不能声称精确复原该局，也不能直接通过现有 PPO 的 replay 合同。

要把该文件真正用于行为克隆或 PPO 预训练，至少还需单独实现并验证：BGA notification 到 canonical action 的映射、每步玩家信息状态与 legal mask 重建、以及对缺失 chance 的条件采样。当前文档不把这些未实现能力算作完成。

## 下一局复用清单

1. 加载 `.scratch/bga-storage-state.json`；仅在失效时用 `.env` 重登并以 `0600` 更新。
2. 打开目标 table，记录 table ID，并确认 Pantheon/Agora 都为 `Yes`。
3. 分别进入两个玩家 replay 视角，保存初始 `gamedatas`；抓取并比较 `g_gamelogs`。
4. 核对 table/player 频道、packet/move 数、终局与双方分数。
5. 映射 source ID 到本地 `1`、`2`，保存为 `training-games/bga/<table-id>.json`，保持 `chance_tape: null`。
6. 写入来源 SHA-256，确认训练目录仍被私有 exclude。
7. 用 `parseBgaReplay()` 定向测试，再在本地 UI 前进到末帧并至少回退一帧。

当前没有为单局抓取新增永久脚本；当需要批量抓取多局时，再把上述浏览器步骤固化为最小 CLI。

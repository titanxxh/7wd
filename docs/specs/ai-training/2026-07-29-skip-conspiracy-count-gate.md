# skip 空决策与 count gate 对齐：最后 4 桌隔离回收

状态：已实施并验证（2026-07-29，用户确认后实施）

## 问题

toTop 边缘化票（`2026-07-29-totop-marginalization.md`）完成后，122 局
v1 canonical 隔离仅剩 4 桌，全部为 `expert_decision_count_mismatch`：
879205528（move 113）、872644359（move 113）、873383700（move 131）、
878777238（move 72）。

四桌逐位同源：玩家主动作后 BGA 弹出"是否触发未准备阴谋"确认窗口
（`actionSkipTriggerUnpreparedConspiracy`），玩家跳过，该 move 通知流
只有 message/gameStateChange，是零信息空决策。BGA 服务端开窗条件与
UI 语义矛盾（第四五批 commit `4ad5169` 已定性），引擎侧此处无决策点，
转换器容错路径（`replay_worlds` 中 matches 为空且 controller 为 skip
时"世界原样通过、不产生样本"）吞掉该决策，但 `convert_capture` 的
count/order gate 仍要求样本与 BGA 决策一一对应，于是整局隔离。
容错与 gate 自相矛盾，属转换器内部缺陷，非数据缺失。

## 方案（只动转换器 `tools/ai/bga_canonical.py`）

1. world 结构增加 `skipped` 列表（`setup_world` 初始为空，
   `_clone_world` 复制）；容错路径通过时记录该决策的 `source_index`。
2. `convert_capture` 两个 gate 对被容错跳过的 index 豁免：
   - 数量：`len(expert_samples) == len(decisions) - len(skipped)`；
   - 顺序：expert 的 `source_decision_index` 序列 ==
     `[i for i in range(len(decisions)) if i not in skipped]`。
   其余 index 仍严格一一对应；`skipped` 之外的任何缺失照旧隔离。
3. 不影响轨迹歧义判定：若多世界 `skipped` 集合不同，样本序列长度/
   序号即不同，哈希不同，仍走 `ambiguous_training_trajectory` 隔离。
4. 明确不改：C++ 引擎、动作 registry、张量布局、v1/v2 冻结物、
   toTop 票的折叠/掩码/剪枝逻辑。

## 成功标准

1. golden gate dataset/manifest 与冻结存档文件级逐位一致（五局不含
   该场景）。
2. 122 局审计重跑：4 桌全部转 admitted（admitted 118 → 122 清零）；
   既有 118 局 trajectory_sha256 逐位不变。
3. 转换器单测全绿（当前 15 个 + 新增 skip 豁免单测）。

## 新鲜证据（2026-07-29 实施回填，commit `04b083f`）

- 实施与预注册一致，无偏差：world 增加 `skipped`（`replay_worlds`
  初始化、`_clone_world` 复制、容错路径记录 `source_index`）；
  count/order gate 抽取为 `_check_expert_alignment(expert_samples,
  decision_count, skipped)` 纯函数并豁免 skipped index。
- 转换器单测 16/16（新增 `_check_expert_alignment` 豁免/严格双向
  单测）。
- golden gate：dataset.jsonl（sha256 `5ea0d50e…`）与 manifest.json
  （sha256 `f8ee788b…`）与冻结存档文件级逐位一致。
- 122 局审计重跑（对比 toTop 票轮次 `.scratch/totop-audit-round1.jsonl`）：
  既有 118 局 admitted 的 trajectory_sha256 **无一变化**；4 桌
  （879205528 136 样本、872644359 130、873383700 132、878777238 79）
  全部转 admitted。
- **122 局 v1 canonical 隔离清零**（convert 全程口径 admitted
  63 → 118（toTop 票）→ 122（本票））；回收在阶段二 v3 重转换时
  统一生效，v1/v2 冻结物未动。

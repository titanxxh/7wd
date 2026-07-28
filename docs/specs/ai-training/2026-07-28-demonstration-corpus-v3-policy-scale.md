# 示范语料 v3 扩容与 BC Policy 起点抬升

状态：预注册冻结（2026-07-28）；抓取进行中

## 问题

value warm-up 排除链完成后（#17–#24、shrinkage 票、streaming 票），policy
侧是唯一有已证明正向信号的方向：policy NLL 在 33 → 129 → 242 局上单调
改善且未饱和，而现有 BC Policy 对 `one_step:v1` 的 Development paired
score 仅 `0.17578125`（D0 基线）。本票把示范语料从 v2 的 563 份来源扩到
候选池上限，重建 canonical corpus v3，重训 policy-only BC，并以 OneStep
Development 对战直接度量起点是否被抬高。

## 阶段一：抓取（机械，多天）

- 队列：`training-games/bga/scheduled-replay-queue.txt`，冻结时 3,660 桌。
- 工具：`tools/ai/run_bga_capture_cycle.cjs`，3 账号轮转，每账号抓到
  BGA 每日 replay 限额，队列原子消费；每天至多一轮 cycle。
- 抓取只新增私有来源文件；v1/v2 来源清单与一切既有冻结物不变。
- 停止条件：队列耗尽，或连续两轮 cycle 消费为零（账号会话/限额异常时
  修复会话后继续，不改队列内容）。

## 阶段二：corpus v3 冻结

- 抓取停止后，冻结 v3 来源清单及 SHA256，用**不变的** canonical 转换器
  （SHA256 必须等于 v1/v2 的 `bd4ec379…`）重跑资格与 canonical gate；
  报告 admitted/quarantined 逐类计数。
- **v3 恢复监督 held-out**：只从此前从未进入任何训练、选模或诊断的
  示范划分组中冻结，至少 40 局且 30 个全新组；在 BC 训练合同冻结前
  保持未读。已消费 held-out（v1 `bc_holdout`、38 局恢复 held-out）及
  其同组新增对局永久排除。
- 其余全部 canonical 准入组进入 v3 `bc_train`。

## 阶段三：policy-only BC 重训门禁

- 沿用 #14/#15 两步模式：先在 v3 `bc_train` 内部按 HMAC group ID 划分
  内部诊断 holdout 选 fixed epoch（policy-only、NLL 选模、patience 5），
  再以该 fixed epoch 在全部 v3 `bc_train` 上双复跑训练（held-out 前
  权重精确一致），然后一次性读取 v3 恢复 held-out。
- held-out 门禁：masked NLL 严格低于同批 uniform-legal NLL，illegal
  probability mass 为 0，fresh value head 精确为零。
- **强度门禁（本票新增）**：通过 held-out 的 checkpoint 在新预注册
  Development 根域 `[31920,32047]`（128-root 双座位，此前未消费）对
  `one_step:v1` 评估一次，paired mean score 必须严格大于 D0 基线
  `0.17578125`。通过则该 checkpoint 获得下一张 PPO 票的初始化资格；
  未通过则记录 no-go，不追加训练或调参。
- Tune/Holdout/Validation/Test 及一切已消费根域保持未读；不运行 PPO。

## 边界

- 原始 replay、玩家身份、凭据仅存 ignored/private 本地文件。
- value 训练在本票内禁止（排除链已关闭该方向）；value head 保持全零。
- 抓取期间不修改转换器、训练代码或评测协议；若必须修 bug，v3 冻结前
  记录并重跑受影响 gate。

## 新鲜证据

（阶段推进时回填：每轮 cycle 的消费计数、v3 来源清单 SHA256、canonical
准入统计、held-out 冻结物、BC 双复跑与 held-out 指标、Development 对战
结果与全部报告哈希。）

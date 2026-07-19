# 阶段 4A：PPO Stretch 调度设计

## 目标

把已通过门槛的 10M Candidate 从 `10,005,276` 训练到至少
`50,000,000` 个 current-policy decisions。保持现有 PPO 算法、固定随机流、
Pantheon + Agora 规则集和 Validation 协议不变。Test roots 始终不可读取。

## 方案

新增一个薄 Python 调度器，顺序调用既有 `train_ppo.py` 和
`evaluate_ppo.py`，不复制训练、评测或 checkpoint 逻辑。训练必须使用能与
10M checkpoint runtime fingerprint 完全匹配的冻结源码和 Clang 17 Release
构建；调度器只接受显式的源码、构建、输出和初始 checkpoint 路径。

每个累计百万决策点执行一个 segment：

1. 从最近 checkpoint 恢复，训练到下一个整百万目标；
2. 对最终 checkpoint 运行固定 10,000-case TorchScript parity；
3. 在 Validation roots `30000..30255` 上与 uniform 进行 512 局双座位评测；
4. 只有两份报告都通过且 checkpoint ID 一致，才把它作为下一段的已评测
   milestone 加入历史池；
5. 删除本 segment 新建的非最终 checkpoint。

50M 完成后停止自动训练。Candidate 对 10M、GreedyBot 和 OneStepBot 的最终
Validation 矩阵由现有评测入口单独执行，不混入训练历史池。

## 状态与恢复

调度器在 ignored artifact 目录原子写入 `stretch-state.json`，记录目标、
当前 segment、阶段、checkpoint ID、报告路径及已删除目录。训练指标继续以
`metrics.jsonl` 为事实来源。

重启时以 checkpoint manifest、报告内容和状态文件交叉验证：

- segment 中断在训练阶段时，从该段最新的完整 checkpoint 继续，不重复加入
  已存在的历史策略；
- parity 或 Validation 中断时，只重跑缺失阶段；
- 报告、runtime、计数器或历史池不一致时立即停止；
- 不自动跳过失败 milestone，不从 Test roots 补数据。

## 磁盘安全

显式 `initial-checkpoint` 的 update 是不可删除边界。调度器永不删除该边界
及以前的目录、已评测 milestone、当前恢复点或历史池引用；因此也能安全接管
已经开始的 11M segment。清理仅发生在 segment 验证成功之后，且仅限该
segment 新生成的中间 checkpoint。预计每段峰值约增加 4GB，最终额外保留
约 40 个 milestone。

## 验证

一个小型 `unittest` 使用临时目录覆盖：目标规划、训练中断恢复、缺失报告
拒绝、历史引用保留和仅清理本段中间 checkpoint。验收还要求实际 11M
segment 完成 parity、固定 Validation 和清理后，才允许无人值守继续到 50M。

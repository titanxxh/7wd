# Rapid v17 anchored structured v2：跨脚本 state hash INVALID

状态：`INVALID`；BGA representation pretrain 完成后，在进入 parent/residual 构造前
被 identity 门停止，没有产生候选或 residual 指标。

- source commit：`726a45e352e0f910d84ec2db26751411245f1d0d`；
- invocation：`e6e37dc1e81c4bbfac8d08f98fba258e`；
- elapsed：`97.35244209899975` 秒；
- failure SHA256：
  `94bb580fa44612d75f93c85e80a9c04817503fe5f59e40ebdd69cc2b25f17b8a`；
- failure：`anchored pretrain state identity differs`；
- private artifact：
  `artifacts/ai-training/rapid-v17-anchored-structured-prototype/seed-20260805-v2/failure.json`。

核对证明 Structured model source 自 v2 commit `e0c271b` 至本 commit 没有 diff，
数据 manifest、seed、sampler stream、optimizer、batch 与 256-step loop 也相同。
错误是把另一个脚本/call graph 下 `torch.compile` 生成的逐 bit weight hash当成跨
脚本训练合同；确定性只保证同一冻结执行图的重放，不能要求不同编译图的浮点归约
逐 bit 相同。

修正不删除语义门：v3 改为复算并匹配 v2 冻结 control 行为（所有连续指标容差
`1e-5`、离散指标精确），同时仍要求 anchored 脚本内两次 repetition 的完整
pretrain state hash 和后续所有字段精确一致。模型、训练、endpoint、门和时限均
不改；必须从新 output root/clean commit 重试。

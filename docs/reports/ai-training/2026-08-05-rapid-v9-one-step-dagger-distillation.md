# Rapid v9：OneStep teacher DAgger 蒸馏 NO-GO

## 结论

Rapid v9 在既有 g0 到达状态上成功学习冻结 `one_step:v1` 的新动作信号，
teacher diagnostic NLL 从 2.346477 降至 2.046075，top-1 accuracy 从
24.625% 提高至 28.263%。但 BGA internal diagnostic NLL 从 1.098814 增至
1.115592，增量 0.016778，超过预注册上限 0.005；teacher argmax changed 为
11.219%，也高于冻结区间上限 10%。因此内部资格机械裁决为有效 `NO-GO`，
没有导出候选 bundle，也没有读取任何 strength root。

本轮证明 OneStep label 是可学习的新策略信号，但否定当前固定 32 updates、
等量 BGA/teacher batch 和 `4 * KL(g0 || candidate)` 的终点配方。失败发生在
内部 probe，不能通过追加比赛、调小学习率、修改 KL 或从同一运行选择更早
checkpoint 补救。

## 正式身份与退出状态

- source commit：`295fd2021cc0c8b366bef8b796438a23e45f8481`；
- profile：`one-step-dagger-full-kl4`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- evaluation runner SHA256：
  `19f1ab5f0ac08e609353a0203e96fa10957271f4b3de9fb0ab35ab1a17bfd7f8`；
- run manifest SHA256：
  `c702a8eae08c377418163e06dc010b5b9fe43f5ea81d04d9392e992b48be27f4`；
- training report SHA256：
  `6dc18e9f3280ffa47c4e055054eaecb39455d0e93d96401fb0d5e35fce612a6c`；
- terminal report SHA256：
  `9066bfbe3c587456dab32ff723c07b762d075b295f179b6739b64f851b5bf93c`；
- detached user systemd service 正常退出，result `success`、exit status 0；
- 从正式 relabel 开始到 terminal report 共 318.052 秒（5.30 分钟），远低于
  65 分钟硬截止；无 OOM、invalid、NaN 或 crash。

## 输入、重标与隔离

本轮没有重新抓 replay，也没有生成新逻辑 self-play 对局。输入仍是冻结 g0
generation 1 的 128 paired roots、256 局和 32,035 个决策，self-play manifest
SHA256 为：
`a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`。

确定性 hash split 只选择其中 64 pairs/128 games。48 pairs/96 games 的
12,260 个决策用于 update；16 pairs/32 games 的 3,931 个决策只用于 teacher
diagnostic。pair split SHA256 为
`f5bd6d9b94bbb9bcf732897bc3fe7aed98c6d2a0d9b66720f13a2f1b8c4a03e5`。
每个 pair 的两个 seat-swap games 始终同组。

冻结 `one_step:v1`（policy hash `770259415840d80e`）对 128 局共生成 16,191
个合法动作标签。四 worker 重标用时 291.720 秒；sidecar manifest SHA256 为
`cb9c61970bf6629370adfb1b631d3c469290936c5836cf117ff24a4849e206d0`。
固定 2-pair/4-game 预检独立复跑完全一致，报告 SHA256 为
`0b3b05b0515f2b194a03986cd368144448efa70ca3f240e4c1bc9e4b21966f03`。

private training index SHA256 为
`7da8bfbff91c5d9cad8ed61b4e515064f76d9aac975e0fb88a553ac96580a2b2`；
它只含 information state、legal actions、actor、source/teacher action 和配对
身份。terminal payload 与 search visits 均未进入 index。原轨迹动作、chance
schedule 和 terminal transcript 只用于重放完整性验证，没有被改写。

## 训练与确定性

候选精确从 g0 checkpoint
`9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286`
启动。唯一训练档使用 fresh AdamW、learning rate `1e-4`、32 updates、batch
2,048；每步各采 1,024 个 BGA expert 和 teacher 样本，loss 为
`0.5 * expert CE + 0.5 * teacher CE + 4 * KL(g0 || candidate)`。共处理
65,536 samples，用时 7.178 秒，吞吐 9,131 samples/s。

完整训练独立执行两次，model state SHA256 均为
`b93ddc2bfe86d83720f041b89031bcc338fc199613069146f4408d9d7a12de8f`，
optimizer state SHA256 均为
`d4716f44e36e6ebc869c1dee03e451414437aace0f3d52cb3d7aee7f98ff20ce`。
value head 前后 SHA256 均为
`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`，
证明 value 逐字节冻结。

## 内部资格结果

| probe | g0 NLL | candidate NLL | delta | g0 accuracy | candidate accuracy | delta | KL | argmax changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BGA 4,096 samples | 1.098814 | 1.115592 | +0.016778 | 60.327% | 60.791% | +0.464pp | 0.017199 | 8.228% |
| OneStep teacher 3,931 samples | 2.346477 | 2.046075 | -0.300402 | 24.625% | 28.263% | +3.638pp | 0.018562 | 11.219% |

机械门结果：teacher NLL、teacher accuracy、BGA accuracy、两类 KL 和 value
冻结均通过；BGA NLL 与 teacher argmax-changed 区间失败。terminal report
因此记录 `qualification_gates.passed=false` 和
`strength_roots_read=false`。

## 裁决与下一信号

这次结果把问题缩小为训练轨迹控制，而不是数据管线或教师信号缺失：仅 32 个
update 已使 teacher NLL 大幅改善，同时越过 BGA NLL 和策略改变量上界。下一票
不得从 Rapid v9 的 32-step 运行回看并挑一个早期 checkpoint，因为这会把
diagnostic 变成选模集。若继续该信号，必须事前冻结一个新的、独立可复现的
trajectory-selection 合同，并在未读取 strength roots 前用新的内部选择边界
确定唯一终点。

本轮未读取 BGA supervised heldout、Rapid v8 比赛 payload、Selection、
Validation 或 Test。预注册的 screen `[52096,52112)` 和 confirmation
`[52224,52256)` 也保持未读；不得把它们分配给当前候选或用于调整配方。

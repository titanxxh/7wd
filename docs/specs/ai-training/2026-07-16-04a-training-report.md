# 阶段 4A：Masked PPO 训练报告

## 结论

阶段 4A 已完成完整 Duel + Pantheon + Agora 的 Smoke、Baseline 与 Candidate 训练。正式 Candidate 为 `update-000397`，累计 `10,005,276` 个 current-policy 决策、`101,632` 局完整游戏，checkpoint ID：

```text
3e36ae94d262690cf927eeb15f4b870ae43b4fab09570cb8d4742971b14fd1da
```

全程累计非法动作概率为 `0`，没有非有限 loss。Candidate 对 Baseline 的固定双座位 Validation 为 `448/0/64`，paired score `0.875`，paired advantage 95% 区间 `[0.345703125, 0.404296875]`，满足进入 Stretch 的建议门槛；本阶段不自动启动 Stretch。

本报告不声称 PPO 收敛到纳什均衡，也不包含阶段五的 Test epoch、完整对手矩阵或发布判定。

## 证据边界

- 训练与评测始终启用 Pantheon 和 Agora，没有使用删减规则配置。
- master seed 固定为 `20260714`；chance、policy sampling 与历史池使用独立 SplitMix64 v1 流。
- 正式评测只使用 Validation roots `[30000, 30255]`，每个 root 交换双方座位，共 `256` 对、`512` 局；没有读取 Test roots。
- 机器可读证据位于忽略目录 `artifacts/ppo/4a-main/`，逐局 transcript、座位、策略 ID、时序和 canonical result hash 均保留在对应 JSON 中。

## 冻结环境与契约

| 项目 | 值 |
| --- | --- |
| Python | `3.11.2` |
| PyTorch | `2.9.0+cpu`，CUDA 不可用 |
| Toolchain | `clang-17` / `clang++-17`，Release |
| Workers / Torch threads | `1` / `16` |
| Information state | `18134` |
| OpenSpiel distinct actions | `4512` |
| 生成 action registry | `4506`，schema v1 |
| Dependency lock | `86c3fbc2e52370b7a7825dc22270f2e2b02bf9408b8b91008e069441ad0b703b` |
| Engine commit | `6fa19b43a6c054f1475cd43842fbd00da7773aa3` |
| OpenSpiel commit | `6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` |

冻结 hash：

```text
training source  ea7bee8b8c2a3727423e4a467372a40e91d71c9c8666323b5ed79229e1f29845
engine source    f862a96f05ecf893ecdb7508ef835f3fff82d3e11fe4a980fe796ad645c3a26d
action schema    2694baad8e30578ec9bdeb834893d0ea9782eeb771f4f32a2e4ca25bc6e75398
material schema  dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d
wonder contract  ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52
chance registry  ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0
stage 2 gate     0193e6faab15847e1fe2673a52c9b97f97aac7c38291ef349dfa3b8269d35222
stage 3 gate     4cfb0590b45d186dd3a148c5cc057f5b832d13d6e9e6be4dfba04d2f38500576
```

阶段二 hash 绑定 `16/16 wonder contracts + 10/10 cross-contracts` 的分支级 PHP、C++、真实可达差分和规则证据。奇迹正确性以该门禁和最终全量测试为准，不以训练中随机撞中效果代替。

## 固定训练配置

网络为共享 `[256, 256]` MLP，输入预处理 `signed_log1p_v1`，policy head 使用完整合法动作 mask，value head 为 `tanh` 标量。Adam 学习率 `3e-4`，PPO clip `0.2`，value coefficient `0.5`，entropy coefficient `0.01`，每批 `4` epochs，minibatch `1024`，max gradient norm `0.5`，每 update `256` 个完整游戏。奖励只使用终局 `+1/0/-1`，没有 reward shaping、GAE 或截断 episode。

## Smoke、恢复与导出

- Smoke 在首个 update 达到 `29,194` 决策，checkpoint `3fdb2869e0687338c94d5426a75ae538bf07a1b4bd3122499b37b66224d6c600`。
- Smoke 与全部可评测 milestone 均在同一组 `10,000` 个 Validation state/mask 上验证 Python/TorchScript：动作顺序完全一致，最大概率误差 `0`，最大 value 误差 `0`，非法概率 `0`。
- parity case hash 始终为 `58f2bc882d3451358ba37954a5c13a2fd619632c0f58500d9ec6fa58f2e854af`。
- 两 update 连续执行与中间保存后恢复的 checkpoint ID 均为 `b515cdc4edfa17c4cbdf018ecbdca6a9e8a85092c71d653e7925a905f23d64fd`。
- checkpoint 使用临时目录和原子 rename；内容损坏、runtime/schema/hash 漂移和目标目录已存在均由测试拒绝。

## Scaling curve

所有行都使用相同 Validation roots、双座位协议和 runner hash `7685ab7ec53cd5d085c18b26170350aa3e4548ade88ec94e268f3ff0f188a161`。终局列顺序为民事/军事/科学/政治/平局。

| 级别 | Update | 决策数 | 对 uniform W/D/L | Paired score | Seat 0 / Seat 1 | 终局 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 36 | 1,017,721 | 511/0/1 | 0.998046875 | 0.99609375 / 1.0 | 233/278/1/0/0 |
| 2M | 75 | 2,001,691 | 510/0/2 | 0.99609375 | 1.0 / 0.9921875 | 234/276/1/1/0 |
| 3M | 115 | 3,005,394 | 511/0/1 | 0.998046875 | 0.99609375 / 1.0 | 159/352/1/0/0 |
| 4M | 156 | 4,024,681 | 511/0/1 | 0.998046875 | 0.99609375 / 1.0 | 90/421/1/0/0 |
| 5M | 196 | 5,009,545 | 511/0/1 | 0.998046875 | 0.99609375 / 1.0 | 96/414/1/1/0 |
| 6M | 237 | 6,023,666 | 511/0/1 | 0.998046875 | 0.99609375 / 1.0 | 78/433/1/0/0 |
| 7M | 277 | 7,019,957 | 512/0/0 | 1.0 | 1.0 / 1.0 | 96/416/0/0/0 |
| 8M | 317 | 8,013,956 | 511/0/1 | 0.998046875 | 1.0 / 0.99609375 | 84/427/1/0/0 |
| 9M | 357 | 9,012,193 | 512/0/0 | 1.0 | 1.0 / 1.0 | 71/441/0/0/0 |
| Candidate | 397 | 10,005,276 | 510/0/2 | 0.99609375 | 1.0 / 0.9921875 | 67/443/2/0/0 |

不可变 checkpoint ID：

```text
Baseline  640ecbd6fd722f4fe92b7643f06ae51afef8fdb4b3c51064d6e52cad2705ca7b
2M        16dfa30f0a8b3433923110fd33a55d5edcf21a50c845696d4f7fc217cc8c7956
3M        0a945813e3d4a96dff089b071ead6b0eae4fe789dc1cf93dd9549738eb8c7613
4M        658fca8bdcd2e2696c79f10cdb3a43e6d6072a44cd0b739c9dd2394daab2dc2c
5M        56ec698c7581e2fa9e88968488edfb81abcd9182eb5894ef53869e7dfc0742e3
6M        6ab11fb5c7c3a8faa9b2147a04cd1b6fa1a12171cc102b3b185f5a78e3139ade
7M        a0e14b7ec5e3cfef776c8bddf81f9d62883994bd7567910632352d6e01bd3b7e
8M        9e12fea8f6071e5c541e89764a86aebb6844641b946642a9e395c3876352593a
9M        683c294efbfeba3123907ac95124da3803dbb9e3c88e34f34b7c72d92115239e
Candidate 3e36ae94d262690cf927eeb15f4b870ae43b4fab09570cb8d4742971b14fd1da
```

对应 uniform Validation canonical result hash：

```text
Baseline  71169c597f65c8320fae020b5a30eb0f059c1b05844bf8cd9627d797471dfb01
2M        bbd5900eb55d2c50a737fc33d5ccae9c16772c22f9987feb58e3bce8d8b256c5
3M        f68f0a1e4a2414bb66d026bf48a16e75358c55d50dc0bed47e47e90f1980bc8d
4M        b80e237507d0e89f402b60e844ee1b02d8270c31ea08115b33b51b9683ba5c29
5M        cd027aa9786f1277cee4f6076345a2ef02b4bcec2ddd0a49d93c34d9744c5d99
6M        52f7a4d1829f114ec0e9a48adfa84a95efec10484523747f529c4b058b68e75e
7M        c54872613dcaa8b01e452f53c8f1bb1be2b52730913dbf61851118494b6d87c4
8M        90d85115ab00a04aa4f4e018bf07c8d8b782bcd3d7498b05567d190a9c5f5ecb
9M        5ce107deef2c30093b59421bd2c47f495c55ee408a30fbf72db5c79936a3474a
Candidate 83855e5ddc982670a01588ddd974baf0f4f4db79c20c79bdd73d20e72d7ea650
```

## 历史策略池

Baseline 后共有 `361` 个历史池 update。每个 update 固定 `205` 局 self-play、`51` 局历史对局，比例违规数为 `0`。最终池为已完成固定 Validation 的 3M–9M 七个不可变 milestone；`previous_champion` 当前为空，因此未占第八个槽位。

训练期 current policy 对各历史策略的累计诊断性 W/D/L：

| 历史策略 | 游戏数 | W/D/L |
| --- | ---: | ---: |
| Baseline | 5,229 | 3038/4/2187 |
| 2M | 3,607 | 2698/0/909 |
| 3M | 2,788 | 1998/0/790 |
| 4M | 2,169 | 1374/0/795 |
| 5M | 1,626 | 929/0/697 |
| 6M | 1,240 | 710/3/527 |
| 7M | 897 | 491/1/405 |
| 8M | 538 | 265/0/273 |
| 9M | 317 | 155/0/162 |

这些数据来自不断变化的 current policy，只用于确认训练分布和池覆盖；强度结论使用冻结 checkpoint 的固定 Validation。

## 完整游戏覆盖

累计自然终局：民事 `76,540`、军事 `24,803`、科学 `48`、政治 `204`、平局 `37`。五种终局均由完整自然对局触发，不依赖删减规则。

年龄样本为 setup/奇迹选择 `695,288`、Age I `3,285,547`、Age II `3,623,945`、Age III `2,400,496`；current-policy 座位样本为 seat 0 `5,014,105`、seat 1 `4,991,171`。

自然玩家决策 phase 计数：

```text
2:554559 4:13640 5:179075 6:6926128 7:75517 8:43818
9:461275 10:66000 11:58684 12:58684 14:1276 15:179484
16:119419 17:203606 18:126676 19:258275 20:113203 21:114545
22:35188 23:35188 24:29783 25:6909 26:55163 27:19965
28:14206 29:11642 30:13313 31:13439 32:27050 33:26893
34:81971 35:63635 36:4312 37:5129 38:1348 39:1323
40:1461 41:968 42:327 43:2137 48:62
```

`NodeKind` 0/1/3 与 44–47 是 setup、chance、terminal 或内部自动结算节点，不进入 policy batch。phase 13（触发已准备阴谋）在自然训练中为 `0`；其真实合法动作、序列化和规则流由定向 C++ 阴谋/state fixtures 覆盖。phase 48（多支付方案）自然出现 `62` 次。Pantheon 的 divinity phases、Agora 的 conspiracy、senate、influence 和 decree phases均有自然非零样本。

## Candidate 固定评测

### 对 uniform

- W/D/L：`510/0/2`；paired score `0.99609375`，95% 区间 `[0.990234375, 1.0]`。
- Seat 0：`256/0/0`；Seat 1：`254/0/2`。
- 终局：民事 `67`、军事 `443`、科学 `2`、政治 `0`、平局 `0`。
- 平均 inference `1.504 ms`，平均 decision `8.687 ms`，平均 game `389.932 ms`；runner peak RSS `389,204 KiB`。

### 对 Baseline

- Baseline checkpoint：`640ecbd6fd722f4fe92b7643f06ae51afef8fdb4b3c51064d6e52cad2705ca7b`。
- W/D/L：`448/0/64`；paired score `0.875`，95% 区间 `[0.845703125, 0.904296875]`。
- paired advantage 95% 区间：`[0.345703125, 0.404296875]`。
- Seat 0 score `0.9140625`；Seat 1 score `0.8359375`。
- 终局：民事 `285`、军事 `226`、科学 `0`、政治 `1`、平局 `0`。
- canonical result hash：`a0f9b21b7278f77a7563c33484dc4d4e4f7d795b7fef60a3db01a0d17d6bb25d`。
- 平均 inference `1.679 ms`，平均 decision `8.831 ms`，平均 game `912.271 ms`；runner peak RSS `458,628 KiB`。

Candidate 相对中性分数 `0.5` 提升 `0.375`，且优势区间下界大于 `0`，因此记录“建议执行 50M Stretch”。Stretch 应继续使用冻结源码、固定种子、相同历史池和 Validation 隔离；本报告没有启动该训练。

## 验收映射

| 主规范要求 | 证据 | 状态 |
| --- | --- | --- |
| Smoke、Baseline、Candidate 可加载和恢复 | 三层 checkpoint、原子恢复测试、Candidate manifest | 通过 |
| 连续/恢复两 update hash 相同 | `b515cdc4...d64fd` 两路一致 | 通过 |
| 无非法动作、NaN、Inf、空合法动作或规则断言 | `397` 个 update；illegal sum `0`；non-finite loss `0`；全量门禁 | 通过 |
| TorchScript/Python 等价 | 每个 milestone 固定 10,000 cases，概率/value 误差 `0` | 通过 |
| 阶段二、三门禁保持有效 | checkpoint 绑定 gate hash；最终生成物和全量测试 | 通过 |
| Candidate 使用统一双座位 Validation | 两份 512 局正式报告、固定 roots、runner hash | 通过 |
| 报告历史池、座位、phase、五种终局 | 本报告及 `metrics.jsonl` | 通过 |

## 最终门禁

| 命令 | 结果 |
| --- | --- |
| `npm run check:local` | 通过 |
| `npm run test:local` | `177/177` 通过，包含五种固定终局、单局全扩展机制和 W01–W16/跨奇迹分支 |
| `python3 tools/ai/generate.py --check` | 通过 |
| `python3 -m unittest discover -s tools/ai/tests -p 'test_*.py'` | `192/192` 通过，`1818.573s` |
| Clang 17 Release CMake configure | 通过 |
| `cmake --build /tmp/seven-wonders-duel-clang --parallel 2` | 通过 |
| `ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure` | 启用测试 `23/23` 通过，`2681.30s` |
| `git diff --check` | 通过 |

CTest 注册了 `306` 项；项目 CMake 明确将 `283` 个上游 OpenSpiel 测试标为 Disabled。本次结论只计入实际执行的 `23` 个门禁，不把 Disabled 项误报为通过。高成本门禁中，`duel_trajectory_test` 用时 `263.13s`，`duel_mccfr_subgame_test` 用时 `2351.50s`。

当前训练产物、`.venv`、缓存和构建目录均位于忽略路径，不属于提交内容。

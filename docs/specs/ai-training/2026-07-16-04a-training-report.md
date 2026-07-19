# 阶段 4A：Masked PPO 训练报告

## 结论

阶段 4A 已完成完整 Duel + Pantheon + Agora 的 Smoke、10M Candidate 和 50M Stretch。10M Candidate `update-000397` 达到 `10,005,276` 个 current-policy 决策；最终 50M checkpoint 为 `update-002017`，累计 `50,021,323` 个决策、`516,352` 局完整游戏，checkpoint ID：

```text
0f732493d23a873df3b9423bb8a32d7274c92c018eb942a351451dcb76191720
```

全程累计非法动作概率为 `0`，没有非有限 loss。50M 对 10M 的固定双座位 Validation 为 `287/1/224`，paired score `0.5615234375`，95% 区间 `[0.51953125, 0.6025390625]`；下界严格高于 `0.5`，因此 50M 成为阶段 4A 新 champion。它对 GreedyBot 和 OneStepBot 的分数分别只有 `0.123046875` 和 `0.10546875`，尚未达到实用发布强度。

本报告不声称 PPO 收敛到纳什均衡，也不包含阶段五的 Test epoch 或发布判定。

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

Candidate 相对中性分数 `0.5` 提升 `0.375`，且优势区间下界大于 `0`，因此触发了下述 50M Stretch。Stretch 继续使用冻结源码、固定种子、相同历史池和 Validation 隔离。

## 50M Stretch

### 执行与恢复

调度器从 10M checkpoint 恢复，连续完成 11M–50M 共 `40` 个里程碑。`stretch-state.json` 最终阶段为 `complete`；`1,620` 个 Stretch update 均严格使用 `205` 局 self-play 和 `51` 局历史对局，没有比例违规。每段成功后仅保留最终 checkpoint，共安全删除 `1,580` 个 `update-000398..update-002016` 中间 checkpoint。

11M parity 报告生成于 `2026-07-18 03:48:32 UTC`，50M 状态完成于 `2026-07-19 20:03:57 UTC`，该观测窗口为约 `40h15m`。用户调整 CPU 调度后，协调器及后续训练、parity、Validation 子进程均固定在 CPU `0-15`，子进程继承同一 affinity；本项目后续并行度上限为 `24`，不得使用 `32`。

可恢复入口为：

```bash
taskset -c 0-15 .venv/bin/python -m tools.ai.run_ppo_stretch \
  --training-root /tmp/seven-wonders-duel-ppo-4a-frozen-src \
  --build-dir /tmp/seven-wonders-duel-ppo-4a-frozen-build \
  --output artifacts/ppo/4a-main \
  --initial-checkpoint artifacts/ppo/4a-main/checkpoints/update-000397 \
  --initial-validation-report \
    artifacts/ppo/4a-main/milestone-10m-vs-uniform-validation.json
```

所有里程碑 parity 均为相同的 `10,000` cases，动作顺序完全一致，概率/value 最大误差与非法概率均为 `0`；case hash 恒为：

```text
58f2bc882d3451358ba37954a5c13a2fd619632c0f58500d9ec6fa58f2e854af
```

### 里程碑证据

| Milestone | Update | Decisions | Checkpoint ID | Uniform W/D/L | Validation canonical hash |
| ---: | ---: | ---: | --- | ---: | --- |
| 11M | 437 | 11,004,348 | `676facd9701c8b515a2817c98c682623be28de8d0be6c65b4a208141dd193de6` | 510/0/2 | `97af6d425f25ebd872f9b54f87406a40ed9827e2b2506535c72d27e1bfe78c72` |
| 12M | 478 | 12,022,392 | `ae95bfbf9f0aa03220404f2b3f4bc101b01fbe9cdeb9d5b171098fd35ef7ccdc` | 511/0/1 | `2c3e05c4625e5f376c696cc8f846fd7f287dc830aa9a1880bc330775563a7a25` |
| 13M | 518 | 13,019,047 | `eee45a18c3b1c4fbfbef2aac542464e3a0d6f1cb130bacf50cc5bec2f85dfdaa` | 512/0/0 | `c81559097f848941bbcc055ce466bc468b28c76bdccf645b1ae36b534d64afd9` |
| 14M | 558 | 14,005,331 | `dfd2fffbdfaa26446354ec2c138762c0447a5d2964afb02458f90bfd33b32612` | 512/0/0 | `ae47058d00077949fbd53c86659b02108abb2908fdd7b5f2ec5eb1c14ad9cdaf` |
| 15M | 599 | 15,015,887 | `530665fcb40bf90f83923c782d14a25cb958b42c3686436491b9b327014c9e4a` | 510/0/2 | `5b4015e630a342d46e9f1c03dfb94e4d13be1c137a6a284dea95d4623bb41ca4` |
| 16M | 639 | 16,005,128 | `52a38bd5a04b136eba5db17eb21841781e85bfe46974f19a71eef962bc94691c` | 512/0/0 | `7b5f2c9884f456762dbd27589a2f2b12583bc6c0e93e602629a244d2fc54d774` |
| 17M | 680 | 17,015,423 | `8df44a1f5da75c6b6d27fc01970f4d552371589a2ab29b42a289f2e8539db3c7` | 512/0/0 | `b7b3193e44feb07e641a2893baa16a76ea3f8573589abd5f4b32603573cf995c` |
| 18M | 720 | 18,007,720 | `22ee03f6e72dc2ccd7854a6de9d0d6717d20ebcaabdabc53bddef1b07bd0246a` | 512/0/0 | `70ae26d3de335eb2d8ce993fc5fb16fea5601b59f65a35369b528c1e65e80cd6` |
| 19M | 761 | 19,023,808 | `d2f2b033bda4b1ff18f5ad212227966283fd91efd9409169402491038dc4cb0b` | 512/0/0 | `a4334e88d683d8411a08d241e6106a5e8ddddd69b984ea7b1e7ad602cd2b88cf` |
| 20M | 801 | 20,012,246 | `f226313eacd7675e65ebf560696a9d51655649580eb495913ef3f1490974b5fa` | 511/0/1 | `7d5af94c8007675c88149dac8bcf15ae4941c2d07b3ca050cb3f6a36b07d20cf` |
| 21M | 842 | 21,023,320 | `9c9c6ccb39564222b31f3df1ffb2ebfb2d3a724e9f6116e413674d55c2a7a148` | 512/0/0 | `03396eeb3b4663c4a61c1ee350ad463dda4955e3ad66e8265bb5a26ce7559e5c` |
| 22M | 882 | 22,010,345 | `71d810918df2387b9c09a0a0de0d3ce0e11572a5b613d175795996ea0c0c0b2d` | 511/0/1 | `d66240d40fb2cbb369134664145ff012db9d676f0c505cc74ed4e33f9897fe52` |
| 23M | 923 | 23,024,350 | `b4a5f9bb00a0f13b83f9e0af13620922dcfc8f7866e7e3cf0c39bd71e26c5be4` | 512/0/0 | `0e9ae52c981a06784599046bbb03c85d110194ec02ae1226150347874c97f47e` |
| 24M | 963 | 24,012,634 | `3aeacaa0f108432a143a2b15c869d08d4d471d87e8a8e1ef20ba151ca229894b` | 511/0/1 | `679f318b3a4a376d1cf10f758370bf54133626f8a71968334e8f09ed19017166` |
| 25M | 1004 | 25,020,697 | `a877bb4604cb0a154dfe775a811aeaa6b29e8b2bfcc630ac440156db5e9b0743` | 512/0/0 | `5a0725cfe278bd867fb54c9cebb62539344b1dd143d941031719ebe1dc7acf7e` |
| 26M | 1044 | 26,003,804 | `2381d5f05840b53786c85e85b6d09c26b6c287c4dee0729720ca09a68e355cf7` | 512/0/0 | `4a0ed45cfb6b32d696314697b238a81cbfdf4566420fd7406abe94432eabd3c7` |
| 27M | 1085 | 27,006,438 | `3754ecf695ff9f369e0f0543ff05a920f87f09ff619e4b09b928c6c93ce6920a` | 511/0/1 | `24c8d31d370536743f0e62b109bdc8a650a8aa5b453e7a560ba1f1c0fd3b4162` |
| 28M | 1126 | 28,004,281 | `6e36ba2118ac72d52d356e781e8c22ea02c02a7a113f2ab8282dd3876cd6751c` | 510/0/2 | `d4e096c20bb7c8d81b91f1303e8b0549be1f37651808a517b9176fe87384e24d` |
| 29M | 1167 | 29,006,706 | `2d2648dd956dcad98f84f1678f24f340fceaedb0a408b40cc5fc33284e686a3a` | 512/0/0 | `66de91b86c74233eb0482328ad933e3c495018778e7c9fc6a5b4bc817ea8896f` |
| 30M | 1208 | 30,015,348 | `26c7328994c3890a0c35833824a8b0f6d6808f2ae13852f9b1335e43e1d9b7a7` | 512/0/0 | `622f16c647e3d3cd1ab36e6338dc1ef991910378e34df93436e1c05e69b069c9` |
| 31M | 1248 | 31,010,050 | `5904c8bdad859354928ecb4568d5e905a36269809c8ac76ab1fc2a375ea2515b` | 511/0/1 | `f285628961cb7e06b65b23c4122497ae2ed56bf1e18d8318673a1668e01e6d96` |
| 32M | 1289 | 32,021,554 | `93017d125a9851cfaf7a1199cffd30237e6b59ef9192549a8521a4ca024aecad` | 511/0/1 | `aa6d7b21eabb6bcef1bc8894a8c52794f2fac420383a8d62d0294aef7d5bb15f` |
| 33M | 1329 | 33,001,354 | `e26514b313a85e94787ee941ebb7ddc9c1fb7c934c63ad7c44fb9e7424fbb54a` | 510/0/2 | `b0b68cbdb48264d1d0b7a0cfb0bf647a08d99548a4ce7fa62187363c61a3f403` |
| 34M | 1370 | 34,009,199 | `c577f9cebbce0497da9005029d54b59e64232661d1397a860434d8c61ff0554c` | 511/0/1 | `80bc6dff2522e69c2f50c5590155e96c5004372330a1f37d9a573266e634cdfc` |
| 35M | 1411 | 35,020,869 | `16ab2ed3b66e75da4232969e736f09c02028c29961ec63236eab89abc0f49bf0` | 511/0/1 | `def9ac4c1748b45ecddb873fdb48847035c4fa1c21e517a8f6694e7bb7a35fe8` |
| 36M | 1451 | 36,003,794 | `bc165b19986e09a442a6eb2fd25c100d9ec68894d5a7bafa1e9c6be46818eb55` | 512/0/0 | `3887612bb65e48f1901d05075efcd4e2657f0e266e2e4d1083580c56eca47d05` |
| 37M | 1492 | 37,013,847 | `4acac92b74f24716f9d8581347e6a131e6b65914fec93c61e6205758516ea865` | 511/0/1 | `9776864e735294f4f997febc6bd52c3d676c77af20028d1a0abadf3c38c9dbf9` |
| 38M | 1532 | 38,007,732 | `6d2c3af87dad1bfed687248b20b483d17620c1ecc7ec7d1ef525ed5937f978a1` | 509/0/3 | `3e9e02ef089c13dece33000354a9d79e7b351a3bfa5676492eff09ff7a98d424` |
| 39M | 1573 | 39,022,795 | `1514d4bd2f55a8eab3faed7dbdb168a443602a5e2e1ea18256c81b63dc01ac07` | 511/0/1 | `320df420c70faa7820afc5c025fadfc95152e3624b2628a6b11c97509c53e7d0` |
| 40M | 1613 | 40,016,627 | `ec18a35b3b62b3a2a4884cd37b660c9d1d672c0af1fe87e437f5e5d5913742a8` | 511/0/1 | `4bdb17a0c1fb8b406f039689c25c473a2fcc0915a8d239af06465308c053dbc8` |
| 41M | 1653 | 41,009,944 | `8052d188f496ac0c435acae6c6fe140771610bb3bef593fbe9d9dde23cb26d1e` | 512/0/0 | `bfc3bd9a0086aea82f0d806cb16df51f438e0c80d4dc2958d57951df2844df84` |
| 42M | 1693 | 42,012,907 | `18ecb140f25b69b3012d18eb6495506d1cd8f71ef9d34290137a64eb3709b0f3` | 512/0/0 | `bb3f2f5deca6dae44511a76b03b718866bdce2509387529d505486de7cfa1b97` |
| 43M | 1733 | 43,010,662 | `315a2b4f1129bd3777ad1a139772c11b65c5c481fb348a591ab8f2b033e2690b` | 511/0/1 | `d503b276c57cdb170e0d02141690f2f0c8614504abf6de9c40aba84cc9a7f21e` |
| 44M | 1774 | 44,021,668 | `70f83fcb3131c9ce15a4b88f06f45f99b1a75997f1a899b8fb23b866cb2ade6e` | 511/0/1 | `7657f683d9ac851e97dd8adf54b0e14ec9035943a594d3c22784d51f47d71707` |
| 45M | 1814 | 45,006,923 | `0180efd67b90d6f48e0261879afb761a818045b1f898125d4d5a606dc4248cc1` | 511/0/1 | `0cf1bcb3bcde399efc6a5c85c5bd58e74aaca12e11707868a1c6aa9ec44330e0` |
| 46M | 1855 | 46,015,925 | `d03d5da2d6d12bb44bf2c725f5dbdf2fd4546554bdccb3e77b01e6a6b37236e4` | 512/0/0 | `7d22f27994d063e51f1381c50b02eba588bec0a3d280a71918a174fbf830ebe5` |
| 47M | 1895 | 47,000,022 | `f0ea29e3f79161e107ca6b8c5bd5c9038e79d57fcb780c6828cc93b654fd605c` | 510/0/2 | `d98000eb0d324b3aba3002236fff97fddd8b93265d6d485207d81626fae84a4a` |
| 48M | 1936 | 48,014,113 | `1d30a8dfb06c0f7a96f6b3f05d7927a01dd38b7c1e5547b81f11817526164b7d` | 512/0/0 | `f2145c60356c695a3c14418efec1835b7c535a4999158060b660528c387768fb` |
| 49M | 1976 | 49,007,699 | `4a542f57bacaa2a2d34a9f5f6367a37c38688d3ddfe2118fd30f4863267df64a` | 512/0/0 | `e68bc9fa0d9b37b29f8a1cad460ec8512f1b33f65bb9bcff29a2604c87060120` |
| 50M | 2017 | 50,021,323 | `0f732493d23a873df3b9423bb8a32d7274c92c018eb942a351451dcb76191720` | 511/0/1 | `5ccecf8369ce27b953699704e519c42b6873acba9984d54758e778535e90da23` |

### 累计覆盖与最终历史池

`2,017` 个 update 累计 `415,321` 局 self-play、`101,031` 局历史对局。自然终局为民事 `384,841`、军事 `127,707`、科学 `49`、政治 `3,550`、平局 `205`；四种胜利方式和 draw 均出现。current-policy 座位决策为 seat 0 `25,159,345`、seat 1 `24,861,978`。phase 48 自然出现 `301` 次；phase 13 仍由定向阴谋/state fixtures 而非随机训练覆盖。

最终历史池固定为已评测的 43M–49M 七个 milestone，决策数分别为 `43,010,662`、`44,021,668`、`45,006,923`、`46,015,925`、`47,000,022`、`48,014,113`、`49,007,699`；训练期间 `previous_champion` 为空。最终 checkpoint 的 policy SHA256 为：

```text
8b0103133257cd30774f1bd6cd6202018067aa2c892d83d56624a7a3d058f809
```

### 最终固定 Validation 矩阵

最终矩阵使用当前 Clang 17 runner `a48e963e17cda9e97305c4d211bf07e1afe4298484b30d611ca457ead1b09b64`、Validation roots `[30000, 30255]`、每组 `256` 对/`512` 局及双座位。终局列顺序为民事/军事/科学/政治/平局。

| 50M vs Opponent | W/D/L | Score 与 95% CI | Seat 0 / Seat 1 | 终局 | Canonical SHA256 |
| --- | ---: | --- | ---: | ---: | --- |
| 10M | 287/1/224 | 0.5615234375 `[0.51953125, 0.6025390625]` | 0.625 / 0.498046875 | 399/112/0/0/1 | `762dc63f39d986559866fbb9dc87f9650a31ad3b89cc7e35a1a26319d5ab5654` |
| GreedyBot | 63/0/449 | 0.123046875 `[0.095703125, 0.150390625]` | 0.1484375 / 0.09765625 | 46/23/50/393/0 | `399cbd36f4b9780f5e166510eb80540fa8d9a06ccc5fd0eacbeee29570ab4c14` |
| OneStepBot | 54/0/458 | 0.10546875 `[0.080078125, 0.1328125]` | 0.14453125 / 0.06640625 | 43/14/60/395/0 | `756ad7fdc0542b783eb953d2e2d70853f59645e004d2c3d545b0f132fe84d92e` |

三组矩阵各自精确复跑一次，第二次的 canonical hash、W/D/L、座位和终局统计均与首跑一致。首跑平均单局时间分别为 `977.775 ms`、`592.058 ms`、`1172.305 ms`。复现命令模板为：

```bash
taskset -c 0-15 env \
  PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  .venv/bin/python -m tools.ai.evaluate_agent \
  --runner /tmp/seven-wonders-duel-clang/duel_evaluation_runner \
  --candidate artifacts/ppo/4a-main/checkpoints/update-002017/policy.ts \
  --candidate-id 0x0f732493d23a873d \
  --opponent OPPONENT \
  --root-start 30000 --root-count 256 --root-batch-size 16 \
  --output REPORT
```

50M 对 10M 的 paired advantage 95% 区间为 `[0.01953125, 0.1025390625]`，paired score 区间下界严格高于 `0.5`，所以 50M 晋级为新 champion。对两个完整规则启发式 Bot 的明显劣势同时说明：该结论只证明 50M 比 10M 强，不构成发布判定。

## 验收映射

| 主规范要求 | 证据 | 状态 |
| --- | --- | --- |
| Smoke、Baseline、10M Candidate、50M champion 可加载和恢复 | checkpoint、原子恢复测试、manifest | 通过 |
| 连续/恢复两 update hash 相同 | `b515cdc4...d64fd` 两路一致 | 通过 |
| 无非法动作、NaN、Inf、空合法动作或规则断言 | `2,017` 个 update；illegal sum `0`；non-finite loss `0`；全量门禁 | 通过 |
| TorchScript/Python 等价 | 1M–50M milestone 均为固定 10,000 cases，概率/value 误差 `0` | 通过 |
| 阶段二、三门禁保持有效 | checkpoint 绑定 gate hash；最终生成物和全量测试 | 通过 |
| 11M–50M 可恢复、逐百万评测并安全清理 | `complete` 状态、40 个里程碑、1,580 个清理记录 | 通过 |
| 完成状态重启仍交叉验证最终证据 | 回归测试及真实 50M parity/Validation 重载 | 通过 |
| Candidate 使用统一双座位 Validation | 固定 roots、512 局矩阵及逐组精确复跑 | 通过 |
| 50M champion 判定不混用 Test | 对 10M paired CI 下界 `0.51953125`；未读取 Test | 通过 |
| 报告历史池、座位、phase、五种终局 | 本报告及 `metrics.jsonl` | 通过 |

## 最终门禁

| 命令 | 结果 |
| --- | --- |
| `npm run check:local` | 通过 |
| `npm run test:local` | `177/177` 通过，`101.256s`；包含五种固定终局、单局全扩展机制和 W01–W16/跨奇迹分支 |
| `python3 tools/ai/generate.py --check` | 通过 |
| PPO environment preflight | 通过；`lock_matches_environment: true`，Clang 17 Release、pyspiel、schema 与阶段二/三 hash 一致 |
| `.venv/bin/python -m unittest discover -s tools/ai/tests -p 'test_*.py'` | `211/211` 通过，`1814.705s` |
| `cmake --build /tmp/seven-wonders-duel-clang --parallel 16` | 通过 |
| `ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure` | 启用测试 `25/25` 通过 |
| 50M complete-state 真实重载 | 最终 parity 与 Validation 重新校验后仍为 `complete` |
| `git diff --check` | 通过 |

CTest 注册了 `308` 项；项目 CMake 明确将 `283` 个上游 OpenSpiel 测试标为 Disabled。本次结论只计入实际执行的 `25` 个门禁，不把 Disabled 项误报为通过。高成本门禁中，`duel_trajectory_test` 用时 `228.64s`，`duel_mccfr_subgame_test` 用时 `2161.91s`。

当前训练产物、`.venv`、缓存和构建目录均位于忽略路径，不属于提交内容。

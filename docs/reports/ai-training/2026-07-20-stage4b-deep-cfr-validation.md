# Stage 4B Deep CFR 验收报告

日期：2026-07-20
规格：[阶段 4B：封闭子博弈 Deep CFR 诊断](../../specs/ai-training/2026-07-14-04-deep-cfr-single-machine-training.md)

## 最终裁决

- `execution_status: complete`：Smoke、校准、冻结配置、`4 × 5`
  矩阵和前后门禁均完成。
- `diagnostic_status: failed`：只有 `agora_senate_endgame` 同时达到
  median exploitability `<= 0.05` 和相对 uniform 下降至少 `80%`；
  其余三个 fixture 未全部达到预注册门槛。
- 矩阵结果按冻结预算保留；没有事后调参、追加 traversal 或选择性重跑
  seed。
- 这是条件子博弈诊断，不是完整游戏策略，不能据此声称 AI 对
  RandomBot、GreedyBot、OneStepBot 或 PPO 的完整游戏强度提升。

| Fixture | Uniform | Tabular MCCFR median | Deep CFR median | 相对下降 | 裁决 |
| --- | ---: | ---: | ---: | ---: | --- |
| `age_three_hidden_building` | 0.575000000000 | 0.000017679245 | 0.065553831964 | 88.5993% | 未通过：绝对门槛 |
| `private_conspiracy` | 0.254184704185 | 0.000000000003 | 0.100693852555 | 60.3856% | 未通过：绝对与相对门槛 |
| `pantheon_private_selection` | 0.592208194906 | 0.000000000091 | 0.402338454373 | 32.0613% | 未通过：绝对与相对门槛 |
| `agora_senate_endgame` | 0.555555555556 | 0.000001952322 | 0.021345576578 | 96.1578% | 通过 |

Deep CFR 在四个条件根上相对 uniform 均有下降，但只在 Agora
fixture 达到完整门槛，且四项仍明显弱于同作用域 tabular MCCFR。
因此阶段 4B 的有效结论是“管线可执行、一个 fixture 通过、整体诊断
失败”，不是“得到可发布 AI”。

## 证明边界

四个 fixture 使用完整基础规则、Pantheon 与 Agora 的同一 C++ 引擎，
但只枚举各自声明的条件根：

| Fixture | 根世界 | 节点 | 信息集 |
| --- | ---: | ---: | ---: |
| `age_three_hidden_building` | 4 | 2,509 | 841 |
| `private_conspiracy` | 11 | 14,719 | 1,291 |
| `pantheon_private_selection` | 2 | 2,675 | 274 |
| `agora_senate_endgame` | 11 | 683 | 7 |

这些子博弈不会在训练中触发全部奇迹。前后 `16/16` wonder contracts
和 `10/10` cross-wonder contracts 只证明底层规则仍正确，不能表述为
Deep CFR 训练覆盖。实验没有读取阶段五 Validation/Test roots，没有
导出完整游戏 policy，也没有执行 PPO 或 Bot cross-play。

## Smoke 与配置冻结

Kuhn Poker 五个固定 seed 的 exploitability 分别为：

| Seed | Exploitability | NashConv |
| ---: | ---: | ---: |
| 11 | 0.017112313888 | 0.034224627776 |
| 23 | 0.027320410742 | 0.054640821484 |
| 37 | 0.012164686267 | 0.024329372535 |
| 53 | 0.022226487506 | 0.044452975012 |
| 71 | 0.019607932541 | 0.039215865081 |

Median 为 `0.019607932541`，通过 `<= 0.02` 门槛。最小 Duel smoke
完成 4 次 traversal，exploitability 为 `0.307653459305`，非法动作
概率为零，并原子生成完整策略。

最大 fixture `private_conspiracy/seed-11` 的校准结果：

| Probe | Exploitability | Active 秒 | Peak RSS KiB |
| --- | ---: | ---: | ---: |
| minimal | 0.307653459305 | 10.834 | 1,323,592 |
| 10 iterations × 16 traversals | 0.057936469525 | 142.204 | 7,987,656 |
| 15 iterations × 20 traversals | 0.061494824413 | 276.794 | 8,024,876 |
| 10 × 16，strategy steps 1000 | 0.087168582247 | 154.810 | 7,991,516 |
| 10 × 16，strategy batch 1024 | 0.116979473269 | 143.685 | 8,470,880 |

按“已完成 probe 中 native exploitability 最低”选择并冻结 10 × 16
配置：

| 参数 | 冻结值 |
| --- | --- |
| Iterations / traversals per player | `10 / 16` |
| Advantage / strategy hidden layers | `[128, 128] / [256, 256]` |
| Learning rate / optimizer | `1e-4 / Adam` |
| Advantage train steps / batch | `20 / full retained set` |
| Strategy train steps / batch | `500 / 256` |
| Advantage / strategy capacity | `20,000 / 50,000` |
| Preprocessing | `signed_log1p_v1` |
| Device / Torch threads | `CPU / 24` |

固定 seed 为 `11, 23, 37, 53, 71`，随机流使用 `splitmix64_v1`
隔离 network、chance、opponent、reservoir 和 batch。冻结配置 SHA256
为：

`e66dad262433f6bb46c18c3ef2cee9c951885083148250820b6162d069243521`

## 运行中发现并修复的边界

第一次正式矩阵在完成 6 个 cell 后，于
`private_conspiracy/seed-23` 发现稀疏行动玩家的 advantage reservoir
在前两轮没有样本。旧实现把合法的零样本轮次当成损坏 reservoir
并终止。

新增固定 seed 回归测试后，solver 在累计 reservoir 仍为空时保留上一
advantage network、记录 `null` loss，并继续后续固定轮次；它不伪造
loss，也不增加 traversal。完整 seed-23 回归和 230 项 Python 门禁
通过后，矩阵使用新的训练源码 hash 从 0/20 重跑。失败矩阵保留在
ignored artifacts 中，没有混入正式结果。

正式矩阵共记录 105 次显式 no-op update：Age III 为 0 次，
Private Conspiracy 为 5 次，Pantheon 为 50 次，Agora 为 50 次。
这些值反映固定采样下目标玩家没有可训练信息集，不是 NaN、Inf 或
非法动作。代表 cell `private_conspiracy/seed-11` 未触发 no-op，其
正式矩阵 hash 与校准完全一致：

- policy:
  `e0c5e914b402d78face2093cd638dd54d616f862d966e36332ec480bf606b847`
- algorithm metrics:
  `14d4d6aecae5d8117b52e7fff3639284081a819633db1fab8e8fc78ecbe60281`

## 正式矩阵

20/20 cell 全部原子提交。总计完成 6,400 次 traversal、访问
1,980,327 个节点；active wall time 为 `1385.130s`，shell elapsed
为 `1388.77s`，paused time 为 `0s`。峰值 RSS 为 `8,173,464 KiB`
（约 `7.79 GiB`），低于 `40 GiB` 上限。所有 cell 的 affinity 都是
CPU `0-23`，Torch threads 为 24。

完整策略映射覆盖每个 fixture 的全部信息集，最大合法概率和误差为
`1.6391277313232422e-07`，非法动作概率质量为 `0`；所有 cell 均满足
`NashConv = 2 × exploitability`，没有 NaN 或 Inf。

| Fixture | Seed | Exploitability | NashConv | No-op | Policy SHA256 | Algorithm metrics SHA256 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `age_three_hidden_building` | 11 | 0.073780578468 | 0.147561156936 | 0 | `3453a8ddcec85d3a5e171c5b7b44809faf85ae6173864d1206bd7c2935e30b04` | `5ffb4326dd9a2641c016c2ac44faf045a2a5f00d001327db745d098cdd9cce63` |
| `age_three_hidden_building` | 23 | 0.080487199892 | 0.160974399784 | 0 | `5573d89a2ad5f10d15750910e2049761797876041f5c83dc6242f8620fd7b01f` | `7a9ce04ee8df407e5be0aed26d94b7c8dd7cb68a26dcccb4b247e2b0fa33a99e` |
| `age_three_hidden_building` | 37 | 0.022575277451 | 0.045150554903 | 0 | `1d1ed36cf2ed477bfe4f926323a67cc808de0475ce3ff9dd58880dc24ec1bf44` | `58aae3147288b2d50451eb8a48be6183843ad6187d0029efecd7aae3c5d7a3c8` |
| `age_three_hidden_building` | 53 | 0.042631718801 | 0.085263437602 | 0 | `4223648c3dcef841115c015b3bad0ba74c4649413763b3cb1ad3a960791b93d6` | `c5a719b5f5f6e0dd810ef0f43274d6a07e5061fd9841128ce2a2a190b3867fd1` |
| `age_three_hidden_building` | 71 | 0.065553831964 | 0.131107663928 | 0 | `9e078a788c0862b4abdf414d53ee2fd5cef4d6ef2b393c02018a1623d8ef6396` | `91be08283ebf40ad5071b64bcff14967203a3d497dd0ea95bfe32fd658bcb7b6` |
| `private_conspiracy` | 11 | 0.057936469525 | 0.115872939049 | 0 | `e0c5e914b402d78face2093cd638dd54d616f862d966e36332ec480bf606b847` | `14d4d6aecae5d8117b52e7fff3639284081a819633db1fab8e8fc78ecbe60281` |
| `private_conspiracy` | 23 | 0.101132958290 | 0.202265916579 | 2 | `cfb1612ef80b7ea98269f0d2e9dc152149abf0db268c3abd6e4713f7edc388f3` | `ad5ea4b6e9d545e399310e9f8ca416cb00434e217660cc8be411bdb42634eea5` |
| `private_conspiracy` | 37 | 0.102097713511 | 0.204195427023 | 0 | `d9f38fdd3d125e434143c0de96369282f1c545f6a15a0c176b7ba5f3b30ad8c8` | `b74958d6a837c1609e7effe0b2fced85789dd7159e41b559264dfc6320094151` |
| `private_conspiracy` | 53 | 0.100693852555 | 0.201387705109 | 1 | `4bb8e9f7aa93c207e6f216141a86debaabac420fd6546075588bda83bf640062` | `c4403e12a992d2e74301c78058bd77373aa8a203cbc1cefc631106e948698d18` |
| `private_conspiracy` | 71 | 0.050483087543 | 0.100966175085 | 2 | `17f2f83446e1a51872980adeca7cd21c4de0a045153c677c07ee472c0531ef59` | `92ab028439dea30b83e7511004381f115dcc27fff08e10601ee01636eedeb13e` |
| `pantheon_private_selection` | 11 | 0.495033517424 | 0.990067034847 | 10 | `100662f2fada979681a7528e93fb2d6de3ea990fea3c2c2a02c6862006b6273a` | `378fa5d6ce506fd835ad5cefb072c87344b5dee3ad0cae3ed7ad0c8e4ee934da` |
| `pantheon_private_selection` | 23 | 0.599894088931 | 1.199788177861 | 10 | `f2991981692bc5e0b76d2c13bce88d60f66ab907abe73ab0158a7afc841307b1` | `88e8237cdc029d0e4838386c063a176a714c883c03477a1a570bbfafadeaed79` |
| `pantheon_private_selection` | 37 | 0.376894002580 | 0.753788005160 | 10 | `fd8e68b4874c91c7d184ee0cb69ad4df4d4bd52ad4bbb6667a0097ad2603f1b1` | `45238ce1db131add947481c270438f1065360687a3fb7435d72f838606838b9e` |
| `pantheon_private_selection` | 53 | 0.402338454373 | 0.804676908746 | 10 | `c109e5b25ec4bf3ab6e964a5ac1afbaa45eb2ea9ee477ad2254e3bc11876a47a` | `04af6b0df371e0d5db182e0cb4f1c19e21f78e09c97fc0f41b0d85703f544aa6` |
| `pantheon_private_selection` | 71 | 0.280966931251 | 0.561933862502 | 10 | `01cbe63dd8b071e152ed19878e3ca0060ae45822b7464a146e9e377e97e2c138` | `44cca818399efc6680d2833cba8bc7d4c85a83f4416d7ca4502be14795a4da97` |
| `agora_senate_endgame` | 11 | 0.021877356138 | 0.043754712276 | 10 | `07a3330224261982c861b5fc0bd6eeb24a7a6c1f4c53276b31d1f85f0048088b` | `9db08a2857602a0171c95d0f9522caac81e89c48fe57cdd16c84f12740e12919` |
| `agora_senate_endgame` | 23 | 0.020868585728 | 0.041737171456 | 10 | `1e0c0c0824c740fa0a022a041d81c5784a39d78724328efe5febff021dd6b1f9` | `1bdaac4518d6816a5e7ed6927c4af84b6c70ec2545eeb011a0f9a3c6d4364bb8` |
| `agora_senate_endgame` | 37 | 0.022730439593 | 0.045460879187 | 10 | `ba96d58a191d20e58180ac6c5491d76d8a9c8b42a7d7185aa9be062f417da235` | `5d34cf44eb9c62d57137a8b3b8c068437d02028a08c029fdd8e5796410c2fc07` |
| `agora_senate_endgame` | 53 | 0.021345576578 | 0.042691153157 | 10 | `1c931afa3e760f8d2adeeb0709e82c163eaa442e5faea54db712b941ebc92c63` | `a82a31791cb44ccbdca1b1c86413a0d430834c47e73edfec88b67c4f0b33f349` |
| `agora_senate_endgame` | 71 | 0.015380685041 | 0.030761370082 | 10 | `0490d11220c9728c7a6e11d81acf18c23486e03570d9fbcad666c208a293a888` | `3f027c66ff944408fee5f604770940e00c68cdf9e26bb5564126f7bed7b0b8d7` |

## 运行合同与 Hash

| 合同 | 值 |
| --- | --- |
| Matrix plan ID | `aabae79dd9bc437161b4e58cf0f22c75492e43fab8e71782f233c262b9466d09` |
| Training source | `8eb55a2081bdbbc15a7ea88ec97b31367fc1881cd44ee021001d567fede9b350` |
| Engine source | `1316dfab5484cc7865515f81ca81e8403785f7713ef95124ec27822fbe53cd85` |
| Engine base commit | `d5248d8730ce0c96af290f861f38c12df6550621` |
| OpenSpiel commit | `6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` |
| Dependency lock | `86c3fbc2e52370b7a7825dc22270f2e2b02bf9408b8b91008e069441ad0b703b` |
| Action schema | `2694baad8e30578ec9bdeb834893d0ea9782eeb771f4f32a2e4ca25bc6e75398` |
| Material registry | `dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d` |
| Wonder contracts | `ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52` |
| Stage 2 gate | `0193e6faab15847e1fe2673a52c9b97f97aac7c38291ef349dfa3b8269d35222` |
| Stage 3 gate | `ec6f2cd35c5f8db27ce8bdb555baf71cada0101c825d05744c181ae7d91b5eb7` |

环境为 Python `3.11.2`、PyTorch `2.9.0+cpu`、Clang/Clang++
17 Release；dependency preflight 记录
`lock_matches_environment: true`。

本地 ignored 证据文件 SHA256：

| 证据 | SHA256 |
| --- | --- |
| Gates before | `21592f65029d0f49a3820d8f5d666976b2cc224e6e059d4a4bc509fecebb0939` |
| Gates after | `eb8a8153c80fcbb9b240634307d666caff956c1fe9e6ddcce81ae07e16b78ca9` |
| Smoke | `81ad700c4d24fbcc0a3847a527acc38c90692378f8197e87ce294dc3b149f997` |
| Calibration | `a2023f5b8ff9f21c63d47685c4facbbc8618def247d55c874ee30e32e7116acd` |
| Matrix plan | `7ed0ca2fff51df27ba609004381a9dae702dbf7ca3c98a45170eef21add03dee` |
| Matrix progress | `55c52df311a5c81d2b272babc2e5038a7fa787ca146598c6ab2362f574d8dfec` |

## 前后门禁

| 门禁 | 矩阵前 | 矩阵后 |
| --- | --- | --- |
| Clang 17 Release configure/build | 通过 | 通过 |
| CTest | 26/26，2825.36s | 26/26，2792.90s |
| Python AI tests | 230/230，2139.45s | 230/230，2159.50s |
| PHP/C++ fixed-seed diff | 512/512，945.24s | 512/512，948.02s |
| Node local tests | 177/177，101.48s | 177/177，103.18s |
| Generated materials | 通过，0.13s | 通过，0.18s |
| Server smoke | 95 步，10/10 扩展机制 | 95 步，10/10 扩展机制 |
| Browser smoke | 通过，46.76s | 通过，46.99s |
| Benchmark smoke | 通过 | 通过 |
| Benchmark 五轮 median | 251,591.69 ops/s | 252,760.96 ops/s |

CTest 共登记 309 项；本报告只把实际执行的 26 项计为通过，283 项
upstream OpenSpiel 测试按项目设计 Disabled，不误报为通过。高成本
门禁中，矩阵后 `duel_trajectory_test` 为 `230.64s`，
`duel_mccfr_subgame_test` 为 `2400.63s`。矩阵后 benchmark 的
median p95 为 `5.481μs`，aggregate 为 `5,610,144.77 ops/s`。

关键命令：

```bash
taskset -c 0-23 env CC=clang-17 CXX=clang++-17 \
  cmake -S . -B /tmp/seven-wonders-duel-clang \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER=ON \
  -DPython3_EXECUTABLE=$PWD/.venv/bin/python
taskset -c 0-23 cmake --build /tmp/seven-wonders-duel-clang --parallel 4
taskset -c 0-23 ctest --test-dir /tmp/seven-wonders-duel-clang \
  --output-on-failure
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  taskset -c 0-23 .venv/bin/python -m unittest discover \
  -s tools/ai/tests -p 'test_*.py'
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  taskset -c 0-23 .venv/bin/python tools/ai/run_rule_diff.py \
  --seed-start 10000 --seed-end 10255 --seat both --jobs 16
npm run check:local
npm run test:local
npm run smoke:local
npm run smoke:browser
taskset -c 0-23 /tmp/seven-wonders-duel-clang/duel_benchmark --smoke
taskset -c 0-23 /tmp/seven-wonders-duel-clang/duel_benchmark
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  taskset -c 0-23 .venv/bin/python -m tools.ai.run_deep_cfr matrix \
  --run-root artifacts/deep-cfr/4b-matrix \
  --build-dir /tmp/seven-wonders-duel-clang
```

控制 CLI 的 `pause/resume/status/stop-after-cell`、stale PID/PGID 拒绝、
暂停窗口 CPU ticks 不增长，以及暂停前后 policy/algorithm hash
一致性均由 Python 全量测试覆盖。正式矩阵没有收到暂停请求，因此其
`pause_count=0`；这不会把测试验证误报为正式矩阵实际暂停。

## 发布边界

阶段 4B 已执行完成，但整体诊断失败。结果不进入阶段五，不替代
OneStepBot 完整游戏基线，也不改变 50M PPO 尚未达到实用基线的既有
结论。若后续要增加预算、改变网络或处理 Pantheon 的拟合问题，必须
新建并预注册独立规格，不能修改本次冻结结果。

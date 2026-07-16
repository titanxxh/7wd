# 阶段 1：C++ OpenSpiel 规则环境验收

## 结论

截至 2026-07-16，Spec 1 的 C++ 正确性、固定种子完整轨迹和性能门禁均已通过。Pantheon 与 Agora 始终启用。

阶段 2 的 PHP/C++ 规则差分和阶段 3 的 information-set/MCCFR 门禁均已通过，见[阶段 2 报告](2026-07-15-stage2-validation.md)与[阶段 3 报告](2026-07-15-stage3-validation.md)。

## 环境

| 项目 | 值 |
| --- | --- |
| CPU | 32 vCPU，Intel Xeon Platinum 8336C，单核单线程 |
| 内存 | 62 GiB |
| 编译器 | Clang 17.0.6 |
| 构建 | Release，`-O3 -DNDEBUG` |
| OpenSpiel | `6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` |

## 正确性门禁

`duel_trajectory_test` 使用根种子 `100000..199999`，Chance 种子等于根种子，玩家动作种子为根种子加 `1000000`。全部 100,000 局均到达终局，并满足 `MaxGameLength`、`MaxHistoryLength`、动作范围、Chance 概率和零和收益约束；种子 `100000` 的重放序列化结果完全一致。

| 终局 | 局数 |
| --- | ---: |
| 军事 | 5,288 |
| 科学 | 444 |
| 政治 | 15 |
| 平民 | 94,162 |
| 平局 | 91 |

最大玩家决策数为 143，最大 history 长度为 447。`duel_base_game_test` 另以定向 fixture 独立覆盖军事、科学、政治、平民和平局五类终局。

种子 `100000` 的单局覆盖掩码为 `16383`（14/14），实际经过：获得、准备并触发同一 Conspiracy；获得 Mythology；放置并激活 Divinity；获得并消耗 Offering；建造 Pantheon Wonder 与 Agora Wonder；建造 Senator；放置 Influence；改变 Senate 控制；控制 Decree。

[材料效果覆盖账本](../../specs/ai-training/2026-07-15-06-material-effect-coverage.md)中的 Wonder 16/16、Building 91/91、Progress Token 15/15 及其他扩展材料定向测试随本次原生套件全部通过。

验证结果：

- 本仓库 CTest：21/21，通过，用时 682.24 秒；
- 项目 PySpiel 注册测试：2/2；
- AI Python 套件：67/67，通过，用时 644.870 秒；生成物检查无差异；
- 本地 Node 测试：104/104，通过，用时 103.711 秒；包含扩展全覆盖单局和五种固定种子终局。

## 性能门禁

`duel_benchmark` 对固定种子 `100000` 产生的 119 个玩家决策状态执行 `Clone()+ApplyAction()`。每轮单线程和 32 worker 各运行 30 秒；计时热路径不调用 I/O、JSON、PHP 或 Python。

| 轮次 | 单线程 ops/s | p95 µs | 32 worker ops/s |
| ---: | ---: | ---: | ---: |
| 1 | 200,181.54 | 7.214 | 5,186,317.00 |
| 2 | 200,839.28 | 7.144 | 5,199,283.50 |
| 3 | 202,319.79 | 7.040 | 5,206,417.80 |
| 4 | 202,933.32 | 7.060 | 5,216,649.63 |
| 5 | 202,648.62 | 7.083 | 5,198,735.67 |
| 中位数 | **202,319.79** | **7.083** | **5,199,283.50** |
| 门禁 | 100,000 | 10.000 | 1,000,000 |

优化前采样的前三个热点为 `DecodeDraftPosition` 34.6%、`ToMaterialIndex` 15.1%、`IsDraftBlocker` 8.23%。当前实现缓存合法动作、一次扫描计算可选牌，并仅在测试/Debug 构建中执行每步全状态不变量检查；构造、反序列化和 fixture 仍始终校验。

## 复现命令

```bash
CC=clang-17 CXX=clang++-17 cmake -S . -B /tmp/seven-wonders-duel-clang -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/seven-wonders-duel-clang --parallel 4
ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure
/tmp/seven-wonders-duel-clang/duel_benchmark
```

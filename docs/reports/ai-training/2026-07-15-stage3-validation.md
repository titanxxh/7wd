# 阶段 3：MCCFR 与信息集验收

## 结论

截至 2026-07-16，阶段 3 及其 P0/P1/P2 加固门禁全部通过，满足启动阶段 4A Masked PPO 完整游戏训练和阶段 4B Deep CFR 子博弈诊断的前置条件。基础规则、Pantheon 与 Agora 在全部验证中始终同时启用；随机过程均使用固定 seed；C++ 只使用 Clang 17 Release 构建。

本阶段证明规则表示、条件信息集和小型真实子博弈求解正确，不把 tabular 子树策略当作完整游戏 AI，也不声称已穷举完整游戏的全部公共历史。

分支级 Wonder contract 已达到 `16/16` 奇迹、`10/10` 跨奇迹合同，canonical hash 为 `ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52`。

## 证明边界

P0 枚举的是四个夹具各自条件根下的全部兼容世界，只证明这些条件根内的信息集封闭。它不证明完整游戏任意公共状态下的全部兼容隐藏历史已被全局枚举。

100,000 条完整轨迹是压力和泄漏审计。独立轨迹中同一 information-set key 的非单例组数为零，因此该结果不能替代成对反事实或条件子树穷举。报告保留机器可读字段 `proof_scope=stress_only` 和 `replaces_pairwise_or_exhaustive_proof=false`。

## 环境与固定参数

| 项目 | 值 |
| --- | --- |
| 编译器 | Clang 17.0.6 |
| 构建 | Release |
| OpenSpiel | `6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` |
| Kuhn | seeds `11,23,37,53,71`，每组 200,000 iterations |
| Duel CFR | 每个子树 200,000 iterations |
| Duel MCCFR | seeds `11,23,37,53,71`，每组 500,000 iterations |
| 策略重放 | 仅 seed `11`；不声明其余 solver seed 已重放 |
| 完整轨迹 | 根 seeds `100000..199999`；动作 seed 为根 seed 加 `1000000` |
| PHP/C++ 差分 | seeds `10000..10255`；双方策略座位，共 512 局 |

## P0：来源、反事实与条件子树穷举

四个 `DuelSubgameFixture` 均保存版本化来源、公共 action 前缀、结构化 chance tape、public-state hash、条件变量和未归一化 reach weight。每个世界都从合法初始状态或已验证的 W06/W13/W16 contract 前缀重放，`Serialize()` 逐字节一致；条件根概率按原始 chance probability 归一化，概率和误差不超过 `1e-12`。W06、W13、W16 前缀历史长度分别为 301、279、371。

五类成对反事实均由固定 chance tape 产生不同裁判状态。隐藏时双方对应 observation、information state、legal-action ID/顺序、canonical 含义和 state-based policy 概率一致；沿共同合法前缀到公开点后 information state 分叉。覆盖未公开 Building、未公开 Decree、对手私有 Conspiracy、Pantheon 私有候选和未来 Divinity 牌序。

| 条件子树 | 世界 | 节点 | 决策节点 | 信息集 | 非单例组 | 最大组 | 首个公开分叉 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Age III 暗牌 | 4 | 2,509 | 844 | 841 | 1 | 4 | 构建 building 89 |
| 私有阴谋 | 11 | 14,719 | 5,797 | 1,291 | 444 | 22 | chamber 4 放置影响力 |
| Pantheon 私有选择 | 2 | 2,675 | 546 | 274 | 272 | 2 | 选择 Divinity deck 2 |
| Agora 议会终局 | 11 | 683 | 77 | 7 | 7 | 11 | chamber 2 放置影响力 |

每个非单例组都逐项比较 legal-action ID、顺序、`CanonicalActionMeaning()`、information-state tensor 和 state-based policy 概率，冲突数为零。公开分叉见证和摘要在重复运行中稳定。

## 完整轨迹确定性审计

固定 seeds 的 100,000 局全部到达终局，两次运行的机器可读摘要逐字一致：

| 指标 | 结果 |
| --- | ---: |
| information-state 记录 | 11,502,182 |
| information-set 数 | 11,502,182 |
| 非单例组 | 0 |
| 最大组 | 1 |
| string 样本 | 179,583 |
| tensor 样本 | 179,583 |
| 抽样规则 | `(key_first&63)==0` |
| 最大玩家决策数 | 143 |
| 最大完整历史长度 | 447 |

终局分布为军事 5,289、科学 444、政治 15、平民 94,161、平局 91。seed `100000` 的机制覆盖掩码为 `16383`，即 14/14。

## P1：奇迹分支证据账本

`tools/ai/wonder_contracts.json` 使用 version 2 分支账本。每个必测分支都必须同时引用实际存在并由全量入口执行的规则来源、PHP 定向测试、C++ 定向测试和真实可达差分测试；缺任一类即不能计为完整合同。

| 奇迹 | 完整分支 | 奇迹 | 完整分支 |
| --- | ---: | --- | ---: |
| W01 Pyramids | 5/5 | W09 Statue of Zeus | 5/5 |
| W02 Colossus | 5/5 | W10 Sphinx | 4/4 |
| W03 Mausoleum | 3/3 | W11 Appian Way | 4/4 |
| W04 Hanging Gardens | 5/5 | W12 Circus Maximus | 5/5 |
| W05 Temple of Artemis | 4/4 | W13 Curia Julia | 8/8 |
| W06 Great Library | 5/5 | W14 Knossos | 8/8 |
| W07 Great Lighthouse | 5/5 | W15 Sanctuary | 5/5 |
| W08 Via Appia | 3/3 | W16 Divine Theater | 9/9 |

奇迹合计 83/83 分支。10 个跨合同分别为 W-SEVENTH 1/1、W-THEOLOGY 2/2、W-AGE-END 4/4、W-DECREE-14 2/2、W-IMMEDIATE-VICTORY 3/3、W-REMOVAL 3/3、W-SACRIFICE 1/1、W-DRAFT 3/3、W-PAYMENT-ENTRY 5/5、W-TRANSFER 2/2，合计 26/26 分支。

加固过程中发现并锁定以下规则边界：

- W06 小盒中有 1 或 2 个 token 时把全部现有 token 列为候选并选择其一，空盒时跳过选择，不再进入无合法动作状态。
- W15 Sanctuary 与 Offering 等折扣叠加后费用下限为零，绝不产生退款。
- W16 牌堆为空时防御性跳过选择；官方合法轨迹中 15 张 Mythology Divinity 最多被 5 个 Mythology token 和 Gate 提前移走 6 张，因此全空状态不可达。
- C11 Turn of Events 先揭示可用草稿并处理释放的 Mythology/Divinity，再进行第一次必选弃牌，之后才是第二次可选弃牌。固定 seed `10002` 的 18 步严格差分覆盖该顺序。
- W14 严格保持 Place 后 Move，Place 造成政治胜利时立即终止，不再执行 Move。
- Decree 8 下所有 16 个奇迹的印刷成本均不含 Coin，`totalCost == tradeCost`；忽略资源导致的等价支付正确归一化为一个选择，不制造虚假分支。
- 终局 PHP snapshot 中遗留的 BGA state stack 不再作为 C++ pending 合同暴露。

## Kuhn Poker 工具链门禁

| Seed | Value | Exploitability | NashConv | Policy hash |
| ---: | ---: | ---: | ---: | --- |
| 11 | -0.055552909898 | 0.000931998987 | 0.001863997974 | `bd10535a24aa67cd` |
| 23 | -0.055574392983 | 0.002029863937 | 0.004059727873 | `06e5b12a46d4fa18` |
| 37 | -0.055555902430 | 0.001087278154 | 0.002174556308 | `1b1b3a1cd4dc290d` |
| 53 | -0.055534905750 | 0.001583738915 | 0.003167477830 | `9896a8737f86cd26` |
| 71 | -0.055582952126 | 0.000863799792 | 0.001727599584 | `e0fb249fd268671a` |

平均 value 为 `-0.055560212637`，median exploitability 为 `0.001087278154`；相同 seed 的策略 hash 稳定。

## Duel CFR/MCCFR 收敛

Exploitability 使用 OpenSpiel 原生 C++ state-based policy 查询；未访问的信息集由 `UniformPolicy` 回退，且 `NashConv = 2 × exploitability`。

| 子树 | Uniform exploitability | MCCFR median | 下降比例 | CFR value | 最大 value 差 | Seed 11 hash |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Age III 暗牌 | 0.575000000000 | 0.000017679245 | 99.9969% | 0.999999143880 | 0.000034 | `7336629384f53136` |
| 私有阴谋 | 0.254184704185 | 0.000000000003 | >99.9999% | 0.999998494565 | 0.000002 | `6e8248fc498fc19d` |
| Pantheon 私有选择 | 0.592208194906 | 0.000000000091 | >99.9999% | 0.999994077918 | 0.000006 | `e0b43d8d6be13637` |
| Agora 议会终局 | 0.555555555556 | 0.000001952322 | 99.9996% | -0.999994444444 | 0.000004 | `1a0d8c16b0b1fb36` |

四个子树均满足 median exploitability 不高于 `0.05`、相对 uniform 至少下降 80%、与 CFR value 差异不超过 `0.02`。完整测试执行 4 个夹具 × 5 个 seeds × 500,000 次 MCCFR，共 10,000,000 次迭代，耗时 2,368.19 秒。策略文件只对 seed 11 做确定性重放。

## P2：代表性性能门禁

性能样本由 119 个固定基线状态和 6 个合法固定前缀状态组成，总计 125：复杂支付、W06、W13、W16、Senate/Influence、即时胜利各 1 个。热路径只测 `Clone()` 与 `ApplyAction()`，没有通过增加随机局数扩充样本。

| 轮次 | 单线程 ops/s | p95 µs | 32 线程 ops/s |
| ---: | ---: | ---: | ---: |
| 1 | 198,672.29 | 7.566 | 5,215,286.27 |
| 2 | 196,199.59 | 7.451 | 5,249,282.37 |
| 3 | 196,960.13 | 7.402 | 5,227,472.93 |
| 4 | 195,905.93 | 7.501 | 5,203,186.50 |
| 5 | 192,847.91 | 7.560 | 5,194,093.93 |
| 中位数 | 196,199.59 | 7.501 | 5,215,286.27 |

门槛分别为单线程至少 100,000 ops/s、p95 不高于 10 µs、32 线程至少 1,000,000 ops/s，三项全部通过；checksum 为 `281342912662`。

## 全量门禁

| 门禁 | 结果 |
| --- | --- |
| Clang 17 Release 构建 | 通过 |
| 本仓库 CTest | 22/22，通过；2,694.58 秒 |
| OpenSpiel 上游 CTest | 283 项按项目配置 Disabled |
| 完整信息集轨迹 | 100,000 局运行两次，机器摘要逐字一致 |
| 四子树 MCCFR | 4/4，通过；2,368.19 秒 |
| AI Python 套件 | 146/146，通过；1,685.685 秒 |
| 本地 Node 套件 | 177/177，通过；101.943 秒 |
| PHP/C++ 固定种子差分 | 512/512，通过 |
| 本地 server smoke | 95 步到 `gameEnd`；10/10 扩展机制 |
| 浏览器 smoke | 95 步到 `gameEnd`；双 viewer、刷新恢复、fit-to-screen、背景均通过 |
| benchmark smoke/五轮 | 通过 |
| JavaScript 语法与生成物一致性 | 通过 |

CMake 通过 FetchContent 从固定源码版本构建 Abseil；上游测试 Disabled 不是因为系统未安装 Abseil。本仓库 22 项原生门禁全部实际执行。

## 复现命令

```bash
CC=clang-17 CXX=clang++-17 cmake -S . -B /tmp/seven-wonders-duel-clang -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/seven-wonders-duel-clang --parallel 4
ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure
/tmp/seven-wonders-duel-clang/duel_trajectory_test
/tmp/seven-wonders-duel-clang/duel_trajectory_test
python3 tools/ai/generate.py --check
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 -m unittest discover -s tools/ai/tests -p 'test_*.py'
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 tools/ai/run_rule_diff.py --seed-start 10000 --seed-end 10255 --seat both --jobs 16
npm run check:local
npm run test:local
npm run smoke:local
npm run smoke:browser
/tmp/seven-wonders-duel-clang/duel_benchmark --smoke
/tmp/seven-wonders-duel-clang/duel_benchmark
```

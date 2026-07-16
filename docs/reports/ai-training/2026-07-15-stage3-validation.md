# 阶段 3：MCCFR 与信息集验收

## 结论

截至 2026-07-16，Duel 的条件子博弈、perfect recall 抽样审计和 OpenSpiel 原生 C++ External-Sampling MCCFR 数值门禁均已通过。基础规则、Pantheon 与 Agora 始终同时启用；阶段 2 的 `16/16` Wonder contract、`10/10` 跨奇迹 contract 及 canonical hash `f3f9226a2972e36c1b6f71d7441b3b2830615ed19a6800a2d1c76b22baa7e024` 保持不变。

本阶段只证明规则表示和小型真实子博弈求解正确，不把 tabular 子树策略作为完整游戏 AI。

## 已知证明边界

当前四个根分布分别枚举 4 或 11 个条件世界，只证明夹具限定条件下的信息集封闭，不证明完整游戏全部公共信息兼容历史已全局枚举。100,000 条独立轨迹负责压力、泄漏和边界抽查；独立采样没有稳定产生非单例 information set，因此不能单独证明同信息集合法动作一致。实际 information-state string/tensor 按确定性规则抽样，报告中的总记录数不等于完整 tensor 检查数。

真实可达前缀、原始 chance reach probability、成对反事实等价类、条件子树全节点审计和奇迹分支证据账本已记录在[阶段 3 验收后加固任务](../../specs/ai-training/2026-07-14-03-mccfr-information-set-validation.md#验收后加固任务)；其中 P0 完成前不启动阶段 4A/4B 训练。

## 环境与固定参数

| 项目 | 值 |
| --- | --- |
| 编译器 | Clang 17.0.6 |
| 构建 | Release |
| OpenSpiel | `6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` |
| Kuhn | seeds `11,23,37,53,71`，每组 200,000 iterations |
| Duel CFR | 每个子树 200,000 iterations |
| Duel MCCFR | seeds `11,23,37,53,71`，每组 500,000 iterations |
| 完整轨迹 | 根 seeds `100000..199999`；动作 seed 为根 seed 加 `1000000` |

## 信息集与子博弈封闭性

100,000 条完整轨迹全部到达终局，共审计 11,502,173 条 information-state 记录和 179,586 个 tensor 样本；未发现 perfect-recall、同信息集合法动作、chance 概率、padding 或隐藏材料泄漏冲突。终局分布为军事 5,288、科学 444、政治 15、平民 94,162、平局 91。seed `100000` 的机制覆盖掩码为 `16383`，即 14/14。

四个 `DuelSubgame` 均从等概率根 chance node 选择兼容隐藏世界。各世界的完整材料不同，但双方 observation、information-state string/tensor 和合法动作完全一致；根 outcome 不进入玩家观察。每个夹具首世界的完整枚举同时可达双方胜利，且节点数远低于 1,000,000 上限。

| 子树边界 | 世界数 | Draft 牌数 | 节点数 | 根世界差异与机制重点 |
| --- | ---: | ---: | ---: | --- |
| Age III 暗牌 | 4 | 5 | 2,509 | 未揭示 building |
| 私有阴谋触发 | 11 | 1 | 672 | 未揭示 decree；Conspiracy 触发链 |
| Pantheon/W16 选择 | 11 | 1 | 276 | 未揭示 decree；公开神祇选择链 |
| Agora 议会终局 | 11 | 0 | 749 | 未揭示 decree；政治即时胜利分支 |

奇迹专用信息集测试继续验证 W06 Great Library 的私有候选与选择者 perfect recall、W13 Curia Julia 的私有 Conspiracy/公开余牌动作，以及 W16 Divine Theater 的公开神祇、Enki token 和余牌顺序。它们与全部 16 个奇迹效果测试一同通过。

## Kuhn Poker 工具链门禁

| Seed | Value | Exploitability | NashConv | Policy hash |
| ---: | ---: | ---: | ---: | --- |
| 11 | -0.055552909898 | 0.000931998987 | 0.001863997974 | `bd10535a24aa67cd` |
| 23 | -0.055574392983 | 0.002029863937 | 0.004059727873 | `06e5b12a46d4fa18` |
| 37 | -0.055555902430 | 0.001087278154 | 0.002174556308 | `1b1b3a1cd4dc290d` |
| 53 | -0.055534905750 | 0.001583738915 | 0.003167477830 | `9896a8737f86cd26` |
| 71 | -0.055582952126 | 0.000863799792 | 0.001727599584 | `e0fb249fd268671a` |

平均 value 为 `-0.055560212637`，与 `-1/18` 的误差小于 `0.000005`；median exploitability 为 `0.001087278154`，低于 `0.02` 门槛。相同 seed 重跑得到完全相同的平均策略 hash。

## Duel CFR/MCCFR 收敛

Exploitability 使用 OpenSpiel 原生 C++ state-based policy 查询；未访问的信息集由 `UniformPolicy` 回退，且 `NashConv = 2 × exploitability`。

solver 在启动时硬校验阶段 2 wonder-contract canonical hash，并把 hash、每个 seed 的 100,000 间隔检查点及最终平均策略写入未跟踪的 `artifacts/mccfr/<fixture>/`。收敛断言在留档之后执行，因此失败时仍可复查 seed、iteration、value、exploitability、NashConv 和策略文件。

| 子树 | Uniform exploitability | MCCFR median | 下降比例 | CFR value | 最大 `|MCCFR value-CFR value|` | Seed 11 hash |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Age III 暗牌 | 0.575000000000 | 0.000017679245 | 99.9969% | 0.999999143880 | 0.000034 | `7336629384f53136` |
| 私有阴谋 | 0.518518518519 | 0.000001112391 | 99.9998% | -0.999994814815 | 0.000004 | `3f1e44025f6df5d2` |
| Pantheon 私有选择 | 0.500000000000 | 0.000001000002 | 99.9998% | -0.999995000000 | 0.000003 | `1740deee3deac972` |
| Agora 议会终局 | 0.842857142857 | 0.000000000012 | >99.9999% | 0.999991571429 | 0.000009 | `d0d8eda31ffe2a75` |

四个子树的 median exploitability 均低于 `0.05`，相对 uniform 均下降超过 80%，与 CFR value 的差异均低于 `0.02`；相同 seed 的重复运行策略完全一致。

## 全量门禁

| 门禁 | 结果 |
| --- | --- |
| Clang 17 Release CTest | 本仓库 21/21，通过；682.24 秒 |
| 完整信息集轨迹 | 100,000/100,000，通过；264.34 秒 |
| 四子树 MCCFR | 4/4，通过；363.84 秒 |
| AI Python 套件 | 67/67，通过；644.870 秒 |
| 本地 Node 套件 | 104/104，通过；103.711 秒 |
| PHP/C++ 固定种子差分 | 512/512，通过；seeds `10000..10255`，双方策略座位 |
| 本地 server/browser smoke | 通过；95 步到 `gameEnd`，10/10 扩展机制 |
| 生成物一致性 | 通过 |

CMake 通过 FetchContent 源码构建固定版本 Abseil。CTest 中另外注册的 283 个 OpenSpiel 上游测试由本项目配置为 Disabled，不是因为缺少 Abseil；本仓库 21 项原生门禁全部实际执行。

## 复现命令

```bash
CC=clang-17 CXX=clang++-17 cmake -S . -B /tmp/seven-wonders-duel-clang -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/seven-wonders-duel-clang --parallel 4
ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure
python3 tools/ai/generate.py --check
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 -m unittest discover -s tools/ai/tests -p 'test_*.py'
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 tools/ai/run_rule_diff.py --seed-start 10000 --seed-end 10255 --seat both --jobs 16
npm run check:local
npm run test:local
npm run smoke:local
npm run smoke:browser
```

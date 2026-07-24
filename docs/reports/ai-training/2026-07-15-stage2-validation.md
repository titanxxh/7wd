# 阶段 2：PHP/C++ 规则差分验收

## 结论

截至 2026-07-16，基础规则、Pantheon 与 Agora 同时启用时，PHP oracle 与 C++ OpenSpiel 引擎已通过逐动作差分门禁。后续阶段 3 的 information-set 与 External-Sampling MCCFR 验证也已通过。

## 固定契约

| 项目 | 结果 |
| --- | --- |
| Wonder contract | **16/16** |
| 跨奇迹 contract | **10/10** |
| Wonder contract canonical hash | `f3f9226a2972e36c1b6f71d7441b3b2830615ed19a6800a2d1c76b22baa7e024` |
| PHP state mapping | 44/44 |
| PHP controller action family | 41/41 |
| synthetic payment action | 6/6 |
| material effect | 183/183 |
| chance scope | 31/31 |
| C++ state format | v11，`9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef` |

### 16 个奇迹

| Contract | 奇迹 | PHP 定向测试 | C++ 定向测试 | 可达差分 |
| --- | --- | ---: | ---: | ---: |
| W01 | The Pyramids | 通过 | 通过 | 通过 |
| W02 | The Colossus | 通过 | 通过 | 通过 |
| W03 | The Great Lighthouse | 通过 | 通过 | 通过 |
| W04 | The Temple of Artemis | 通过 | 通过 | 通过 |
| W05 | The Mausoleum | 通过 | 通过 | 通过 |
| W06 | The Great Library | 通过 | 通过 | 通过 |
| W07 | Piraeus | 通过 | 通过 | 通过 |
| W08 | The Hanging Gardens | 通过 | 通过 | 通过 |
| W09 | The Statue of Zeus | 通过 | 通过 | 通过 |
| W10 | The Sphinx | 通过 | 通过 | 通过 |
| W11 | The Appian Way | 通过 | 通过 | 通过 |
| W12 | Circus Maximus | 通过 | 通过 | 通过 |
| W13 | Curia Julia | 通过 | 通过 | 通过 |
| W14 | Knossos | 通过 | 通过 | 通过 |
| W15 | The Sanctuary | 通过 | 通过 | 通过 |
| W16 | The Divine Theater | 通过 | 通过 | 通过 |

跨奇迹门禁 `W-SEVENTH`、`W-THEOLOGY`、`W-AGE-END`、`W-DECREE-14`、`W-IMMEDIATE-VICTORY`、`W-REMOVAL`、`W-SACRIFICE`、`W-DRAFT`、`W-PAYMENT-ENTRY` 和 `W-TRANSFER` 均通过。清单及证据符号由 `tools/ai/wonder_contracts.json` 固定，缺项、测试符号未执行或 hash 漂移都会失败。

## 差分结果

六条固定轨迹 `scientific`、`military`、`political`、`civilian`、`draw` 和 `coverage` 均逐步通过；五类终局的赢家和 returns 一致。`coverage` 在一局 95 步内触发 10/10 核心扩展机制并到达 `gameEnd`。

扩展随机门禁完整执行 PHP seed `10000..10255`，两个策略座位各一次，共 **512/512** 局。每个同步边界均比较：

- 语义 chance tape 及候选材料；
- 双方 canonical observation；
- 完整 canonical legal-action 集合；
- 完整 referee state、终局和 returns。

512 局以 11 个不重叠区间并行运行，合并后恰好覆盖整个闭区间；任一失败都会写入 `artifacts/rule-diff/` 并给出单条重放命令。本次无失败 artifact。

差分过程中先按官方契约修正 PHP，再对齐 C++。主要回归包括：奇迹目标归属和颜色、Great Library/Enki/Curia/Divine Theater 私有候选、Knossos 可选 Place/Move、Anubis 与 Sabotage 的不同移除语义、逐格军事与 Senate 中断、只在放置 Influence 时翻开 Decree、Treason/Property Fraud/Coercion/Obscurantism 合法域、Mythology 连续翻牌以及单张剩余 Divinity。非法注入覆盖 41 个 PHP action family 和 6 个支付选择，拒绝后状态、观察与 chance cursor 均不变。

显式项目裁决也已锁定：Sanctuary 费用最低为 0；Divine Theater 只允许非空 deck，公开全部候选、Enki Token 与玩家确定的余牌顺序；已经公开的隐藏材料遵守 perfect recall，不因放回牌堆或 box 而从 information state 消失。

## 验证结果

| 门禁 | 结果 |
| --- | --- |
| Clang 17 Release CTest | 21/21，通过；682.24 秒；100,000 局固定种子轨迹包含在内 |
| AI Python 套件 | 67/67，通过；644.870 秒 |
| 本地 Node 套件 | 104/104，通过；103.711 秒 |
| 本地语法检查 | 通过 |
| 本地 smoke | 通过；Pantheon=1、Agora=1、95 步、10/10 机制 |
| 生成物一致性 | 通过；183 个材料、4,506 个 PHP 动作、4,512 个总动作 |

CMake 仍源码构建固定版本的 C++ Abseil。OpenSpiel 自带的 283 个上游测试在本项目 CTest 中标记为 Disabled；其中 Python 测试依赖独立的 `absl-py`，不属于本仓库原生规则门禁。plain `ctest` 因此只执行本仓库 18 项并得到零失败。

## 复现命令

```bash
CC=clang-17 CXX=clang++-17 cmake -S . -B /tmp/seven-wonders-duel-clang -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/seven-wonders-duel-clang --parallel
ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 -m unittest discover -s tools/ai/tests -p 'test_*.py'
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  python3 tools/ai/run_rule_diff.py --seed-start 10000 --seed-end 10255 --seat both --jobs 16
npm run check:local
npm run test:local
npm run smoke:local
npm run smoke:browser
python3 tools/ai/generate.py --check
```

# 自博弈阶梯运行日志

[阶段规格](../../specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md) · [构建和复跑命令](../../../tools/ai/ladder/README.md)

**2026-12-16，S0 通过。** 已交付无搜索自博弈、两个规则对手的 pyspiel
入口、配对评测脚本和记分表。规则门禁通过，六项 S0 检查均已完成。停在
S0 评审点，尚未启动 S1 训练。

命令从仓库根目录运行，先设置 `dgx=tools/ai/run_ladder_dgx.sh`。
结果和回放位于本机的 `artifacts/restart-s0/`。镜像内将此目录挂载为
`/out`。规则修正前的试跑单独保留在 `pre-parity/` 中。

| 日期 | 基线提交 | 改动 | 结果 | 判定 |
| --- | --- | --- | --- | --- |
| 2026-12-16 | `bb0fde9` + 工作区 | S0 重新构建、恢复冻结策略合同测试、注册两个内置 bot | pyspiel 注册 4/4，完整编译 57.97 秒 | 通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 统一议事厅控制与暗置法令的翻面时机 | 复现种子 3/3 一致，10 万局压力测试两次摘要一致 | 定向验证通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 修正差分工具对被军事标记打断的元老院行动次数的读取 | 首轮 511/512，修正后种子 10207 座位 0 全部 117 步通过 | 定向验证通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 修正后重跑全部种子与两个座位 | 512/512，59,034 步，原有 511 局重放输入逐字节未变 | 双端差分通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 复核规则合同、全扩展压力与性能 | CTest 33/33，Python 193/193，原生性能三项均达标 | 规则门禁通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 三个内置对手两两配对 | 4,584 局。Greedy 对 Random 得分率 99.41%，OneStep 对 Greedy 55.50%，两个区间均覆盖历史值 | 基线复现通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 单进程无搜索自博弈 | 随机 1,044.25 局/秒，小网络 140.69 局/秒 | 通过 ≥ 50 局/秒 |
| 2026-12-16 | `bb0fde9` + 工作区 | 关闭优化器，采样、重放、计算优势与损失、导出评测 | 128 局 14,703 步可重放，未训练模型对 Greedy 1/0/1,527，54.63 秒 | 空跑与 600 秒时限通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 为实际对局增加即时和延迟翻面断言 | 种子 10016、10041 逐步比对两席视图，另复核 10207 的中断恢复 | 3/3 通过 |
| 2026-12-16 | `bb0fde9` + 工作区 | 比对 Development 人类决策 | 2,498 局、298,790 次决策。Greedy 一致率 29.82%，OneStep 30.33% | 校准完成，S0 通过 |

## S0 记分表

使用修正后的引擎。每组在 `ladder-development` 的同一批 764 个根种子
`[202612160000, 202612160764)` 上交换座位，共 1,528 局。每对使用相同的
语义 chance 流，策略采样独立。胜、平、负分别计 1、0.5、0，按整对发牌
做 10,000 次 bootstrap，种子 20261216。保留两侧决策时间和五类终局占比的
原始记分表为 `artifacts/restart-s0/scoreboard.jsonl`。未使用 Validation 或 Test 根。

| 对阵 | 胜 / 平 / 负 | 得分率 | 配对 95% 区间 | 座位 0 / 1 | 平均分差 | 民事 / 军事 / 科学 / 政治 / 平局 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy 对 Random | 1519 / 0 / 9 | 0.994110 | [0.990183, 0.997382] | 0.9974 / 0.9908 | −2.28 | 34 / 189 / 105 / 1200 / 0 |
| OneStep 对 Random | 1518 / 0 / 10 | 0.993455 | [0.989529, 0.997382] | 0.9961 / 0.9908 | −4.37 | 21 / 169 / 100 / 1238 / 0 |
| OneStep 对 Greedy | 843 / 10 / 675 | 0.554974 | [0.530105, 0.579843] | 0.5851 / 0.5249 | −3.94 | 871 / 152 / 325 / 170 / 10 |
| 初始网络对 Greedy | 1 / 0 / 1527 | 0.000654 | [0, 0.001963] | 0 / 0.0013 | +4.17 | 18 / 197 / 88 / 1225 / 0 |

[归档验证报告](../../specs/ai-training/2026-07-17-greedy-onestep-validation-report.md)
的 0.9902 和 0.5703 分别落在第一行与第三行的区间内。前三组的候选方均
更强，未经训练的初始网络更弱。平均分差取终局时双方的 `score_total` 之差。
军事、科学和政治立即获胜时，获胜方可能仍落后于对手的盘面分数。

### 评测耗时

依次运行三个对阵的命令为 `"$dgx" python -u -m tools.ai.ladder --jobs 16 baselines`，
共 969.73 秒。第四个对阵来自后面的空跑。每个子进程串行评估候选动作，
用 16 个进程并发对局。单局时间为 runner 内部均值，墙钟时间含进程启动和汇总。
三个测量阶段各自开始前的 CPU 空闲率为 96%–98%，GPU 利用率 1%。

| 对阵 | 候选每步均值 / P95 (ms) | 对手每步均值 / P95 (ms) | 单局均值 (ms) | 1,528 局墙钟 (s) |
| --- | ---: | ---: | ---: | ---: |
| Greedy 对 Random | 9.414 / 34.719 | 0.0029 / 0.0084 | 355.16 | 43.33 |
| OneStep 对 Random | 115.423 / 466.670 | 0.0033 / 0.0087 | 4,295.01 | 469.16 |
| OneStep 对 Greedy | 64.157 / 236.403 | 13.447 / 42.033 | 4,437.92 | 456.65 |
| 初始网络对 Greedy | 4.314 / 7.268 | 9.241 / 33.439 | 471.16 | 54.63 |

两种规则策略对 Random 的得分率都超过 0.99，政治终局分别占 78.53% 和
81.02%。对相同的 Random，OneStep 决策平均用时约为 Greedy 的 12.3 倍。
后续训练需单独测量混入陪练后的吞吐，评测仍保留完整 764 对。

### 无搜索自博弈与空跑

`"$dgx" python -u -m tools.ai.ladder benchmark --games 2048 --batch 256`
先分别预热 256 局，正式使用种子 `[20261216, 20263264)`。各局从标准开局
到合法终局。网络采样计入两个座位的轨迹记录。

| 策略 | 完整局数 | 耗时 (s) | 局/秒 | 民事 / 军事 / 科学 / 政治 / 平局 |
| --- | ---: | ---: | ---: | ---: |
| CPU 随机 | 2,048 | 1.961 | 1,044.25 | 1926 / 108 / 9 / 1 / 4 |
| CUDA 批推理 | 2,048 | 14.557 | 140.69 | 1902 / 137 / 8 / 0 / 1 |

残差 MLP 宽度 512、4 块、5,081,555 个参数。TorchScript 接受 18,134 维
信息状态，在模型内取前 1,236 维。自博弈直接读取等价的行动方观测前缀。
策略屏蔽非法动作，价值在 [−1, 1]。辅助头按引擎的五种终局分类，分差
按行动方视角截到 [−22, 22] 共 45 档。两个辅助头只用于计算损失。

`"$dgx" python -u -m tools.ai.ladder --jobs 16 dry-run --games 128`
全程 62.95 秒，评测前 6.77 秒。种子 `[20261216, 20261344)` 的两次采样
以及独立容器的一次采样均得到相同的 141,063 字节。可用以下命令复核。

```bash
"$dgx" python -c '
from pathlib import Path
from types import SimpleNamespace
from tools.ai.ladder.__main__ import sample
args = SimpleNamespace(seed=20261216, games=128, device="cuda")
_, episodes, data = sample(args)
Path("/out/reference-episodes.jsonl").write_bytes(data)
print(len(episodes), len(data), sum(len(e.decisions) for e in episodes))'
cmp artifacts/restart-s0/{reference-episodes,episodes}.jsonl
```

逐步重放检查 7,355 个座位 0 决策和 7,348 个座位 1 决策的行动者、信息状态
前缀、合法集、动作、价值和对数概率，并核对每局终局和奖励符号。

沿各座位自己的决策序列计算 GAE，γ = 1，λ = 0.95。所有损失和梯度均有限，
总损失 0.667170，概率比与 1 的最大偏差为 0.00000238。参数逐项未变。
导出的 `initial.ts` 用于计时与接口验证，未执行训练更新。

### 人类动作校准

`"$dgx" python -u -m tools.ai.ladder.calibration --corpus /corpus --jobs 16`
使用冻结的 `live-corpus-v2`。该清单只划分 `bc_train` 和 `bc_holdout`，
本次以 `bc_train` 的 2,498 局作为 Development。按匿名对局和组别检查
分区互斥，在打开回放和样本前排除 `bc_holdout` 的 277 局。清单的
`manifest_sha256` 为
`2f94e0a9748c55009d9b6311e418d27c7536bcf35080c2f456669138a832e1ec`。

先校验每局样本文件的 SHA256，再按原转换器选择第一个符合回放的隐藏世界，
从开局重放到终局。每个被计入的决策都要核对行动方、完整的 18,134 维信息
状态、合法动作集和实际动作 ID，核对通过后才分别调用两种规则策略。
按决策数加权，排除引擎自动补齐的跳过动作和内部支付选择。仅统计动作是否
一致，不设通过阈值，不据此估算对人类的胜率。

16 个 CPU 进程按对局并行，每局内部按顺序重放，两个对手串行评估候选
动作。共用时 9,061.50 秒，含容器启动的总墙钟为 2 小时 31 分 02 秒。
全部 2,498 局都完成核对。计数及比例见 `calibration.log` 的末条 JSON
和提取出的 `calibration.json`。

| 决策范围 | 决策数 | Greedy 一致次数 | Greedy 一致率 | OneStep 一致次数 | OneStep 一致率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 298,790 | 89,094 | 29.82% | 90,621 | 30.33% |
| 至少两个合法动作 | 296,381 | 86,685 | 29.25% | 88,212 | 29.76% |
| 只有一个合法动作 | 2,409 | 2,409 | 100% | 2,409 | 100% |

OneStep 共多匹配 1,527 次，相差 0.51 个百分点。差异全部来自有多个选项的局面。

## 构建和规则验证

基础游戏、Pantheon、Agora 同时启用。使用工作区源文件构建。原有预检在
`duel_frozen_policy_bundle_contract_test` 引用了已归档的 Python 包。现在用
固定的清单模板和测试时生成的 TorchScript 构造 bundle，保留好坏样例和校验。
移除退役的 Rapid 专用评测入口和独立 MCCFR 探针，保留子博弈测试、冻结
bundle、策略路由和本地 UI 的 worker 接口。

### 规则依据

[公开上游的 Senate.php](https://github.com/koenheltzel/bga-sevenwondersduel/blob/f023693fa764eedbfea5f858749a09253e6064f3/modules/php/Senate.php#L188-L283)
在取得控制时公布法令。修复前，工作区基线的 `modules/php` 与 fork 的
`origin/develop` 相同。分歧来自本地的 `4460415`、`6232c1f` 和
`f2c62cc`。公开源代码无法确认 BGA 线上部署的精确提交。
本节更新了[阶段 2 历史报告](2026-07-15-stage2-validation.md)中仅放置影响力时翻面的旧判定。

| 动作 | 修正后的行为 |
| --- | --- |
| 放置影响力 | 延续原有放置翻牌规则 |
| 移动或移除影响力 | 打破平局的一方取得控制，公布该厅暗置法令。移动时两端分别检查 |
| 移动暗置法令 | 目的厅有控制者时翻开移入的法令。空厅或平局时保持暗置，直到取得控制 |
| 9 号法令 | 暗置期间没有军事效果。翻开后按真实控制者结算，重复查看或未换控制者不会再次触发 |

用 `"$dgx" python /out/follow_reveals.py` 复核公开桌面通知，共 261.39 秒。
从初始暗置位置出发，按 move ID 跟踪法令位置、控制者和 `decreeReveal`，
移动法令时将来源第一格对应到目标第二格。以下计数只包含动作前暗置的法令。

| 回放范围 | 放置影响力取得控制后翻开 | 移动影响力取得控制后翻开 | 法令移入受控厅后翻开 | 法令移入无人控制厅后保持暗置 |
| --- | ---: | ---: | ---: | ---: |
| 冻结语料的 `bc_train`，2,498 局 | 6,387/6,387 | 655/655 | 6/6 | 无样本 |
| 冻结清单之外 2,511 局中含移动法令通知的 371 局 | 918/918 | 139/139 | 5/5 | 5/5 |

后面 5 次均追踪到同一位置的后续公开事件。4 次因移动影响力取得控制而
翻开，1 次因放置影响力取得控制而翻开。冻结清单外的回放仅用于核对规则。

检查 PHP 的公开通知、两位玩家视图及拒绝动作后的快照。C++ 对比只更换暗置
法令身份的两种局面，翻开前两席均不可区分，翻开后两席均能区分。另检查
发现事件次数、军事方向以及拒绝动作前后的序列化、历史、chance 账本及张量。
该对照只验证给定局面。

### 规则门禁

| 检查 | 命令 | 新结果 |
| --- | --- | --- |
| 构建与 Python 注册 | `"$dgx" build` | Clang 17 Release，pyspiel 注册测试 4/4，runner 和所有目标链接成功 |
| 全部原生测试 | `"$dgx" ctest --test-dir /workspace/build --output-on-failure` | 33/33，1,680.81 秒。包含 MCCFR 子博弈 1,453.79 秒、runner 合同 4.93 秒、冻结 bundle 合同 16.85 秒。另有 283 个上游测试按项目配置禁用 |
| 生成物 | `"$dgx" python tools/ai/generate.py --check` | 无差异，0.52 秒 |
| Python 全套 | `"$dgx" python -m unittest discover -v -s tools/ai/tests` | 193/193，1,076.51 秒，含 16/16 个奇迹的 83 个分支和 10/10 个跨奇迹合同的 26 个分支、全部 41 个动作族及 6 个内部支付动作的拒绝原子性、5 种固定终局和全扩展流程的逐步差分 |
| 追加的可达局面检查 | 见下方双端定向命令 | 全套后补充一个双种子用例，连同另外两个受影响的用例共 3/3，54.92 秒 |
| PHP 定向 | `php -l modules/php/Senate.php`、`node --test --test-name-pattern='decree\|Senate moves' local/php-runtime.test.mjs` | 7/7，含 8 个非法操作，1.59 秒 |
| C++ 定向 | `"$dgx" /workspace/build/duel_agora_flow_test` | 空厅、平局、移入移出、移除、9 号法令和两席信息检查通过 |
| 先前失败的差分 | `"$dgx" python tools/ai/run_rule_diff.py --seed N --seat S` | (10001, 0)、(10002, 1)、(10003, 0) 分别 118、127、121 步，全部民事终局，共 55.91 秒 |
| PHP/C++ 全量差分 | `"$dgx" python tools/ai/run_rule_diff.py --seed-start 10000 --seed-end 10255 --seat both --jobs 14 --artifact-dir /out/rule-failures-final --corpus-dir /out/rule-replays-final > artifacts/restart-s0/rule-diff-final.json` | 512/512，673.18 秒，14,196 个 chance 事件。民事 483，军事 27，科学 2。政治、平局另由定向用例和压力测试覆盖 |
| 翻面专项复核 | `"$dgx" python /out/verify_replays.py` | 512 局重放至终局，2,084 次视图核对，3.31 秒 |
| BGA 固定回放 | `"$dgx" python /out/golden_safe.py`，按 `GOLDEN_SOURCE_DIGESTS` 筛选后运行 `python -m tools.ai.bga_canonical --golden --targets <五局清单> --output /out/golden` | 5 局、648 行、41 类动作、44 类通知，4 种真实终局及合成平局，确定性检查通过，51.81 秒 |
| 完整轨迹与信息集压力 | CTest 中的 `duel_trajectory_test`，再独立执行 `"$dgx" /workspace/build/duel_trajectory_test` | 111.44 秒和 112.80 秒。两次 100,000 局的覆盖、信息审计与终局三行摘要逐字节相同 |
| 本地 JavaScript 与 PHP | `npm run check:local && npm run test:local` | 260 通过，0 失败，9 跳过，93.88 秒。覆盖 5 种终局和全扩展流程 |
| 服务端冒烟 | `npm run smoke:local` | 95 步到 gameEnd，10/10 机制 |
| 真实 worker | `"$dgx" node --test local/ai-worker-protocol.test.mjs` | 25 通过，2 项依赖旧 50M PPO 权重而跳过。21.33 秒 |
| 恢复与复用 | 容器内运行 `node --test --test-name-pattern='real PHP and C\+\+ recover\|POST /local/ai-action reuses' local/ai-complete-match.test.mjs local/dev-server.test.mjs` | 2/2，0.64 秒 |
| 三个内置对手的整局对战 | `"$dgx" node /out/real-matches.mjs`，调用 `local/ai-complete-match.test.mjs` 的 `runMatch`，固定 (座位, seed) 为 (0, 7)、(1, 11) | 6 局，84.48 秒，双方合法集分别检查 200、202 次，非法动作、重放差异、座位错误均为 0 |
| 浏览器 | 宿主机指定 Chromium headless shell 1255 和 `DUEL_AI_RUNNER="$PWD/$dgx"`，运行 `npm run smoke:browser` 与 `npm run smoke:browser:ai` | 双座位分别 33、34 步至 gameEnd，浏览器错误 0，44.00 秒。首回合与异常恢复测试通过，7.81 秒 |
| 原生性能 | `"$dgx" /workspace/build/duel_benchmark --smoke` 和 `"$dgx" /workspace/build/duel_benchmark` | 125 个状态，正式 5 轮，每轮单线程和 32 个工作线程各 30 秒。共 302.74 秒，正式 checksum 为 `412017364610` |

本机缺少旧版 50M PPO 权重。完整的四策略 UI 对战、旧权重的推理和时延
验收未计入结果。容器 worker 使用 `--init` 转发停止信号，浏览器验收退出后
确认没有残留 worker。

全套运行后只补改了差分测试。以下定向检查覆盖新增、重命名和提取共用回放
步骤的三个用例。通过 `"$dgx" python /out/check_test_inventory.py` 比对
unittest 发现的用例名与两次成功日志，现有 194 个用例均有通过记录。

```bash
suite=tools.ai.tests.test_rule_diff_runner.RuleDiffRunnerTest
"$dgx" python -m unittest -v \
  "$suite.test_moved_decree_waits_until_the_chamber_is_controlled" \
  "$suite.test_forced_placement_preserves_both_remaining_politician_actions" \
  "$suite.test_military_decree_moved_into_control_matches_through_terminal"
```

压力测试的根种子为 `100000..199999`，动作种子为根种子加 1,000,000。
军事 5,484，科学 434，政治 14，民事 93,985，平局 83。最大玩家决策数
143，最大历史长度 447。根种子 100000 的覆盖掩码为 16383，14/14。
11,503,049 条信息集记录中非单例组为 0，字符串与张量各抽查 179,850 条。
压力检查不提供全局信息集封闭证明。

原有四个条件根逐一通过信息集检查和 MCCFR 测试。Age III 暗牌、
私有阴谋、Pantheon 私有候选、Agora 议会终局分别检查
4、11、2、11 个条件世界，节点数分别为 2,509、14,719、2,675、683。
这些计数仅限各夹具的公共前缀和条件，未扩展到其他公共历史。

第一轮全量差分用了 21 分 17 秒，保留失败记录
`test-artifacts/rule-diff/seed-10207-seat-0-step-112.json`。第 112 步的
强制放置打断了政治家的三次行动。PHP 栈用一个 `senateActions` 标记和
`senate_actions_left=2` 记录待恢复的两次行动，C++ 分别存入两帧。
两端随后确实各执行两次。差分工具现在完整展开该标记，继续比较双方视图、
合法动作与全部状态。定向用例覆盖中断、拒绝跳过、两次恢复和换人，7.35 秒。

最终 512 局中，移动暗置法令到受控厅 11 次，全部即时翻开。移到无人
控制厅 12 次，全部保持暗置。其中 4 次随后因移动影响力翻开、4 次因放置
影响力翻开、4 次到终局仍暗置。9 号法令在移动法令、移动影响力和放置
影响力时分别翻开 3、12、41 次。

以下例子都可用 `"$dgx" python tools/ai/run_rule_diff.py --seed N --seat S`
复跑。动作序号从 1 开始，跳过 chance。

| 种子 N | 策略座位 S | 操作和结果 |
| ---: | ---: | --- |
| 10016 | 0 | 第 15 步把 2 号法令从 6 厅移到 1 厅，两席均看不到身份。第 37 步影响力从 2 厅移入后，两席同时看到身份 |
| 10041 | 1 | 第 64 步把 9 号法令从 2 厅移入座位 1 控制的 1 厅，当场翻开，冲突标记由 +2 到 +1 |
| 10058 | 0 | 第 28 步把 11 号法令移入 3 厅，第 102 步因放置影响力翻开 |
| 10001 | 0 | 第 45 步把 4 号法令移入 6 厅，直到第 118 步终局都保持暗置 |

固定回放的 5 个来源都在本次冻结清单之外。选取前排除了 277 局
`bc_holdout`。以下文件 SHA256 与[历史报告](../../specs/ai-training/2026-07-29-totop-marginalization.md)
记录的前缀一致。

- `dataset.jsonl` 为 `5ea0d50ed7dc6fa66ec7f8187f81086df258aab1c0562d08b3481fe70368ab59`。
- `manifest.json` 为 `f8ee788bc1f74f4e9bbde0863bfde8bf22ed3f0bd2f638479cbfba233064fc08`。

全部正确性检查结束后单独运行性能测试。测前用 `vmstat 1 4` 和
`nvidia-smi` 确认空闲，采样记录在 `idle-*.log`。原生测试前 CPU
空闲 97%–98%，GPU 利用率 1%。`Clone()+ApplyAction()` 五轮中位数如下。

| 指标 | 实测 | 原生门槛 |
| --- | ---: | ---: |
| 单线程 ops/s | 665,504.73 | ≥ 100,000 |
| 单线程 P95 | 1.920 µs | ≤ 10 µs |
| 32 个工作线程 ops/s | 7,260,940.53 | ≥ 1,000,000 |

### 环境与合同

- ARM64，NVIDIA GB10，`seven-wonders-duel-dgx:25.11-v1`。镜像 ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。
- Clang 17.0.6，Python 3.12.3，Torch `2.10.0a0+b558c986e8.nv25.11`，
  CUDA 13.0，PHP 8.3.6，Node v24.19.0。
- schema 版本 1，动作注册表版本 1，状态格式 11。4,506 个生成动作和 6 个
  内部支付动作，共 4,512 个。完整信息状态 18,134 维。
- 通过 `sha256sum cpp/generated/schema_manifest.json` 及
  `"$dgx" /workspace/build/duel_evaluation_runner --describe-policies true --candidate greedy:v1 --opponent one_step:v1` 读取合同。

| 对象 | 摘要 |
| --- | --- |
| schema_manifest.json | `63e396b617e8857eb0893db68d4d7eb3562390c612550190be39090e057de265` |
| 状态和观测 | `9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef` |
| 动作注册表 | `9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3` |
| chance scope | `ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0` |
| 材料 | `dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d` |
| 奇迹合同 | `ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52` |
| Greedy / OneStep | `a35b785804e78525` / `770259415840d80e` |

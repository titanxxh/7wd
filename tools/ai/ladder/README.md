# 自博弈与陪练阶梯

在 ARM64 DGX Spark 的仓库根目录运行。脚本使用本地工作区和
`seven-wonders-duel-dgx:25.11-v1`，无需宿主 Python 虚拟环境。
默认将 `/tmp/seven-wonders-duel-dgx` 挂到 `/workspace/build`，
将 `artifacts/restart-s0` 挂到 `/out`。可分别设置
`DUEL_DGX_BUILD_DIR` 与 `DUEL_DGX_OUTPUT_DIR` 指向其他绝对路径。
S1 和 S2 分别写入 `artifacts/restart-s1` 与 `artifacts/restart-s2`，
在容器中对应 `/s1` 与 `/s2`。
本地 Node 可用时会挂入容器以运行奇迹差分测试。容器以只读方式使用工作树，
测试写入 `artifacts/restart-s0/test-artifacts/`。

## 构建和检查

```bash
dgx=tools/ai/run_ladder_dgx.sh
"$dgx" build
"$dgx" ctest --test-dir /workspace/build --output-on-failure
"$dgx" python -m unittest tools.ai.tests.test_ladder
"$dgx" python -m unittest discover -s tools/ai/tests
"$dgx" python tools/ai/run_rule_diff.py --seed-start 10000 --seed-end 10255 --seat both --jobs 8
```

构建脚本显式编译 pyspiel、运行注册测试，再编译全部目标。可用
`pyspiel.load_bot("duel_greedy", game, seat)` 和
`pyspiel.load_bot("duel_one_step", game, seat)` 创建内置对手。

改动 C++ 陪练或评测程序后，先用 `"$dgx" build` 重建。训练中的进程已经
加载了 pyspiel。若只优化速度且策略标识不变，可设置另一个
`DUEL_DGX_BUILD_DIR` 完成构建与检查，等当前更新写入 `updates.jsonl`
后停止原进程，再用新构建目录和相同的训练命令恢复。两个进程不能同时
写同一训练目录。若规则对手的策略标识变了，旧实验用原构建复现，
新实验另开目录。S1 和 S2 的 `latest.pt` 记录实际加载的规则对手版本。
原地续训时，若版本缺失或与当前构建不符，程序会在写入新记录前停止。
读取冻结模型做独立评测不受此限制。评测会核对同一轮训练历次记录中的对手版本。
训练调用普通 `Step`，省去生成决策详情的开销。需要解释选招时仍可用
`StepVerbose`。评测程序按连续内存读取整行 logits，保留原来的双精度
归一化、合法动作掩码和采样顺序。两处优化都随构建生效。

宿主机上的浏览器和本地 PHP 服务也可以调用镜像里的 runner。脚本收到
`--mode` 时会把参数交给 runner，保留 worker 的标准输入。浏览器冒烟测试
需要本机的 Chromium，路径可通过 `CHROMIUM` 指定。

```bash
DUEL_AI_RUNNER="$PWD/$dgx" npm run smoke:browser
DUEL_AI_RUNNER="$PWD/$dgx" npm run local
```

## 测量

等其他耗时任务结束后，依次运行下面的命令。记分表
`scoreboard.jsonl` 每个对阵追加一行。各行包含双方决策时延、两座得分率、
胜平负、五类终局、候选方平均分差和墙钟时间。即时胜利也按终局盘面计算分差，
胜负始终取自引擎。区间用固定随机种子对整对发牌做 10,000 次 bootstrap，
每局胜、平、负分别记 1、0.5、0。

```bash
"$dgx" python -m tools.ai.ladder --jobs 16 baselines
"$dgx" python -m tools.ai.ladder benchmark --games 2048 --batch 256
"$dgx" python -m tools.ai.ladder --jobs 16 dry-run --games 128
```

- `baselines` 固定使用 `ladder-development` 的 764 个 root，范围为
  `[202612160000,202612160764)`，每个 root 交换座位。对局使用
  C++ runner 的语义 chance 流和独立策略流。任一归档参考值落在对应的
  95% 区间外时，保留结果并以非零状态退出。
- `benchmark` 分别预热随机策略和小网络，再从标准起点计时到每局合法终局。
  小网络使用单进程同步批推理，保留两个座位的决策、价值与动作对数概率。
  计时包括环境、输入、采样和轨迹生成，结果追加到 `benchmark.jsonl`。
- `dry-run` 比较两次采样的 `episodes.jsonl` 字节，逐步重放所有动作，
  核对每个座位的输入、合法动作与终局回报。每个座位沿自己的决策序列计算 GAE，
  即使连续行动也保留同一视角。只计算损失和梯度，检查参数没有变化。
  `dry-run.jsonl` 保存损失，`initial.ts` 只输出策略和价值，最后用它打满
  1,528 局 Greedy。重复空跑会替换本目录的初始模型和轨迹。
- 用 `"$dgx" python -m tools.ai.ladder evaluate /out/initial.ts` 可对任意
  同接口 TorchScript 依次评测 Random、Greedy、OneStep。可用
  `--previous /out/previous.ts` 追加上一个里程碑。固定根域不提供
  Validation 或 Test 参数。

## 人类校准

```bash
"$dgx" python -m tools.ai.ladder.calibration --corpus /corpus --jobs 16
```

使用本地 `live-corpus-v2` 的 `bc_train` 作为 Development。
在打开原始回放和样本前先按冻结清单筛选，排除 `bc_holdout`。
从回放重建可执行状态，逐决策检查它与冻结样本的行动方、完整信息张量、
合法动作和人类选择一致。统计全部样本及有多个合法选项的子集。
不把引擎自动补齐的动作和内部支付步骤算作人类决策。不更新模型。

阶梯评测为每组对手启动一个 runner。多线程按整对根动态领取任务，结果按根、
座位顺序写回。只有显式提供 `ladder_cpu_logits` 的无状态阶梯模型会共享只读
权重。旧模型和有局内状态的对手由各线程独立加载。并行评测和人类校准设置
`DUEL_BOT_SERIAL=1`，避免单局搜索再占用整机线程。单任务评测和本地 UI
保留原有的并行方式。

## S1 训练与恢复

先执行上面的构建，确认 [S0 验收记录](../../../docs/reports/ai-training/restart-log.md)。
正式训练与吞吐试跑使用独立种子和存档。两者都从标准开局走到终局。

```bash
dgx=tools/ai/run_ladder_dgx.sh
"$dgx" python -m unittest discover -s tools/ai/tests -p 'test_ladder*.py' -v
"$dgx" python -u -m tools.ai.ladder.train --pilot
"$dgx" python -u -m tools.ai.ladder.train --jobs 18
"$dgx" python -m tools.ai.ladder.replay 2026121700000 --actions
"$dgx" python -m tools.ai.ladder.audit 1 64
```

试跑在 `/s1/ppo-fixed/pilot` 更新两次，不写评测记分表。正式运行默认使用
`/s1/ppo-fixed`。旧目录 `/s1/ppo` 保留法令奖励结算修复前的错误轨迹，
仅用于复现。重复执行同一命令会从最近一次完整更新恢复模型、Adam、
历史池和下一个对局种子。评测中断时会检查初始权重并补齐未完成的对阵。
使用 `--directory /s1/<唯一运行名>` 可将新实验隔离，记分表通过目录末段区分运行。
重放命令从完成日志找到种子，重建所有 chance 结果，逐步检查合法集和终局标签。
`audit 1 64` 逐局重放第 1 至 64 次更新，核对每局对手、快照、种子、座位、
决策数与训练日志。输出按胜、平、负分别统计终局类型，方便检查获胜路线
是否单一。训练中对手池的统计与固定评测分开使用。

默认每次更新 2,560 局，收集约 20 万个学习方决策。GPU 处理 1,280 局当前模型
自博弈和 640 局历史对手。每 16 次更新存一份历史快照，从初始模型起保留，
每批最多 128 局等概率抽一份快照。CPU 并行跑 630 局 Greedy
（每批 8 局）和 10 局 OneStep（每批一局），整轮采样时使用同一版参数。
自博弈保留双座决策，其余对阵按种子
奇偶轮换学习方座位。只用学习方决策做 PPO。每次至少抽一局复核每个对手和
学习方座位的组合，更新前重新计算抽样决策的动作对数概率及价值。

策略只读取行动方的 1,236 维前缀和合法集。模型内部按行动方交换硬币及
影响力、调整冲突方向、缩放数值，并把可见材料放到固定位置。未知材料
依公开顺序填入空位，保留未知标记。TorchScript 接口继续接收 18,134 维。
PPO 沿各座位的决策序列计算 GAE，γ = 1，λ = 0.95。每批数据训练 4 轮，
每个小批量最多 4,096 条，clip 为 0.2，熵系数为 0.03，梯度范数上限 0.5。
Adam 学习率按已完成局数从 0.0003 线性衰减到 0.00003。

DGX 上使用 CUDA FP32、确定性算子和融合 Adam。GPU 交错推进三组独立的
自博弈或历史对手批次，缓存已经转换的学习方输入。各批次保留原始行数。
CPU 端在固定 GB10 镜像和 `--jobs` 至少为 8 时启动两个调度进程，平分指定
数量的规则搜索线程。多行推理按固定顺序合批，单行单独执行，softmax 保留
原始合法集宽度。观测通过共享内存返回。若规则对手尚未结束，先整理已完成的
神经对局，按局计算 GAE。所有对局结束后，按种子和行动顺序合并两部分，
统一合法动作的填充宽度，再计算整批统计量。

策略的输出仍覆盖 4,512 个动作。固定镜像在 GB10 上对完整的 4,096 行 PPO
小批量仅计算合法列，沿用原矩阵乘法的 FP32 累加顺序。运行前核对合法序列，
并用独立随机流核对输出和梯度的原始字节。运行环境或校验不匹配时以及尾批
均使用原有稠密计算。采样和 PPO 复用同一条 CUDA 侧流录制计算图，避免按更新
重复预留临时缓冲。PPO 每次更新只录制当次的图，完成后复用显存池。图只重放
固定形状的运算，随机排列、梯度裁剪和 Adam 仍逐步执行。复现训练时应固定
批大小、精度和种子。

启动时输出 CUDA 设备、可用内存、总内存和请求的 CPU 并行数。每轮日志的
`cuda_peak_bytes` 是活跃张量的分配峰值，`cuda_reserved_peak_bytes`
是 PyTorch 分配器含缓存的保留峰值。后者从 S1 内存复核起记录。
在 CUDA 上整理大批特征时，两块连续存储的容量按 8,192 行取整。
这样，游戏长度略有变化时可复用原缓存，模型仍只读取实际的决策行。
GB10 使用统一内存，
大批量读取回放后系统文件缓存也会影响 CUDA 可分配的内存。可在训练前用
`"$dgx" python -c 'import torch; print(torch.cuda.mem_get_info(), torch.ones(1, device="cuda"))'`
检查分配。

测量整轮吞吐时，先确保机器空闲，在另一终端采样 GPU 利用率。在新的目录中
运行 `--pilot --directory /s1/<运行名>`，避免从已完成的两轮试跑恢复。
以 `updates.jsonl` 中的 `recorded_at` 和各阶段耗时区分 GPU 批推理、
等待规则对手和 PPO 更新。`neural_seconds` 从发布权重计至神经采样结束，
包含在 `rollout_seconds` 内。差值包含等待、提前打包和接收规则对局的
重叠时间。`optimization_seconds` 包括余下的打包、核对与 PPO 更新。
对照时同时核对总耗时和同一版策略的轨迹。

```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,clocks.current.sm,temperature.gpu \
  --format=csv,noheader,nounits -lms 250
```

在更新 0、每 64 次更新和 200 万局检查点暂停训练。每个对手 764 对，
交换座位，统一追加到 `/out/scoreboard.jsonl`。S1 没有上一阶段的已训练模型，
后续可用 `--previous` 指定。一旦对固定对手的得分率超过 0.85，保留该对手
用于回归检查，另加对上一次评测模型的配对对局。曲线中 `Previous` 随每个
检查点滚动，原始记录保存实际文件名。若 Greedy 的配对得分率下界大于 0.5、双方座位
均至少 0.5 且对 Random 至少 0.95，程序会停下，留给终局分布核验、强策略
规则差分及启发式调权。200 万局时也会停下检查曲线。训练中对手得分只供
诊断，晋级要看固定根上的独立评测。

| 文件 | 内容 |
| --- | --- |
| `updates.jsonl` | 采样局数、双方决策数、终局分布、耗时、PPO 统计 |
| `episodes/<更新序号>.jsonl` | 每局的完整动作序列、终局回报、对手及座位 |
| `latest.pt`、`history-*.pt` | 可恢复的最近一次更新和冻结历史池 |
| `actor-*.ts`、`scores.svg` | 评测用模型和配对得分率曲线，含 95% 区间 |

### S1 强策略规则差分

通过配对门槛并检查终局分布后，令 `actor` 指向通过的容器内
`/s1/ppo-fixed/actor-*.ts`。使用 S0 相同的种子和座位，单独保存强策略的轨迹和失败。

```bash
"$dgx" python tools/ai/run_rule_diff.py --checkpoint "$actor" \
  --seed-start 10000 --seed-end 10255 --seat both --jobs 14 \
  --artifact-dir /s1/final-failures --corpus-dir /s1/final-replays \
  > artifacts/restart-s1/final.json
```

两席均按策略概率抽样，交换座位时交换各自的随机数流。PHP 记录发牌和后续
随机事件，C++ 同步推进，模型只获得当前行动者的信息张量和合法动作。
录制时先比较两端状态，再检查合法集，便于定位第一处差异。
生成一局后，重新初始化两端，按原差分门禁逐步核对座位视图、合法动作、
状态、随机事件游标和终局。未带 `--checkpoint` 时仍使用原有随机策略。

### S1 通过后的规则对手调权

在训练停止、强策略差分通过之后单独运行。沿用上一步的 `actor`。

```bash
"$dgx" python -u -m tools.ai.ladder.tune --jobs 18 --actor "$actor"
```

进程内隐藏 CUDA，使用 18 个独立的 CPU 进程，单局关闭 bot 内部并行。
使用 [Hansen 的 CMA-ES 教程附录 A](https://arxiv.org/pdf/1604.00772#page=29)
中的正权重更新，在 11 个非终局模块的对数倍率上做全协方差搜索。起点是
原 Greedy 的单位倍率，初始步长 1.25。实际对局使用 0.001 到 8 倍的整数
千分值。保留原有战术优先级、终局常量及两个固定 bot 的标识。

每代 12 组权重，对相同的 64 个新种子换座。对手从单位倍率和历代本代第一名
中轮流洗牌抽取。20 代共 30,720 局，起始种子 2027121700000。再用
2027122700000 起的 256 对新种子比较各代第一名、最后的均值和单位倍率。
从调出的版本中选择得分最高者。每次对阵的两个座位独立从同一初始种子开局。
调权和筛选都不读取 Development、Validation 或 Test 的根。

各代对手、权重和逐座结果保存在 `/s1/tuning/generation-*.json`。复跑会核对并
复用已完成的整代。筛选记录为 `selection.json`，选中的版本为 `champion.json`。
最后在固定 Development 上分别评测新对手对 Random、Greedy、OneStep 以及
里程碑模型对新对手，追加到同一份记分表。判断强弱只看独立评测。

训练、独立评测和审计都可用 `--tuned s1` 复用第 18 代选出的权重。
2026 年 12 月 20 日修复暗牌位置泄漏后，同一时代的未知建筑、议员和
大神庙会一起分配到未知牌位。Greedy、OneStep、Strategist 及调权版
的策略标识都已更新。TunedGreedy 从 `ea6b0696d9072230` 变为
`09a26c5d296645ef`。检查第 704 轮的冻结存档时，仍按当时的对手版本验证。
若用 `--tuned /s1/tuning/champion.json` 指定文件，文件中的基础策略和
调权策略标识需与当前构建匹配，旧版文件会被拒绝。启用时，
每批 640 局规则对手分成 316 局原 Greedy、314 局调权版本和 10 局 OneStep。
评测增加独立的 TunedGreedy 行。每个对手都覆盖两席，恢复存档时必须沿用
同一组权重。不带该参数时保留 S1 原始配比。

## S2 从 S1 里程碑续训

保留原记分表和 `/s1/ppo-fixed`。入口会核对 S1 导出模型的 SHA256、
固定对手的策略标识、Development 根与配对结果。它从 S1 的 `latest.pt`
读取学习器和 Adam，并核对模型、最后的历史快照与导出权重一致。

```bash
dgx=tools/ai/run_ladder_dgx.sh
export DUEL_DGX_CPUSET=0-3,5-13,15-19
"$dgx" python -m unittest -v tools.ai.tests.test_ladder_s2
"$dgx" python -u -m tools.ai.ladder.train --stage S2 --jobs 18
```

本机有 20 核。上述 `DUEL_DGX_CPUSET` 让训练、评测和复核容器共用指定的
18 个核心。需留出 6 核时可设为 `0-3,5-8,10-12,15-17` 并使用 `--jobs 14`。
其他机器可按实际 CPU 编号指定集合，未设置时使用 Docker 自身的 CPU 分配。

S2 在 `/s2/ppo-s2` 单独记录新增的更新、轨迹和快照，原 S1 目录保留不变。
中断后用同一命令恢复。局数、学习方决策数、优化器步数和更新编号累计，
第 193 次更新从种子 2026122191520 开始，历史池包含从 0 到 192 的
13 份 S1 快照。学习率沿用 S1 的线性衰减，到更新 384（累计 983,040 局）
为止。从更新 385 起将原曲线的值减半，仍设 `3e-5` 下限。
S2 自动启用上述 TunedGreedy 配比。训练仍从标准开局走到终局。

每 64 次更新在相同的 764 对 Development 根上分别评测 Random、Greedy、
OneStep、TunedGreedy 和固定 S1 里程碑。首次评测时，S1 同时是上一个版本。
之后另测最近一次评测的模型，记为 `Previous`。每组 1,528 局，结果追加到
`/out/scoreboard.jsonl` 中的 `stage=S2` 行。曲线为 `/s2/ppo-s2/scores.svg`。
每组原始配对对局另存到 `/s2/ppo-s2/evaluations/<更新编号>-<对手>.jsonl.gz`，
路径见记分表的 `games_path`。本次运行从更新 384 开始保存。
按 `root_seed` 和 `candidate_seat` 对齐不同版本即可复盘胜负变化。
重新计算已有行的得分与区间可以直接读取这些文件。

```bash
"$dgx" python -c 'import gzip, json
from tools.ai.ladder.evaluation import ROOTS, summarize
with gzip.open("/s2/ppo-s2/evaluations/00384-OneStep.jsonl.gz", "rt") as games:
    print(summarize(list(map(json.loads, games)), ROOTS))'
```

通过要求为 OneStep 配对 95% 区间下界严格大于 0.5，两个座位各至少 0.5，
Random 得分率至少 0.95，Greedy 至少达到 S1 的 856 / 1,528。比较使用原始
得分。达到数值条件后暂停，检查终局类型与获胜路线。累计 1,000 万局时
额外评测一次，OneStep 低于 0.45 时触发止损，否则按得分曲线复核。
所有评测仅使用 Development。

按累计更新编号审计，以下两条命令分别核对 S2 的首个完整评测区间与首局。
并行审计按更新分配任务，逐局检查机会抽取和合法动作，并核对上一条更新的
累计数。省略 `--jobs` 可用单进程 Python 回放独立交叉检查。

```bash
"$dgx" python -m tools.ai.ladder.audit --stage S2 --jobs 18 193 256
"$dgx" python -m tools.ai.ladder.replay --directory /s2/ppo-s2 2026122191520 --actions
```

### S2 终局辅助头

[补充规格](../../../docs/specs/ai-training/2026-12-18-s2-terminal-auxiliary-heads.md)。
正式命令默认使用五类终局和全局分差。两项开关彼此独立，轨迹始终记录原始五种原因和真实分差。

- `TerminalHeads(seat_outcomes=True)` 将四种胜负各拆成行动方胜和负，平局独立。
- `TerminalHeads(scoring_margin=True)` 只对民事与计分平局监督分差，保留原小批次分母。
  PPO 的 `margin_valid_rows` 和 `margin_valid_fraction` 按决策行计数。
  `margin_valid_ce` 只对有效行求平均，无有效行时写入 `null`。

下例只读加载实验起点或该组的断点。历史池固定到 592，开关决定独立目录
`/s2/experiments/terminal-heads-602/{five,nine}-{all,scoring}/`。

```python
from pathlib import Path
from tools.ai.ladder.train import Schedule
from tools.ai.ladder.terminal_heads import TerminalHeads
from tools.ai.ladder.terminal_trial import TerminalTrial

schedule = Schedule.for_s2(Path("/out/scoreboard.jsonl"))
trial = TerminalTrial(TerminalHeads(seat_outcomes=False, scoring_margin=True))
model, adam, row, history = trial.restore(schedule, "cuda")
```

实验存档使用 `trial.checkpoint(schedule, model, adam, row)`。正式恢复入口拒绝实验断点。
以下命令仅执行测试，不进入正式训练。

```bash
tools/ai/run_ladder_dgx.sh python -B -m unittest -v tools.ai.tests.test_ladder_terminal_heads
tools/ai/run_ladder_dgx.sh python -B -m unittest discover -v -s tools/ai/tests -p 'test_ladder*.py'
```

## S3a 冻结 704 的搜索评测

沿用[搜索规格](../../../docs/specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md#s3搜索反哺)。
`tools.ai.ladder.s3a` 读取原 704，在内存中核对导出、断点、历史权重和里程碑。
各阶段只写独立的 `/out`，已存在的阶段目录会阻止覆盖。复现时应使用新的输出目录。
不要传给训练入口或写回原记分表。

```bash
dgx=tools/ai/run_ladder_dgx.sh
export DUEL_DGX_CPUSET=0-3,5-13,15-19
export DUEL_DGX_OUTPUT_DIR="$PWD/artifacts/restart-s3"
sha256sum --quiet -c artifacts/restart-s1/milestone.sha256 artifacts/restart-s2/milestone.sha256 \
  artifacts/restart-s2/resume-602-b3d8930/frozen-704.sha256
"$dgx" build
"$dgx" ctest --test-dir /workspace/build --no-tests=error -R '^duel_ladder_search_test$' --output-on-failure
"$dgx" python -B -m unittest -v tools.ai.tests.test_ladder_s3a
"$dgx" ctest --test-dir /workspace/build --no-tests=error --parallel 4 --output-on-failure
"$dgx" python -B -m unittest discover -v -s tools/ai/tests -p 'test_ladder*.py'
"$dgx" python -B -u -m tools.ai.ladder.s3a verify
```

`verify` 重放 64 局，逐根对照旧信念采样器，复跑比对轨迹，再关搜索与 704 导出对照。
确认检查通过、CPU 和 GPU 空闲后，再单独执行一次吞吐验收。

```bash
"$dgx" python -B -u -m tools.ai.ladder.s3a throughput
```

双边搜索按 192、384、512 的顺序选批宽，锁定后热身 128 局，连续计时三轮各 512 局。
查看 `pilot/throughput/result.json`。只有 `passed` 为真才能依次执行以下命令。
其他重任务与测量重叠时，这份计时不能用于验收。

```bash
"$dgx" python -B -u -m tools.ai.ladder.s3a evaluate
"$dgx" python -B -u -m tools.ai.ladder.s3a diagnose
```

- `evaluations/search-bare/` 比较同一份 704 权重的两种走法，共 764 个 Development 开局换座。
  两组 `*-strategist/` 只用前 64 个开局，报告同开局、同席差值，不参与晋级。
- 每组的 `games.jsonl` 按局保存真实机会与行动、根统计和模拟。局内 `rows` 按决策顺序排列，
  `trials` 按模拟序号排列，每项依次为世界下标、路径动作、选择深度、停止原因
  （0 终局、1 一步胜、2 新节点、3 深度上限）、估值席位、回报及可选抽检叶 logits。
  `target`、`N` 和实际 `action` 含义各异。强制和一步胜根均无模拟。
- `timing.jsonl` 与 `run.json` 分别记录逐局计时和整组吞吐。`queue_ns` 是各行从就绪到
  本批开始打包的等待总和，除以 `queued_rows` 得到均值。与工作线程耗时重叠。
  `audit.json` 记录独立重放、抽检和轨迹摘要。每组评测另存 `paired.json`。
- `diagnosis/` 保留旧题来源哈希、每次实走、逐题统计和主比较的收尾机会。
  每题的 32 次重复共享开局，两面共用策略随机字。诊断结束即停，S3b 另行评审。

## S3b 搜索训练与纯 PPO 对照

按[训练方案](../../../docs/specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md#s3b-搜索训练与纯-ppo-对照)
从只读 704 分出两组。首轮已在评审点停止，详见[运行记录](../../../docs/reports/ai-training/restart-log.md#s3b-搜索训练与纯-ppo-对照)。
在保留首轮产物的机器上，只读核验用下面的命令。耗时取决于磁盘读取速度。

```sh
(cd artifacts/restart-s3/s3b && sha256sum --quiet -c evidence.sha256)
```

以下是新运行的完整顺序。先核对 S1、S2 里程碑和 S3a 证据。沿用上文的 Release 构建、
DGX 容器与独立输出目录。小试目录须为新路径，正式两组使用同一份小试证明。

```sh
export DUEL_DGX_OUTPUT_DIR="$PWD/artifacts/restart-s3"
export DUEL_DGX_CPUSET=0-3,5-13,15-19
dgx=tools/ai/run_ladder_dgx.sh
pilot=/out/s3b/checks/pilot-03
"$dgx" python -B -m tools.ai.ladder.s3b pilot --pilot "$pilot"
"$dgx" python -B -m tools.ai.ladder.s3b audit --pilot "$pilot" --jobs 2
```

小试分别检查两组从第一批恢复后，第二批的逐局轨迹、权重和 Adam 是否与连续运行一致。
完整测试通过且机器空闲后按下面顺序执行。一组达到终点并正常退出后再启动下一组。

```sh
"$dgx" python -B -m tools.ai.ladder.s3b search --pilot "$pilot"
"$dgx" python -B -m tools.ai.ladder.s3b ppo --pilot "$pilot"
"$dgx" python -B -m tools.ai.ladder.s3b lock
"$dgx" python -B -m tools.ai.ladder.s3b speed
```

- 输出位于 `$DUEL_DGX_OUTPUT_DIR/s3b`。训练时创建其中的空文件 `pause` 可在完整批次
  边界暂停。协调好空档后移走该文件，重新执行相应组的命令即可续跑。不要重建小试。
- 每组的五位数字目录是完整更新。轨迹、模型、优化器和每十六次追加的历史快照写完后
  一起发布。异常中断的 `.pending-*` 保留现场，不计入进度。若检测到外部负载平均超过
  4 核，保留 `.loaded-*` 并停止。空闲后重跑同一批，核对轨迹、权重和 Adam 再计时。
- `review/locked.json` 记录搜索组终点、纯 PPO 等局数和等时间终点及跨过预算的时差。
  `speed` 单独复测搜索组终点的双边搜索吞吐。此后不用独占机器，复核与评测可按负载调低
  `--jobs`。重放失败先检查原始分片，保留失败记录，不继续判定。
- `speed` 和 `transfer` 会新建各自的输出目录。下方命令会写复核结果，勿对已归档的
  首轮目录重复执行。首轮锁定后补齐了断点校验对 `terminal_heads.py` 的覆盖，修正了
  可选分差头的统计和批量采样接口对错误参数的处理。原运行保留当时的源码清单，
  旧断点与新训练代码不混用。

```sh
"$dgx" python -B -m tools.ai.ladder.s3b verify-speed
"$dgx" python -B -m tools.ai.ladder.s3b audit --jobs 12
"$dgx" python -B -m tools.ai.ladder.s3b evaluate --jobs 18
"$dgx" python -B -m tools.ai.ladder.s3b review --jobs 12
"$dgx" python -B -m tools.ai.ladder.s3b transfer --jobs 12
```

`audit` 独立重放训练轨迹并核对搜索目标和实际送入优化器的各列。`review` 逐局复算
Development 动作、统计和配对差值，逐题计算裸网络概率，结果在 `review/result.json`。
`transfer` 从独立发牌取 512 局，只比较最后一批的教师、监督分布和学生，不更新权重。
它的两个防守指标只统计至少有一种安全弃法和一种可被对手按所定义的短路线取胜的弃法，
且弃牌后直接交给对方决策的局面。这里的安全仅针对指定短路线。


## S3b 补充实验，冻结 704 识别政治连招

[实验规格](../../../docs/specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md#s3b-补充实验-识别对手的政治连招)
只比较两种搜索。`search` 沿用原 S3a，`political` 额外检查对手第一次非强制选择时的
公开议员胜线。`political_uncached` 只检验缓存等价性。Greedy、OneStep 只在实局行动。
模型、训练及记分表全程只读。使用独立的空目录，已归档的结果保留在原处。

```bash
dgx=tools/ai/run_ladder_dgx.sh
export DUEL_DGX_CPUSET=0-3,5-13,15-19
export DUEL_DGX_OUTPUT_DIR="$PWD/artifacts/restart-s3/political-reply"
"$dgx" build
"$dgx" ctest --test-dir /workspace/build --no-tests=error -R '^duel_ladder_search_test$' --output-on-failure
"$dgx" python -B -m unittest -v tools.ai.tests.test_ladder_political_reply
"$dgx" ctest --test-dir /workspace/build --no-tests=error --parallel 4 --output-on-failure
"$dgx" env DUEL_BOT_SERIAL=1 python -B -m unittest discover -v -s tools/ai/tests -p 'test_ladder*.py'
"$dgx" python -B -u -m tools.ai.ladder.political_reply verify
```

`verify` 用同一组 64 局检查逐步重现、裸网络导出和缓存。若已在改动前保留
`checks/legacy/games.jsonl`，也逐字节比对原版轨迹。确认主机空闲后单独运行 `speed`，
每组先核对快速路径，再热身 128 局，连续计时三批各 512 局。`speed` 结束即可释放机器。
之后执行 `audit-speed`，独立重放每次命中的胜线，复核超限和抽样的其他分支。

```bash
"$dgx" python -B -u -m tools.ai.ladder.political_reply speed
"$dgx" python -B -u -m tools.ai.ladder.political_reply audit-speed
"$dgx" python -B -u -m tools.ai.ladder.political_reply source
"$dgx" python -B -u -m tools.ai.ladder.political_reply probe
```

`source` 只从裸网络的实局前缀出题，所有答案锁定在 `source/questions.json`。
`probe` 按原发牌配对重采样，主结论在 `probe/result.json`。`probe/actions.jsonl`
按题号、重复号和组别记录每个危险动作的访问、分数、概率与反击。
`rows.jsonl` 的 `trials` 沿用原布局，停止原因 4 表示已证明的政治反击。
实验组每次模拟对应一个 `replies` 项，未触发时为空，字段按
[Check](political_reply/audit.py) 的顺序排列。深度只计有多个合法动作的选择。

旧题独立诊断。首条命令只在宿主机读取已核验的历史文件，导出诊断前缀，不读取新题。
无论旧题表现如何，只有前置检查和主指标均通过才可执行 `evaluate`。

```bash
python3 -B tools/ai/ladder/political_reply/archive.py
"$dgx" python -B -u -m tools.ai.ladder.political_reply diagnose
"$dgx" python -B -u -m tools.ai.ladder.political_reply evaluate
```

`matches/result.json` 按对手单列配对得分差、终局分布和可一步兑现的科学与军事机会。
核对结果后停在 S3b 评审点。

## S3b 学生拟合，冻结教师与新发牌

[学生拟合规格](../../../docs/specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md#s3b-学生拟合实验)
固定使用 704 加 `political` 生成一次样本。教师、历史快照和正式记分表只读。
四组均训练四个头，仅改变损失能否更新共享主干。每组从 704 的可训练副本和空 Adam
开始，按三份相同的逐批排列配对。正式 S3b 仍停在评审点。

下面是独立复现的次序。使用新的输出目录，不在已封存的目录重跑。构建目录也可通过
`DUEL_DGX_BUILD_DIR` 独立指定。仓库已有 S1、S2 及冻结 704 的完整本地存档是前提。

```bash
set -e
dgx=tools/ai/run_ladder_dgx.sh
stage=tools.ai.ladder.student_fit
export DUEL_DGX_CPUSET=0-3,5-13,15-19
export DUEL_DGX_OUTPUT_DIR="$PWD/artifacts/restart-s3/student-fit-reproduction"
"$dgx" build
"$dgx" python -B -m unittest -v tools.ai.tests.test_ladder_student_fit tools.ai.tests.test_ladder_s3b.NativeTest
"$dgx" ctest --test-dir /workspace/build --no-tests=error --parallel 4 --output-on-failure
"$dgx" env DUEL_BOT_SERIAL=1 python -B -m unittest discover -v -s tools/ai/tests -p 'test_ladder*.py'
"$dgx" python -B -u -m "$stage" pilot-data
"$dgx" python -B -u -m "$stage" pilot-audit --jobs 2
"$dgx" python -B -u -m "$stage" pilot-fit
```

`pilot-fit` 的恢复检查在新进程执行。核对全共享第一批与原优化器相同，且四组恢复
第二批后模型、Adam、逐步损失和排列均与连续运行相同。小试数据不进入后续更新。
发牌区间与旧训练、保留区间和旧实验完成核对后，按以下次序运行。

```bash
"$dgx" python -B -u -m "$stage" collect
"$dgx" python -B -u -m "$stage" audit --jobs 10
"$dgx" python -B -u -m "$stage" fit
"$dgx" python -B -u -m "$stage" review --jobs 10
"$dgx" python -B -u -m "$stage" verify
```

- `collect` 写入拟合 16 批、留出 4 批，每批 2,560 局。每个分片的 `games.jsonl`
  保留实局轨迹和搜索证据，`arrays.npy` 依次存储各分组的六个 NumPy 数组，
  `batch.json` 记录顺序、摘要和资源。按实际步号跳过机会及非学习席后，顺序对应学习行。
- `audit` 先重放全部对局，核对教师分数和价值、学习数组与政治证明，再写
  `data/locked.json`。跨集合的实际输入重复掩码仅供事后统计。
- `fit` 只打开拟合分片。一次加载一批，顺序执行 12 个独立优化器。
  每个 `students/<组别>/<重复>/<批号>/` 包含 `state.pt`、`orders.npy` 和
  `step.json`，后者含上一步摘要。若采集或拟合意外中断，保留未完成目录，
  确认没有数值或信息边界问题后可用同命令从已发布的完整批次继续。
- `review` 要求全部终点锁定后才提取公开防守题并计分。查看 `review/result.json`
  中的 `held.intervals`、`held.decision` 和两侧的 `politics`。普通决策为
  `search`，排除与拟合输入重合的留出普通决策为 `novel`。
  `verify` 再用完整动作掩码导出、原始样本与逐局直接重采样核验，写入
  `review/verified.json`。重复只反映小批顺序变化。结果不能推断整局强度。

## S3b 采集复现与测速

这一入口只重放冻结 704 已用过的训练批。每批 2,560 局，`search` 对应 S3b 的第
705 批，`political` 对应学生拟合集的第 1 批。它只读 S1、S2 和 704 的权重，
不更新参数，不访问留出局或评测集。每次在指定输出目录下新建 `collector-<时间戳>`。
构建完成、其他重任务结束后，在 GB10 上运行。

```bash
export DUEL_DGX_CPUSET=0-3,5-13,15-19
export DUEL_DGX_OUTPUT_DIR="$PWD/artifacts/restart-s3/efficiency"
dgx=tools/ai/run_ladder_dgx.sh
"$dgx" build
bench=tools.ai.ladder.s3b.benchmark
"$dgx" env NUMPY_MADVISE_HUGEPAGE=0 python -B -u -m "$bench" --teacher search --repeats 5
"$dgx" env NUMPY_MADVISE_HUGEPAGE=0 python -B -u -m "$bench" --teacher political --repeats 0
```

- `serial` 使用当前代码的同步调度和 64 个 CUDA 图。默认与 `overlap` 对照，后者
  在一组等待 GPU 时推进另一组。两组共用最多 18 个 CPU 工作线程，保留每次推理的
  行序和宽度。GB10 的 FP32 环境默认采用后者。只为当前网络按实际出现的批宽缓存
  最多 512 个图，每个宽度第 8 次出现才建图。每个历史对手仍最多 64 个图。
  `--variants overlap64 overlap` 增加只重叠、保留 64 个图的对照。
  三种调度都要匹配旧轨迹和逐分组的六列数组摘要，任何一列不一致即停。
- 另加 `--variants overlap64 overlap merged merged16` 可检查两种历史合批。它们按历史版本
  分开推理，当前网络负责所有搜索叶子，单次最多 512 行。`merged16` 将各版历史请求
  攒到 16 行，所有对局都在等待时排空尾组。改变批宽可能改变 FP32 舍入和选着，
  这两个选项只供测速，分别记录 `matches_archive`，不可用于续接原实验。
- 第 0 轮含首次建图，后续轮次交替正反顺序。每个 `result.json` 的 `wall_ns`
  包含采集、数组组装、摘要、轨迹落盘和同步。`seconds` 扣除数组摘要时间，与 S3b
  采集口径一致。CPU、CUDA 和排队计时可重叠，不相加。多调度共用进程时内存峰值
  包含已驻留的其他缓存。`latency_ms` 和 `snapshot_latency_ms` 分别记录全体决策
  和各历史对手的 P50、P95、P99。其他任务平均占用超过 4 核会中止测速并保留现场。
- 上述命令仅在计时进程内关闭 NumPy 的透明大页申请，避免多个大数组分配受内存整理
  干扰。支持 Linux PSI 时，`machine.psi_full_us` 记录这段时间的系统内存完全停顿微秒数。
- `run.json` 保存构建、源文件、权重与归档摘要。`--repeats 0` 只做一次冷态核对。
  采集速率不含优化、模型存档或评测。训练源码清单已包含 `s3b/dispatch.py`，
  直接用新代码续写旧断点会触发源码一致性检查。

## 从 PPO 1289 继续

[本轮规格](../../../docs/specs/ai-training/2026-12-16-restart-fast-selfplay-ladder.md#s3b-从-ppo-1289-继续)
固定使用原 S3b 等时间对照的裸网络。需保留 S1、S2、原 S3b 证据和 Development
诊断题。使用同一份 GB10 构建、18 核和 Strategist v9。新输出写到
`artifacts/restart-s3/ppo-1289/`，原记分表、704 和 1289 均只读。

在仓库根目录设置环境。先指定已构建的 `DUEL_DGX_BUILD_DIR`，运行中保持不变。

```bash
export DUEL_DGX_CPUSET=0-3,5-13,15-19
export DUEL_DGX_OUTPUT_DIR="$PWD/artifacts/restart-s3"
run_growth() { tools/ai/run_ladder_dgx.sh python -B -u -m tools.ai.ladder.ppo_growth "$@"; }
run_growth pilot
run_growth play
run_growth online
run_growth questions
run_growth verify --arm online
```

- `pilot` 和 `questions` 各自创建新目录，只执行一次。`play` 可从第一组未完成的
  比赛继续。`online` 重放已结束的组，打印 `partial review` 时还需等剩余组完成后重跑。
  只有 12,608 局全部复核且固定题验证完成，才能进入纯 PPO 续训。
- 两组按顺序单独执行下列命令。先设 `arm=control`，完成评审和核验后再设
  `arm=senate`。两组均从 1289 起跑。参院组只增加行动方和对手的六厅控制标记
  及控制数量，共 26 列。其余权重、历史和原有 Adam 状态均按同一方法恢复。

```bash
arm=control
run_growth prefix --arm "$arm"
run_growth train --arm "$arm"
run_growth audit --arm "$arm" --jobs 12
run_growth evaluate --arm "$arm" --jobs 18
run_growth review --arm "$arm" --jobs 12
run_growth verify --arm "$arm"
```

- `prefix` 和 `train` 需独占计时窗口，分别启动进程。`prefix` 重算 1290、1291。
  `train` 从 1290 的存档复算 1291，核对轨迹、模型和 Adam 后，从已验证的 1291
  继续到 1417。重复批与预热不计入 128 批。计时到此结束。
- 如需在批间暂停，在 `ppo-1289/` 下放置 `pause` 文件。撤销暂停后重新执行中断的命令。
  若外部 CPU 超过 4 核，保留 `.loaded-*`，待空闲重跑，结果必须与原批一致。
  不移动、删除或改写编号存档、合同或复跑证据。
- `audit` 重放每批并验证导出。`evaluate` 仅用 CPU 对局，`review` 逐动作核对，
  复测固定题并给出成对比较。`verify` 直接从原始轨迹复算比分、政治失利和区间，
  输出 `verified.json`。两组证据各自保存在同名目录。评审结果不自动替换正式模型。

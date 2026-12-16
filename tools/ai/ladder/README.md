# S0 无搜索自博弈

在 ARM64 DGX Spark 的仓库根目录运行。脚本使用本地工作区和
`seven-wonders-duel-dgx:25.11-v1`，无需宿主 Python 虚拟环境。
默认将 `/tmp/seven-wonders-duel-dgx` 挂到 `/workspace/build`，
将 `artifacts/restart-s0` 挂到 `/out`。可分别设置
`DUEL_DGX_BUILD_DIR` 与 `DUEL_DGX_OUTPUT_DIR` 指向其他绝对路径。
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

多进程评测和人类校准在子进程内设置 `DUEL_BOT_SERIAL=1`，让每个进程
独自评估一局中的候选动作，避免每个进程再创建整机数量的线程。内置策略的
计算顺序按动作索引固定。单进程评测和本地 UI 默认保留原有的并行方式。

# Rapid v38：末段条件信念 MCCFR 资格

状态：**CLOSED / INVALID (RUNTIME)**。

## INVALID-1 与冻结窄修

首次正式资格从 clean source `7fc28d6`、固定 image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`
启动。该实现把三个 seed solver 串行放在同一 root process；首 root 在冻结的 60 秒
内没有返回，hard timeout 后命令以 `real 61.13 s`、
`v38 runner exceeded the qualification hard timeout` 退出。没有返回或解析任何 policy，
没有生成 report，scratch/runner 均已清理，空 artifact root 为 mode `0700`；因此这是纯
runtime INVALID，不是 stability/effect NO-GO。

在不查看 teacher policy 的前提下冻结一次窄工程修复：每个 one-root process 内三个
独立 seed solver 以 `seed_workers=3` 并行；每次 repetition 的首 root 独占运行并保留
`<60 s` 门，首 root 通过后其余 one-root subprocess 以 `root_workers=4` 并行。结果仍按
下表冻结 identity 排序，solver state、RNG seed、25k/50k checkpoints、simple average、
16 worlds、所有门槛和全局 `<600 s` 均不变。这个调度只利用 DGX Spark CPU 并行度，
不共享 solver state、不改变任何策略计算；下一次 clean run 是同一资格的唯一允许重跑。

唯一允许的 clean rerun 从 `b685cd5` 启动。`seed_workers=3` 已生效，但首 root
仍在 hard timeout 前没有返回；命令以 `real 62.31 s` 和同一 timeout 错误退出。
`root_workers=4` 阶段因此从未启动，仍没有返回或解析任何 policy。scratch/runner 清理、
空 artifact root mode `0700` 和禁止输入隔离均通过。由于同一冻结 teacher 在允许的窄
调度修复后仍无法满足首 root `<60 s`，v38 以 runtime INVALID 关闭；不能据此声称
teacher 无效。任何减少 worlds/iterations、改变 source depth/solver 或放宽时限的尝试
都必须成为新的预注册假设。

## 独立假设与已关闭路线

v34/v37 已分别关闭 frozen v6 direct terminal continuation 与“两次真实 OneStep
decision + v6 terminal”在旧 g1–g4 pair 上的固定 KL tilt；v21 关闭旧 self-play search
visits 的 structured residual。v38 不再使用 OneStep、v6 terminal return、旧 visit target
或 source outcome 产生 teacher，而是在已有对局的末段公开/私有边界上定义固定
16-world 条件经验信念游戏，并用 OpenSpiel External-Sampling MCCFR 从真实规则终局
反事实采样产生根策略。

本票只做 12-root solver 资格：判断新 teacher 是否在 `<600 s` 内收敛到跨 seed 稳定、
且不同于 source v6 visits 的根策略。它不训练参数、不生成 bundle/candidate、不读取任何
fresh strength root。资格 GO 只授权另立的 cross-root extraction + neural residual
Development；后者仍需独立 GO 和 fresh double-seat strength 才能成为 Rapid Seed。

## Outcome-free 工程资格与冻结选择

在读取任何 terminal return、source outcome、OneStep、v6 logits/value 或旧 effect
payload 前，扫描既有 512 pairs 得到：

- 最后 branching decision 的 public age 为 age 2 `39`、age 3 `473`；
- `488/512` games 的最后 branching decision 已是 source transcript 最后 decision；
- 以 SHA256 domain `rapid-v38-late-cfr-feasibility-v1` 每个
  partition×generation 选 4 个、共 48 roots，16 个等距 belief bins 均得到 16 个不同
  world；因此真实 compatible domain 可能大于 16，不能声称全局 information-set closed；
- 单 root tree-count 显示最后 branching 太浅；倒数第 3 个 branching 的 12-cell 样本仅
  `1/12` 在 200,000 cached nodes 内，倒数第 2 个也仅 `3/12`。因此 v38 必须 lazy
  transition + external sampling，禁止构建完整 cached tree。

资格 root 对每个 partition×generation 复用上述 outcome-free domain，按

```text
SHA256("rapid-v38-late-cfr-feasibility-v1:{partition}:{generation}:{pair_index}")
```

排序取第一个 pair；如果该 pair 少于两个 branching decisions 则 INVALID，不得换 pair。
随后固定取 source transcript 的倒数第 2 个 branching decision。冻结 identities：

| Partition | g1 | g2 | g3 | g4 |
| --- | ---: | ---: | ---: | ---: |
| update | 54 | 53 | 85 | 0 |
| control | 99 | 36 | 20 | 31 |
| audit | 38 | 12 | 51 | 55 |

12-root identity SHA256 为
`b5cc69445f09087e4f6d6423ff47ef30aabb2ba4d1ee6e8b91bb5c94d28451ee`；
outcome-free replay 显示 actor `0/1 = 6/6`。这些值只冻结 source boundary 与运行规模，
没有读取 terminal reward 或 teacher policy。

## 冻结输入与禁止项

允许读取：

- g1–g4 self-play raw transcript/shard/manifest，semantic SHA256 依次为
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`、
  `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`、
  `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`、
  `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`；
- v15 pair split semantic/file SHA256
  `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` /
  `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f`；
- source row information tensor、legal actions、256 search visits 与 chosen action，只作
  parent behavior comparison，不作 root/endpoint 选择。

禁止读取 source/BGA terminal outcome、v33–v37 effect payload、recovery heldout、任何
fresh strength payload、新 self-play、Selection `[60000,60511]`、Validation
`[60512,61535]` 或 Test `[40000,48191]`；禁止重抓 replay；不得停止或修改
vLLM/ComfyUI。

## 16-world 条件经验信念边界

对每个冻结 source state 的 acting player 调用现有 `duel-belief-world-v3` sampler。
使用单位区间中点

```text
u_i = (i + 0.5) / 16, i=0..15
```

取回并按 serialized SHA/bytes canonical 排序的全部 16 个 sampler-support worlds；必须
exactly 16 unique，且 acting player、information-state string/tensor、legal actions 全部
一致。chance root 对这 16 worlds 等权 `1/16`。

这个条件游戏的 hidden support **按定义就是这 16 个冻结 worlds，已完整枚举**；它是
确定性的 sampled-belief diagnostic，不是原完整游戏 information set 的全局闭包，也
不得把它报告为 globally information-set closed。后续节点使用每个真实 world 的原始
information state、chance probabilities、legal actions 与 terminal return；不得做
perfect-information merge、跨 world 泄露或 source-world 特判。

## Lazy game 与 MCCFR 合同

新增独立 `duel_mccfr_probe_runner`，输入每个 root 的 16 个 serialized worlds，不接收
source behavior。游戏只缓存 root world bytes；选择 chance world 后按需 clone/apply 原
`DuelState`，绝不预展开或缓存全树。source behavior 只由 Python 保留，并在 runner
返回三个冻结 final policies 后参与比较。

每个 root 独立运行 solver seeds `[11,23,37]`：

- algorithm：OpenSpiel `ExternalSamplingMCCFRSolver`；
- 每个 seed 从空 cumulative regrets/average policy 开始；
- checkpoints：`25,000`、`50,000` iterations；
- root policy 从 acting player 的共享 root information state 读取，按升序 legal action
  输出 float64 probabilities；必须 finite、非负、sum 与 1 误差 `<=1e-12`；
- 同 seed 两个 checkpoint、三个 seed final policy、root information/legal/world hash
  和 iteration counts 全部记录；
- solver 不读取 source visits，直到三个 final policies 已冻结；source visits 只在
  Python 端归一化并与冻结 teacher 比较；
- teacher 是三个 `50,000`-iteration policies 的逐 action arithmetic mean，不按 seed、
  partition、generation、actor、outcome 或 divergence 选择。

runner 每次只接收一个 root，以 subprocess hard timeout
`max(1,floor(started+600-monotonic_now))` 运行；异常、非法 policy、world/info mismatch、
少于 12 roots 或残留 scratch 均为 INVALID。

## 预注册资格门

对 distribution `p/q` 的 total variation 为 `0.5*sum(abs(p-q))`；JS divergence 使用
自然对数，`0 log 0 = 0`。每个 root 记录：

- `checkpoint_tv`：三个 seed 各自 25k→50k TV 的最大值；
- `seed_tv`：三对 final seed policy TV 的最大值；
- `teacher_behavior_js`：三-seed mean teacher 与 source visit distribution 的 JS；
- top-1 按 probability、再按最小 action ID 决胜。

Qualification GO 必须全部满足：

1. 12/12 root/world/information/legal/solver integrity 通过，actor `6/6`；
2. first completed root `<60 s`，全部两次独立 qualification 总计 `<600 s`；
3. 两次 qualification 排除 timing/resource 后 semantic view 逐 bit 一致；
4. 至少 `9/12` roots 的 `checkpoint_tv <=0.15`，且 12-root median
   checkpoint TV `<=0.10`；
5. 至少 `9/12` roots 的 `seed_tv <=0.20`，且 12-root median seed TV `<=0.12`；
6. teacher 与 source behavior 的 mean JS `>=0.01`，且至少 `3/12` roots top-1 不同，
   证明它提供新监督而非复制 v6 visits；
7. 每个 partition 与 generation 至少各有一个 root 同时满足 checkpoint/seed TV 门；
8. 输入隔离、lazy no-cache、hard timeout、private output 与服务隔离全部通过。

稳定性或新信息门失败为 NO-GO，关闭“second-last branching + deterministic 16-world
sampled belief + 50k external-sampling MCCFR”资格。输入、build、边界、数值、复现、
时限或实现失败为 INVALID，只能窄修同一合同并从空 output 重跑；不得调整 roots、
iterations、seeds 或门槛。

## 输出与出口

- output：`artifacts/ai-training/rapid-v38-late-sampled-belief-mccfr/qualification-v1`；
- building directory mode `0700`，每个 root input 完成即删除；最终只允许 mode `0600`
  的 `report.json`；
- report 记录 source/image/build、12 root identities、world/info/legal/source-behavior
  hash、solver/checkpoint policies、TV/JS/top-1、两次 semantic exact、first/total timing、
  RSS、全部 gates、`selected=null`；不得保留 serialized worlds、solver regrets、policy
  table、模型、bundle 或 candidate。

GO 只授权新的 cross-root MCCFR target extraction/training Development 票；NO-GO 不
读取任何 fresh root。先手优势不在本资格中用 outcome 判断；任何后续 strength 必须继续
同 root 双座位并设分座位门。

## Requirement-to-evidence checklist

| Requirement | Required evidence |
| --- | --- |
| 独立监督 | OneStep/v6 terminal/source outcome/effect payload 均未读 |
| 条件 support 完整但不夸大全局闭包 | exactly 16 canonical worlds；report 明示 sampled support |
| lazy no-cache | state transition test、node cache count `0`、RSS 与 runner contract |
| MCCFR 固定 | exact seeds/checkpoints/iterations、empty solver state per seed |
| 根策略合法 | action identity、finite/nonnegative/sum、shared info-state parity |
| 快速反馈 | first `<60 s`、double total `<600 s`、subprocess hard timeout |
| 稳定与新信息 | checkpoint/seed TV、JS、top-1、partition/generation coverage gates |
| 可复现 | two semantic exact、source/build/image hashes |
| 隔离与出口 | forbidden inputs empty、selected null、single private report、services alive |

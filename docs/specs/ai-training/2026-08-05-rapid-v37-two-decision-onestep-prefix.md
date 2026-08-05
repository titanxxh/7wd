# Rapid v37：双决策 OneStep 前缀分块终局重分析

状态：**CLOSED / DEVELOPMENT NO-GO**。正式证据见
[`docs/reports/ai-training/2026-08-05-rapid-v37-two-onestep-prefix-no-go.md`](../../reports/ai-training/2026-08-05-rapid-v37-two-onestep-prefix-no-go.md)。

第一次正式尝试从 clean source `1e89e53a7612e4b320f8f9280ef03f3ecd5b802a`
运行，在 `810.901340202 s` 内完成 runner，但实现错误地把 process
`peak_rss_kib` 纳入 semantic repetition comparison，并对包含两个预期 `false`
read flags 的 outcome-isolation 字典调用 `all(values)`。因此 report 错误记录
`reproducible=false`、`integrity=false` 和 `verdict=NO-GO`；按本规格它必须归类
`INVALID`，不是效果结论。失败 report SHA256 为
`cc880be4178f3c091bc0348a9e0daf5f01f62c85e8e4bd409a9fdf3f43109a71`，保留在
ignored artifact `invalid-attempt-1-source-1e89e53/report.json`。

诊断证明两次 repetition 除 process peak RSS 外 semantic view 完全一致，且原 report
中的 outcome-isolation 字段精确符合正负 read-flag 合同。修复只排除该资源字段、改为
精确 isolation 字典比较，并令 semantic/integrity failure fail closed 为 INVALID；没有
改变 pair、root、world、teacher、parent、chunk、KL、bootstrap 或效果 gate。第一次
尝试已经计算过 effect payload，但这些值不得用于改变固定设计，也不得作为 GO/NO-GO；
修复必须从空的 canonical output、全新 process 在新的 clean commit 完整双跑。

修复后的正式双跑从 clean source
`1e9adf230a93f71c46a9c8d89f13d69cdc141304` 完成，semantic exact、integrity 与时限
全部通过，正式 verdict 为 **NO-GO**。它关闭本文件冻结的双决策前缀机制，不授权
teacher ticket、fresh strength、Rapid Seed、Selection、Validation 或 Test。

## 独立问题与 v36 边界

Rapid v36 在 C++ runner 返回任何 terminal payload 前发生 runtime INVALID：四决策
前缀的 repetition 1 remaining 在约 `1,794 s` 后才结束 CPU 阶段，随后因全部中间
state 同驻留而在 CUDA parent load 报 OOM。Python 没有读取 pair outcome、Q、gain、
bootstrap 或效果 gate，所以 v37 的任何选择都不受 v36 teacher 效果影响。

v37 只根据这两个 outcome-free 工程事实冻结新机制：

1. 每条 trajectory 的强 planner 前缀从四个 player decisions 改为精确两个；通常对应
   forced root action 后的 opponent response 与 root actor counter-response，但 extra
   turn 仍按实际 decision event 计数，不按 actor round 解释；
2. update 只承担 scale calibration，不承担 GO 效果结论，因此从既有 320 update pairs
   中 outcome-free、分 generation 固定选择 64；control/audit 仍完整保留 `96/96`；
3. runner 每次只接收至多 32 roots，完成 OneStep 前缀与 v6 terminal 后立即返回并释放
   state；不再让全部 trajectory state 同驻留；
4. 1,800 秒总 deadline 作为每个 subprocess 的动态 hard timeout，而不是只在双跑末尾
   检查。

双决策真实前缀不同于 v15/v33 的 root heuristic preference/component：它在强制 root
action 后真实应用 chance 和两个 `OneStepBot` actions，再从已改变的 state 用冻结 v6
走到真实终局。它也不同于 v34 的纯 v6 self-consistency。

Development GO 只说明该 terminal teacher 在已消费 pair split 上方向稳定；不产生模型、
bundle、candidate 或 Rapid Seed，不授权 Selection、Validation 或 Test。

## 冻结输入与 hash

允许读取：

- g1–g4 self-play/shards/manifests：
  `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/`，
  semantic SHA256 依次为
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`、
  `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`、
  `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`、
  `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`；
- v15 pair split semantic/file SHA256
  `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` /
  `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f`；
- v15 sidecars 与 v33 direction/report，仅作同-row baseline；v33 direction/report
  semantic SHA256
  `4584099c4fd538f40e00663a92acdd2a464b87a4b30a4facfa94fe4d08a92363` /
  `dd82e916f2f0b1594ac0340096d39e814d52382800a1f71a9650ac2084438de8`；
- `one_step:v1`，policy hash `770259415840d80e`；
- frozen v6 bundle/model SHA256
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`。

禁止读取 BGA/recovery heldout、任何 strength payload、新 self-play、v34/v36 terminal
payload、Selection `[60000,60511]`、Validation `[60512,61535]` 或 Test
`[40000,48191]`；禁止重抓 replay；不得停止或修改 vLLM/ComfyUI。

## Outcome-free calibration subset

control/audit 的 `96/96` pairs 全部保留。update 对每个 generation 的 80 pairs 计算：

```text
SHA256("rapid-v37-update-calibration-v1:{generation}:{pair_index}")
```

按 digest、再按 pair index 升序取前 16 个，四代共 64。selector API 不接受 root_seed、
seat、decision、terminal、chosen action、visits、OneStep、v33/v34/v36 或 parent output。
选择后按 `(partition,generation,pair_index)` canonical order，三个 partition 计数必须精确
为 `64/96/96`，generation 计数为 update 每代 16、control/audit 每代 24。subset
identity SHA 在正式运行前报告并在两次 repetition 中逐 bit 相同。

Outcome-free qualification 冻结的 subset semantic SHA256 为
`dbff22f582e6790f07aa59aba0e2ba8345b07393276cc4946b021948832ef390`；每代 update
pair indexes 为：

- g1：`[4,8,25,26,39,47,56,64,69,70,78,84,104,105,109,119]`；
- g2：`[2,7,21,37,58,59,66,68,82,92,97,99,108,111,112,119]`；
- g3：`[31,48,52,60,67,71,78,83,85,91,96,98,107,111,112,115]`；
- g4：`[5,18,20,21,25,33,37,43,53,67,76,83,88,100,110,115]`。

这个缩减不降低效果门的 control/audit 样本量；update 只用于 outcome-free target KL
scale。update outcome 在 scale 冻结后可用于诊断，但不进入任何 GO gate，也不要求
预注册 discordant count。

## Root、belief 与 teacher

每个 pair 的 source game、v34 SHA256-min branching-row selector、source transcript
重建、四个 belief quantile `u={0.125,0.375,0.625,0.875}`、source actual world 排除、
information/legal/action/visits/v33 sidecar identity 全部复用 v34 的逐 bit 合同。不能按
actor、age、generation、behavior support、Q 或 outcome 删除 root/action/world。

每条 trajectory：

1. quantile world clone 后强制升序 legal root action；
2. chance 复用 `rapid-v34-terminal-chance-v1` common-random-number schedule；
3. 后续前两个非 chance decision events 调用 worker-local `OneStepBot::StepVerbose`，
   action 必须合法、payload action/policy hash 必须精确；提前 terminal 可少于两个，
   否则必须精确等于两个；
4. 保持 state 与 chance ordinal，固定 batch `256` 输入 v6 CUDA FP32 TorchScript，TF32
   disabled、deterministic algorithms，取 legal masked argmax 直到真实 terminal；不读
   actor value；
5. 记录 root actor `-1/0/+1` return 与 terminal reason。

唯一 teacher score：

```text
Q_prefix2(s,a) = mean_four_quantile_terminal_return_for_root_actor
```

Q 必须处于精确四分之一格点。不得使用 OneStep breakdown、v6 value、source outcome、
v33 component 或 v34/v36 未返回 payload 作为 teacher。

## 32-root streaming 与 hard timeout

第一 root 单独运行并输出 progress。其余 255 roots 按 canonical order 切成连续最多
32-root chunks；chunk size 不受 action 数、age、actor、generation 或运行时间影响。
每个 chunk 调用新的
`rapid-v37-two-onestep-prefix-terminal-rollout` C++ mode：

- 输入 contract 固定 worker threads `20`、prefix decisions `2`、同一 v6 bundle；
- 20 个 worker 只并行 OneStep 前缀并写预分配 slot；随后单 GPU owner batch v6；
- chunk 返回后 Python 立即校验完整 root/action/quantile lattice、累计 canonical trace，
  不保留 serialized/intermediate state；
- 每个 subprocess 的 timeout 为
  `max(1, floor(formal_started + 1800 - monotonic_now))` 秒；timeout、少于 20 CPU、
  OOM、worker exception、parent mask/parity 或结果缺失均为 INVALID；
- 两次 repetition 都从 raw game、空 statistics、全新 bots 与重新加载的每 chunk
  TorchScript 开始；不得复用 first-run worlds、terminal、Q、scale 或 metrics。

每次 repetition 的 semantic trace 由 ordered chunk input hash、OneStep trace、terminal
returns/reasons、parent counts/parity 和 canonical root identity组成；排除 timing/resource
后两次必须逐 bit 一致。

正式效果运行前的 first-root qualification 只输出 runtime/identity：48 trajectories、
96 个 OneStep decisions、4,805 个 v6 decisions、114 parent batches、441 chance actions，
runner `1.642220470 s`，teacher trace `4218752a3dea5f72`，peak CUDA
`139,334,656 B`、RSS `1,064,104 KiB`；terminal payload 在 Python 中立即丢弃，未绑定
source outcome、未计算 Q/gain。

同样 outcome-free 的 canonical first 32-root chunk 独立运行两次，均为 1,308
trajectories、2,616 个 OneStep decisions、79,523 个 v6 decisions、401 parent batches、
10,064 chance actions、maximum history `184`，teacher trace 均为
`20612a5b1acaecea`；runner 分别 `70.491868584 s`、`70.450609929 s`，peak CUDA 均为
`139,333,120 B`，peak RSS 分别为 `2,030,344/2,067,076 KiB`。两次 terminal payload
均在 Python 中立即丢弃，未绑定 source outcome、未计算 Q/scale/gain/bootstrap。这个
资格门只证明固定 32-root chunk 在 300 秒 hard timeout 内可复现完成，不替代正式双跑
的 1,800 秒总时限或效果 gate。

## Behavior tilt、评价与 GO gates

behavior probability、零支持、target pair-macro KL `0.002`、64 次 float64 bisection、
同-row v33 baseline、source pair advantage、control/audit 等权 combined、10,000 次
PCG64 pair bootstrap完全复用 v34。scale 只在 64 update roots 的 teacher Q 上拟合，
且必须在读取任何 pair terminal 前冻结。

Development GO 不放宽 v34 效果门：

1. control/audit macro gain 都严格 `>0`；combined `>=0.001`；bootstrap 95% CI
   下界严格 `>0`；
2. combined 相对同-row v33 baseline 至少改善 `0.00025`；
3. control/audit actor 0/1 四个 cell 全部严格 `>0`；
4. 八个 partition×generation cells 至少六个严格 `>0`，任一不得 `<-0.001`；
5. control+audit 固定 88 个 discordant roots 的 positive-gain fraction `>=0.58`，
   concordant gain 绝对值 `<=1e-12`；
6. update KL 误差 `<=1e-8`，control/audit KL 各 `<=0.004`，combined argmax changed
   fraction 在 `[0.005,0.15]`；
7. control/audit 各至少 `60%` roots 的 supported Q range `>0`，三个 partition 的
   teacher argmax action family 均不得占 `>80%`；
8. subset/root/world/action、OneStep/v6、chunk trace、两次复现、信息集、输入隔离、
   首根和总时限全部通过。

任一效果门失败为 NO-GO；输入、hash、subset、build、信息边界、runner、timeout、OOM、
数值或复现失败为 INVALID。

## 输出、时限与出口

- first-root progress `<60 s`；
- 两次完整 256-root teacher/evaluation 总计 `<1800 s`；
- output：
  `artifacts/ai-training/rapid-v37-two-onestep-prefix/development-v1`；
- scratch/output building mode `0700`，任何退出删除全部 chunk input；最终只允许 mode
  `0600` `report.json`；
- report 记录 source/image/build、全部输入/subset/chunk hash、root/action/world/
  trajectory、OneStep/v6/chance/terminal counts、Q/scale/gain/bootstrap/gates、两次
  semantic exact、first/total timing、CUDA/RSS/cgroup、`selected=null`；不得保留
  serialized state、verbose trace、模型、方向或 candidate。

GO 只授权 fresh-root prefix2 teacher + information-state policy correction + direct
double-seat strength 的新票；该后续再次 GO 才能成为 Rapid Seed。NO-GO 关闭
“two real OneStep decision events + v6 terminal + four belief quantiles + KL tilt”，不得
改变 prefix、calibration subset、parent、KL 或按失败 cell 过滤挽救。INVALID 只能修复
同一合同的实现并从空 output 重跑。

## Requirement-to-evidence checklist

| Requirement | Required evidence |
| --- | --- |
| v37 未使用 v36 effect | v36 runner-not-returned evidence；`v36_effect_payload_read=false` |
| calibration selector outcome-free | selector unit vectors、每代 16、identity SHA、API 无 outcome |
| control/audit 完整 | exact `64/96/96` partition counts、control/audit identities |
| 双决策语义冻结 | runner input/metrics exact 2；提前终局 count；OneStep policy hash |
| 分块释放 state | chunk roots `1 + <=32`、每 chunk独立 process/model、无 scratch residue |
| v6 terminal 正确 | batch256、TF32 off、parity/mask/argmax、actor value unread |
| 全 action×4 worlds | exact action/world/trajectory/terminal lattice and reason counts |
| 效果门 | control/audit/combined/CI/actor/generation/root-sign/KL/support/family |
| hard deadline | subprocess timeout budget、first/total timing、INVALID cleanup test |
| 隔离与不可越权 | forbidden inputs empty、sealed roots false、selected null、no bundle/candidate |
| 可复现与可审计 | clean commit、pinned hashes、two semantic exact、single private report |

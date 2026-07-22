# 阶段 4C-R5：Top-K 根分配的 ISMCTS V3 强度恢复

状态：Development go/no-go 失败，已停止（2026-07-22）

## Problem Statement

R4 的 `ismcts:v2` 在 Development `[20000,20063]` 上四档总分仅为
`0.453125/0.484375/0.4765625/0.4921875`，没有档位同时满足总分
`>=0.55`、两个座位均 `>0.50`。Tune V2、Holdout V2、Validation 和 Test
roots 均未读取，V2 未冻结。

Development 根 `20030` 的确定性诊断表明，V2 在候选方第 1–3 个决策便偏离
OneStep。完全同分的动作 `2327/2329` 被 `10^-4` 量级叶值差打破平局；动作
`8/9` 同分时又因访问数 `54/53` 选择了 OneStep 不选的动作。既有多步 trap
更暴露了预算稀释：21 个同 rank 根动作只各得到 3–4 次模拟，当前正确动作由
多一次访问选中，其搜索均值并不优于 OneStep 动作。因此问题不是增加相等
伪访问，而是根分支过宽且最终访问数受取模和低幅度噪声支配。

R5 不修改规则、belief、启发式或冻结的 Greedy/OneStep 策略。它把候选升级为
`ismcts:v3`，使用 OneStep 排序的固定 Top-K 根束、等额根分配和独立搜索均值
选择，使 64 次预算真正进入可信候选的多步子树。

## Fixed Policy Contract

每次决策按以下固定顺序执行：

1. 取得 `observation-closed-v1` belief，并完成既有 bounded root proof；
2. 使用与 `one_step:v1` 相同的 guidance 语义：setup age `0` 使用一个规范
   belief world，其余阶段最多 16 个；
3. 先删除可删除的 `proven_immediate_loss`，再只保留最高 `TacticalRank`；
4. 按 OneStep 的 `Better` 顺序排序：总分降序，`1e-12` 内按 Action ID 升序；
5. 只保留档位规定的前 K 个动作，第一项登记为 `root_guidance_action`；
6. K=1 时直接返回且 simulations 为零；否则 64 次模拟按 guidance 顺序
   round-robin 分配根动作，任意两个根动作的次数差不超过 1；
7. 根以下继续使用既有 information-state UCT、`sqrt(2)`、深度 8、chance
   stream、叶值和 transition guard；根不再使用伪访问；
8. 最终按仅由真实模拟构成的 `search_mean_value` 最大者选择，`1e-12` 内按
   guidance 顺序打破平局，不再按根访问数选择。

四档只改变根动作上限：

| Profile | Top-K | Simulations | Depth | Proof transitions/action |
| --- | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 8 | 256 |
| L1 | 2 | 64 | 8 | 256 |
| L2 | 4 | 64 | 8 | 256 |
| L3 | 8 | 64 | 8 | 256 |

canonical bytes 首行固定为 `ismcts:v3`，并记录 guidance policy hash、setup
world contract、Top-K、round-robin 根分配、无伪访问、搜索均值选择及全部既有
schema/hash。四档必须具有不同的完整 SHA256 和 64 位 ID。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 仅诊断和 go/no-go，不进入 selector |
| Sealed V1/V2 | `[20064,20255]` | 永久拒绝；不得重跑或改作 V3 数据 |
| Tune V3 | `[20256,20319]` | 每个性能合格档一次 |
| Holdout V3 | `[20320,20383]` | 机械选中档一次 |
| Validation | `[30000,30255]` | 冻结 V3 后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development/Tune V3/Holdout V3。最终 `ismcts:v3` 只在
Holdout 通过并冻结后注册，且只接受 Validation。所有旧校准区间和 Test roots
必须由 C++ runner、Python orchestration 与测试共同拒绝。

## TDD and Acceptance

实现前 RED 必须覆盖：

- setup 与非 setup fixture 的 L0 动作精确等于 OneStep；
- 四档精确得到 Top-K `1/2/4/8`，round-robin 次数差不超过 1，根总真实
  visits 为 64，且 verbose 不再含伪访问；
- 同分动作保持 OneStep 的 Action ID tie-break，不由访问数覆盖；
- 固定轨迹 `{100000,11}` 的多步 trap 在 L1 的两个根候选各获得 32 次模拟，
  选择固定 Greedy continuation 下获胜的动作；旧 `{100000,9}` 夹具只因 V2
  访问数取模偶然选对，不再作为搜索正确性证据；
- policy bytes/hash/ID、V3 root domains、旧域拒绝和 final-token 隔离。

GREEN 后依次运行聚焦 C++/Python 测试、两次字节一致的完整 4C-0B、Clang 17
全量 enabled CTest。随后四档只在 Development 双座位对战 OneStep；至少一档
必须同时满足总 score `>=0.55`、seat 0/1 均 `>0.50`，否则 R5 停止且不读取
Tune V3、Holdout V3 或 Validation。

通过 go/no-go 后，每档在空闲机器以 `taskset -c 0-23` 做五个 fresh 125-state
单 runner benchmark。资格保持 median P95 `<=80 ms`、任一 P95 `<=100 ms`、
peak RSS `<4 GiB`。仅性能合格档运行一次 Tune V3；沿用 `0.01` 等价带、延迟、
policy ID 的机械 tie-break。选中档只运行一次 Holdout V3，必须总 score
`>=0.55` 且两个座位均 `>0.50`。

Holdout 通过后才冻结并注册唯一 `ismcts:v3`，重跑最终 4C-0B、全部规则与差分
门禁，再执行原 4C 的四组 Validation 及独立复跑。主 Validation 门槛保持总分
`>=0.55`、95% 下界 `>0.50`、两个座位均 `>0.50`；性能、确定性、local、
stress、W01-W16、10 个 cross-wonder、41/41 action family 和全扩展流程门槛
全部不变。

## Execution Result

V3 实现通过聚焦 C++ 测试、22 个 Python evaluation 测试和 30 个 enabled
CTest；`duel_mccfr_subgame_test` 用时 `2376.52 s`。两次完整 4C-0B 均覆盖
512 局、59036 个决策根和 944583 个反事实对，无反例且字节相同，报告 SHA256
均为 `f910bb513b26b6ab76bd9c488ff5a16d6bfdc3175b929ade94c6d3931b08ab0e`。

四档随后在 Development `[20000,20063]` 上以单 worker、双座位对战
`one_step:v1`：

| Profile | Total | Seat 0 | Seat 1 | Canonical result SHA256 |
| --- | ---: | ---: | ---: | --- |
| L0 | 0.5000000 | 0.5078125 | 0.4921875 | `425ba01d59889b01f3d06b23787ae8c70e9f7c844c3c5d137fe68eb7e7aff9f7` |
| L1 | 0.4648438 | 0.4687500 | 0.4609375 | `d4d37719f7ca4f1335b7a2561bd23a0f3108fb49c6a22cb4b56b34351f5cc864` |
| L2 | 0.4921875 | 0.4843750 | 0.5000000 | `533617a80037849b15ed006ee8e239e01218d06e540dd248d5b6a983bbdb3d4c` |
| L3 | 0.4609375 | 0.5625000 | 0.3593750 | `1e5443dd9bd02320e04919a6311b7e352a2264b8b38ab8f679f9735e24b6b7ad` |

没有 profile 同时满足 total `>=0.55` 和两个座位 `>0.50`，因此 R5 按
预注册规则停止。Tune V3、Holdout V3、Validation 和 Test roots 均未读取，
`ismcts:v3` 未注册为 final policy。

Development 诊断还确认，L1-L3 的根动作按全局 simulation index 的不同余数类
取得互不重叠的 belief/chance 样本，搜索均值不是配对比较；同时根以下新节点仍
按最小 Action ID 首次展开并立即截断。后续恢复必须使用新 policy 版本和新根域，
不得重新解释或选择 V3 结果。

## Out of Scope

- 修改 BGA/PHP/C++ 规则、奇迹效果、Pantheon/Agora 默认配置；
- 修改 `DuelHeuristic` 权重、OneStep/Greedy hash 或 belief 分布；
- 使用 PPO 叶值、训练网络、持久化跨回合树或增加运行时调参；
- 读取旧 Holdout、Tune/Holdout V2、Validation 或 Test 来选择 V3；
- 放宽原阶段 4C 的强度、性能、信息封闭或规则门槛。

# Rapid v27：current-parent on-policy structured value

## 状态与目标

状态：**STAGE A NO-GO / CLOSED**。

Stage A 已在 clean source commit `6a4eeac313b7398d70fd5aef2f5bbdf656d3a275`
按本票冻结合同完成。collection 的 64 pairs / 128 games、完整性和全部资源门通过，
但 development control 的 pair-macro AUC/MSE、micro、actor、age、variance 和 pair
稳定性门失败，正式结果见
[NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v27-current-parent-on-policy-value-no-go.md)。
Stage B 未生成且永久禁止用于本机制；没有导出 candidate，也没有读取任何 strength、
Selection、Validation 或 Test root。

Rapid v26 证明 actor-relative 1,335 维 public-state aggregate 在旧 g1–g4 混合
自博弈上有明显 value 信号：audit pair-macro AUC `0.653544`、MSE 从 best simple
`0.999902` 降到 `0.919732`。但 g3 MSE 与 pair-bootstrap 稳健性门失败，正式
[NO-GO](../../reports/ai-training/2026-08-05-rapid-v26-structured-selfplay-leaf-value-no-go.md)。
其失败模式指向 policy-conditional return drift，而不是表示完全无信号。

本票唯一改变数据分布：用当前 Rapid v6 parent 直接采集一套 fresh on-policy
terminal-return corpus。表示、ridge、target 和 age calibration 不靠 audit 调参。
Stage A 只提供约 15 分钟快速 development feedback；通过只授权另行预注册 Stage B
独立 confirmation，不构成离线 candidate GO，更不构成 #33 Rapid seed GO。

## 冻结 parent、runner 与 runtime

- parent bundle：
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- policy.ts SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- parent model state SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero-value state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- Clang 17 runner：
  `/tmp/seven-wonders-duel-dgx-v6-retry/duel_evaluation_runner`；
- runner SHA256：
  `35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611`；
- `duel_evaluation_protocol_test` 在本票预注册前 fresh rebuild 后 `1/1 PASS`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- 16 actors、单一 GPU inference owner、float32/TF32、maximum batch 16，禁止
  bfloat16、第二 GPU owner 或 actor-count sweep。

runner 和 parent 只允许用于新 self-play collection，不修改 policy、搜索参数或游戏
规则。collection 前必须记录 clean source full commit 和上述所有 hash。

## Stage A root domain 与数据量

固定 run seed `20260805`，复用现有 `derive_self_play_root` 的
`domain-separated-splitmix64-v1`，但使用从未采集过的 collection token `27`：

```text
root_seed(pair_index) =
  derive_self_play_root(27, pair_index, run_seed=20260805)
```

- pair index `[0,64)`；每个 root 必须严格生成 seat-swap `0/1` 两盘；
- 共 64 pairs / 128 games；
- update 为 pair `[0,48)`：48 pairs / 96 games；
- development control 为 pair `[48,64)`：16 pairs / 32 games；
- 同 pair 两盘和全部 decision 永不拆分；
- schedule 必须证明不与旧 run seed `20260803` 的 g1–g4 512 个 pair roots、v27
  Stage B token 28 roots或已保留的 evaluation root domain 重合；
- search 固定现有 `release-search-v1`：16 belief worlds、256 simulations、16 search
  workers、maximum choice depth 8、`c_puct=1.5`、全部 root actions；
- temperature 固定前 24 个 branching choices `1.0`，之后 `0.25`；
- 每局完整终局，target 为 `complete_terminal_return_actor_perspective`。

Stage A output：

`artifacts/ai-training/rapid-v27-current-parent-on-policy-value/stage-a-v1`

固定 Stage A probe output：

`artifacts/ai-training/rapid-v27-current-parent-on-policy-value/stage-a-probe-v1`

必须保留 private raw JSONL、training shard 和 mode `0600` manifest；构建失败保留
`.building-*` 只作 failure evidence，不得把 partial games 当训练数据。不得 resume
单局、替换失败 root 或增加 games。

## Collection admission 与资源截止

必须同时满足：

- exactly 128 accepted clients、128 valid terminal games、64 complete roots×two seats；
- zero quarantined/duplicate/missing games；每局 header、policy hash、root seed、seat、
  decision ordinal、256-visit distribution、terminal return 与 transcript hash 全部通过；
- training shard rows 等于所有 game decisions 总和，information/actor/return/visits
  descriptor size/hash 全部密封；
- first completed game `<180 s`，完整 collection `<1,200 s`；
- games/s `>=0.10`，owner 不提前停止，maximum observed batch `=16`，queue-wait P95
  `<10 ms`；
- GPU peak、process/actor RSS 与 cgroup memory 必须报告；不得停止或修改现有
  vLLM/ComfyUI 服务。

容量依据不是 acceptance evidence：已有四代 256-game collection 在相同 16-actor
合同下为 `0.1430–0.1481 games/s`、`1,728.7–1,790.4 s`；Stage A 点估计约
`128/0.143=895 s`。

任一身份、完整性、deadline 或资源门失败为 INVALID；不降低 games、simulations、
actors 或门槛重跑。只有外部进程中断且没有 sealed manifest 时，才允许原 output
root 完整删除后从相同 schedule 全量重跑；partial 数据永不续用。

## Stage A 固定离线诊断

collection 完整密封后才运行，不能在采集过程中看 outcome 分布或拟合模型。

### 表示、权重与 target

- 复用 `actor-relative-observation-aggregate-v1` 1,335 features，contract SHA256
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- 只读 observation 前 1,236 维，不读 events、visits、legal mask、policy logits、
  chosen action、winner/terminal reason、绝对 seat、root/pair ID；
- target 只读 actor-relative `-1/+1` terminal return；
- 48 update pairs 等权，pair 内两盘等权，盘内 rows 等权；control 同理；
- fixed ridge `lambda=0.1`、update weighted mean/std、std floor `1e-6`、clip
  `[-8,8]`、CUDA TF32 Cholesky；
- calibration 为 `pair_index mod 4` 的 update-only 4-fold OOF，每 fold 12 pairs；
  public-age scale 仍是 OOF weighted least-squares ratio clipped `[0,1]`；
- final value 为 float32 `alpha_age * clip(ridge,-1,1)`；
- 完整 feature/cross-fit/final fit 从零运行两次，参数、OOF、scale、prediction 与
  reproducible view 必须 bit-exact。

禁止扫描 ridge、fold、scale、feature、generation weight、game filter、winner filter、
残局窗口、target 或门槛。旧 g1–g4 数据只能作为已报告的历史对照，不能参与 v27 fit。

### Development control 快速门

16-pair control 同时报告 pair-macro、decision-micro、actor、age、starter 和每 pair
MSE gain。Stage A 继续到 Stage B 必须全部满足：

1. 两次 update fit bit-exact，所有 identity/integrity/finite/bounded checks 通过；
2. pair-macro candidate MSE 至少比 best simple 低 `0.03`；
3. pair-macro candidate AUC 至少比 best simple 高 `0.08`；
4. decision-micro MSE/AUC 也分别达到 `-0.03 / +0.08` margin；
5. actor 0/1 AUC 各 `>=0.55`，对应 MSE 不高于 best simple；
6. age 2 AUC `>=0.58`、age 3 AUC `>=0.65`；
7. prediction standard deviation `[0.10,0.55]`；
8. 至少 10/16 control pairs 的 MSE gain 严格为正，mean pair gain `>0.03`。

16 pairs 只用于 fast screen，不用 bootstrap CI 声称统计确认。任一有效门失败即
Stage A NO-GO，关闭 current-parent fixed-ridge mechanism，不采 Stage B、不导出
candidate、不读任何 strength root。

## Stage B 保留但本票禁止运行

Stage A 全过后才能另写并提交一次性 confirmation 预注册。暂冻结但本票严禁采集：

- token `28`、run seed `20260805`；
- pair `[0,128)`，256 games，完全独立于 Stage A；
- 预计约 30 分钟；完整 Stage B 才可作为 confirmation，不从中切 development；
- Stage B 之前不得实现 TorchScript wrapper、创建 bundle 或读取 strength roots。

若 Stage A GO，后续预注册必须在 Stage B collection 前冻结完整 confirmation gates、
candidate bytes、TorchScript parity 与 fresh-root 授权边界；不得根据 Stage B outcome
再选 scale、feature 或阈值。

## 隔离

- 使用现有 BGA 数据、现有 engine/runner、现有 parent 和 DGX Spark 基础设施；不
  重新抓取任何 replay；
- Stage A/Stage B self-play 是新逻辑对局，manifest 必须明确记录，不伪装成旧数据；
- 先手影响由同 root 双座位、pair-level split/weight 和 actor/starter 子组控制；
- recovery supervised heldout 仍只作 expert-policy generalization monitor，不用于选择；
- Screen、Confirmation、Replication、Selection、Validation `[60512,61535]` 与 Test
  `[40000,48191]` root/payload 保持未读。

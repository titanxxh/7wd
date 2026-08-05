# Rapid v28：antithetic paired-outcome chosen-action policy update

## 状态与目标

状态：**CLOSED / NO-GO**。正式结果见
[关闭报告](../../reports/ai-training/2026-08-05-rapid-v28-paired-outcome-policy-no-go.md)。

Rapid v27 证明 current-parent on-policy terminal return 不能通过浅层 linear value
泛化，但同一 collection 的两条 seat-swap/antithetic 轨迹提供了此前 v5/v6 未用的
leave-one-out baseline。development 已把唯一配方冻结为 update 16，见
[开发报告](../../reports/ai-training/2026-08-05-rapid-v28-paired-outcome-policy-development.md)。

本票只判断“成对 chosen-action policy update”能否在新的 current-parent roots 上
复现独立 outcome-alignment，同时保持既有 BGA 行为。offline GO 只授权另写 bundle、
parity、性能与 fresh-root strength 票，不构成 Rapid seed GO。

## 冻结输入与 runtime

- v6 parent bundle：
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- bundle/model/model-state SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071` /
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen value-state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- v27 collection semantic/file SHA256：
  `b424b8356ac77d39072681c997146e0717bd69804d225f62a2a6224b3a557fe5` /
  `1e18925739ebee29ff13452c115f3bb4e1f989a13a761a966a7f707fa17ba585`；
- demonstration/BGA split semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- runner SHA256：
  `35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。

训练与 probe 使用 CUDA FP32/TF32、deterministic algorithms；collection 使用
16 actors、单 GPU inference owner、float32、maximum batch 16。不得停止或修改
已有 vLLM/ComfyUI。

## 冻结成对优势与训练分区

v27 pair `[0,48)` 是唯一训练 self-play 输入；`[48,64)` 已降级为 consumed
development regression，不是 confirmation。对同 pair 的 current game `g`、另一
条 antithetic game `g'` 与当前 row actor `a`：

```text
A(g,a) = 0.5 * (return(g,a) - return(g',a))
```

- return 只允许完整终局 actor-perspective `-1/+1`；
- 同胜者 pair 的全部优势为 0，不进入 paired sampler；
- 分胜者 pair 的优势严格为 `-1/+1`；
- sampler 每行依次等概率选择 discordant pair、seat-swap、actor、该 actor 的一个
  decision，固定 NumPy PCG64 seed `20260805` 及其完整初始 state hash；
- raw JSONL 的 chosen action、training shard information/actor/legal action 必须逐行
  对齐；search visits 不作训练 target，terminal reason 不作输入。

每次完整 repetition 精确从 v6 parent 开始：

- exactly 16 updates；每步 128 BGA + 384 paired rows；
- BGA 只来自 group split `update`，固定 sampler stream
  `rapid-v28-development:bga-update`；
- AdamW learning rate `1e-5`、betas `0.9/0.95`、weight decay `1e-4`；
- gradient clip `0.5`；
- objective：`0.25*expert_CE + 0.75*mean(-A*log pi(chosen)) +
  2.0*KL(pi_parent||pi_candidate)`；KL 只在合法动作上；
- DenseResMlp policy 参数可训练，value head永久冻结；不得训练 structured residual、
  value、search visit distillation 或 OneStep target。

两次 repetition 的 model/optimizer state、逐 update metrics、训练 row identity、
control prediction/logits-derived metrics 和 candidate bytes 必须 bit-exact。v27 consumed
control 必须机械复现 development 边界：macro/micro gain 各 `>=0.0010`，actor 0/1
gain均 `>0`，至少 9/16 pairs gain `>0`；BGA control NLL 不高于 parent、accuracy
不低于 parent；self-play KL `<=0.005`、argmax changed `[0.02,0.06]`。任一失败即
NO-GO，不生成 audit corpus。

候选通过上述 regression 后，写 private provisional `policy.ts` 和 candidate lock；
它不是 bundle，不可供 runner/strength/UI 使用。固定 output：

`artifacts/ai-training/rapid-v28-paired-outcome-policy/seed-20260805-v1`

## 新 audit corpus

只有 candidate lock 密封后才能采集。固定 run seed `20260805`、collection token
`29`、pair `[0,64)`：

```text
root_seed(pair) = derive_self_play_root(29, pair, run_seed=20260805)
```

- 64 roots / 128 games，每 root 严格 seat-swap `0/1`；
- 数据生成 policy 始终是原 v6 parent，不得使用 provisional candidate；
- search/temperature/actor/GPU owner 合同与 v27 Stage A 完全相同；
- 必须证明 token 29 与旧 g1–g4、v27 token 27、禁止的 token 28、reserved
  evaluation domains 全部零交集；
- exactly 128 accepted clients、128 完整终局、零 missing/duplicate/quarantine；
- first game `<180 s`、总计 `<1,200 s`、games/s `>=0.10`、maximum batch `16`、
  queue P95 `<10 ms`、owner 不提前停止；
- raw JSONL、training shard 与 mode `0600` manifest 完整密封。

固定 corpus output：

`artifacts/ai-training/rapid-v28-paired-outcome-policy/audit-corpus-v1`

采集进度和终态只允许显示数量、耗时、资源与 manifest hash；不得在 candidate lock
前生成该 corpus，也不得在 audit probe 前人工查看 outcome/pattern。

## 一次性 independent audit

probe 先重算 provisional candidate、v27 input、token29 corpus、runner/runtime 和全部
file hash。token29 全 64 pairs 只读一次；同样按 pair/game/actor/row 等权计算：

```text
gain = A * (log pi_candidate(chosen) - log pi_parent(chosen))
```

concordant pair gain 固定为 0，不删除；bootstrap 单位为全部 64 root pairs，固定
NumPy PCG64 seed `20260805`、10,000 次、Hyndman-Fan type 7。必须同时满足：

1. 至少 32/64 pairs 为 discordant，且其中至少 70% 的 pair gain 严格 `>0`；
2. 64-pair macro gain `>=0.0005`，bootstrap 95% CI 下界严格 `>0`；
3. decision-micro、actor 0、actor 1 gain 全部严格 `>0`；
4. parent→candidate legal-action KL `<=0.005`；
5. argmax changed 位于 `[0.01,0.06]`；
6. finite、value frozen、candidate/model/input identity 与所有 collection gates 全过。

既有 BGA `control` 是已消费的保护集，不作独立选择证据；candidate lock 后只允许
以冻结 stream 复算一次，要求 NLL delta `<=0.002`、accuracy下降 `<=0.25pp`、
KL `<=0.02`。原 BGA audit 已被 Rapid v25 消费，recovery supervised heldout 明确
禁止用于 candidate selection。

两次 candidate training bit-exact且所有 audit/保护门全过才是 offline GO。输出只在
最终写一份 mode `0600` report；NO-GO 时 `candidate_files` 指向的 provisional 文件
不得升级为 bundle。

## 隔离、时限与出口

- 不重新抓 replay；新 token29 对局必须明确标作新逻辑 self-play；
- 不读旧 strength payload、recovery heldout、Selection、Validation 或 Test；
- training first progress `<60 s`、双 repetition/candidate lock `<360 s`；audit probe
  `<360 s`，collection 使用独立 `<1,200 s` 门；
- 禁止扫描 learning rate、updates、KL、loss weight、batch、advantage、sampler、
  winner/pair filter、architecture 或 audit threshold；
- offline GO 只授权另写 candidate bundle/TorchScript parity、性能及全新同 root
  双座 strength 预注册；在那些门完成前不得称为 Rapid seed 或进入 #33。

任一 identity/完整性/顺序/资源违约为 INVALID；有效训练或 audit 门失败为 NO-GO。
Invalid 只允许同一 source、seed、schedule、配方和全新 output root 从头重跑，不能
续用 partial/candidate state。

# Rapid v27 current-parent on-policy structured value：NO-GO

## 结论

Rapid v27 Stage A 是有效且可复现的 **NO-GO**。fresh current-parent on-policy
collection 的 64 pairs / 128 games 全部通过身份、完整性和资源门；冻结 probe 两次
update fit 逐 bit 一致，控制集只在 endpoint lock 后读取一次。但 16-pair development
control 上，candidate 的 pair-macro AUC 为 `0.423560`、MSE 为 `1.028563`，均差于
best simple 的 `0.500000 / 1.000291`。这不是接近阈值的失败，因此不得采集 Stage B。

`candidate_files=null`；没有生成 structured value payload、TorchScript wrapper 或
新 bundle，也没有读取任何 strength root。

## 正式身份与 collection

- source commit：`6a4eeac313b7398d70fd5aef2f5bbdf656d3a275`，clean worktree；
- parent bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- parent policy SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- runner SHA256：
  `35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611`；
- root schedule SHA256：
  `e08a347586301c686ff14f6ee20f61fcfc0832fd81b568979ce5c9a16201304e`；
- collection manifest semantic/file SHA256：
  `b424b8356ac77d39072681c997146e0717bd69804d225f62a2a6224b3a557fe5` /
  `1e18925739ebee29ff13452c115f3bb4e1f989a13a761a966a7f707fa17ba585`；
- collection output：
  `artifacts/ai-training/rapid-v27-current-parent-on-policy-value/stage-a-v1`；
- probe output：
  `artifacts/ai-training/rapid-v27-current-parent-on-policy-value/stage-a-probe-v1/report.json`；
- report semantic/file SHA256：
  `8f880c3be5ec66acfcd4b31ea73baff5e8af44055ac4b5bd4d287669ca805796` /
  `a8b951a3845f1dfffc1ec3a6b91199a112f0952c2fe2ddade1f75121a9436097`；
- collection manifest/report mode 与大小：`0600 / 82,887 B`、`0600 / 75,985 B`。

collection 使用 token `27`、run seed `20260805`、64 个唯一 root，每个严格生成
seat-swap `0/1`。它与旧 g1–g4、保留 evaluation domain 及 Stage B token `28` 的
交集均为零。共接受 128 clients、128 个完整终局、15,781 decisions，零 quarantine；
training shard 的 15,781 rows 和 151,683 visit entries 均已密封。

## Collection 资源证据

- first completed game：`72.288 s`，门为 `<180 s`；
- games complete：`834.031 s`，含 shard/manifest 封存总计 `855.184 s`，门为
  `<1,200 s`；
- throughput：`0.149675 games/s`，门为 `>=0.10`；
- 16 actors、单 GPU owner、maximum batch `16`，owner 未提前停止；
- queue wait P50/P95：`0.944 / 2.087 ms`，P95 门为 `<10 ms`；
- process peak RSS `1,093,844 KiB`、maximum actor peak RSS `1,022,220 KiB`、
  cgroup memory peak `5,933,441,024 B`。

所有 resource gates 为 true。已有 vLLM/ComfyUI 服务没有停止或修改。

## 冻结 probe 与复现性

update 为 pair `[0,48)` 的 96 games / 12,001 rows；control 为 pair `[48,64)` 的
32 games / 3,780 rows。probe 只读新 v27 corpus，不使用旧 self-play 或 BGA replay
拟合。两次从零 fit 得到完全相同：

- feature contract SHA256：
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- final parameter SHA256：
  `e33a237eaf6d5165f720fcadaf7ffe4ef8269b7b744f4667639fbb0e4b2697b8`；
- parameter payload SHA256：
  `7bc652b0989a76bfca979a9c3b357c67aba84c22098815fa8aa4596cbb4b463b`；
- OOF prediction SHA256：
  `8429d42680c46f41f244260e58bdb5848d97356d95ca7bb20fcd714ad172a092`；
- control prediction SHA256：
  `c64e63628177e57073b66fed26982e23571ffefa927c062819233fcb2f3d0a40`；
- public-age scale：`0 / 0.05853635 / 0.14156343 / 0.18264604`，SHA256
  `a2b36f4f6d6a92258817af658be7a20e8f2f8d3b5c8b0e4d115f3ade2bd306fb`。

repetition 1/2 为 `1.323 / 0.837 s`；包含唯一 control 的总 probe 为 `3.016 s`。
峰值 CUDA allocation `160,038,912 B`、process peak RSS `1,531,296 KiB`、cgroup
memory peak `1,004,937,216 B`。`reproducible=true`、
`parameter_bytes_match=true`，integrity/finite/bounded checks 全过。

update-only OOF 只显示弱信号：AUC `0.546577`、MSE `0.992249`，对应 best simple
为 `0.529070 / 0.997258`。它没有证明 unseen root 泛化；正式判定只看锁定后的
control。

## Development control 结果

| View | Candidate MSE | Best simple MSE | Candidate AUC | Best simple AUC | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Pair-macro | `1.028563` | `1.000291` | `0.423560` | `0.500000` | **FAIL** |
| Decision-micro | `1.025186` | `1.000266` | `0.436434` | `0.500000` | **FAIL** |

pair-macro prediction standard deviation 只有 `0.092421`，低于冻结下限 `0.10`；
sign accuracy 为 `43.5443%`。actor 0/1 AUC 为 `0.413673 / 0.480324`，对应 MSE
`1.035474 / 1.021752`，全部失败。age 2/3 AUC 为
`0.385011 / 0.543678`，也都低于 `0.58 / 0.65`。

16 个 control pairs 中只有 7 个 MSE gain 严格为正，低于 10-pair 门；mean gain
为 `-0.028272`，低于事前 `>0.03` 门，范围 `[-0.184498, 0.198712]`。描述性
bootstrap 95% 区间为 `[-0.079360, 0.027585]`，包含零。除完整性与 variance 上限外，
所有 outcome-quality gates 均失败。

先手影响没有被忽略：同 root 双座、pair-level split/weight 均保持，starter 0/1
与 actor 0/1 视图都已报告。失败不是把先手优势误当作 value signal。

## 隔离、停止条件与路线结论

- control 在 endpoint lock 前未读；Stage B 未生成；
- 未重新抓 replay，旧 g1–g4 self-play 没有参与 fit；
- 未读 recovery heldout、strength、Selection、Validation 或 Test payload；
- Stage A 失败后不允许调 ridge、fold、scale、feature、target、pair filter 或门槛，
  也不允许用 token `28` 扩样本挽救同一机制。

本结果关闭“current-parent on-policy terminal return + 1,335-feature fixed ridge +
public-age OOF scale”机制。v26 的旧混合策略 audit 有明显信号，而 v27 在同分布新
root 上反向泛化，说明问题不只是旧 policy drift；以完整终局 Monte Carlo return
直接监督浅层线性 public-state value 的方差和 root-level不确定性仍过大。下一路线
必须改变 target 或模型归纳偏置，并继续用新的 development root 快速筛选；不能把
样本量增加或 post-hoc 参数调整冒充独立 confirmation。

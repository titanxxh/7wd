# Rapid v28 成对终局优势策略更新：NO-GO

## 结论

Rapid v28 在 source commit
`f768279f0c64a3233aa87724eaf24cdd220dad6d` 上完成冻结训练、候选锁、全新
token `29` 的 64-root/128-game current-parent collection 和一次性 independent
audit。正式 verdict 为 **NO-GO**。

候选机械复现了 consumed development：pair-macro gain `+0.001561696`，两个
actor 均为正，10 个 discordant control pairs 中 9 个为正，BGA control NLL 与
accuracy 均未退化。但全新 token29 roots 上只有 12/33 discordant pairs 为正
（`36.36%`），64-pair macro gain 为 `-0.000262822`，bootstrap 95% interval
为 `[-0.000751057, 0.000220534]`。decision-micro 与 actor 0/1 gain 也全部为负。
开发集上的 chosen-action alignment 因而没有独立泛化。

候选 `policy.ts` 保持 private provisional 且用途为 forbidden；没有生成 bundle，
没有运行 parity、性能或 strength，也没有读取 recovery heldout、Selection、
Validation 或 Test。

## 实现与验证

冻结实现新增 paired-outcome corpus 对齐、PCG64 hierarchy sampler、训练/候选锁、
token29 collector、pair bootstrap 和 audit gate。正式运行前执行：

```text
docker run --rm --network none --user 1000:1000 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 \
  -m unittest discover -s tools/ai/tests -p 'test_neural_search_*.py'
```

结果为 `183/183` tests passed，耗时 `31.540 s`。另外逐行校验 v27 的
15,781 个 raw decisions 与 information/actor/legal actions/chosen action/terminal
return shard 完全对齐；update/control 分别含 28/10 个 discordant pairs。

正式 image 为 `seven-wonders-duel-dgx:25.11-v1`，image ID：
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。
runner SHA256 为
`35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611`。

## 候选训练与锁

两次 repetition 都从同一 v6 parent 开始，固定 16 updates、每步 128 BGA +
384 paired rows、learning rate `1e-5`。正式训练总耗时 `26.663 s`，第一次进度
为 `25.055 s`。两次 repetition 的下列身份完全一致：

- model-state SHA256：
  `94b87253b29d5f15284ba887d1e7cbce1d858fae451c8ef33448eaf95a0e3a81`；
- optimizer-state SHA256：
  `c1d8e16ed155a0f63bb0b4ade16e187274d03da08b68977e43e92923d6552181`；
- value-state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- sampled-row SHA256：
  `855e10992a8cfca1ec9b96f22babfb67d698260ab5d1620b89313bb2eb5cf85e`；
- 16-step metrics、control predictions、sampler initial/final state 与同名
  TorchScript bytes 均 bit-exact。

两份 formal `policy.ts` 文件 SHA256 都是
`a7a8385ae354f42406ac6acc4db8ed8fb5e8e7aaa028a75ad004a9948fb9ec0c`。
training report semantic/file SHA256：
`b70e9577f7018b71f2440ce5f46647f00ab61c4d275cf5fe41debc2e151dfce6` /
`eb136b158376ac23358558ba89d63349cdb27cfc65d30f295f911afa228b4e70`；
candidate lock semantic/file SHA256：
`d41d67762b95ee437908633a7b93a0de0967985cc7659167251fb05887b971b2` /
`cc8394859b2df199e93213233e699b3a794731dbd0b570168412e22563cb73d1`。

Consumed regression 的正式指标为：

| Metric | Parent / candidate | Gate |
| --- | ---: | ---: |
| Pair macro / micro gain | `+0.001561696 / +0.001501027` | pass |
| Actor 0 / 1 gain | `+0.001230771 / +0.001892620` | pass |
| Positive discordant pairs | `9/10` | pass |
| BGA NLL | `1.066746250 / 1.065591842` | pass |
| BGA accuracy | `62.890625% / 63.085938%` | pass |
| Self-play KL / argmax changed | `0.001202450 / 3.4127%` | pass |

## Token29 collection

候选锁之后才采集 token29；生成 policy 始终是原 v6 parent。collection 得到：

- 64 roots / 128 games / 16,042 decisions，零 quarantine；
- first game `73.236 s`，total `858.324 s`；
- throughput `0.149128 games/s`；
- 128 accepted clients，maximum batch `16`，queue P95 `2.085 ms`；
- GPU owner 未提前停止，全部 resource gates passed；
- semantic/file manifest SHA256：
  `6650b7a46a3a888e0442c2ee0c0742c9f544133b7009ab42dcc6ea0d16780142` /
  `927a5e4b8209dc3dd1a41558a2d0bea4ab8924bdaef8d808293df29e9d786464`。

采集期间只显示完成数、耗时、资源与 manifest hash，没有提前查看 outcome pattern。

## Independent audit

audit 耗时 `49.576 s`。候选重算的 16-step metrics、model/optimizer/value state、
sampler state 和 row identity 都逐项匹配 candidate lock。正式 outcome 指标为：

| Gate | Result | Verdict |
| --- | ---: | --- |
| Discordant pairs | `33/64` | pass (`>=32`) |
| Positive discordant fraction | `12/33 = 36.36%` | fail (`>=70%`) |
| Pair macro gain | `-0.000262822` | fail (`>=0.0005`) |
| Bootstrap 95% lower | `-0.000751057` | fail (`>0`) |
| Decision-micro gain | `-0.000249545` | fail (`>0`) |
| Actor 0 gain | `-0.000157445` | fail (`>0`) |
| Actor 1 gain | `-0.000368199` | fail (`>0`) |
| Parent→candidate KL | `0.001198205` | pass (`<=0.005`) |
| Argmax changed | `3.3849%` | pass (`1%..6%`) |
| BGA NLL | `1.066746250 → 1.065591842` | protection pass |
| BGA accuracy | `62.890625% → 63.085938%` | protection pass |
| BGA KL | `0.001247722` | protection pass |

Bootstrap 使用全部 64 pairs、NumPy PCG64 seed `20260805`、10,000 repetitions、
Hyndman-Fan type 7。audit report semantic/file SHA256：
`9160552f723d328e6b6d61b248f3129638f937c73e6e0b80b8025e1521e048a4` /
`41ff1b957dac657a2a262a53f0c6c1427c5ea142dd0a6d00edc8b7b173ae667e`；
文件 mode `0600`。

### TorchScript archive identity 注记

audit 实现额外比较了第三次跨进程 TorchScript archive 的 file SHA，因此报告中的
`identity` 为 false。这个额外比较不是训练配方中的语义差异：第三次重算的
model-state、optimizer-state、value-state、16-step metrics、sampler state 与 sampled
rows 全部和 candidate lock 相同；显式预注册的两次 repetition archive bytes 也一致。
一次不读取 token29 的机械复现再次得到相同 model/optimizer state，但 archive file
SHA 变为 `7edec4709ceadc6afee6245960bee0f2d7a558e649401685ec2ca46befa9de3e`，
证明跨进程 TorchScript zip bytes 不能替代 model-state 语义身份。

即使把该实现额外项按语义身份校正为 pass，上表六个独立 outcome gate 仍失败，
NO-GO 不受影响。token29 已消费，不重跑、不调整门槛或配方。

## 出口

Rapid v28 到此关闭。不得：

- 将 provisional candidate 升级为 bundle 或 Rapid seed；
- 使用 token29、v27 control、BGA control 或 recovery heldout 调参后声称 confirmation；
- 因为 BGA protection 通过而覆盖新的 current-parent outcome 反向证据；
- 进入 issue #33 的两次 12 小时训练、generation 96、Selection、Validation 或 Test。

后续如继续，必须另写新机制和全新独立数据票；不能修改 v28 的 update、loss、
sampler、winner filter 或门槛来挽救本候选。

# Rapid v26 actor-relative structured self-play leaf value：NO-GO

## 结论

Rapid v26 是有效的离线 **NO-GO**。两次完整 update cross-fit/final fit 逐 bit
复现，冻结 endpoint 后才读取一次 audit；整体、decision-micro、两个 actor、两个
starter relation、age 2/3、四代 AUC、variance 和 positive-pair 门均通过。但两个
事前冻结的稳健性门失败：

1. g3 audit MSE 为 `1.010667`，没有优于该代 best simple 的 `0.999651`；
2. 96-pair MSE gain bootstrap 95% CI 为 `[0.017043, 0.143243]`，下界没有严格
   大于 `0.02`。

结果因此是 NO-GO，而不是 INVALID。没有写 `structured_value.f32`、TorchScript
bundle 或 C++ candidate，没有读取任何 strength、Selection、Validation 或 Test root。

## 正式身份

- source commit：`dd35abc0f647c281ff02e69e0e60155191e25a31`；
- image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runtime：PyTorch `2.10.0a0+b558c986e8.nv25.11`、CUDA `13.0`、
  NVIDIA GB10、matmul/conv `tf32`；
- output：
  `artifacts/ai-training/rapid-v26-structured-selfplay-leaf-value/seed-20260805-v1/report.json`；
- report semantic SHA256：
  `101974815dfa5e0c259128e7f4431eacc46fec8533138c0e4ad3e3a497ac1c70`；
- report file SHA256：
  `e9008f029c2521a0f6f835376a986df34147e6117304a176d238b8545be85da6`；
- report mode/size：`0600` / `193,562 B`；output root 只有 `report.json`。

## 重复性与运行资源

两次 update 均读取 320 pairs / 640 games / 78,621 rows，并得到完全相同：

- feature SHA256：
  `c7f19bccf99ee93193dc6e4cda83737e025124370fb140ce00d8cc8567aee480`；
- final ridge parameter SHA256：
  `15ed7e3228f5872cb878c1a1b5820dcfc0fa6fb0b7bd957fc0e6d539a7f2c391`；
- OOF prediction SHA256：
  `2f879a75358a1bed9b75fdd5cfb100be113943fc2bca47c8aff95751eb406560`；
- age scale SHA256：
  `e7dc7a5e59cac161f7ae54f2b15706a2fe2ba8d6ec96c7e4885941288ce22879`；
- 16,040-byte parameter payload SHA256：
  `c6de0bde079388aecbdc1160bf624748b1acda2619ed1f3c0d62187c1325707a`；
- age 0/1/2/3 scale：
  `0.32160759 / 0.57596695 / 0.70865101 / 0.80675560`。

repetition 1/2 为 `7.661 / 7.110 s`，唯一 audit 为 `1.865 s`，总计
`20.034 s`。首个 2,048-row progress 在 `3.476 s`。峰值 CUDA allocation
`870,221,824 B`，process peak RSS `4,811,420 KiB`，cgroup memory peak
`2,761,093,120 B`。GPU 作业与已有 vLLM/ComfyUI 共存，没有停止或修改服务。

## Audit 结果

audit 为此前未读的每代 pair `[104,128)`：96 pairs / 192 games / 23,631 rows。
feature/prediction SHA256 分别为：

- `a52944b56cba091286243014afafbf39e78f45930bd8eef67f02713193be0a5a`；
- `784f83d47d725b2bd984d12e0276cebf2a1abf89aa84a21f1685eef01a53a855`。

| View | Candidate MSE | Best simple MSE | Candidate AUC | Best simple AUC | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Pair-macro | `0.919732` | `0.999902` | `0.653544` | `0.500000` | PASS |
| Decision-micro | `0.918730` | `0.999863` | `0.654593` | `0.500000` | PASS |

pair-macro sign accuracy 为 `60.1776%`，prediction standard deviation 为
`0.342594`。actor 0/1 AUC 为 `0.646847 / 0.661301`；age 2/3 AUC 为
`0.654461 / 0.771898`。这些门全部通过。

每代结果：

| Generation | Candidate MSE | Best simple MSE | Candidate AUC | AUC gate | MSE gate |
| --- | ---: | ---: | ---: | --- | --- |
| g1 | `0.877012` | `0.996614` | `0.681191` | PASS | PASS |
| g2 | `0.879156` | `0.999944` | `0.688358` | PASS | PASS |
| g3 | `1.010667` | `0.999651` | `0.584947` | PASS | **FAIL** |
| g4 | `0.912093` | `0.999770` | `0.660793` | PASS | PASS |

96-pair mean MSE gain 为 `0.080170`，58 pairs 严格为正，正数门恰好通过；但 gain
范围为 `[-0.849983, 0.711506]`，bootstrap 95% CI 下界 `0.017043` 未过事前
`>0.02` 门。失败来自跨 root pair 的长尾与 g3 行为分布，不是整体没有 outcome
信号。

## 隔离与停止条件

- `reproducible=true`、`parameter_bytes_match=true`、integrity 全过；
- audit rows 在 candidate lock 前未索引，development control 在 formal 中未重读；
- 未重新抓 replay、未生成 self-play、未读 recovery supervised heldout；
- 未读 strength、Selection、Validation 或 Test payload；
- `candidate_files=null`，不得事后放宽 g3 或 bootstrap 门，也不得把本参数写入
  parent bundle。

本结果关闭“旧 g1–g4 混合行为策略 terminal return + 固定 structured ridge +
public-age OOF scale”机制。可复用的学习结论是：actor-relative 表示确实包含较强
value 信号，但混合旧行为策略的 Monte Carlo return 存在足以破坏 pair-level 稳健性
的 policy-conditional 分布漂移。下一路线必须改变 target/data distribution 或显式
处理 epistemic uncertainty；不能只调整 ridge、fold、scale、generation weight 或
门槛。

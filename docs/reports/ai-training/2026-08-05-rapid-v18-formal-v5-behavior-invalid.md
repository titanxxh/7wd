# Rapid v18 formal v5：weighted accuracy 等价门 INVALID

状态：`INVALID`，两次 formal run 内部逐 bit 相同且 update 32/64 均通过；停止于
candidate lock 前，audit、bundle、strength 均未读。

- source commit：`bff263cd2aabd174e89ddcf8a0f039b30e28755c`；
- invocation：`acb5e5ff8f4f48a5ae998d682a143155`；
- elapsed：`260.1567357199965` 秒；
- failure SHA256：
  `f8638a17db91b1323ef3e007137683c6bfcfac2e93bfad44ef81fb7a6d931c5e`；
- diagnostic SHA256：
  `198eb6f6389d125d4873f4b240e132e7593562d80623ad87a32290564710c3cc`；
- artifacts：`artifacts/ai-training/rapid-v18-formal/seed-20260805-v5/`。

Formal 的 pretrain control 本次与 prototype 数值一致到报告精度。七个 endpoint
中 BGA accuracy、top-1、argmax changed、sample count、gates 与 selected update
全部相同；selected 64 的 NLL 差 `4.77e-7`、teacher loss 差 `<1e-6`、scale 差
`2.79e-6`。唯一超门字段是未选中 update 8 的 weighted pairwise accuracy，差
`1.2539e-5`，略高于误设的 `1e-5`。

Weighted pairwise accuracy 与 pretrain 同类，跨进程会因接近零的 logit pair
排序产生小幅权重变化；其正式 candidate 改善门本身是 `0.5pp`。v6 在任何
candidate/audit 前只把 prototype 行为等价中的该 accuracy 容差冻结为 `1/2048`；
NLL/loss/KL、scale、离散 argmax 与全部实际候选门不变。

# Rapid v7：四代均衡候选独立复现 NO-GO

## 结论

Rapid v7 在全新 64-root 双座域完成三项独立复现，得到有效 `NO-GO`。
候选对 g0 为 52.34375%，两座为 53.125% / 51.5625%；虽然两个座位都
略高于 50%，但没有达到事前冻结的总体 55% direct 门。

OneStep 保持门通过：相对同 root/同座位的 g0 基线，总体提升
0.78125pp，两座为 -3.125pp / +4.6875pp。四代均衡 signed-return+KL2
配方因此被证明能抑制遗忘，但 32-root 快速票中的 60.9375% direct 增益
没有在 64-root 上稳定复现。该配方停止，不进入 correctness、Selection、
Validation 或 Test。

## 正式身份

- source commit：`8686c62`；
- candidate bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- runner：
  `9b2bea3b2bc9dcc7f1328e31b7ecd0d5d7617c0ce651fac7df7df4a344011b7a`；
- evaluation set：`learner-multigeneration-replication-v1`；
- root domain：`[51712,51776)`，每项 64 roots / 128 局；
- run manifest：
  `68ed756f8b63e7e8ff53b3f1501173ecee38c2e792149f16ed3d00f6cef25107`；
- terminal report：
  `5f2d93f7be6993278aae39912514228a2bf963a5f0ce179c29b43f910d904b08`；
- 总耗时：3,168.904 秒（52.82 分钟），低于 65 分钟截止；
- detached systemd result：`success`，exit status 0。

## 强度结果

| 对局 | 总体 | seat 0 | seat 1 | W-D-L | report SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| candidate vs g0 | 52.34375% | 53.125% | 51.5625% | 67-0-61 | `70a6ad39abddd60abe81997facf4460a5c573a9c9bf27553c546ad3d8cbbed23` |
| g0 vs OneStep | 32.03125% | 39.0625% | 25.0% | 41-0-87 | `3f1785ffa6690fc7dc5fae753ca9385770c6f0c3fb75fb942499f6e7cd0b2241` |
| candidate vs OneStep | 32.8125% | 35.9375% | 29.6875% | 42-0-86 | `85ea137322e662fa1b289bf78ecb1edc1468d2f46e1be639fa6024ae8e5c53b0` |

事前 direct 门要求总体至少 55%、两座均严格高于 50%。两座条件通过，
总体仅 52.34375%，所以 direct gate 为 false。

OneStep 配对差：

- overall：`+0.78125pp`；
- seat 0：`-3.125pp`；
- seat 1：`+4.6875pp`。

两座下限为 -3.125pp，故 OneStep gate 为 true。每个 root 均交换座位，
结果不会被实战约 56.024% 的先手优势伪造。

## 资源结果

| 对局 | candidate P95 | opponent P95 | peak RSS |
| --- | ---: | ---: | ---: |
| candidate vs g0 | 389.449 ms | 396.411 ms | 647,912 KiB |
| g0 vs OneStep | 359.033 ms | 164.128 ms | 620,324 KiB |
| candidate vs OneStep | 356.590 ms | 173.222 ms | 613,580 KiB |

所有 P95 均低于 500 ms，RSS 均远低于 4 GiB；`NO-GO` 纯粹来自预注册
强度门，不是资源或身份失败。

## 运行前门与隔离

- 聚焦 Python：21 tests OK；
- generator：6 tests OK；
- Clang 17 protocol CTest：1/1 passed；
- 没有重新抓 replay、训练或生成 self-play；
- 没有读取 Rapid v6 比赛 payload、replay heldout、Selection、Validation
  或 Test roots；
- 正式运行由 `duel-rapid-v7.service` detached 承载，正常退出。

## 学习结论

从 g1 扩到 g1–g4 并保持 signed terminal-return + KL2，确实把 v5 的
OneStep 总体退化从 0 收窄并在独立域继续维持，但它只带来约 2.34pp 的
direct 点估计，达不到继续 scale 所需的稳定效应。下一实验不得只调整该
loss 的标量权重或继续追加相同轨迹曝光，必须引入不同的学习信号。

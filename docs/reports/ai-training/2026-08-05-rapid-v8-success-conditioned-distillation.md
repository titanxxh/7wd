# Rapid v8：成功条件化离线蒸馏 NO-GO

## 结论

Rapid v8 在新 16-root screen 上对 g0 得到 59.375%，满足事前冻结的灾难
筛查门；但在随后新 32-root confirmation 上只有 34.375%，两个座位分别
为 28.125% / 40.625%，因此得到有效 `NO-GO`。screen 是假阳性，不能授权
64-root 复现、correctness、Selection、Validation 或 Test。

候选对 OneStep 为 48.4375%，同根同座位的 g0 基线为 35.9375%，总体增量
为 +12.5pp，两个座位为 +18.75pp / +6.25pp，OneStep 保持门通过。这说明
成功条件向量并非完全没有行为信号，但它没有形成相对 g0 的稳定策略改进；
当前 success-conditioning 配方停止，不追加 root 或调整条件/KL 权重。

## 正式身份

- source commit：`dff5c347906f0978ca4d903ce1d311bffd2660a3`；
- profile：`success-conditioned-g1-g4-kl2`；
- candidate bundle：
  `6243ef225535675563bde6b0e51793fbe3347decd812e8c26d68126c3f880051`；
- evaluation runner：
  `a6df8bdc6dd6c3d422d438ad4beef5e2feb272fdeb44446b5773d1975c4c8b5e`；
- run manifest：
  `4b23e0aab0f290086bf749085860c81cf958e5fa1c5583ee5b511448956d68cb`；
- training report：
  `15d2837f26bfc4c189db58bed7e63a1346a434eeb061ecb89c056ddbc1173278`；
- terminal report：
  `5a769818b3c2adf48032db9e65a4336021eaf85f66478e98888f1735c7626219`；
- 总耗时：2,437.145 秒（40.62 分钟），低于 65 分钟硬截止；
- detached user systemd service 正常退出，exit status 0。

## 训练与折叠

训练从冻结 g0 启动，只优化 512 维 `e_success`，使用既有 g1-g4 的 1,024
局、126,133 个 self-play 决策和冻结 demonstration corpus，不生成新数据。
256 updates 共处理 524,288 samples，用时 22.314 秒，吞吐
23,496 samples/s。最终条件向量 norm 为 0.288520，部署分支 KL 为
0.009834。

`z=+1` 条件向量折叠进 encoder bias 后，合法动作 logits 最大绝对误差为
`3.4869e-5`，通过预注册的 `5e-5` 门。value head 在训练前、训练后和折叠后
均保持：
`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。
所有训练数值有限，bundle 仍是普通 `dense-resmlp-v1`；强度失败不是数值、
导出或资源故障。

## Screen

screen 使用 `learner-success-conditioning-v1-screen=[51840,51856)`，每个 root
交换座位，共 32 局：

| 比较 | 总体 | seat 0 | seat 1 | W-D-L | candidate / g0 P95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate vs g0 | 59.375% | 81.25% | 37.5% | 19-0-13 | 291.01 / 289.20 ms | 631,352 KiB |

冻结 screen 门只要求总体至少 50%、两座至少 37.5%；候选恰好压线通过
seat 1 门，因此程序写入 confirmation armed marker
`e33965139941ed0f4b3ad90ad91b3d6ff58c0b8fd552cff078962443848d8385`。
screen 不构成 GO 证据。

## Confirmation

confirmation 使用此前未读的
`learner-success-conditioning-v1-confirmation=[51968,52000)`；每项 32 roots、
64 局：

| 比较 | 总体 | seat 0 | seat 1 | W-D-L | 双方 P95 | Peak RSS | report SHA256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| candidate vs g0 | 34.375% | 28.125% | 40.625% | 22-0-42 | 348.77 / 346.74 ms | 638,796 KiB | `256fe399444560b5584b85e235cb4beb56a12942528517c65a1b995f77edd41c` |
| g0 vs OneStep | 35.9375% | 46.875% | 25.0% | 23-0-41 | 360.11 / 155.57 ms | 593,916 KiB | `8935bc4b90a87430602060ff71542e247e53d3b49b3b6c3677414818d18aaaca` |
| candidate vs OneStep | 48.4375% | 65.625% | 31.25% | 31-0-33 | 264.10 / 139.46 ms | 605,796 KiB | `bfbfbe9b5613db8d84c4bf28e3754f591ecbce3f1692a21eebfc4c4edc60eec8` |

事前 direct 门要求总体至少 51.5625%、两座至少 46.875%；三项均失败。
OneStep 配对差为：

- overall：`+12.5pp`；
- seat 0：`+18.75pp`；
- seat 1：`+6.25pp`。

因此 terminal report 中 `direct=false`、`one_step=true`，机械裁决为
`NO-GO`。所有 decision P95 都低于 500 ms，peak RSS 都低于 4 GiB。

## 先手控制、隔离与学习结论

每个 root 均交换座位，OneStep 增量也在同 root/同座位内计算；现有实战
约 56.024% 的先手胜率不能制造 screen 或 confirmation 差异。confirmation
仍表现出很大的座位差，因此两个座位门必须继续保留。

本轮没有重新抓 replay、生成 self-play，或读取 Rapid v7 比赛 payload、
replay heldout、Selection、Validation、Test。正式运行前的 generator、
聚焦 Python、Clang 17 protocol CTest、真实输入身份和 clean-worktree 门均
通过。

成功条件化在小 screen 上表现良好，却在独立 confirmation 上相对 g0 下降
15.625pp，同时相对 OneStep 上升 12.5pp。它更像一次改变策略分布的定向偏移，
而不是可复现的 policy improvement。下一票不得继续调整该 embedding 或
KL 标量；应回到可信 expert-policy 数据，先检验不含终局条件和 self-play
visit target 的 expert-only 优化是否还能抬高 g0。

# Rapid v5 v1 资源门 INVALID 报告

日期：2026-08-04  
规格：[Rapid v5：Outcome-aware policy improvement + g0 KL 恢复](../../specs/ai-training/2026-08-04-rapid-v5-outcome-kl-recovery.md)

## 裁决

- v1 正式裁决为 **`INVALID`**，不是强度 `NO-GO`。
- `winner-kl1` 的 16-root screen 完成后，g0 对手 decision P95
  为 `501.670473 ms`，超过预注册 `500 ms` 门 `1.670473 ms`。
- 编排在资源验证处立即停止；`signed-kl1`、`signed-kl2` screen
  和全部 confirmation roots 均未读取。
- `[50928,50944)` 已永久停用，不得续跑、追加或用于选档。

终态报告 canonical SHA256 为
`23305c1442f1db0a3484908f9c052eddf3cbcab316e8a7bd8d79ece26e7f7e91`，
文件 SHA256 为
`bcf60250b664183b1454a5c1c680e9a921a371fd784ee2723bb7e374cd634b0f`。

## 有效训练证据

三档均从相同 g0 checkpoint 完成 64 updates，训练子进程随后退出。
三档 value head 的 before/after logical SHA256 均为
`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`，
证明 value 位级冻结成功。

| Profile | Training report | Bundle | Training peak RSS |
| --- | --- | --- | ---: |
| `winner-kl1` | `189c291233236e7e3e15cc402c7a357292e3a398c08d1102940bfc3265014e83` | `a1ba0880341c5255964daa9f0ba94f768d2baeeb131e5831b98439b4a8278c6f` | 5,272,480 KiB |
| `signed-kl1` | `cd5a059f0fff8b4559f6e8bad4beeef7b0df977344fc4b451c1db7205504943d` | `d7c0e1a1cf43a35f613e7ac2869be9e11a7bd47fd4349420e4c7f9a22dc93d7e` | 5,104,616 KiB |
| `signed-kl2` | `5819a7dbc1f91440f85db349aa93ef12f0d0948b64d1ac724d78c1c39ecbdada` | `04bb3dae423e30fa9f199a006d4c2970508d03867b924115ab17b63c4b283084` | 5,104,084 KiB |

训练 RSS 不是评估 `<4 GiB` 门的测量对象；训练已在独立子进程
退出，首档 runner peak RSS 仅 `638,212 KiB`。

## 资源诊断

对已完成 scratch shards 做只读聚合（不运行新 root）得到：

| 项 | 候选 | g0 对手 |
| --- | ---: | ---: |
| decision P95 | 491.696486 ms | **501.670473 ms** |
| decision max | 836.211531 ms | 719.349625 ms |

当时使用 3 个 evaluation workers，每个 runner 内部使用 16 个 search
workers；尾延迟越界与多 runner CPU 竞争一致。本次未将 screen 分数
写入报告或用于选档，所以不能据此判断 `winner-kl1` 强度。

## 合同与隔离

| 合同 | 值 |
| --- | --- |
| Source commit | `f560771` |
| Run manifest | `fc59c744522feaefcb8e450fe14e2aae6e5bc9a275ed93c57da8caa5f900cf50` |
| Screen armed marker | `a3ac662a0c98f00d76321de398da481bcce21e9dd5d28c4d75577481f6ee9b5e` |
| Evaluation runner | `e3a6b1f468e7aeeab31a18e6a8356cec837e782d7137b2443d6f61b1735d76eb` |
| Elapsed | 507.615445 s |

run manifest 记录未重新抓取 replay、未生成 self-play，未读 replay
heldout、Rapid v3/v4 比赛 payload、Selection、Validation 或 Test。

## 出口

只允许一张纯执行恢复票：绑定三份已密封 bundle，不重训练、
不改学习目标或 500 ms 门，在全新 screen/confirmation 根域使用
2 个 evaluation workers。

# Rapid v18 formal v7：runner recovery 18A GO

状态：18A `GO`。在首次 strength v1 于零对局处暴露 C++ root registry 漏项后，
v7 从 clean source 完整重做两次训练、candidate lock、fresh audit、bundle、
8,192-state parity 与 runner gates。v7 没有复用 v6 state，没有重新抓 replay，
也没有生成新 logical game。三个 strength evaluation set 仅以 `root-count=0`
验证 parser/name/domain；Screen、Confirmation、Replication 的任何 root game 均未
读取。

## 身份与命令

- source commit：`c961ed59da4bb2c9b4d1451d95a7d5ab96e72786`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `e7c36344c43db8f1423f5bbe49abf541f3c69b55e1f174f6b72f8e6212d7ee8c`；
- report SHA256：
  `840e5d119c2aea5b27d4ff8dee76a3d0a9bd1636487620b05bc5dd849d3bd926`；
- candidate lock SHA256：
  `7f2d2dafb06e68cad83697715cc3f8cda3d8b04bed65806f1d2f1c5dc687ea7d`；
- audit report SHA256：
  `085ac7a65904a14127495184d22a5d784b2b412816197402f4c10a79a0a5f78f`；
- logical checkpoint SHA256：
  `fe6c109084261f4488935e7e54d6e3d672b3b335444a2dcaeaf058234684d9d4`；
- candidate state SHA256：
  `0a16e05f6c17238bfad5a241840ce833aea41d1a706eeaabc663637c1579fe6d`；
- bundle SHA256：
  `575b932892e9a1172104c4f3f0fb043f69e99b8aaf7ec1838e9317e451e583b1`；
- `policy.ts` SHA256：
  `8daf54b72d2de6ba60e7393a95ab085e95eb5614281390a7ab9567f7c9fbb418`；
- policy ID：`6294786706653159703`。

正式命令在 pinned image 内运行：

```text
python tools/ai/run_neural_search_anchored_formal.py \
  --runner /workspace/build/duel_evaluation_runner \
  --output artifacts/ai-training/rapid-v18-formal/seed-20260805-v7
```

Artifact：
`artifacts/ai-training/rapid-v18-formal/seed-20260805-v7/`。

## Reproduction 与 fresh audit

两次 run 的 selected update 都是 `64`，candidate state 都为
`0a16e05f…9fe6d`；除时间与 peak memory 外的正式 reproducible view 相同。
Fresh audit 的两次 candidate metrics 完全相同，全部九项 gate 为 true：

| 指标 | v6 parent | v7 candidate | 差值 |
|---|---:|---:|---:|
| BGA NLL | 0.9966953 | 0.9972869 | +0.0005916 |
| BGA accuracy | 66.016% | 66.357% | +0.342pp |
| Teacher pairwise loss | 1.0602777 | 1.0085237 | -4.881% |
| Teacher pairwise accuracy | 47.672% | 48.772% | +1.100pp |
| Teacher top-1 | 23.535% | 24.121% | +0.586pp |

BGA/teacher `KL(v6||candidate)` 分别为 `0.00174034`、`0.00184109`；teacher
argmax changed 为 `3.125%`。Audit 固定读取 `2,048 BGA + 2,048 preference`
samples，未读取 supervised heldout、Selection、Validation 或 Test。

## Bundle、parity 与 runner

Bundle 继续保持唯一外部 seam
`(information_state, legal_mask) -> (masked logits, actor value)`，architecture 为
`anchored-structured-residual-v1`，search 为 `release-search-v1`。CPU eager 与
TorchScript 在 control+audit 共 `8,192` 个状态上 logits、value、argmax 和非法
mask 逐 bit 相同，maximum absolute error 为 `0`。

Runner 的 `bundle-contract`、`bundle-search-contract`、`bundle-route-parity` 均
`ok=true`。新增 root-domain gate 对以下三组分别使用正确 start 和
`root-count=0`，runner 均先识别 evaluation set，再返回该 set 的 domain 拒绝：

- Screen `[54400,54416)`；
- Confirmation `[54528,54560)`；
- Replication `[54656,54720)`。

这些调用不加载或运行任何 game root，只证明 C++ 与 Python registry 一致。Formal
总耗时 `285.447 s`，process peak RSS `5,820,072 KiB`，cgroup memory peak
`5,819,072,512 bytes`，peak CUDA allocation 低于 `1 GiB`。

## 出口

v7 是唯一可进入 strength v2 的 Rapid v18 offline 输入。Strength 必须绑定本报告、
candidate lock、audit、checkpoint、bundle 与 runner 的完整 SHA256；仍按原冻结顺序
执行 Screen，只有通过才 arm Confirmation。不得复用 v1 scratch、调整 recipe、
search、阈值或 root。

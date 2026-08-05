# Rapid v19：bit-exact frozen TorchScript export

状态：19A `GO`，fresh Screen outcome `NO-GO`；Rapid v19 已关闭，Confirmation 与
Replication 未读。

## 目的

Rapid v18 在 fresh Screen 上 outcome 通过，但 anchored scripted bundle 的 decision
P95 为 `2.029 s`。诊断证明 `_action_keys()` 固定子图在每次 inference 重算；仅执行
`torch.jit.freeze` 可在正式 8,192 状态保持逐 bit 相同，并在 256 个真实 BGA
单状态得到 `5.197x` P95 forward speedup。Rapid v19 不改训练、权重、logits、search
预算或强度阈值，只把 v7 candidate 导出为常量折叠后的部署图，并用全新 roots
重新验证因新 bundle hash/policy ID 产生的完整搜索行为。

## 冻结输入

- v7 offline report SHA256：
  `840e5d119c2aea5b27d4ff8dee76a3d0a9bd1636487620b05bc5dd849d3bd926`；
- v7 candidate lock SHA256：
  `7f2d2dafb06e68cad83697715cc3f8cda3d8b04bed65806f1d2f1c5dc687ea7d`；
- v7 audit report SHA256：
  `085ac7a65904a14127495184d22a5d784b2b412816197402f4c10a79a0a5f78f`；
- v7 checkpoint SHA256：
  `fe6c109084261f4488935e7e54d6e3d672b3b335444a2dcaeaf058234684d9d4`；
- v7 bundle/policy SHA256：`575b9328…e583b1` / `8daf54b7…fbb418`；
- v7 candidate state SHA256：`0a16e05f…9fe6d`；
- recipe、parent、data/split/preference/audit hashes 与 v7 完全相同。

Formal v19 不读取 v18 per-game payload，不重新抓 replay、不生成 logical game、不
训练、不调参。v18 report 的 aggregate timing 只作为立项诊断，不能成为 v19 gate。

## 19A：formal frozen export

从 clean implementation commit 在 pinned image 运行，输出到
`artifacts/ai-training/rapid-v19-frozen-export/seed-20260805-v1/`：

1. 逐项验签 v7 report/lock/audit/checkpoint/bundle 与 runner；
2. CPU 加载原 `policy.ts` 并 `.eval()`，唯一转换为
   `torch.jit.freeze(module)`；禁止 `optimize_for_inference`、trace、重新 script、
   quantize、compile、改 dtype 或改权重；
3. 保存 frozen `policy.ts` 到私有 building 目录，使用原 checkpoint、training mix、
   architecture `anchored-structured-residual-v1` 与 search `release-search-v1` 创建新
   schema-v2 manifest，再原子 rename；
4. 在 v7 相同 control+audit 共 8,192 状态比较 original/frozen：legal logits、
   actor value、argmax、illegal `-1e9` 必须逐元素相同，maximum error `0`；
5. 以 256 个冻结 BGA control 单状态、CPU 1 thread、各 8 次 warmup 测 forward，
   frozen P95 `<=4 ms`、相对 original P95 speedup `>=4x`；记录每个样本 ns；
6. Python load、C++ `bundle-contract`、`bundle-search-contract`、
   `bundle-route-parity` 与三组 v19 zero-count root-domain CLI gate 全过；
7. 报告封存 original/frozen policy、new bundle/policy ID、runner、所有 input 与
   parity/benchmark hashes。总时限 `120 s`，peak RSS `<8 GiB`。

任一 identity/parity/benchmark/runner 失败为 19A `NO-GO` 或基础设施 `INVALID`；
不得打开 strength root。

## 19B：fresh-root strength

在 Python/C++ root registry 同时注册并以 focused tests 验证互不重叠：

| 阶段 | evaluation set | root domain | games |
|---|---|---:|---:|
| Screen | `learner-anchored-frozen-v1-screen` | `[54784,54800)` | 32 |
| Confirmation | `learner-anchored-frozen-v1-confirmation` | `[54912,54944)` | 每组 64 |
| Replication | `learner-anchored-frozen-v1-replication` | `[55040,55104)` | 每组 128 |

所有 root 同 root 双座位，evaluation workers `2`、root batch `1`。Screen candidate
vs Rapid v6 parent：overall `>=0.5625`、两 seat 均 `>=0.5`，双方 decision P95
`<=500 ms`、RSS `<4 GiB`。任一失败立即 `NO-GO`，不得读 Confirmation。

Screen GO 后按固定顺序运行 candidate-vs-parent、parent-vs-OneStep、
candidate-vs-OneStep：

- direct overall `>=0.515625`，两 seat 均 `>=0.46875`；
- 相对 OneStep paired delta overall `>=0`，两 seat 均 `>=-0.03125`；
- 双方 P95/RSS 同上，零非法动作、NaN、crash、OOM、fallback、identity mismatch。

Confirmation GO 才授权 64 个 replication roots 上相同三组和 gates。19B 不含
replication 最多 `45` 分钟，replication 最多 `90` 分钟。不得追加 root、改变
evaluation workers/search、按 v18 outcome 调阈值或复用 v18 roots。

## 出口

19A、Screen、Confirmation、Replication 全部 GO 后，新 immutable bundle 才成为
Rapid seed GO，并授权进入 #33 两个独立训练 seed；Selection/Validation/Test 仍未
读。任何有效门失败都关闭 Rapid v19，不以 v18 outcome 或离线 bit-exact 替代。

# Rapid v20：identity-preserving runtime freeze

状态：20A `GO`，fresh Screen outcome `NO-GO`；Rapid v20 已关闭，Confirmation 与
Replication 未读。

## 目的

Rapid v19 证明 `torch.jit.freeze` 可将 anchored candidate 的 256-state forward P95
从 `36.468 ms` 降到 `2.821 ms`，并使完整决策 P95 达到 `309.864 ms`；但将冻结图
另存为新 bundle 改变了 bundle hash 与 policy ID。Neural search RNG 合同包含 policy
ID，因此 v19 不是完整搜索行为 identity-preserving 的部署替换，其 fresh Screen
outcome 为 `0.34375` 并有效失败。

Rapid v20 保留 Rapid v18 v7 的原始 manifest、`policy.ts`、bundle SHA256
`575b9328…e583b1` 与 policy ID `6294786706653159703`。唯一变化是在 C++
`FrozenPolicyBundle::Load` 验签并 `.eval()` 后，对 architecture
`anchored-structured-residual-v1` 的内存 module 执行 `torch::jit::freeze`，再交给
inference route。Dense parent 不转换；磁盘 artifact、policy contract、search 参数、
权重、dtype、logits/value 与 RNG seed derivation 均不变。

## 冻结输入与禁止项

- v7 formal report：
  `840e5d119c2aea5b27d4ff8dee76a3d0a9bd1636487620b05bc5dd849d3bd926`；
- v7 bundle：
  `575b932892e9a1172104c4f3f0fb043f69e99b8aaf7ec1838e9317e451e583b1`；
- v7 `policy.ts`：
  `8daf54b72d2de6ba60e7393a95ab085e95eb5614281390a7ab9567f7c9fbb418`；
- v7 policy ID：`6294786706653159703`；
- Rapid v6 parent bundle：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- v19 formal/report 只证明 freeze 的 bit-exact 与性能性质；v19 Screen outcome 不得
  复用、合并或用来调阈值。

本路线不训练、不抓 replay、不生成 logical game、不改 manifest 或另存模型，不使用
`optimize_for_inference`、trace、重新 script、quantize、compile、dtype/weight 变换，
也不改变 search budget、belief、worker、seat 或 opponent 合同。

## 20A：runtime implementation 与 formal gate

1. 新增单一 C++ runtime transform helper。原 module 先 `.eval()` 并通过既有 output
   contract；仅 anchored architecture 调用 C++ `torch::jit::freeze`，dense architecture
   保持 `none-v1`。转换后再次验证 output contract。
2. `FrozenPolicyBundle` 暴露只读 runtime transform metadata；它不进入 bundle identity
   或 RNG。新 runner contract mode 必须证明 v7 candidate 为
   `torch-jit-freeze-v1`，parent 为 `none-v1`，二者 policy hash/ID 与磁盘 manifest
   精确相同。
3. C++ focused contract 以临时 dense/anchored bundles 验证分支；runner CLI regression
   验证真实 candidate/parent identity、search contract 与 sequential/parallel route
   parity。
4. 从 clean implementation commit 在 pinned image 重新运行 v7 control+audit 共 8,192
   状态 raw/runtime parity：legal logits、actor value、argmax、illegal `-1e9` 逐元素
   相同，maximum error `0`。此步骤不保存新 policy。
5. 同一 256 BGA control、CPU 单线程、各 8 次 warmup，runtime-frozen P95 `<=4 ms`
   且相对 raw speedup `>=4x`；记录全部 ns 样本。
6. 新 runner 对原 v7 bundle的 `bundle-contract`、`bundle-search-contract`、
   `bundle-route-parity` 与三组 v20 zero-count root-domain CLI gate 全过。Formal 不产生
   root game。
7. Formal report 封存 source、runner、v7/v19 evidence、runtime transform、parity、
   benchmark 与所有 input hashes；总时限 `120 s`，process peak RSS `<8 GiB`。

任一 identity、transform、parity、benchmark 或 runner 失败为 20A `NO-GO` 或基础设施
`INVALID`，不得读取 strength root。

## 20B：fresh-root strength

Python/C++ registry 同时注册下列互不重叠的全新 domains：

| 阶段 | evaluation set | root domain | games |
|---|---|---:|---:|
| Screen | `learner-anchored-runtime-frozen-v1-screen` | `[55168,55184)` | 32 |
| Confirmation | `learner-anchored-runtime-frozen-v1-confirmation` | `[55296,55328)` | 每组 64 |
| Replication | `learner-anchored-runtime-frozen-v1-replication` | `[55424,55488)` | 每组 128 |

所有 root 使用同 root 双座位、evaluation workers `2`、root batch `1`。Screen 为原
v7 candidate vs Rapid v6 parent：overall `>=0.5625`、两 seat 均 `>=0.5`，双方
decision P95 `<=500 ms`、RSS `<4 GiB`。任一失败立即关闭 v20，不得读 Confirmation。

Screen GO 后固定顺序运行 candidate-vs-parent、parent-vs-OneStep、
candidate-vs-OneStep：

- direct overall `>=0.515625`，两 seat 均 `>=0.46875`；
- 相对 OneStep paired delta overall `>=0`，两 seat 均 `>=-0.03125`；
- 双方 P95/RSS 同上，零非法动作、NaN、crash、OOM、fallback 或 identity mismatch。

Confirmation GO 才授权 Replication 上相同三组与门槛。Screen 单独停在 reviewable
checkpoint；Confirmation 最多 `45` 分钟，Replication 最多 `90` 分钟。不得追加
root、复用 v18/v19 root、改变 runner transform/search 或按 outcome 调阈值。

## 出口

20A、Screen、Confirmation 与 Replication 全部 `GO` 后，原 v7 immutable bundle 加
versioned runtime transform 才成为 Rapid seed GO，并授权进入 #33 两个独立训练
seed。Selection、Validation 与 Test 在此前始终不可读。任何有效门失败都关闭 v20。

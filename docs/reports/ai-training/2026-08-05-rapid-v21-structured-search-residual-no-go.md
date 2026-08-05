# Rapid v21 structured search-policy residual：Prototype NO-GO

日期：2026-08-05  
规格：[Rapid v21 预注册](../../specs/ai-training/2026-08-05-rapid-v21-structured-search-policy-residual.md)

## 裁决

Rapid v21 Prototype 为有效 `NO-GO`。两次从零训练排除 elapsed time 与 peak CUDA
bytes 后逐字段相等，所有 model/pretrain state hash 一致；但是七个 endpoint 的
search visit loss 与 search top-1 两项主门均失败，因此没有 selected endpoint。
按预注册合同，不执行 formal、不发布 bundle、不读取任何 strength root。

- source commit：`ff2f72b26bb291a54865a9a672cc5d63f58c699e`；
- canonical report SHA256：
  `d2f7e197ceba5c4010fd6b2ac7ea4b6e52534120292b4a6fb6160587e0e6619d`；
- report file SHA256：
  `2f8dafafb4491c013841b3204da5d3514e0d225f6c6d96c5cdc28cf7851d17c6`；
- elapsed：`215.154s`；
- repetition 1/2 learner elapsed：`119.058s` / `91.744s`；
- peak CUDA allocated：`1,071,138,304` / `1,072,457,216` bytes；
- verdict：`NO-GO`，`reproducible=true`，两个 `selected=null`。

## 主门结果

Frozen v6 baseline 在 2,048 条未训练 self-play control rows 上为：

- visit loss `1.1346356273`；
- visit top-1 `81.34765625%`。

事前门槛分别为 visit loss 至少降低 `2%`，即 `<=1.1119429147`；top-1 至少提高
`0.5pp`，即 `>=81.84765625%`。实际最优点为：

| 指标 | 最优 endpoint | 实测 | 相对 baseline | 门槛 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| visit loss | 32 | `1.1292642057` | `-0.4734%` | `<=-2%` | FAIL |
| visit top-1 | 64 | `81.591796875%` | `+0.244140625pp` | `>=+0.5pp` | FAIL |

Update 4 起 self-play argmax changed 已进入 `[1%,10%]`，但主门仍同时失败。不能把
“方向正确但幅度不足”事后解释为通过，也不能降低阈值、扩大 residual scale、追加
updates 或挑选 control 最优 state。

## 保护门

Update 64 可说明失败边界：

| Control | Baseline | Update 64 | 预注册保护 | 结果 |
| --- | ---: | ---: | --- | --- |
| BGA NLL | `1.0447920635` | `1.0441741496` | 增量 `<=0.002` | PASS |
| BGA accuracy | `63.818359375%` | `63.76953125%` | 下降 `<=0.25pp` | PASS |
| Teacher pairwise loss | `1.0159804156` | `1.0257856948` | 退化 `<=1%` | PASS |
| Teacher pairwise accuracy | `48.96637450%` | `48.85167012%` | 下降 `<=0.5pp` | PASS |
| Teacher top-1 | `22.705078125%` | `22.705078125%` | 下降 `<=0.5pp` | PASS |
| BGA / teacher / search KL | `0` | `0.000349 / 0.000372 / 0.000382` | 各 `<=0.02` | PASS |
| Search argmax changed | `0` | `1.806640625%` | `[1%,10%]` | PASS |

这说明实现没有遗忘、数值不稳定或 scale 被完全压死；失败来自已有 visit target 对
frozen v6 parent 提供的增量信息太小。Baseline 本身已经在 control 上达到
`81.35%` search top-1，64 updates 的新结构化 residual 只能再改变约 `1.81%` 的
argmax，未形成预注册的最小离线效应。

## 输入、隔离与复现

- 四代 manifest hash 分别为 `a6320892…40cb`、`60f34728…694`、
  `fb7f0bc7…e24e`、`e9eb08c8…2740e`；所有 shard file hash 在运行前重算通过；
- pair split 为每代 update/control/audit `160/48/48` games，两个 seat 不拆分；
- update/control decisions 与规格逐项一致；
- 新增 policy-only memmap path，并由回归测试证明 terminal-return 数组一旦访问即抛错；
  正式运行记录 `terminal_return_target_read=false`；
- audit payload、Rapid v18–v20 比赛 payload、fresh strength、Selection、Validation、
  Test 均未读取；没有新对局、没有 replay refetch；
- 两次 pretrain state 均为
  `2efbef2a75637e9e0b2a4fd48065a8bed7e6a42040eabd6cdd2e2cb740688bf2`，
  pretrain BGA/teacher 行为逐项匹配冻结 Rapid v18 值；
- 运行期间既有 vLLM 与 ComfyUI 未停止，训练未 OOM。

聚焦验证：

```text
python3 -m py_compile \
  tools/ai/neural_search/selfplay.py \
  tools/ai/neural_search/structured_search_residual.py \
  tools/ai/probe_structured_search_residual.py

docker run ... python -m unittest \
  tools.ai.tests.test_neural_search_structured_search_residual \
  tools.ai.tests.test_probe_anchored_structured_policy \
  tools.ai.tests.test_neural_search_multigeneration
# 16 tests OK
```

正式命令：

```bash
docker run --rm --gpus all --ipc=host \
  --user 1000:1000 --env HOME=/tmp/duel-home \
  --env PYTHONPATH=/workspace/7wd \
  --mount type=bind,src=$PWD,dst=/workspace/7wd \
  --workdir /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 \
  tools/ai/probe_structured_search_residual.py \
  --output artifacts/ai-training/rapid-v21-structured-search-residual-prototype/seed-20260805-v1
```

## 出口

Rapid v21 关闭。不得运行 formal 或 `[55552,55872)` 三组 fresh strength 域，也不得
在本配方内扫描 visit weight、KL、updates、generation weight、winner filter 或 scale。
下一路线必须提供 v6、OneStep preference 和旧 g1–g4 visit distribution 之外的新
增量监督，或改变搜索产生训练 target 的方式；仅对同一旧 target 增加曝光没有依据。

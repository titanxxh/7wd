# Rapid v17 structured-action prototype v2：NO-GO

状态：`NO-GO`。结构化表示显著学到 historical OneStep preference，但 cold
warm-start 与 BGA 保持门失败；不授权正式 Rapid v17、新强度 root 或复用权重。

## 冻结执行与隔离

- source commit：`e0c271ba4216cf3ed8a1958197957e8163b8c6b3`，clean worktree；
- image：`seven-wonders-duel-dgx:25.11-v1`；
- command：
  `python -u tools/ai/probe_structured_action_policy.py --output /workspace/7wd/artifacts/ai-training/rapid-v17-structured-action-prototype/seed-20260805-v2`；
- report SHA256：
  `cca2d201783af82a8db3ecdffd3ed2ec7a7ae37552d32436eaef907fb31a1041`；
- runtime：234.54698958500376 秒；两次 repetition 分别 121.92019122199417、
  111.55008345600072 秒；
- peak CUDA allocation：755,369,472 / 754,730,496 bytes；
- 参数：953,606；action descriptor：
  `55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`。

只读取既有 BGA/preference `update/control` payload 与冻结 partition 元数据；报告
确认 audit payload、strength roots、Selection、Validation、Test 均未读，未重抓
replay、未生成新逻辑对局。第一打点、warm-start 和总运行均通过 45/180/480 秒
时限。

独立复核从 private `report.json` 去掉 `report_sha256` 后重算得到同一 SHA；两次
run 去掉 repetition/时间/peak memory 后逐字段完全一致，包括每个 model-state
hash、metric 与 gate。

## 机械结果

Warm-start historical BGA control：NLL 1.4451769590377808（要求 `<=1.15`），
accuracy 0.4541015625（要求 `>=0.60`），两门均失败。Preference 前的 teacher
基线为 pairwise loss 0.8482882383304395、pairwise accuracy
0.47017952780773636、top-1 0.23388671875。

| update | BGA NLL | BGA acc | teacher loss | pair acc | top-1 | teacher 三门 | BGA 两门 |
|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 8 | 1.4896449447 | 0.4350585938 | 0.6735210195 | 0.5815921917 | 0.3037109375 | PASS | FAIL |
| 16 | 1.4960105270 | 0.4326171875 | 0.6390408876 | 0.6068168269 | 0.3085937500 | PASS | FAIL |
| 32 | 1.4866124094 | 0.4287109375 | 0.6287514123 | 0.6061769864 | 0.3090820312 | PASS | FAIL |
| 64 | 1.4876023084 | 0.4243164062 | 0.6108952437 | 0.6051779130 | 0.3237304688 | PASS | FAIL |

到 update 64，teacher pairwise loss 相对 warm-start 降约 28.0%，pairwise accuracy
升约 13.5pp，top-1 升约 9.0pp；说明 action-conditioned 表示能够吸收 OneStep
排序信号。与此同时 BGA NLL 增加约 0.0424、accuracy 下降约 3.0pp，远超允许的
0.01/0.5pp。所有 endpoint 都是 teacher 三门通过、BGA 两门失败；warm-start 自身
也未达门，故 `selected=null`，机械 verdict 为 `NO-GO`。

## 结论边界

本结果反驳的是“从冷启动以 65,536 个 expert labels 后，直接用 50/50 preference
loss 即可成为候选”的配方，不反驳结构化表示本身。下一次 historical development
若继续，必须针对两处已观测边界做非同构改动：以现有强基线作行为锚点解决 cold
warm-start，并把 preference 更新改为小步、受锚约束的 residual；不能只放宽门、
追加同配方 endpoint 或触碰新证据域。

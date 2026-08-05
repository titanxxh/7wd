# 真人结局 value sidecar：数据门 GO

## 结论

现有冻结 BGA capture 可以在**不重新抓取、不改写 policy 语料**的前提下，
为 Rapid v15 的 1,375 局训练侧语料生成 actor-perspective `+1/-1` 终局标签。
两次从零构建得到完全相同的 manifest 和三个数组哈希；1,375 局全部成功映射，
没有缺失、歧义或跨 group 分区泄漏。

本结论只证明数据路径可用，不证明 value 模型有效，也不注册正式 Rapid 候选。
此前自博弈残局 value 在旧 dense representation 上不泛化，因此真人结局只能先进入
无 strength root 的快速离线探针。

## 冻结输入

- source implementation commit：`cf502e7`；
- replay audit semantic SHA256：
  `8c500010af75e12a8abcfe28dd0cab75d8ea9dbd555dc971b61e9cd1197a6206`；
- replay audit file SHA256：
  `33a86f7345d8e6d2c855eaa3c633ee4515b4a8b0f43f4c8bbd26ef32e289000a`；
- frozen capture evidence file SHA256：
  `4e29be3f6c7db8f9bc7b4e8355ea3df84e55dea4daf7a823e27c52b43c5d209c`；
- policy memmap manifest semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- policy memmap manifest file SHA256：
  `7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53`；
- Rapid v15 group split semantic SHA256：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- Rapid v15 group split file SHA256：
  `1d26da4c5a2987296a4dd2e9d781c75b79f7d27a4c4e081173c2ed94d176dd31`；
- 1,375 个被选 capture 的匿名 identity aggregate：
  `483b6bdc702780e8214840aa11b865988291560df0fe979e9c0bfd15379d9ab1`。

构建器逐个重新校验 raw capture 的 frozen file SHA256，再调用与规范化审计相同的
`engine_seat_map`。winner 映射为当前引擎 actor 的 `+1/-1`；原 policy
information state、legal mask、expert action 文件没有被写入或修改。

## 输出与复现

主输出：

`artifacts/ai-training/rapid-v22-human-outcome-value-index-v1/`

- semantic manifest SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- manifest file SHA256：
  `2ea3c1c91d9b206366dc3d6f220c5ae655afc4799809fcede1ff7d16d110c078`；
- `target_return.i8`：
  `467db7ad42425b9e541aeed3e7c2ba1b1b2a0ca3f4d88ccb8efa4e7c9ed7f196`；
- `actor.i8`：
  `27169a141298d05465d2d0d8201035cc85582a3fca35114ef690ec2808bc764e`；
- `age.i8`：
  `2059bb338a700ea41588232d3141a0c322bfe807745468a97ee2863adcd04167`；
- 四个文件权限均为 `0600`。

第二个全新输出目录得到相同 semantic manifest 和数组哈希：

`artifacts/ai-training/rapid-v22-human-outcome-value-index-repro-v1/`

第二次构建 wall time `160.13 s`，容器侧 peak RSS `26,864 KiB`；没有使用 GPU。

正式构建命令：

```bash
docker run --rm --ipc=host --user 1000:1000 \
  --env HOME=/tmp/duel-home --env PYTHONPATH=/workspace/7wd \
  --mount type=bind,src=$PWD,dst=/workspace/7wd \
  --workdir /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 \
  tools/ai/build_neural_search_outcome_values.py
```

复现命令只增加：

```text
--output artifacts/ai-training/rapid-v22-human-outcome-value-index-repro-v1
```

## 分区与先手偏差

Rapid v15 的 group split 精确覆盖 457 个 unordered-player-pair groups，且三分区
互斥。`initial_start_seat` 在全部 1,375 局中均为 engine seat 0。

| 分区 | Groups | Games | Decisions | 先手胜局 | 正标签比例 | 只猜先手的行级 accuracy | update actor-mean MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| update | 329 | 984 | 118,347 | 542 / 984 = 55.081% | 51.380% | 54.845% | 0.989880 |
| control | 64 | 226 | 27,686 | 142 / 226 = 62.832% | 51.528% | 62.107% | 0.961707 |
| audit | 64 | 165 | 19,264 | 92 / 165 = 55.758% | 52.377% | 55.435% | 0.986517 |

三分区合计先手胜局为 `776/1,375 = 56.436%`，与此前全部 1,519 局的
`56.024%` 方向一致。control 恰好出现更强的先手偏斜，因此后续离线 gate 不能只
要求 value MSE `<1.0`；模型必须击败由 update 拟合、应用到 control/audit 的
actor/age baseline，并按 actor、age 报告结果。否则只是学会了先手优势。

## 验证

```bash
docker run --rm --ipc=host --user 1000:1000 \
  --env HOME=/tmp/duel-home --env PYTHONPATH=/workspace/7wd \
  --mount type=bind,src=$PWD,dst=/workspace/7wd,readonly \
  --workdir /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 -m unittest \
  tools.ai.tests.test_neural_search_outcome_values \
  tools.ai.tests.test_neural_search_demonstrations
```

结果：3 tests OK。随后以 `verify_hashes=true` 分别从 update/control/audit 固定采样
256 行，target 均只含 `{-1,+1}`，actor 只含 `{0,1}`，age 覆盖 `0..3`。

没有读取任何 screen、confirmation、replication、Selection、Validation 或 Test
root；没有创建 checkpoint 或 bundle；VLLM 与 ComfyUI 未停止。

## 下一步边界

下一步只能先预注册并运行无 root 的 value-head 可行性探针：policy/trunk 必须
bit-exact 冻结，只允许 513 个 value-head 参数变化；control 用于机械选择，audit
只允许在配置冻结后读取一次模型结果。若不能同时击败 constant、actor 和
age×actor baseline，立即 NO-GO，不分配 strength root。

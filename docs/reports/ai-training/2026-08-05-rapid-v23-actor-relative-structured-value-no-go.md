# Rapid v23 行动者相对结构化真人终局 value：NO-GO

## 结论

Rapid v23 是有效的离线 **NO-GO**。固定 1,335 维 actor-relative structured
表示和闭式 ridge 在未加权 decision micro view 上得到明显信号，但在预注册的独立
group 等权 macro view 上没有超过包含先手因素的 simple baseline。因此该信号主要
由部分长局/高行数 group 支撑，不能作为跨对局泛化证据。

两次从原 memmap 独立投影、拟合和预测得到完全相同的 feature、参数、control
prediction 与指标。control macro 未通过，所以 audit observation 没有输入投影器，
没有写候选参数，也没有读取任何 strength、Selection、Validation 或 Test root。

## 冻结身份与运行

- 预注册提交：`6164e05`，starter baseline 勘误提交：`922f292`；
- 实现/source commit：`15ca39ecdd0a146fcb237f4183ee0a6b143c1b98`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- feature contract SHA256：
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- demonstration semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- outcome semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- material SHA256：
  `dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d`；
- update/control/audit：`329/64/64` 个互斥 groups，分别
  `118,347 / 27,686 / 19,264` rows；
- artifact：
  `artifacts/ai-training/rapid-v23-actor-relative-structured-value/seed-20260805-v1/report.json`；
- report semantic SHA256：
  `11f1181cc8bab126ec105299016e0e744cd372126a37526a21b15ff8343f3ddf`；
- report file SHA256：
  `eccbd43aea37d1681793223f53211da41536b93a0c3ff36049e8e31e7dab7040`。

正式命令：

```bash
docker run --rm --user 1000:1000 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  seven-wonders-duel-dgx:25.11-v1 \
  python tools/ai/probe_actor_relative_structured_value.py \
  --output artifacts/ai-training/rapid-v23-actor-relative-structured-value/seed-20260805-v1
```

首个 2,048-row feature progress 在 `3.219 s` 输出；两轮及报告共
`18.223 s`，低于 `60/360 s` 截止。repetition 1/2 分别为
`8.059 / 7.020 s`。峰值 CUDA allocation `1,294,813,184 B`，process peak RSS
`7,110,532 KiB`，cgroup memory peak `2,512,343,040 B`。

## 表示与确定性

投影只读取 observation 的前 `1,236` 维，不读取 visible event history、expert
action、legal mask 或 policy logits。terminal reason/winner、绝对 seat、game/group ID
均不进入特征。固定表示包括 actor-relative header、zone/owner/material-kind/flag
聚合，以及 material identity 的 self/opponent ownership/active 状态。

两次结果：

- update feature SHA256：
  `d00c9807049dc50b4f74b93bdc3e9f8141ac31450b709300660da3636c628fd0`；
- control feature SHA256：
  `17d08c20e4a46075e9f3d253c4bfade3e1a19f02327c6b8a0748474b654d221f`；
- canonical float32 parameter SHA256：
  `572341895f158456c216266f29bdd0bcea8adc1933ca05eaba28b7273969538b`；
- parameter bytes：`16,024`；Cholesky info：`0`；weight L2：`0.531666`；
- 1,335 features 中 `578` 个在 update group-weighted statistics 下为常量；
- `reproducible=true`、`parameter_bytes_match=true`、integrity gate 通过。

运行时 `np.where` 为常量特征计算未选分支时产生了一条 divide-by-zero warning；最终
inverse scale、参数与预测全部 finite，常量分支实际值为 `1`，且两轮 hashes/指标
bit-exact，因此不构成 Invalid。提交 `63f075d` 已用带 `where=` 的 `np.divide` 消除该
纯诊断 warning；没有用修复后的代码重跑或覆盖本次 sealed artifact。

## Control 结果

baseline 只从 update group-macro weight 拟合，包含 constant、actor、age×actor、
starter relation 和 age×starter。现有 capture 的 game starter 全部为 engine seat 0，
所以 actor 与 starter relation 等价；这正是显式控制真人先手优势所需的边界。

| View | Candidate MSE | Best simple MSE | 改善 | Candidate AUC | Best simple AUC | 增量 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| group-macro | `0.941930` | `0.938101` | `-0.003828` | `0.673887` | `0.677822` | `-0.003936` | **FAIL** |
| decision-micro | `0.895467` | `0.960093` | `+0.064625` | `0.698114` | `0.622992` | `+0.075121` | PASS |

macro 要求 MSE 至少改善 `0.005`、AUC 至少增加 `0.015`；候选两项都略差于
baseline。macro 子组中：

- actor 0：AUC `0.639498`，MSE `0.911761`，优于该组 best simple
  `0.918469`；
- actor 1：AUC `0.615246`，MSE `0.972947`，差于该组 best simple
  `0.958242`；
- age 2/3 AUC 为 `0.674858 / 0.702005`，均通过 floor；
- overall prediction std `0.470691`，资源和 finite 门通过。

因此 macro 失败项精确为：overall MSE、overall AUC、actor 1 MSE，以及与 actor 1
等价的 starter-opponent MSE。micro 的全部 overall、actor、starter、age、std 门均
通过，但按预注册不能覆盖 macro 失败。

## 隔离与判定

- `selected=null`、`audit=null`、`candidate_files=null`；
- audit sidecar 标签已做输入合同验证，但 audit observation 未投影、没有模型输出；
- 没有重新抓取或修改对局/policy payload；
- 没有读取 self-play terminal return、OneStep value 或历史单局 strength payload；
- 没有创建/读取 v23 暂保留的 `[56256,56576)` roots；
- Selection、Validation、Test 均未读取。

本次 actor-relative structured ridge 路线关闭。不得在本结果上扫描 lambda、删除
macro gate、改 group weight、选择长局、追加 material feature 或直接把 micro PASS
升级为候选。下一张恢复票必须改变监督/决策机制，并继续以独立 group 为统计单位；
在新的无-root泛化证据前不得分配 strength roots。

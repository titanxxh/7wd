# Rapid v16：公共 Age 3 边界无-root探针

## 结论

现有 g1–g4 `update/control` 数据支持把 `DuelState::Age() == 3` 冻结为下一张
候选票的公开、单调、可部署路由边界。control 的 Age 3 OneStep 最佳动作分数
对 actor 视角终局回报 AUC 为 `0.718910`，八个 generation×actor 子组均为
`[0.656883,0.779074]`；该信号不是单一代或单一 actor 造成。

Age 3 覆盖 control 最后 20 个决策的 `87.9427%`，但又不依赖未来的终局长度。
源 v6 搜索动作在 Age 3 只与 OneStep 同意 `27.4784%`，同 tactical rank 下有
正 teacher regret 的比例为 `68.7557%`，平均正 regret 为 `2783.187834`。因此
`Age 0–2 -> v6 neural search; Age 3 -> one_step:v1` 是有实质动作差异的恢复候选，
不是 no-op。

本探针只能证明边界具有跨组 oracle 信号和候选差异，不能证明替换动作会提高
胜率。因果强度仍必须由预注册后的全新双座位 screen/confirmation/replication
裁决。本探针没有生成 bundle、训练模型或读取任何 strength、Selection、
Validation、Test root。

## 冻结输入与隔离

- source commit：`857a3b8fc239fda91afd24e3d36e2a386df87db9`，运行前工作树干净；
- image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- v15 update/control index file SHA256：
  `59e2be4a19550d952d796a2ff36677240d4304a2efdd6cdef707eeb85b4767b3`；
- v15 update/control semantic SHA256：
  `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34`；
- g1–g4 source manifest file SHA256：
  `5de996ae8798ad3e6f08d8f46d44571e5f7e2ff3680a255b67d129676a877418`、
  `66636fd73883b0c1223db740010cb80b089bc3a9acf9340995efc218ebe474fe`、
  `963642970dfc97d382d9258c061e365eeca91045791ff1f178f81c7d3204fec0`、
  `479e7c0c5318d069c41fe77a7d23d50d355024ad144f974014b2290915e1e40c`；
- 只读取 index 中 `update/control` 的 `832` 局、`102,588` 个决策；明确
  `audit_read=false`、`strength_roots_read=false`；
- workspace 以 read-only mount 进入 `--rm` 容器，没有写出 artifact；
- 成功探针 wall time 为 `56.98 s`。此前两次 parser contract 检查分别在
  sidecar terminal 行和 source terminal 回报位置处 fail-closed，没有产出或
 采用统计结果。

成功命令的执行外壳为：

```text
docker run -i --rm --user 1000:1000 \
  -v /home/xxh/7wd:/workspace/7wd:ro \
  -w /workspace/7wd \
  seven-wonders-duel-dgx:25.11-v1 python -
```

内嵌只读程序按 index 中每个 game identity 打开对应 source game 与 OneStep
preference sidecar，只接受 `kind=decision` / `kind=label`，从 source terminal
读取两位玩家回报，从 information state header offset `6` 读取 public age；
逐局验证 decision count/index 和 age 单调性，再计算 Mann–Whitney tie-aware AUC、
action agreement、tactical-rank downgrade 与同 rank teacher regret。

## 按 public age 的 control 结果

| Age | Rows | Source=OneStep | Tactical downgrade | Teacher total AUC | Teacher sign accuracy | 同 rank 正 regret 均值 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,464 | 0.316257 | 0.000000 | 0.548389 | 0.525273 | 36.711485 |
| 1 | 7,850 | 0.226369 | 0.000255 | 0.504818 | 0.495287 | 372.054268 |
| 2 | 8,892 | 0.254498 | 0.004049 | 0.581345 | 0.539249 | 1228.285963 |
| 3 | 5,568 | 0.274784 | 0.017062 | 0.718910 | 0.660201 | 2783.187834 |

Age 3 的 oracle 关系明显强于 Age 0–2，且路由会改变约 `72.52%` 的源动作。
`tactical downgrade` 只表示源动作的 OneStep tactical rank 低于 teacher 动作；
regret 也是 teacher 自身规则分数差，两者都不替代胜率评测。

## Update/control 一致性

| Partition | Age 3 rows | Agreement | Tactical downgrade | Teacher total AUC | Sign accuracy |
|---|---:|---:|---:|---:|---:|
| update | 18,182 | 0.269332 | 0.022275 | 0.687522 | 0.628479 |
| control | 5,568 | 0.274784 | 0.017062 | 0.718910 | 0.660201 |

Age 3 出现在 `589/640` 个 update games 和 `176/192` 个 control games，分别为
`92.0313%` 与 `91.6667%`。所有 `832` 局的 age 序列都单调，无回退错误。

control 最后 20 步共 `3,840` 行，其中 Age 1/2/3 分别为 `6/457/3,377`；
Age 3 占 `87.9427%`。反向看，Age 3 的 `5,568` 行中 `60.6501%` 位于最后
20 步，所以 Age 3 比不可在线判定的“最后 20 步”更宽，但仍聚焦残局。

## Age 3 跨组 AUC

| Group | AUC | Group | AUC |
|---|---:|---|---:|
| g1 actor 0 | 0.779074 | g1 actor 1 | 0.746806 |
| g2 actor 0 | 0.742156 | g2 actor 1 | 0.751009 |
| g3 actor 0 | 0.656883 | g3 actor 1 | 0.695560 |
| g4 actor 0 | 0.719369 | g4 actor 1 | 0.666177 |

所有八组均高于 `0.65`。这满足“公共边界有跨代、跨 actor 方向一致信号”的
无-root前提，但不授权改变 v6/OneStep bytes、按子组设计路由或读取任何强度域。

## 出口

下一张票只能冻结一个 threshold：`Age() < 3` 使用完全不变的 Rapid v6 bundle，
`Age() == 3` 使用完全不变的 `one_step:v1`。不得加入 actor、absolute seat、
generation、score 或未来 remaining-decision 条件。实现必须验证两个分支的逐字节
trace 等价、game reset、非法 age fail-closed、outer identity 和双语言 manifest
解释一致；完成并冻结 candidate lock 后才允许读取全新的 16-root screen。

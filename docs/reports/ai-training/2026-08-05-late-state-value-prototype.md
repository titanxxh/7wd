# 残局低噪声价值原型：NO-GO

## 结论

本原型只使用 Rapid v15 已公开的 g1–g4 update/control 分区，检查终局回报或
OneStep 残局分数能否形成可泛化的 neural leaf value。OneStep 最佳动作分数本身
在残局确实是强 oracle：control 最后 20/10/5 个决策对终局胜负的 AUC 分别为
`0.801840`、`0.885062`、`0.959567`。但现有 `18,134` 维 information state
与现有样本量不能把该 oracle 稳定蒸馏进网络。

冻结 v6 表征、独立训练新表征、残局限定、逐特征归一化、低容量强正则，以及
BGA/OneStep policy 多任务约束都没有得到跨代、跨 actor 稳定的 control 信号。
最佳 aggregate control terminal AUC 约为 `0.56`，同时仍有 generation/actor
子组低于 `0.5`；继续训练只会记住 update games。该路线不注册正式 Rapid
候选，不读取 audit 或任何 strength root。

## 输入与隔离

- source commit：`32235c1223a226524eaeef5122553ee027047d1e`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- Rapid v6 parent `policy.ts` SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- v15 update/control index semantic SHA256：
  `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34`；
- v15 update/control index file SHA256：
  `59e2be4a19550d952d796a2ff36677240d4304a2efdd6cdef707eeb85b4767b3`；
- rows：`78,814` update、`23,774` control；残局最后 20 个决策为
  `12,800` update、`3,840` control；
- g1–g4 self-play semantic SHA256 仍为
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`、
  `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`、
  `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`、
  `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`；
- 所有命令使用只读 workspace mount、临时 `--rm` 容器和固定 seed
  `20260803`，没有写出 checkpoint、bundle 或新 artifact；
- 每个输出都记录 `audit_read=false`。没有 map v15 audit index，没有读取
  screen、confirmation、replication、Selection、Validation 或 Test。

原型命令均采用以下只读执行外壳，内嵌脚本只改变目标、模型容量或多任务损失：

```bash
docker run -i --rm --user 1000:1000 --gpus all --ipc=host \
  -v /home/xxh/7wd:/workspace/7wd:ro -w /workspace/7wd \
  seven-wonders-duel-dgx:25.11-v1 python -
```

## 信号定位

先按每局相对进度和距终局决策数，只读重算 OneStep 最佳动作的 ordinal/total
与 actor-perspective terminal return 的关系：

| control 范围 | Rows | Teacher total AUC | Pearson correlation |
|---|---:|---:|---:|
| 全部决策 | 23,774 | `0.596668` | `0.187053` |
| 前 25% | 6,015 | `0.512487` | `0.019593` |
| 最后 25% | 5,869 | `0.750699` | `0.368723` |
| 最后 20 个决策 | 3,840 | `0.801840` | `0.445852` |
| 最后 10 个决策 | 1,920 | `0.885062` | `0.601871` |
| 最后 5 个决策 | 960 | `0.959567` | `0.794217` |

最后 20 个决策的八个 generation×actor 子组 AUC 范围为
`[0.745421, 0.868208]`，说明 oracle 关系不是单一代或单一 actor 偶然造成。
OneStep total 的符号在 control 上直接预测终局胜负的 accuracy 为
`0.731771`。

## 神经探针

### 1. 终局回报价值

冻结 v6 encoder、只训练 linear/MLP value head 时，control MSE 未低于零输出
基线 `1.0`，correlation 约为零。随后复制 v6 encoder/4 residual blocks/norm，
冻结 policy head，只训练独立 value representation；512 updates 后：

- control MSE：`1.682326`；
- sign accuracy：`0.496887`；
- prediction/target product：`-0.006547`；
- 运行时间：`15.180 s`。

全量 terminal return 因早中局噪声而无效。

### 2. 只训练残局

把训练与 control 都限制为每局最后 20 个决策，并分别训练 terminal return、
`tanh(OneStep total / 8192)` 与 `/32768`。128 updates 后：

| Target | Baseline target MSE | Control MSE | Control terminal AUC |
|---|---:|---:|---:|
| terminal，最后 20 | `1.000000` | `1.013564` | `0.495118` |
| OneStep `/8192` | `0.378272` | `0.362773` | `0.541963` |
| OneStep `/32768` | `0.211109` | `0.207747` | `0.520482` |

用 OneStep total 符号改成 BCE 并训练 2,048 updates 后，update teacher AUC
达到 `0.987881`，但 control teacher AUC 为 `0.496924`、control terminal AUC
为 `0.536556`。运行时间 `31.691 s`。这是明确的 game memorization。

### 3. 归一化与低容量

information state 有 `18,134` 个输入特征，update 上只有 `12,800` 个残局行；
其中 `4,088` 个特征在 update 中非恒定。对每个特征只用 update 计算 mean/std，
clip 到 `[-8, 8]`，再测试 linear 与 64-hidden dropout MLP：

- teacher-sign linear 的 control terminal AUC 最高约 `0.543`；
- teacher-sign small MLP 的 aggregate control terminal AUC 最高为
  `0.560181`，但子组仍低至约 `0.416`；
- 直接 terminal linear/small 在 control 上约为 `0.49–0.51`；
- 同时 update AUC 可迅速升到 `0.99–1.0`。

因此失败不是单纯输入尺度或原模型容量过大。

### 4. Policy 约束的共享表征

最后从 v6 parent 训练共享 trunk，同时使用：

```text
0.5 * BGA CE
+ 0.5 * late-state OneStep pairwise
+ 4.0 * KL(v6 || candidate)
+ 0.5 * late-state value MSE
```

64 updates 后，policy control 指标确实改善：pairwise loss 从 `0.907444`
降至约 `0.825–0.827`，pairwise accuracy 从 `0.528088` 升至
`0.553326–0.554926`，BGA accuracy 保持约 `0.633–0.635`。但价值仍不合格：

| Value target | Control value MSE | Control terminal AUC | 最差子组 AUC |
|---|---:|---:|---:|
| OneStep sign | `0.973549` | `0.549542` | `0.462868` |
| `tanh(total/8192)` | `0.361394` | `0.547675` | `0.470974` |

两次共享训练分别约 `12.46 s` 和 `12.76 s`。Policy anchor 能抑制一部分
漂移，但没有产生可部署的 value。

## 停止条件与出口

以下路线由本报告关闭：

- 在现有 dense information state 上继续加 terminal-return updates；
- 只把训练窗口裁到残局；
- 只改变 OneStep total 的 `tanh` scale、sign/MSE/BCE；
- 只对输入做逐特征归一化、缩小 value MLP 或增加正则；
- 在同一 Dense-ResMLP trunk 上把 BGA/OneStep policy loss 与残局 value loss
  做标量混合。

下一张正式恢复票必须改变信息表示或直接改变决策机制，而不是继续调整上述
value loss 权重、训练步数或叶值尺度。未经新的无-root泛化证据，不得为这条
路线分配 strength roots。

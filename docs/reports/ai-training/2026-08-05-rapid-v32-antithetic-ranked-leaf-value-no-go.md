# Rapid v32 antithetic trajectory-ranked leaf value：development NO-GO

## 结论

Rapid v32 在 source commit
`4f4e2666119f7f1cd138215156b153bf448f12ae` 上完成两次完整、逐 bit 可复现的
development，正式 verdict 为 **NO-GO**。

同 root 双座胜/负轨迹的 pairwise rank 没有改善 v26 的绝对 terminal-return ridge。
A/B 等权 combined common-stratum accuracy 为 `55.9662%`，低于 v26 baseline 的
`56.9593%`；logistic loss 为 `0.6447702`，差于 baseline `0.6244947`。77 个
discordant roots 的 partition-equal loss gain 均值为 `-0.0208605`，bootstrap 95%
区间 `[-0.0403366,-0.00215575]` 完全为负。

结果关闭“旧 g1–g4 + 同 root seat-swap trajectory phase rank + linear structured
leaf value”机制。没有写 parameter payload、TorchScript、bundle 或 runner candidate，
没有采集新 self-play，也没有读取 strength、recovery heldout、Selection、Validation
或 Test roots。

## 预注册计数勘误与无效首轮

原预注册提交 `3fa0f67` 的标签可用性脚本错误地把 18,134 维 information-state
文件按 1,236 维 stride memmap。正式 extractor 在读取任何模型效果前发现该问题；
提交 `58d6b64` 只修正 contrast 计数为：

| Partition | Rows | Discordant roots | Common contrasts | Age 2+3 |
| --- | ---: | ---: | ---: | ---: |
| update | 78,621 | 176 | 5,136 | 2,517 |
| control A | 23,881 | 40 | 1,201 | 609 |
| control B | 23,631 | 37 | 1,076 | 524 |

算法、模型、权重、baseline 和全部 GO 门没有改变。

source `a2ad267` 的第一次完整运行虽然得到相同 NO-GO 指标，但 `report.json` 没有
持久化已强制执行的首 progress 时间，因此作为输出合同 INVALID 保留在 ignored：

`artifacts/ai-training/rapid-v32-antithetic-ranked-leaf-value/invalid-missing-first-progress-a2ad267/`

提交 `4f4e266` 只把 progress event 写入报告并从可复现视图排除 wall-clock 字段。新
output root 从空目录完整重跑；rank payload、v26 payload、所有 prediction/margin、
bootstrap 和效果指标均与无效首轮相同。

## 正式命令、身份与资源

```text
docker run --rm --network none --user 1000:1000 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 -u \
  tools/ai/probe_antithetic_ranked_leaf_value.py \
  --output artifacts/ai-training/rapid-v32-antithetic-ranked-leaf-value/development-v1
```

- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- PyTorch/CUDA：`2.10.0a0+b558c986e8.nv25.11` / `13.0`，matmul/conv
  `tf32`，deterministic algorithms enabled；
- first progress：`0.650136 s`，门为 `<60 s`；
- total：`33.481899 s`，门为 `<360 s`；
- process peak RSS：`2,440,396 KiB`；cgroup memory peak：`2,345,078,784 B`；
- rank parameter payload SHA256：
  `b0d11bb8ae5fb1b48a138eeb60daca1d7f1cda3053ff7fa6d74a16a373a475a6`；
- 重算 v26 payload SHA256：
  `c6de0bde079388aecbdc1160bf624748b1acda2619ed1f3c0d62187c1325707a`，
  精确匹配 v26 正式历史身份；
- report semantic/file SHA256：
  `97dfcad02de2c426dc6cbc0da0a539f584c1d47bf20dc82c85cd49a65e2f33f5` /
  `6e65d15dcd430aef67977686d45ae8df33f57c8c104c38e1939685c2dfc0b9ff`；
- output/report mode：`0700` / `0600`，output root 只有 `report.json`。

## 冻结 development 结果

| View | Rank accuracy candidate / v26 | Rank loss candidate / v26 | Trajectory accuracy candidate / v26 |
| --- | ---: | ---: | ---: |
| control A | `57.6110% / 58.7422%` | `0.630481 / 0.617104` | `68.6553% / 77.1780%` |
| control B | `54.3214% / 55.1764%` | `0.659059 / 0.631886` | `73.9545% / 75.6906%` |
| combined | `55.9662% / 56.9593%` | `0.644770 / 0.624495` | — |

两座 combined accuracy 为 actor 0 `55.8064%`、actor 1 `56.1259%`；actor 0 未过
`>=56%`。age 1 为 `56.4079%`，但 age 0 因冻结 scale `0.0570531` 出现大量精确
ties，仅 `21.2535%`；late age 2+3 虽为 `72.1937%`，仍低于 v26 的 `76.6860%`。

八个 partition×generation cells 只有 A/g1、A/g4、B/g4 三个 accuracy 高于 v26；
预注册要求至少六个。B/g1 又从 v26 `61.9228%` 降到 `52.1032%`，超过保护边界。

绝对 value 同样没有补偿 rank 退化：

| View | Candidate MSE / v26 | Candidate AUC / v26 |
| --- | ---: | ---: |
| A pair-macro | `0.874822 / 0.848329` | `0.707500 / 0.719795` |
| A decision-micro | `0.870990 / 0.846883` | `0.711105 / 0.719964` |
| B pair-macro | `0.936924 / 0.919732` | `0.645331 / 0.653544` |
| B decision-micro | `0.937741 / 0.918730` | `0.644571 / 0.654593` |

A 的两个 MSE 保护门失败；B 虽在 `+0.02` 容忍内，但没有产生 rank 改善。
combined prediction standard deviation `0.296006` 和四个 age scale
`0.0570531 / 0.3106964 / 0.4321953 / 0.5091801` 均有效，说明失败不是 value
塌缩、数值异常或尺度越界。

## 测试、隔离与出口

最终实现运行：

```text
docker run --rm --network none --user 1000:1000 \
  -e HOME=/tmp/duel-home -e PYTHONPATH=/workspace/7wd \
  -e PYTHONPYCACHEPREFIX=/tmp/pycache \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  --entrypoint python seven-wonders-duel-dgx:25.11-v1 \
  -m unittest discover -s tools/ai/tests -p 'test_neural_search_*.py' -q
```

结果为 `206/206` tests passed，耗时 `33.805 s`。正式作业前后 vLLM PID
`394939` 继续监听 `127.0.0.1:8000`，ComfyUI PID `263535` 继续监听
`127.0.0.1:8189`；没有停止、重启或修改服务。

不得通过扫描 L2、Newton steps、phase 数、fold、age scale、generation weight 或
门槛挽救 v32，也不得把高 trajectory accuracy 当作 candidate。后续路线必须改变
可学习目标或引入真正 action-conditional/counterfactual information；继续用同一
terminal return 对 public-state trajectory 做绝对或相对线性拟合，已经不能提供
进入新 self-play audit 的依据。

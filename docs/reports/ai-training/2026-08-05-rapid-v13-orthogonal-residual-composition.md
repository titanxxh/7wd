# Rapid v13：正交残差组合 NO-GO

## 结论

Rapid v13 从干净提交按预注册公式构造了唯一候选，并在固定资格 audit 处于
`7.253811` 秒内得到有效 `NO-GO`。除 teacher accuracy 外，BGA/teacher NLL、
BGA accuracy、两个 KL、teacher argmax changed 和冻结 value head 全部通过。

teacher accuracy 从 `0.23923076923076922` 提升到
`0.24717948717948718`，改善 `0.00794871794871796`；预注册要求至少改善
`0.01`，实际距离门槛 `0.00205128205128205`。按停止条件，运行没有发布 bundle，
也没有创建或读取 screen/confirmation strength root；不得用其余指标覆盖该失败。

终局报告：

- semantic SHA256：
  `949950929c273ee277a9c345717679b6c2500ed4f1f4f7026822b544a82ef31a`；
- verdict：`NO-GO`；
- reason：`fixed residual candidate failed qualification audit`；
- systemd invocation：`006b7279503a4c6cb7499ffb27b83ca4`；
- service/docker exit：`0`，`Result=success`；
- 总耗时：`7.253811` 秒，低于 `3900` 秒上限。

## 冻结身份与运行边界

- source commit：`0b7a450ae5ba008d9e5619654fe1410356f45244`；
- clean worktree：`true`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- image ID：
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- runner SHA256：
  `a1832df06d2a9c3ecbe957c98b705cd5fee83dfa8af75de49e946b9b69b2aad0`；
- run manifest SHA256：
  `ac794c94e4ce84d1ddc4753f28d13ae08d13d05c6b1f6e2e7620c8c94ec20cd2`；
- training mix SHA256：
  `793c7f1cf339050f2d5cc00d8986d8eb27fa332e39d0035444cc6fec5ac912cc`；
- logical checkpoint SHA256：
  `61b8d102488f4f26d63fc39df7463b9e35c88305ad9b096e61cd434637de03ae`；
- candidate lock SHA256：
  `b6865919e1c01f2691d5042984435d9e1f9a91f37629c5ce521038d2969440fb`；
- construction report SHA256：
  `8fe97062d574c117e3e27f64de9bff61f100fbcc94b0c554659237e17c74686e`；
- audit report SHA256：
  `d09878770613248026c5c5d59626f77f439ce8ec164ba28963aa7fdd80b809f9`。

run manifest 明确记录：没有重抓 replay、重标 sidecar、生成新逻辑对局、重训
source model、读取历史逐局 payload 或复用旧 strength roots；BGA supervised
heldout、Selection、Validation 与 `test-v1` 均未读取。

## 候选构造

候选严格执行：

```text
theta_v13 = theta_v6 + (theta_v11 - theta_g0)
```

三个输入 bundle 的 identity 均通过；所有 floating tensor 以 float32 逐元素组合，
non-floating tensor 要求三者逐位相同。两次独立构造 identity 完全一致：

- model state SHA256：
  `6fa87c2c98500f4eb3b585d1aca58e773a2d7ff3f294a5464f67955acae12708`；
- value state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- floating dimensions：`13,706,657`；
- outcome residual L2：`4.076146125793457`；
- teacher residual L2：`0.10935764014720917`；
- dot product：`0.062347039580345154`；
- cosine：`0.13986754417419434`；
- teacher/outcome norm ratio：`0.026828685775399208`。

## 固定资格 audit

audit 使用预注册的 Rapid v10 crossfit partitions：4096 个 BGA samples 与 3900
个 teacher samples。baseline 和 candidate 均重复计算两次，完整结果相同。

| 指标 | g0 baseline | v13 candidate | 门槛 | 裁决 |
|---|---:|---:|---:|---|
| BGA NLL | `1.113412618637085` | `1.0734918117523193` | 增加 `<=0.005` | 通过 |
| BGA accuracy | `0.599853515625` | `0.61474609375` | 下降 `<=0.0025` | 通过 |
| BGA KL | `0` | `0.010754849761724472` | `<=0.02` | 通过 |
| teacher NLL | `2.4229472468449518` | `2.3867281713241186` | 下降 `>=0.02` | 通过 |
| teacher accuracy | `0.23923076923076922` | `0.24717948717948718` | 改善 `>=0.01` | **失败** |
| teacher KL | `0` | `0.008939107075715677` | `<=0.02` | 通过 |
| teacher argmax changed | `0` | `0.09358974358974359` | `[0.01,0.10]` | 通过 |
| value state | frozen | frozen | hash 不变 | 通过 |

qualification gate 的完整复算结果只有 `teacher_accuracy=false`，总门
`passed=false`。

## 强度域未读证明

预注册 root domains 仍是：

- `learner-residual-composition-v1-screen=[53120,53136)`；
- `learner-residual-composition-v1-confirmation=[53248,53280)`。

orchestrator 在写入 audit report 后立即按失败分支终止。终局报告记录
`strength_roots_read=false`，artifact 树只有七个已封印 JSON；`screen/`、
`confirmation/`、`evaluations/` 与 `training/bundle/` 均不存在。因此本轮没有
W-D-L 或双座结果，也没有消耗上述 fresh roots。

## 验证命令与独立验签

实现前置门：

```bash
python3 tools/ai/generate.py --check
python3 -m unittest tools/ai/tests/test_generation.py
docker run --rm --gpus all --ipc=host \
  -v /home/xxh/7wd:/workspace/7wd -w /workspace/7wd \
  -e PYTHONPATH=/workspace/7wd \
  seven-wonders-duel-dgx:25.11-v1 \
  python -m unittest \
    tools.ai.tests.test_neural_search_residual_composition \
    tools.ai.tests.test_neural_search_crossfit_distillation \
    tools.ai.tests.test_neural_search_bundle \
    tools.ai.tests.test_neural_search_halfstep_distillation \
    tools.ai.tests.test_neural_search_recovery \
    tools.ai.tests.test_ppo_evaluation
docker run --rm --gpus all --ipc=host \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd seven-wonders-duel-dgx:25.11-v1 \
  ctest --test-dir /workspace/build \
    -R '^duel_evaluation_protocol_test$' --output-on-failure
```

结果为 generator 6/6、相关 Python 33/33、CTest 1/1；Clang 17 的
`duel_evaluation_runner` 与 `duel_evaluation_protocol_test` 均重新编译成功。

正式运行后另起固定容器重新计算七个 semantic seal、runner hash、时间与引用链，
重放 qualification gates，并从三份源 bundle 在 GPU 上再次构造两遍候选。全部
identity 与正式产物一致；同时枚举 artifact 树确认所有 strength 目录和 bundle
均未产生。

## 解释与停止条件

v13 证明小幅 OneStep 残差可以在不伤害 BGA imitation 的情况下改善两个监督域，
但完整残差仍不足以跨过预注册 teacher accuracy 下限。失败发生在 strength root
之前，因此不能推断该候选对 g0 或 OneStep 的实战强度。

按停止条件，本轮不放宽 `0.01` teacher accuracy 门、不乘残差系数、不追加 audit
样本，也不打开 fresh roots。Rapid v13 到此关闭；下一候选必须以新的预注册假设
处理“teacher accuracy 改善不足”与“direct strength 尚未被同时证明”的矛盾。

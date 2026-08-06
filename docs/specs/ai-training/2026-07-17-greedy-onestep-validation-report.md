# GreedyBot 与 OneStepBot Validation 报告

## 状态

本阶段已验收。以下数字均来自最终代码的 Clang 17 fresh 构建；四组
Validation 均完成首跑和独立完整复跑，全部 canonical result hash 一致。
没有读取 Test roots。

## 冻结协议

- 规则：Duel + Pantheon + Agora，扩展不可关闭；
- Validation roots：`[30000,30255]`；
- 每个 root 交换座位，共 256 对、512 局；
- Test roots：不得读取或运行；
- GreedyBot v1：`a35b785804e78525`；
- OneStepBot v1：`770259415840d80e`；
- PPO checkpoint：
  `artifacts/ppo/4a-main/checkpoints/update-000397`；
- PPO checkpoint ID：
  `3e36ae94d262690cf927eeb15f4b870ae43b4fab09570cb8d4742971b14fd1da`；
- PPO policy ID：`0x3e36ae94d262690c`；
- PPO `policy.ts` SHA256：
  `dd5124ef97061e2e12c504708abb0e32bc5a8e55609e7f2d391b46d7881517b9`；
- runner SHA256：
  `a48e963e17cda9e97305c4d211bf07e1afe4298484b30d611ca457ead1b09b64`。

Fresh preflight 确认 Python 3.11.2、Torch 2.9.0 CPU、pyspiel、Clang 17、
schema/gate hashes 均匹配，dependency lock SHA256 为
`86c3fbc2e52370b7a7825dc22270f2e2b02bf9408b8b91008e069441ad0b703b`，
且 `lock_matches_environment=true`。

## 搜索语义选择证据

以下是固定 16-root、双座位 pilot，只用于选择 OneStep 搜索边界，不计入
Validation 验收：

| OneStep response | W/D/L | Score | Seat 0/1 | Candidate P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| 嵌套完整 16-world Greedy | 17/0/15 | 53.125% | 43.75%/62.50% | 152.2 ms | 1.51 s |
| 1-world bounded Greedy | 21/0/11 | 65.625% | 62.50%/68.75% | 17.27 ms | 84.14 ms |

最终 policy 采用第二行：

```text
root belief worlds = 16
root actions = all
response belief worlds = 1
response second-order threats = false
response control period = complete
```

## 规则与聚焦证据

- `duel_evaluation_protocol_test`：固定流与新 policy hash 通过；
- `duel_belief_test`：四类 conditioned fixture、五条隐藏轴、2/16/>16
  基数、公开信息反例和 roots `30000..30015` 完整轨迹通过；
- `duel_bot_test`：模块化评分、双方胜法、阻断、允许失败、draw、非法节点、
  OneStep trap 和隐藏轴行为等价通过；
- policy sweep：41/41 generated action family、16/16 可建奇迹；
- 内部支付：coin/clay/glass/papyrus 为 4/4 结构可达动作；
  wood/stone 由材料与费用结构静态证明不可达。

奇迹效果正确性仍由 W01–W16 定向规则测试、10 个 cross-wonder contract
状态及规则差分门禁裁决；Bot sweep 只证明 policy 能合法、有限地评价所有
奇迹动作并交给真实引擎结算。

## 正式 Validation

正式结果可由以下入口复现，四组只替换 candidate、opponent 和 output；PPO
额外传入固定 `--candidate-id 0x3e36ae94d262690c`：

```bash
.venv/bin/python -m tools.ai.evaluate_agent \
  --runner /tmp/seven-wonders-duel-clang/duel_evaluation_runner \
  --candidate CANDIDATE --opponent OPPONENT \
  --root-start 30000 --root-count 256 --root-batch-size 16 \
  --output REPORT
```

终局列为民事/军事/科学/政治/平局：

| Candidate vs Opponent | W/D/L | Score 与 95% CI | Seat 0/1 | 终局 | Canonical SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Greedy vs uniform | 507/0/5 | 99.02% [98.05%, 99.80%] | 99.61%/98.44% | 20/49/29/414/0 | `d84c8d38313b1d49587332b6b29c01a95232be498d3d303b04ef7eefd395dcbb` |
| OneStep vs Greedy | 291/2/219 | 57.03% [52.83%, 61.13%] | 62.30%/51.76% | 287/49/119/55/2 | `86c747a112f5bd2fe418050dbb584435b8ae9f07ddc75368514f4ce4fb131d78` |
| PPO vs Greedy | 63/0/449 | 12.30% [9.57%, 15.04%] | 14.06%/10.55% | 42/24/57/389/0 | `9686475a15392639d2dae32e35f3a70c088448ae14263434f301edd8f385a7f1` |
| PPO vs OneStep | 58/0/454 | 11.33% [8.59%, 14.26%] | 14.45%/8.20% | 48/16/77/371/0 | `354b30d94f8e19123b1603390cba3d85c245004d8cb10a9ce792ba82fb03c11b` |

时延均为首跑实测，单位毫秒：

| Candidate vs Opponent | Candidate P50/P95/Max | Opponent P50/P95/Max | Game Mean/Max | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Greedy vs uniform | 5.507/18.822/71.446 | 0.007/0.019/0.044 | 271.462/1055.817 | 134.2 MiB |
| OneStep vs Greedy | 12.910/28.069/182.820 | 6.456/17.287/318.201 | 1261.791/2425.361 | 220.2 MiB |
| PPO vs Greedy | 8.989/10.049/105.306 | 5.796/19.806/123.391 | 609.275/1891.428 | 179.3 MiB |
| PPO vs OneStep | 9.414/10.496/49.811 | 14.941/42.261/246.487 | 1070.373/2139.759 | 300.9 MiB |

PPO inference P50/P95 分别为 1.684/2.083 ms 和 1.965/2.392 ms。四组独立
复跑分别再次得到上述四个完整 canonical SHA256。

Greedy 和 OneStep 的 score、95% CI 下界、双座位、P95 与 RSS 均满足门槛。
固定强度顺序为 OneStep > Greedy > frozen PPO，且 Greedy 显著超过 uniform。

## Fresh 全量门禁

| 门禁 | Fresh 结果 |
| --- | --- |
| Clang 17 Release configure/build | 全部目标构建通过，含 runner、pyspiel 与 25 个项目测试 |
| CTest | 25/25 enabled 通过；283 个 upstream 测试按配置 disabled |
| MCCFR subgame | 通过，2389.92 秒 |
| 轨迹 stress | CTest 首跑与独立复跑均为 100,000 局；复跑 229.07 秒、11,502,182 information records |
| Python AI tests | 200/200 通过，1788.336 秒 |
| PHP/C++ 全量规则差分 | 512/512 通过，seeds 10000–10255、双方换座 |
| Generator | `.venv/bin/python tools/ai/generate.py --check` 通过 |
| Local syntax/tests | syntax 通过；177/177 Node tests 通过，101.438 秒 |
| Local/browser smoke | 均在 95 步到 `gameEnd`，单局触发全部扩展机制；浏览器零错误 |
| Benchmark smoke | 125 样本；257,229 ops/s，P95 5.378 µs |
| Benchmark full | 5 轮中位数 254,831 ops/s，P95 5.424 µs，32-worker 6.54M ops/s |
| PPO preflight | 通过，依赖锁与环境匹配 |
| 工作树卫生 | `git diff --check` 通过；artifacts、`.venv`、cache、build 均未跟踪 |

W01–W16、10 个 cross-wonder contract、五种终局、信息边界与全扩展流程均在
上述 C++、Python、Node 和差分门禁中 fresh 执行。Test roots、PPO 权重、
浏览器 UI 和 generated registry 均未修改。

# Rapid v5 v2：2-worker 资源恢复

状态：已完成；正式裁决为有效 `NO-GO`。

正式结果见
[Rapid v5 v2 Outcome/KL 恢复报告](../../reports/ai-training/2026-08-04-rapid-v5-v2-outcome-kl-recovery.md)。
`signed-kl2` 在 screen 为 68.75%，但在新 32-root confirmation 对 g0
仅 48.4375%；对 OneStep 的配对增量为 0，因此保护门通过但
direct 门失败。

## 目的与唯一变量

Rapid v5 v1 的三档训练、bundle 密封和 value 冻结全部成功，但首档
screen 的 g0 decision P95 为 501.670 ms，比 500 ms 资源门高
1.670 ms，因此整轮为 `INVALID`。

v2 只把 evaluation workers 从 3 降为 2，减少两个各自启动 16-thread
search 的 runner 之间的 CPU 尾延迟竞争。它不重训练、不改 profile、
bundle、选档规则、强度门、500 ms 门、RSS 门或 65 分钟截止。

## 冻结输入

- v1 terminal report SHA256：
  `23305c1442f1db0a3484908f9c052eddf3cbcab316e8a7bd8d79ece26e7f7e91`，
  必须是 reason 为 opponent P95 超 500 ms 的 `INVALID`。
- v1 run manifest / screen armed SHA256：
  `fc59c744522feaefcb8e450fe14e2aae6e5bc9a275ed93c57da8caa5f900cf50` /
  `a3ac662a0c98f00d76321de398da481bcce21e9dd5d28c4d75577481f6ee9b5e`。
- 按以下顺序绑定 profile training report / bundle：
  - `winner-kl1`：
    `189c291233236e7e3e15cc402c7a357292e3a398c08d1102940bfc3265014e83` /
    `a1ba0880341c5255964daa9f0ba94f768d2baeeb131e5831b98439b4a8278c6f`；
  - `signed-kl1`：
    `cd5a059f0fff8b4559f6e8bad4beeef7b0df977344fc4b451c1db7205504943d` /
    `d7c0e1a1cf43a35f613e7ac2869be9e11a7bd47fd4349420e4c7f9a22dc93d7e`；
  - `signed-kl2`：
    `5819a7dbc1f91440f85db349aa93ef12f0d0948b64d1ac724d78c1c39ecbdada` /
    `04bb3dae423e30fa9f199a006d4c2970508d03867b924115ab17b63c4b283084`。
- 三档 value before/after logical SHA256 必须均为
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。
- g0 bundle SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`。
- 固定 v1 相同的完整 base + Pantheon + Agora、`release-search-v1`、
  belief、RNG、schema、action registry、pinned DGX image。

v2 正式输入验证不得读 v1 `evaluations/` 或 scratch payload。正式输出
只写：

`artifacts/ai-training/rapid-v5-outcome-kl-recovery/seed-20260803-v2`

## 新根域与裁决

Python/C++ protocol 同时登记：

- `learner-recovery-v2-screen = [51200,51216)`；
- `learner-recovery-v2-confirmation = [51328,51360)`。

screen 顺序、每档 16-root 双换座、入选门、排序和平局优先级与
v1 完全相同。有入选档后，confirmation 仍按 selected-vs-g0、
g0-vs-OneStep、selected-vs-OneStep 顺序，每项 32-root 双换座。

`GO`/`NO-GO`/`INVALID` 的 direct、OneStep delta、分座位、P95
`<=500 ms`、RSS `<4 GiB`、有限数值和 read-once 门与 v1 完全相同。
`GO` 仍只授权新 64-root 独立复现，不授权自博弈、跨 seed、
Selection、Validation、Test 或发布。

所有强度比较按相同 root 交换座位，OneStep delta 再按相同
root/座位配对，所以现有实战数据中 56.024% 的先手胜率不会制造
候选增益。

## 执行与隔离

- 固定 2 evaluation workers、root batch size 1；
- 从 run manifest 到 terminal report 硬截止 65 分钟；
- 预计 screen `<=25` 分钟，confirmation `<=35` 分钟；
- screen 和 confirmation 各自在首个 root 前写 read-once armed marker；
- 不重新抓 replay、不训练、不生成 self-play，不读 v1 比赛
  payload、replay heldout、Selection、Validation 或 Test。

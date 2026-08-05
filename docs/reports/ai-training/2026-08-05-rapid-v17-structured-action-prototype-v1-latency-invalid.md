# Rapid v17 structured-action prototype v1：反馈时延 INVALID

状态：`INVALID`；未观察到训练或 control 指标，不能判为模型 `GO/NO-GO`。

## 冻结执行

- source commit：`6edd8fe00d1ef4a844f38f44d619e08b409a3f80`，clean worktree；
- image：`seven-wonders-duel-dgx:25.11-v1`；
- service：`duel-rapid-v17-structured-probe.service`；
- 开始：`2026-08-05T08:38:10+08:00`；请求停止：
  `2026-08-05T08:46:40+08:00`；
- private failure artifact：
  `artifacts/ai-training/rapid-v17-structured-action-prototype/seed-20260805-v1/operator-termination.json`。

运行期间 GPU 利用率观测为 95–96%，容器约使用一个 CPU core、2.34 GiB
内存，没有 OOM、非有限数或输入身份错误。510 秒内没有发出首个 256-update
进度点，也没有写出模型/control 指标。为遵守快速反馈边界，精确停止本容器并
保留失败目录；未把这个运行误计为模型失败。

## 新鲜定时诊断

停止后在同一 commit、同一 image、同一已有 BGA update 数据上，分离测量八个
batch 512：

- CPU 取样：`0.06986517699988326` 秒；
- CPU→CUDA：`0.23666674899868667` 秒；
- `torch.compile(fullgraph=True)` 加首个前反向：
  `11.003074409003602` 秒；
- 随后四个完整前反向：`13.915932208001323` 秒，即约
  `3.4789830520003308` 秒/update；
- peak CUDA allocation：`1,876,095,488` bytes。

所以首个 256-update 点预计约 15 分钟，v1 的两次 1,280-update repetition
不是分钟级探针。瓶颈不在取样/搬运，而是 batch 512 对 1,207 条 padded event
逐条做重 embedding/反传。此证据只授权重做运行形状与事件编码；没有读取 audit、
strength、Selection、Validation 或 Test，也没有授权复用任何 v1 权重。

## 处置

v2 保留完整当前状态、完整历史低成本统计和最近历史的重编码，但把所有 compiled
batch 统一为 256，并将训练压到可在数分钟内给出第一组 control 指标。v2 必须另行
预注册、从头初始化；v1 artifact 永不作为模型选择证据。

# DGX Spark CUDA 训练运行时与性能合同

- 日期：2026-08-03
- 研究票：[选择 DGX Spark 的 CUDA 训练运行时与性能合同](https://github.com/titanxxh/7wd/issues/27)
- 范围：只决定项目隔离的训练运行时、精度、编译组合和 12 小时快速反馈所需的性能合同；不选择训练算法、网络结构或最终搜索算法。

## 结论

采用一个 **digest 固定的 NVIDIA NGC PyTorch 25.11 ARM64 派生容器**，主机只提供 DGX OS、R580 驱动、Docker 与 NVIDIA Container Runtime：

```text
nvcr.io/nvidia/pytorch:25.11-py3@sha256:4a85d8cf6fb3a943280960b8948cf4e9b6eca77b4414c68c9b2c7bb863f79b70
```

该 ARM64 manifest digest 是 2026-08-03 在本机以只读 `docker manifest inspect --verbose` 得到的；实现时还必须记录最终派生镜像自己的 digest，不能只记录可变 tag。NVIDIA 当前 DGX Spark PyTorch playbook 也明确以 `nvcr.io/nvidia/pytorch:25.11-py3` 为起点，并通过 `--gpus all` 运行。[NVIDIA DGX Spark PyTorch playbook](https://build.nvidia.com/spark/pytorch-fine-tune/instructions)

选择 25.11 而不是“最新”容器的原因是它与当前主机的 CUDA 13.0 代际精确对齐：该容器包含 Ubuntu 24.04、Python 3.12、CUDA 13.0.2 和 PyTorch `2.10.0a0+b558c986e8`；NVIDIA 说明其 Blackwell 优化容器经过测试和调优，但同时明确容器内有 pip constraints，覆盖其中包版本会离开已测试组合。[NVIDIA PyTorch 25.11 release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-11.html)

首选计算合同是：

- 模型主权重、优化器状态、损失归约和策略掩码/归一化保持 FP32；矩阵密集的 forward/backward 使用 CUDA BF16 autocast；不使用 FP16、FP8 或 FP4。
- `torch.compile` 不是默认前提。先以 eager 建立正确性和吞吐基线，只有 `mode="reduce-overhead"` 在固定形状微基准中通过数值等价、冷编译和稳态加速门槛后才冻结启用。
- C++ 规则引擎、`pyspiel` 和 `duel_evaluation_runner` 全部在同一派生容器内用 Clang 17、C++20、Release 构建；runner 链接该容器同一份 LibTorch。
- CUDA 只由一个 learner/batched-inference 进程持有；CPU 自博弈 actor 使用 `spawn`，每进程一个线程，只传 CPU 数据。先测 8/12/16 actor，机械选出稳定吞吐拐点后冻结；12 是首个推荐探针值，不是未经测量的永久常量。

这套组合服务于快速有效性试验，而不是复活旧的 CPU BC/PPO 合同。旧 `.venv`、`requirements-ai.lock` 的 x86_64/CPU Torch 约束和逐位权重复现要求都不进入新运行时。

## 为什么选 PyTorch，而不是 JAX

JAX 本身不是硬件障碍：官方当前提供 Linux `aarch64` 的 CUDA 13 wheels，并要求 Linux CUDA 13 使用至少 R580 驱动。[JAX installation](https://docs.jax.dev/en/latest/installation.html)

但本项目的现成 seam 已经是 PyTorch：训练模型、checkpoint、TorchScript 导出、CMake 的 `find_package(Torch)` 和 C++ evaluation runner 都使用同一 LibTorch contract；项目的 OpenSpiel overlay 只构建 `pyspiel`，显式关闭 OpenSpiel 自带的 JAX/PyTorch 可选层。切换 JAX 会同时重写训练器、导出格式和 C++ 推理集成，却不会改善规则引擎或 replay 数据。

与本机精确对齐的 NVIDIA 25.11 档位也没有 JAX NGC 容器。[NVIDIA JAX 25.11 release notes](https://docs.nvidia.com/deeplearning/frameworks/jax-release-notes/rel-25-11.html) 因此 JAX 保留为以后出现明确 PyTorch blocker 时的替代项，不进入 12 小时首轮矩阵。

## 当前机器只读盘点

2026-08-03 的本机观测如下；这些值只用于选择合同，正式运行仍须由 preflight 重新采集：

| 项目 | 本机观测 | 合同含义 |
| --- | --- | --- |
| 架构 | `aarch64`，20 核；10× Cortex-X925 + 10× Cortex-A725 | actor 数必须测量，不沿用旧 16/24/32 线程假设 |
| GPU | NVIDIA GB10，compute capability 12.1 | 必须验证镜像内 `torch.cuda.get_device_capability() == (12, 1)` |
| 内存 | 约 121 GiB 可见统一内存，单 NUMA node | CPU 与 GPU 共用容量和带宽，不能把“显存”和 RSS 当两份预算 |
| 系统 | Ubuntu 24.04.4，DGX OTA 7.5.0，kernel 6.17 | 与 NVIDIA 2026-07 发布栈同代 |
| 驱动/Toolkit | driver `580.173.02`；`nvidia-smi` CUDA 13.0；host `nvcc` 13.0.88 | 选择 CUDA 13.0.x 容器，不在首轮跨到 CUDA 13.1/13.3 |
| 容器 | Docker server 29.2.1 ARM64；NVIDIA runtime 可用；Container Toolkit 1.19.1 | 主机底座足够，训练依赖放入派生镜像 |
| 存储 | 根卷约 3.5 TiB 可用 | 快速试验仍须限制 artifact 增长并保留 1 TiB |
| host Python/C++ | Python 3.12.3；无 PyTorch；无 Clang 17 | 不能在 host Python 上直接训练或构建受支持的 engine |

NVIDIA 的当前 DGX Spark 发布说明列出 DGX OS 7.5.0、R580、CUDA 13.0.2 和 kernel 6.17；DGX Spark porting guide 把 CUDA 13.0、Container Toolkit 1.17.7+ 和 Deep Learning Frameworks 25.09+列为受支持底线。[DGX Spark release notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html) [DGX Spark dependencies](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/dependencies.html)

当前交互 shell 的补充组尚未刷新，因此直接连接 `/var/run/docker.sock` 会被拒绝，虽然账号已经写入 `docker` group；新登录 shell 或 `newgrp docker` 后 Docker server 和 NVIDIA runtime 可见。这是启动前置条件，不是训练代码问题。NVIDIA 的 Spark 文档也要求在加入 docker group 后刷新组上下文。[NVIDIA Container Runtime for Docker](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html)

## 冻结的运行时合同

### 主机边界

主机只冻结并报告以下内容：

1. `uname`、DGX OS/OTA、GPU 名称与 compute capability；
2. NVIDIA driver、Container Toolkit、Docker server 版本；
3. 容器启动时的 GPU 可见性；
4. `/proc/meminfo`、swap I/O、磁盘可用量和温度/节流遥测。

不允许训练进程从 host `site-packages`、host CUDA toolkit 或 host `.venv` 取库；不把 host `LD_LIBRARY_PATH` 注入容器。DGX Spark 官方把 NVIDIA Container Runtime 作为容器访问 GPU 和驱动库的桥梁，并说明该 runtime 在 Spark 上预装。[NVIDIA Container Runtime for Docker](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html)

### 派生镜像

派生镜像必须：

- `FROM` 上述 25.11 ARM64 digest；
- 保留容器自带 Python 3.12、CUDA 13.0.2、cuDNN/LibTorch，不原地升级 Torch、Triton、NumPy 或 CUDA 包；
- 安装并精确冻结 Clang 17、CMake、Ninja 和构建 `pyspiel` 所需的 Python headers；
- 以 hash-locked requirements 安装项目额外 Python 包，并把完整 `pip freeze`、apt 包版本和派生 image digest 写入 preflight；
- 不把 replay、checkpoint、Git 凭据或私有数据烘入镜像。

OpenSpiel 的 Linux `pyspiel` 预编译包只保证 x86_64；ARM64 应从源构建，并需要 CMake、Clang 和 Python development headers。[OpenSpiel installation](https://openspiel.readthedocs.io/en/latest/install.html) 本仓库已经固定 OpenSpiel 及其 Abseil、pybind11 等源码 revision，所以派生镜像只提供编译环境，不能替换这些 pin。

### C++/Python ABI

在容器内固定：

```text
CC=clang-17
CXX=clang++-17
CMAKE_BUILD_TYPE=Release
C++ standard=20
Python=container /usr/bin/python3 (3.12)
```

`pyspiel`、项目 C++ targets 和 `duel_evaluation_runner` 必须来自同一次 configure tree；配置 runner 时用该 Python 查询 `torch.utils.cmake_prefix_path`。preflight 还要记录 `torch._C._GLIBCXX_USE_CXX11_ABI`、`TORCH_CXX_FLAGS`、`pyspiel.so` SHA256、runner SHA256、源码 commit、schema/action-registry/state-format 版本。

不要为了利用 `-mcpu=gb10` 擅自升级项目编译器：NVIDIA 说明该专用 target 从 LLVM 21/GCC 15 才可用，而本仓库唯一支持的是 Clang 17。首轮保持 Clang 17；若以后要升级编译器，应作为独立正确性和性能决策。[DGX Spark optimization guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html)

## 数值精度合同

### 首选 BF16

以 FP32 master parameters 和 optimizer state 训练，在 `torch.amp.autocast("cuda", dtype=torch.bfloat16)` 内执行适合低精度的 forward/loss 部分；策略 mask、`log_softmax`、概率归一化、returns/advantages、梯度裁剪和 optimizer update 保持或显式转回 FP32。PyTorch AMP 的目的就是让线性层等适合低精度的算子与需要 FP32 动态范围的归约共存。[PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)

首轮不使用 FP8/FP4：硬件能运行更低精度不等于当前小型策略网络能无损使用；它们会增加量化、缩放和部署 parity 变量，却不是 12 小时内证明训练有效性的必要条件。FP16 也不进入矩阵；BF16 未通过时直接回退 FP32/TF32，而不是再引入 GradScaler 分支。

### BF16 资格门禁

使用从训练分区固定抽取的 4,096 个真实 canonical 决策，按正式 batch shape 同时运行 FP32 与 BF16；所有门槛必须通过：

| 指标 | BF16 门槛 |
| --- | ---: |
| non-finite logits/loss/gradient/parameter | 0 |
| 非法动作概率质量 | 精确为 0 |
| 每行合法动作概率和最大误差 | `<= 1e-5` |
| FP32/BF16 policy loss 相对差 | `<= 1%` |
| flattened gradient cosine similarity | `>= 0.99` |
| 合法动作 top-1 一致率 | `>= 99%` |
| warm steady-state samples/s 相对 FP32 | `>= 1.20x` |

任一数值门禁失败，或加速不足 20%，就冻结 FP32，并设置 `torch.set_float32_matmul_precision("high")` 后重新记录 TF32 路径；PyTorch 明确说明 `high` 在 CUDA 上允许 TF32/较低内部乘法精度，但输出仍是 FP32。[PyTorch float32 matmul precision](https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html)

这不是用一次微基准选模型；它只在已固定模型/批大小下选一个数值执行路径。选择结果、样本 hash 和原始测量必须进入 preflight。

## 编译执行合同

先冻结 eager 作为 reference。只比较一个候选：

```python
torch.compile(model, mode="reduce-overhead", dynamic=False)
```

固定 batch shape 才允许 `dynamic=False`。候选必须同时满足：

- 冷编译加 warm-up `<= 300 s`；
- warm-up 后无 graph break、无重新编译；
- 与 eager 通过上述数值门禁；
- 1,000 个正式 learner step 的中位 samples/s 至少为 eager 的 `1.10x`；
- 峰值统一内存没有使 `MemAvailable` 低于下述安全线。

否则整个 12 小时试验使用 eager。PyTorch 官方说明 `reduce-overhead` 主要用 CUDA graphs 降低小 batch 的 Python overhead，但可能增加内存且并非总能生效；冷 JIT 编译可从数秒到数分钟，较大模型甚至更久。[torch.compile API](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) [torch.compile troubleshooting](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_troubleshooting.html) 因而不在首轮尝试 `max-autotune`，也不把编译成功当作性能提升。

## CPU actor 与 GPU owner 合同

进程拓扑固定为：

```text
CPU pyspiel actors --CPU tensors/messages--> one GPU inference/learner owner
                                             |
                                             +--> checkpoints/telemetry
```

- CUDA 初始化只发生在 GPU owner；actor 不持有 CUDA context，不发送 CUDA tensor。
- Python multiprocessing start method 固定为 `spawn`；actor 内 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`torch.set_num_threads(1)`（若 actor 必须导入 Torch）。
- 使用有界 queue/shared-memory slab；消息携带 task/game/decision ID，learner 按 ID 恢复确定顺序，不以到达顺序定义训练样本。
- 初始探针为 12 actors；依次对 8、12、16 actors 做各 5 分钟 steady-state 测量。选择完整 games/s 最高的稳定档；若更大档提升 `<5%`，选择较小档。actor count、CPU affinity 和测量结果随后冻结。
- 20 核中至少保留 4 核给 GPU owner、orchestrator、checkpoint 和 OS；因此首轮不测超过 16 actors。

PyTorch 明确警告 CUDA 与 `fork` 的 poison-fork 风险，并要求 CUDA 子进程使用 `spawn` 或 `forkserver`；其 multiprocessing 指南也建议控制每个子进程的线程数以避免 CPU oversubscription。[PyTorch multiprocessing best practices](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html)

## 统一内存合同

DGX Spark 的 128 GB 是 CPU/iGPU 共享的 UMA；`nvidia-smi` 显示 `Memory-Usage: Not Supported` 是官方记录的预期行为，`cudaMemGetInfo` 也不能完整反映可由 swap 回收的 DRAM。[DGX Spark known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html)

因此不能以 `nvidia-smi` 的“显存使用”作为唯一门禁。每 10 秒同时记录：

- `/proc/meminfo` 的 `MemAvailable` 与 swap；
- cgroup/process-tree RSS 与 peak RSS；
- `torch.cuda.memory_allocated/reserved/max_memory_allocated`（只表示 Torch allocator）；
- GPU util、temperature、clock/throttle reasons；
- actor queue depth、batch fill、games/s、environment decisions/s、inference requests/s、learner samples/s。

12 小时试验的硬停止条件：

- `MemAvailable < 24 GiB` 持续 60 秒；
- warm-up 后出现任何 swap-in，或进程树 peak RSS 达到 96 GiB；
- 可用磁盘 `< 1 TiB`，或本次 artifacts 超过 256 GiB；
- OOM、worker death、queue corruption、non-finite、非法动作概率或训练进度停滞 10 分钟。

NVIDIA CUDA 指南强调即使使用 unified memory，也应减少迁移并让数据尽量留在访问它的处理器附近。[CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) 因而模型、optimizer 和正式 learner batch 留在 GPU；actor 的 game state、transcript 和长期 replay buffer 留在 CPU/NVMe，不在每步来回搬整份数据。

## 60 分钟 runtime go/no-go

12 小时钟表启动后的第一个小时只允许完成以下资格检查；超过 60 分钟仍未完成就停止，不把环境调试算作训练证据。

| 截止 | 必须完成 |
| --- | --- |
| 15 分钟 | digest/版本采集；`torch.cuda.is_available()`；GB10 `(12,1)`；CUDA BF16 smoke；Docker GPU 访问 |
| 30 分钟 | Clang 17 Release 的项目/`pyspiel`/runner 已构建；`pyspiel.load_game("seven_wonders_duel")`；runner policy contract；focused CTest |
| 45 分钟 | FP32/BF16 资格；eager/compile 资格；最终精度、batch、compile setting 已冻结 |
| 60 分钟 | 8/12/16 actor sweep；15 分钟集成 actor→GPU→checkpoint→resume smoke；最终 actor count 已冻结 |

集成 smoke 还必须满足：

- 0 worker death、0 queue/task 丢失、0 非有限值、0 非法动作；
- policy inference queue-wait P95 `<= 50 ms`；
- checkpoint 写入和一次 resume 均 `<= 60 s`，resume 后 counters/task IDs 连续；
- 连续 15 分钟每个 60 秒窗口都有完整游戏和 learner progress；
- 未触发统一内存或磁盘停止线。

OpenSpiel 官方把自身实现定位为参考/原型而非自动高度优化的生产实现，因此必须测量本项目实际 C++ game 和网络，而不能用框架宣传吞吐代替。[OpenSpiel contributing guidelines](https://openspiel.readthedocs.io/en/latest/contributing.html)

## 12 小时快速反馈合同

运行时通过一小时 go/no-go 后，算法票可以在同一冻结 runtime 上开始快速有效性试验。运行时层必须保证：

1. 预训练 baseline 和 3、6、12 小时 checkpoint 都能进入固定双座位 strength evaluation；任何一次 evaluation 从调度到报告不得超过 30 分钟。
2. 至少 8 小时 wall time 真正用于数据生成/learner update；build、compile、环境修复和重复 benchmark 不得侵占它。
3. 每 30 分钟原子 checkpoint，并在每次 strength evaluation 前额外 checkpoint；checkpoint 失败即停止。
4. 除明确标记的 evaluation 窗口外，任意连续 10 分钟不能没有完整游戏或 optimizer progress。
5. 第一小时和最后一小时的同合同 steady-state throughput 差异不超过 20%；如果因热节流、swap 或 queue 增长下降更多，本次强度曲线不能作为放大依据。
6. 最终报告同时给出 games/s、environment decisions/s、inference requests/s、learner samples/s、batch fill、queue wait P50/P95、CPU actor 利用率、GPU util、RSS/`MemAvailable`、checkpoint/evaluation wall time。只报 GPU utilization 或 loss 不合格。

strength 是否上升由训练方案决定；runtime go/no-go 只证明“机器在稳定地产生可评测 checkpoint”。快速有效性试验仍必须用完整游戏对局强度曲线判定，不能用 loss、GPU utilization 或监督 accuracy 代替。

## 精确冻结字段

每次 12 小时试验的 `preflight.json` 至少包含：

- host：DGX OS/OTA、kernel、driver、Container Toolkit、Docker、GPU/capability、CPU topology、`MemTotal`、swap、disk free；
- container：base name、ARM64 manifest digest、derived image digest、Ubuntu/Python/CUDA/cuDNN/Torch/Triton 版本、Torch git revision、pip/apt lock hashes；
- native：Clang/CMake/Ninja、CMake cache hash、`pyspiel.so`/runner SHA256、Torch C++ ABI flags、OpenSpiel pins；
- project：Git commit、dirty=false、schema manifest/action registry/state format 各自版本与 hash、corpus/split/source hashes；
- execution：master seed、actor count/cpuset/start method/thread limits、batch sizes、precision/autocast/TF32、eager/compile mode、queue bounds、checkpoint/evaluation schedule；
- measurements：所有资格基准的原始 rows、warm-up 次数、sample hashes、wall/monotonic timestamps 和选择结果。

训练权重无需跨运行逐位一致，但上述输入、环境、任务清单、checkpoint 内容和报告必须可哈希审计。快速试验先用一个固定 seed；只有出现正向强度趋势后，才在相同 runtime contract 上用两个额外 seed 做统计复跑。

## 被拒绝的选项

| 选项 | 原因 |
| --- | --- |
| host Python + pip CUDA packages | 混合 host toolkit/driver/Python/编译器，且当前 host 无 Torch/Clang 17；不能形成项目隔离合同 |
| 继续使用旧 CPU-only `.venv` | 与 aarch64、CUDA learner 和本次统计复现目标冲突 |
| JAX 首轮 | 硬件可用，但要重写训练/导出/C++ runner；25.11 又无对应 NVIDIA JAX 容器 |
| 直接用最新 26.07 | 26.07 已是 CUDA 13.3.1/PyTorch 2.13 alpha，而当前主机是 R580/CUDA 13.0；没有必要在 12 小时首轮同时验证跨小版本兼容与新框架行为。[NVIDIA PyTorch 26.07 release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-07.html) |
| 默认 `torch.compile(max-autotune)` | 冷编译时间和内存不可控，挤占快速反馈；只保留可机械退出的 `reduce-overhead` 比较 |
| FP8/FP4 首轮 | 增加数值和部署变量，当前任务没有证明它们是吞吐瓶颈的证据 |
| 每个 actor 各持一个 CUDA model/context | 浪费统一内存、放大并发和 fork 风险，难以批处理和冻结吞吐 |
| 用 `nvidia-smi` memory 作为容量门禁 | Spark iGPU 官方不支持该读数；必须联合 `MemAvailable`、RSS、swap 和 Torch allocator |

## 后续实现入口

本研究只决定合同。下一张实现票应一次性交付：digest-pinned Dockerfile/lock、preflight、Clang 17 CMake build、GPU owner + spawn actors、precision/compile/actor sweep、统一内存 telemetry，以及一个能在 60 分钟内机械给出 go/no-go 的 smoke 命令。算法设计只能消费该 smoke 冻结出的 runtime manifest，不能自行改版本、精度、actor 数或 batch shape。

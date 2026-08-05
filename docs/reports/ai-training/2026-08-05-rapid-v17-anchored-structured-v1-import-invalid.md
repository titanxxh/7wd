# Rapid v17 anchored structured v1：启动导入 INVALID

状态：`INVALID`；Python 在进入 `main` 前退出，没有打开数据、初始化模型或产生
任何指标，不能判作模型 `GO/NO-GO`。

- source commit：`30df6157cd2512a72c3aa89e8aec93bfb860882d`；
- service invocation：`047a22dfd5ec41178bcf6e02bc43b89a`；
- 开始/失败：`2026-08-05T09:08:37+08:00` / `09:08:38+08:00`；
- error：`ModuleNotFoundError: No module named 'tools.ai'`；
- retained private evidence：
  `artifacts/ai-training/rapid-v17-anchored-structured-prototype/seed-20260805-v1/import-failure.json`。

原因是以文件路径执行新脚本时 `sys.path[0]` 是 `tools/ai/`，入口在首次 repo
import 前没有像既有 structured probe 那样加入 repo root。修复只移动启动路径
设置，不改变模型、输入、训练、门或时限。精确同配方只能从新的 `v2` 输出根、
新的 clean commit 重试；v1 永久保留为启动 INVALID。

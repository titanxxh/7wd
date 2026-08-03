from __future__ import annotations

import resource
from pathlib import Path


def runtime_snapshot() -> dict[str, object]:
    memory = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            memory[f"{key.lower()}_kb"] = int(value.strip().split()[0])
    cgroup = {}
    for name in ("memory.current", "memory.peak", "memory.swap.current"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            if value.isdigit():
                cgroup[name.replace(".", "_") + "_bytes"] = int(value)
    return {
        "memory": memory,
        "process_peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cgroup": cgroup,
    }


def configure_fp32_tf32() -> None:
    import torch

    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"

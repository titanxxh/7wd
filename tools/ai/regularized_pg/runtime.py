from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from .contract import frozen_contract


PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
PINNED_PACKAGE_INVENTORY_SHA256 = (
    "2c83f4ebd4550c977f89adf3e9dad633ceae8cd8a288b8cd998781a59078808a"
)
PINNED_TORCH = "2.10.0a0+b558c986e8.nv25.11"


class RegularizedRuntimeError(RuntimeError):
    pass


@dataclass(frozen=True)
class RuntimeAttestation:
    report: dict[str, object]
    package_inventory: bytes


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return _sha256_bytes(encoded)


def _run_bytes(command, *, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, capture_output=True)


def _run_text(command, *, cwd=None, check=True) -> str:
    return subprocess.run(
        command,
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _cmake_cache(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise RegularizedRuntimeError("CMake cache is unavailable") from error
    values = {}
    for line in lines:
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key_and_type, value = line.split("=", 1)
        values[key_and_type.split(":", 1)[0]] = value
    return values


def _configure_math() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def collect_runtime_attestation(repository_root, build_root) -> RuntimeAttestation:
    repository_root = Path(repository_root).resolve()
    build_root = Path(build_root).resolve()
    _configure_math()
    package_process = _run_bytes([sys.executable, "-m", "pip", "freeze", "--all"])
    if package_process.returncode != 0:
        raise RegularizedRuntimeError("cannot collect package inventory")
    package_inventory = package_process.stdout
    cache_path = build_root / "CMakeCache.txt"
    cache = _cmake_cache(cache_path)
    runner = build_root / "duel_evaluation_runner"
    protocol_test = build_root / "duel_evaluation_protocol_test"
    for path, label in ((runner, "runner"), (protocol_test, "protocol test")):
        if not path.is_file() or path.is_symlink():
            raise RegularizedRuntimeError(f"evaluation {label} is unavailable")
    protocol_process = _run_bytes([str(protocol_test)], cwd=repository_root)
    schema_process = _run_bytes(
        [sys.executable, str(repository_root / "tools/ai/generate.py"), "--check"],
        cwd=repository_root,
    )
    pyspiel_path = build_root / "open_spiel-build/python"
    if str(pyspiel_path) not in sys.path:
        sys.path.insert(0, str(pyspiel_path))
    try:
        import pyspiel
    except ImportError as error:
        raise RegularizedRuntimeError("pyspiel import failed") from error
    game = pyspiel.load_game("seven_wonders_duel")
    schema = json.loads(
        (repository_root / "cpp/generated/schema_manifest.json").read_text()
    )
    source_status = _run_text(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=repository_root,
    )
    properties = (
        torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    )
    report = {
        "contract_id": "regularized-pg-runtime-v1",
        "container": {
            "image_id": os.environ.get("SEVEN_WONDERS_DUEL_IMAGE_ID"),
            "dockerenv": Path("/.dockerenv").is_file(),
            "network_interfaces": sorted(
                path.name for path in Path("/sys/class/net").iterdir()
            ),
            "source_mount_read_only": bool(
                os.statvfs(repository_root).f_flag & os.ST_RDONLY
            ),
            "build_mount_writable": os.access(build_root, os.W_OK),
            "uid": os.getuid(),
            "gid": os.getgid(),
        },
        "platform": {"machine": platform.machine()},
        "python": {
            "version": platform.python_version(),
            "executable": str(Path(sys.executable).resolve()),
        },
        "torch": {
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "device": "cuda:0",
            "device_name": None if properties is None else properties.name,
            "compute_capability": (
                None if properties is None else [properties.major, properties.minor]
            ),
            "total_memory_bytes": (
                None if properties is None else properties.total_memory
            ),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "float32_matmul_precision": "highest",
            "matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
            "cudnn_conv_fp32_precision": (torch.backends.cudnn.conv.fp32_precision),
            "cudnn_rnn_fp32_precision": torch.backends.cudnn.rnn.fp32_precision,
            "matmul_tf32": (torch.backends.cuda.matmul.fp32_precision != "ieee"),
            "cudnn_tf32": (
                torch.backends.cudnn.conv.fp32_precision != "ieee"
                or torch.backends.cudnn.rnn.fp32_precision != "ieee"
            ),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "packages": {
            "command": [sys.executable, "-m", "pip", "freeze", "--all"],
            "inventory_sha256": _sha256_bytes(package_inventory),
            "bytes": len(package_inventory),
            "line_count": len(package_inventory.splitlines()),
        },
        "toolchain": {
            "build_root": str(build_root),
            "source_root": cache.get("CMAKE_HOME_DIRECTORY"),
            "build_type": cache.get("CMAKE_BUILD_TYPE"),
            "c_compiler": cache.get("CMAKE_C_COMPILER"),
            "cxx_compiler": cache.get("CMAKE_CXX_COMPILER"),
            "evaluation_runner_enabled": cache.get(
                "SEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER"
            ),
            "cmake_cache_sha256": _sha256_file(cache_path),
            "runner_sha256": _sha256_file(runner),
            "protocol_test_sha256": _sha256_file(protocol_test),
            "protocol_test_returncode": protocol_process.returncode,
            "protocol_test_stdout_sha256": _sha256_bytes(protocol_process.stdout),
            "protocol_test_stderr_sha256": _sha256_bytes(protocol_process.stderr),
        },
        "pyspiel": {
            "game": "seven_wonders_duel",
            "module_path": str(Path(pyspiel.__file__).resolve()),
            "module_sha256": _sha256_file(Path(pyspiel.__file__).resolve()),
            "num_distinct_actions": game.num_distinct_actions(),
            "information_state_size": game.information_state_tensor_shape()[0],
            "max_game_length": game.max_game_length(),
            "max_history_length": game.max_history_length(),
        },
        "schemas": {
            **schema,
            "generator_check_returncode": schema_process.returncode,
            "generator_stdout_sha256": _sha256_bytes(schema_process.stdout),
            "generator_stderr_sha256": _sha256_bytes(schema_process.stderr),
        },
        "source": {
            "commit": _run_text(["git", "rev-parse", "HEAD"], cwd=repository_root),
            "tree": _run_text(["git", "rev-parse", "HEAD^{tree}"], cwd=repository_root),
            "dirty_entries": source_status.splitlines() if source_status else [],
            "spec_sha256": _sha256_file(
                repository_root
                / "docs/specs/ai-training/2026-08-06-t1-regularized-dense-resmlp-pg.md"
            ),
            "contract_sha256": _canonical_sha256(frozen_contract()),
        },
    }
    mismatches = []
    exact = {
        "image ID": (report["container"]["image_id"], PINNED_IMAGE_ID),
        "container marker": (report["container"]["dockerenv"], True),
        "network": (report["container"]["network_interfaces"], ["lo"]),
        "source mount": (report["container"]["source_mount_read_only"], True),
        "build mount": (report["container"]["build_mount_writable"], True),
        "uid": (report["container"]["uid"], 1000),
        "gid": (report["container"]["gid"], 1000),
        "architecture": (report["platform"]["machine"], "aarch64"),
        "Python": (report["python"]["version"], "3.12.3"),
        "PyTorch": (report["torch"]["version"], PINNED_TORCH),
        "CUDA": (report["torch"]["cuda_available"], True),
        "CUDA device count": (report["torch"]["device_count"], 1),
        "CUDA name": (report["torch"]["device_name"], "NVIDIA GB10"),
        "CUDA capability": (report["torch"]["compute_capability"], [12, 1]),
        "deterministic algorithms": (
            report["torch"]["deterministic_algorithms"],
            True,
        ),
        "matmul precision": (
            report["torch"]["float32_matmul_precision"],
            "highest",
        ),
        "matmul FP32": (report["torch"]["matmul_fp32_precision"], "ieee"),
        "cuDNN convolution FP32": (
            report["torch"]["cudnn_conv_fp32_precision"],
            "ieee",
        ),
        "cuDNN RNN FP32": (
            report["torch"]["cudnn_rnn_fp32_precision"],
            "ieee",
        ),
        "matmul TF32": (report["torch"]["matmul_tf32"], False),
        "cuDNN TF32": (report["torch"]["cudnn_tf32"], False),
        "cuDNN benchmark": (report["torch"]["cudnn_benchmark"], False),
        "cuDNN deterministic": (
            report["torch"]["cudnn_deterministic"],
            True,
        ),
        "intra-op threads": (report["torch"]["intraop_threads"], 1),
        "inter-op threads": (report["torch"]["interop_threads"], 1),
        "CUBLAS workspace": (
            report["torch"]["cublas_workspace_config"],
            ":4096:8",
        ),
        "package inventory": (
            report["packages"]["inventory_sha256"],
            PINNED_PACKAGE_INVENTORY_SHA256,
        ),
        "build source": (report["toolchain"]["source_root"], str(repository_root)),
        "build type": (report["toolchain"]["build_type"], "Release"),
        "evaluation runner option": (
            report["toolchain"]["evaluation_runner_enabled"],
            "ON",
        ),
        "protocol test": (report["toolchain"]["protocol_test_returncode"], 0),
        "schema generator": (report["schemas"]["generator_check_returncode"], 0),
        "game": (report["pyspiel"]["game"], "seven_wonders_duel"),
        "action space": (report["pyspiel"]["num_distinct_actions"], 4512),
        "information state": (report["pyspiel"]["information_state_size"], 18134),
    }
    for name, (actual, expected) in exact.items():
        if actual != expected:
            mismatches.append(f"{name}: expected {expected!r}, got {actual!r}")
    if Path(str(report["toolchain"]["c_compiler"])).name != "clang-17":
        mismatches.append("C compiler is not clang-17")
    if Path(str(report["toolchain"]["cxx_compiler"])).name != "clang++-17":
        mismatches.append("C++ compiler is not clang++-17")
    if mismatches:
        raise RegularizedRuntimeError(
            "regularized PG runtime contract mismatch: " + "; ".join(mismatches)
        )
    return RuntimeAttestation(report=report, package_inventory=package_inventory)

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


CONTRACT_ID = "seven-wonders-duel-dgx-spark-runtime-v1"
BASE_IMAGE_DIGEST = "sha256:4a85d8cf6fb3a943280960b8948cf4e9b6eca77b4414c68c9b2c7bb863f79b70"
EXCLUDED_FIRST_HOUR_TESTS = ("duel_mccfr_subgame_test",)


class PreflightError(RuntimeError):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _output(*command):
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _first_line(*command):
    return _output(*command).splitlines()[0]


def _cmake_cache(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key_and_type, value = line.split("=", 1)
        key = key_and_type.split(":", 1)[0]
        values[key] = value
    return values


def _meminfo():
    result = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            result[key] = value.strip()
    return result


def _ctest_summary(path):
    text = path.read_text(encoding="utf-8")
    result = re.search(
        r"(?P<percent>\d+)% tests passed, "
        r"(?P<failed>\d+) tests failed out of (?P<enabled>\d+)",
        text,
    )
    timing = re.search(r"Total Test time \(real\) = (?P<seconds>[0-9.]+) sec", text)
    totals = [int(value) for value in re.findall(r"\d+/(?P<total>\d+) Test", text)]
    if result is None or timing is None or not totals:
        raise PreflightError("CTest summary is incomplete")
    percent = int(result["percent"])
    failed = int(result["failed"])
    enabled = int(result["enabled"])
    passed = enabled - failed
    if percent != 100 or failed != 0 or passed != enabled:
        raise PreflightError("CTest evidence is not fully passing")
    registered = max(totals)
    disabled = text.count("***Not Run (Disabled)")
    if registered != enabled + disabled + len(EXCLUDED_FIRST_HOUR_TESTS):
        raise PreflightError(
            "CTest enabled, disabled, and first-hour exclusions do not add up"
        )
    return {
        "registered": registered,
        "enabled": enabled,
        "passed": passed,
        "failed": failed,
        "disabled": disabled,
        "excluded_project_tests": list(EXCLUDED_FIRST_HOUR_TESTS),
        "total_seconds": float(timing["seconds"]),
        "log_sha256": _sha256(path),
    }


def _write_private_json(path, value):
    if path.exists() or path.is_symlink():
        raise PreflightError("preflight output already exists")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    temporary = path.with_suffix(f"{path.suffix}.tmp-{os.getpid()}")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(f"{json.dumps(value, indent=2, sort_keys=True)}\n")
    temporary.chmod(0o600)
    temporary.replace(path)
    path.chmod(0o600)


def collect(arguments):
    import torch

    build_dir = arguments.build_dir.resolve()
    source_dir = arguments.source_dir.resolve()
    pyspiel_dir = build_dir / "open_spiel-build/python"
    sys.path.insert(0, str(pyspiel_dir))
    import pyspiel

    cache = _cmake_cache(build_dir / "CMakeCache.txt")
    game = pyspiel.load_game("seven_wonders_duel")
    device = torch.device("cuda")
    matrix = torch.randn((256, 256), device=device, dtype=torch.bfloat16)
    product = matrix @ matrix
    if not torch.isfinite(product).all().item():
        raise PreflightError("CUDA BF16 smoke produced non-finite values")
    if torch.cuda.get_device_capability(0) != (12, 1):
        raise PreflightError("expected GB10 compute capability 12.1")
    if cache.get("CMAKE_C_COMPILER") != "/usr/bin/clang-17":
        raise PreflightError("CMake did not freeze clang-17")
    if cache.get("CMAKE_CXX_COMPILER") != "/usr/bin/clang++-17":
        raise PreflightError("CMake did not freeze clang++-17")

    schema_path = source_dir / "cpp/generated/schema_manifest.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    runtime_lock_path = source_dir / "tools/ai/dgx-spark/runtime.lock.json"
    runtime_lock = json.loads(runtime_lock_path.read_text(encoding="utf-8"))
    requirements_lock_path = source_dir / "tools/ai/dgx-spark/requirements.lock"
    dockerfile_path = source_dir / "tools/ai/dgx-spark/Dockerfile"
    if runtime_lock["contract_id"] != CONTRACT_ID:
        raise PreflightError("runtime lock contract ID does not match")
    if runtime_lock["base_image"]["platform_digest"] != BASE_IMAGE_DIGEST:
        raise PreflightError("runtime lock base digest does not match")
    if runtime_lock["derived_image"]["id"] != arguments.image_id:
        raise PreflightError("derived image ID does not match runtime lock")
    if runtime_lock["derived_image"]["tag"] != arguments.image_tag:
        raise PreflightError("derived image tag does not match runtime lock")
    if runtime_lock["requirements_lock_sha256"] != _sha256(requirements_lock_path):
        raise PreflightError("requirements lock hash does not match runtime lock")
    if runtime_lock["dockerfile_sha256"] != _sha256(dockerfile_path):
        raise PreflightError("Dockerfile hash does not match runtime lock")
    php_package = _output(
        "dpkg-query",
        "-W",
        "-f=${Package}=${Version}",
        "php8.3-cli",
    )
    if runtime_lock["php_package"] != php_package:
        raise PreflightError("PHP package does not match runtime lock")
    runner_path = build_dir / "duel_evaluation_runner"
    pyspiel_path = Path(pyspiel.__file__).resolve()
    ctest_log = arguments.ctest_log.resolve()
    if not runner_path.is_file() or not ctest_log.is_file():
        raise PreflightError("runner or CTest evidence is missing")
    ctest = _ctest_summary(ctest_log)

    return {
        "contract_id": CONTRACT_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "commit": arguments.source_commit,
            "staging": "git archive of the recorded commit plus preflight tooling",
            "schema_manifest_sha256": _sha256(schema_path),
            "schema_version": schema["schema_version"],
            "action_count": schema["action_count"],
            "action_registry_sha256": schema["action_sha256"],
        },
        "image": {
            "tag": arguments.image_tag,
            "id": arguments.image_id,
            "base_digest": BASE_IMAGE_DIGEST,
            "runtime_lock_sha256": _sha256(runtime_lock_path),
            "dockerfile_sha256": _sha256(dockerfile_path),
            "requirements_lock_sha256": _sha256(requirements_lock_path),
        },
        "platform": {
            "machine": platform.machine(),
            "python": platform.python_version(),
            "kernel": platform.release(),
            "meminfo": _meminfo(),
            "nvidia_smi": _output(
                "nvidia-smi",
                "--query-gpu=name,driver_version,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ),
        },
        "toolchain": {
            "clang": _first_line("clang-17", "--version"),
            "clang_package": _output("dpkg-query", "-W", "clang-17"),
            "php": _first_line("php", "--version"),
            "php_package": php_package,
            "cmake": _first_line("cmake", "--version"),
            "ninja": _output("ninja", "--version"),
            "c_compiler": cache["CMAKE_C_COMPILER"],
            "cxx_compiler": cache["CMAKE_CXX_COMPILER"],
            "build_type": cache["CMAKE_BUILD_TYPE"],
        },
        "torch": {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "bf16_smoke_finite": True,
            "glibcxx_use_cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
            "cmake_prefix_path": torch.utils.cmake_prefix_path,
        },
        "open_spiel": {
            "module_path": str(pyspiel_path),
            "module_sha256": _sha256(pyspiel_path),
            "game": "seven_wonders_duel",
            "num_distinct_actions": game.num_distinct_actions(),
            "information_state_tensor_size": game.information_state_tensor_size(),
            "max_game_length": game.max_game_length(),
        },
        "evaluation_runner": {
            "path": str(runner_path),
            "sha256": _sha256(runner_path),
        },
        "ctest": ctest,
        "packages": {
            "pip_freeze": _output(sys.executable, "-m", "pip", "freeze").splitlines(),
            "dpkg": _output("dpkg-query", "-W").splitlines(),
        },
    }


def parser():
    result = argparse.ArgumentParser()
    result.add_argument("--source-dir", type=Path, required=True)
    result.add_argument("--build-dir", type=Path, required=True)
    result.add_argument("--ctest-log", type=Path, required=True)
    result.add_argument("--source-commit", required=True)
    result.add_argument("--image-tag", required=True)
    result.add_argument("--image-id", required=True)
    result.add_argument("--output", type=Path, required=True)
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        report = collect(arguments)
        _write_private_json(arguments.output, report)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError, PreflightError) as error:
        print(f"preflight failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({
        "contract_id": report["contract_id"],
        "image_id": report["image"]["id"],
        "source_commit": report["source"]["commit"],
        "device": report["torch"]["device"],
        "capability": report["torch"]["capability"],
        "pyspiel_sha256": report["open_spiel"]["module_sha256"],
        "runner_sha256": report["evaluation_runner"]["sha256"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

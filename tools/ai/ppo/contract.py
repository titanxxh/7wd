import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path


MASK64 = (1 << 64) - 1
OPEN_SPIEL_COMMIT = "6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f"

STREAM_TAGS = {
    "chance": 0x4348414E43450001,
    "policy": 0x504F4C4943590001,
    "history_pool": 0x48495354504F0001,
    "minibatch": 0x4D494E4942410001,
}


def splitmix64(value):
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def derive_seed(master_seed, stream_tag, *fields):
    value = splitmix64(master_seed ^ stream_tag)
    for field in fields:
        value = splitmix64(value ^ field)
    return value


class ContractError(RuntimeError):
    pass


def _read_path(value, path, errors):
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            errors.append(f"{path}: missing")
            return None
        current = current[part]
    return current


def validate_runtime(runtime):
    errors = []
    exact = {
        "contract_version": 1,
        "platform.machine": "x86_64",
        "torch.version": "2.9.0+cpu",
        "torch.cuda_available": False,
        "toolchain.c_compiler": "clang-17",
        "toolchain.cxx_compiler": "clang++-17",
        "toolchain.build_type": "Release",
        "pyspiel.game": "seven_wonders_duel",
        "pyspiel.num_distinct_actions": 4512,
        "pyspiel.information_state_tensor_size": 18134,
        "pyspiel.max_game_length": 512,
        "pyspiel.max_history_length": 1024,
        "schemas.valid": True,
        "schemas.schema_version": 1,
        "schemas.action_count": 4506,
        "dependencies.lock_matches_environment": True,
        "source.open_spiel_commit": OPEN_SPIEL_COMMIT,
    }
    for path, expected in exact.items():
        actual = _read_path(runtime, path, errors)
        if actual is not None and actual != expected:
            errors.append(f"{path}: expected {expected!r}, got {actual!r}")

    python_version = _read_path(runtime, "python.version", errors)
    if python_version is not None and not python_version.startswith("3.11."):
        errors.append(f"python.version: expected 3.11.x, got {python_version!r}")

    for path, length in (
        ("schemas.action_sha256", 64),
        ("schemas.material_sha256", 64),
        ("schemas.wonder_contract_sha256", 64),
        ("schemas.chance_scope_registry_sha256", 64),
        ("dependencies.lock_sha256", 64),
        ("source.engine_commit", 40),
        ("source.engine_source_sha256", 64),
        ("source.training_source_sha256", 64),
        ("gates.stage2_sha256", 64),
        ("gates.stage3_sha256", 64),
    ):
        value = _read_path(runtime, path, errors)
        if value is not None and (
            not isinstance(value, str)
            or len(value) != length
            or any(character not in "0123456789abcdef" for character in value)
        ):
            errors.append(f"{path}: expected {length}-character lowercase hex digest")

    module_path = _read_path(runtime, "pyspiel.module_path", errors)
    if module_path is not None and not module_path.endswith("/pyspiel.so"):
        errors.append("pyspiel.module_path: expected pyspiel.so")

    if errors:
        raise ContractError("runtime contract mismatch: " + "; ".join(errors))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cmake_cache_value(cache, name):
    match = re.search(rf"^{re.escape(name)}:[^=]+=(.+)$", cache, re.MULTILINE)
    if match is None:
        raise ContractError(f"toolchain.{name}: missing from CMakeCache.txt")
    return match.group(1)


def _cmake_tool_name(cache, name):
    return Path(_cmake_cache_value(cache, name)).name


def _open_spiel_commit(root):
    source = (root / "cpp/cmake/OpenSpiel.cmake").read_text()
    match = re.search(r"open_spiel/tar\.gz/([0-9a-f]{40})", source)
    if match is None:
        raise ContractError("source.open_spiel_commit: missing")
    return match.group(1)


def _chance_scope_registry_hash(root):
    source = (root / "cpp/game/seven_wonders_duel.h").read_text()
    match = re.search(
        r'kChanceScopeRegistrySha256\s*=\s*"([0-9a-f]{64})"', source
    )
    if match is None:
        raise ContractError("schemas.chance_scope_registry_sha256: missing")
    return match.group(1)


def _source_bundle_hash(root, patterns):
    files = sorted(
        {
            path
            for pattern in patterns
            for path in root.glob(pattern)
            if path.is_file()
        }
    )
    if not files:
        raise ContractError("source bundle has no files")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        contents = path.read_bytes()
        digest.update(str(len(relative)).encode() + b":" + relative)
        digest.update(str(len(contents)).encode() + b":" + contents)
    return digest.hexdigest()


def collect_runtime(root, build_dir):
    root = Path(root).resolve()
    build_dir = Path(build_dir).resolve()
    pyspiel_dir = build_dir / "open_spiel-build/python"
    if str(pyspiel_dir) not in sys.path:
        sys.path.insert(0, str(pyspiel_dir))
    try:
        torch = importlib.import_module("torch")
        pyspiel = importlib.import_module("pyspiel")
    except ImportError as error:
        raise ContractError(f"dependency import failed: {error}") from error

    game = pyspiel.load_game("seven_wonders_duel")
    cache = (build_dir / "CMakeCache.txt").read_text()
    manifest = json.loads((root / "cpp/generated/schema_manifest.json").read_text())
    schema_check = subprocess.run(
        [sys.executable, str(root / "tools/ai/generate.py"), "--check"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    engine_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    installed = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    locked = [
        line
        for line in (root / "requirements-ai.lock").read_text().splitlines()
        if line and not line.startswith("--")
    ]
    runtime = {
        "contract_version": 1,
        "python": {"version": platform.python_version()},
        "platform": {"machine": platform.machine()},
        "torch": {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "toolchain": {
            "c_compiler": _cmake_tool_name(cache, "CMAKE_C_COMPILER"),
            "cxx_compiler": _cmake_tool_name(cache, "CMAKE_CXX_COMPILER"),
            "build_type": _cmake_cache_value(cache, "CMAKE_BUILD_TYPE"),
        },
        "pyspiel": {
            "game": "seven_wonders_duel",
            "module_path": str(Path(pyspiel.__file__).resolve()),
            "num_distinct_actions": game.num_distinct_actions(),
            "information_state_tensor_size": math.prod(
                game.information_state_tensor_shape()
            ),
            "max_game_length": game.max_game_length(),
            "max_history_length": game.max_history_length(),
        },
        "schemas": {
            "valid": schema_check.returncode == 0,
            "schema_version": manifest["schema_version"],
            "action_count": manifest["action_count"],
            "action_sha256": manifest["action_sha256"],
            "material_sha256": manifest["material_sha256"],
            "wonder_contract_sha256": manifest["wonder_contract_sha256"],
            "chance_scope_registry_sha256": _chance_scope_registry_hash(root),
        },
        "dependencies": {
            "lock_sha256": _sha256(root / "requirements-ai.lock"),
            "lock_matches_environment": installed == locked,
            "installed": installed,
        },
        "source": {
            "engine_commit": engine_commit,
            "engine_source_sha256": _source_bundle_hash(
                root,
                (
                    "CMakeLists.txt",
                    "cpp/cmake/*.cmake",
                    "cpp/evaluation/*.cc",
                    "cpp/evaluation/*.h",
                    "cpp/game/*.cc",
                    "cpp/game/*.h",
                    "cpp/generated/*",
                ),
            ),
            "open_spiel_commit": _open_spiel_commit(root),
            "training_source_sha256": _source_bundle_hash(
                root,
                (
                    "requirements-ai.lock",
                    "tools/ai/ppo/*.py",
                    "tools/ai/train_bc.py",
                    "tools/ai/train_ppo.py",
                    "tools/ai/evaluate_ppo.py",
                    "docs/specs/ai-training/2026-07-15-04a-masked-ppo-single-machine-training.md",
                ),
            ),
        },
        "gates": {
            "stage2_sha256": _sha256(
                root
                / "docs/reports/ai-training/2026-07-15-stage2-validation.md"
            ),
            "stage3_sha256": _sha256(
                root
                / "docs/reports/ai-training/2026-07-15-stage3-validation.md"
            ),
        },
    }
    if schema_check.returncode != 0:
        runtime["schemas"]["error"] = schema_check.stderr or schema_check.stdout
    return runtime


def write_preflight(runtime, output):
    validate_runtime(runtime)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output.parent, delete=False, encoding="utf-8"
    ) as temporary:
        json.dump(runtime, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--build-dir", type=Path, default=Path("/tmp/seven-wonders-duel-clang")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/ppo/preflight.json")
    )
    arguments = parser.parse_args()
    runtime = collect_runtime(arguments.root, arguments.build_dir)
    write_preflight(runtime, arguments.output)
    print(json.dumps(runtime, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import socket
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.rapid import (  # noqa: E402
    seal_evaluation_report,
    write_json_once,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.population_crossplay import (  # noqa: E402
    ANCHORS,
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_PLAN_CONTRACT_ID,
    CONFIRMATION_REPORT_CONTRACT_ID,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    DEVELOPMENT_EVALUATION_SET,
    DEVELOPMENT_REPORT_CONTRACT_ID,
    DEVELOPMENT_ROOT_COUNT,
    DEVELOPMENT_ROOT_START,
    EVALUATION_WORKERS,
    PINNED_IMAGE,
    PINNED_IMAGE_ID,
    ROOT_BATCH_SIZE,
    RUN_CONTRACT_ID,
    ComparisonTask,
    PairObservation,
    PopulationCrossplayError,
    analyze_confirmation,
    analyze_mode,
    build_confirmation_plan,
    confirmation_tasks,
    describe_inventory,
    development_tasks,
    file_sha256,
    observation_evidence,
    recommended_training_parent,
    task_endpoint,
    validate_cell_report,
    validate_inventory,
)
from tools.ai.ppo.evaluation import EvaluationError, run_validation  # noqa: E402


DEFAULT_OUTPUT = ROOT / "artifacts/ai-training/population-crossplay-v1"
EXPECTED_MACHINE = "aarch64"
EXPECTED_PYTHON = "3.12.3"
EXPECTED_TORCH = "2.10.0a0+b558c986e8.nv25.11"
IMAGE_ID_ENV = "SEVEN_WONDERS_DUEL_IMAGE_ID"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--stage", choices=("development", "confirmation"), required=True
    )
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--protocol-test", type=Path, required=True)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=EVALUATION_WORKERS)
    return result


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _require_clean_source() -> str:
    if _git("status", "--porcelain"):
        raise PopulationCrossplayError(
            "formal population cross-play requires a clean worktree"
        )
    return _git("rev-parse", "HEAD")


def _resolve_formal_output(path: Path) -> Path:
    path = Path(path)
    if path.is_symlink():
        raise PopulationCrossplayError("formal output root must not be a symlink")
    output = path.resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise PopulationCrossplayError(
            "formal population cross-play requires the frozen output root"
        )
    return output


def _cmake_cache_values(path: Path) -> dict[str, str]:
    values = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise PopulationCrossplayError("CMake cache is unavailable") from error
    for line in lines:
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key_and_type, value = line.split("=", 1)
        key = key_and_type.split(":", 1)[0]
        values[key] = value
    return values


def _build_tree(runner: Path, protocol_test: Path) -> tuple[Path, dict[str, object]]:
    runner_input = Path(runner)
    protocol_input = Path(protocol_test)
    if runner_input.is_symlink() or protocol_input.is_symlink():
        raise PopulationCrossplayError("evaluation build tools must not be symlinks")
    runner = runner_input.resolve()
    protocol_test = protocol_input.resolve()
    if (
        runner.name != "duel_evaluation_runner"
        or protocol_test.name != "duel_evaluation_protocol_test"
        or runner.parent != protocol_test.parent
    ):
        raise PopulationCrossplayError(
            "runner and protocol test must be canonical siblings in one build tree"
        )
    build = runner.parent
    cache = build / "CMakeCache.txt"
    if not cache.is_file() or cache.is_symlink():
        raise PopulationCrossplayError("evaluation build CMake cache is missing")
    values = _cmake_cache_values(cache)
    if (
        values.get("CMAKE_HOME_DIRECTORY") != str(ROOT)
        or values.get("CMAKE_BUILD_TYPE") != "Release"
        or Path(values.get("CMAKE_C_COMPILER", "")).name != "clang-17"
        or Path(values.get("CMAKE_CXX_COMPILER", "")).name != "clang++-17"
        or values.get("SEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER") != "ON"
    ):
        raise PopulationCrossplayError("evaluation build tree contract differs")
    return build, {
        "build_directory": str(build),
        "cmake_cache_sha256": file_sha256(cache),
        "source_directory": str(ROOT),
        "build_type": "Release",
        "c_compiler": values["CMAKE_C_COMPILER"],
        "cxx_compiler": values["CMAKE_CXX_COMPILER"],
    }


def _rebuild_evaluation_tools(
    runner: Path, protocol_test: Path
) -> dict[str, object]:
    build, evidence = _build_tree(runner, protocol_test)
    command = [
        "cmake",
        "--build",
        str(build),
        "--target",
        "duel_evaluation_runner",
        "duel_evaluation_protocol_test",
        "--parallel",
        "2",
    ]
    started = time.monotonic()
    completed = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise PopulationCrossplayError(
            f"evaluation tool rebuild failed: {detail}"
        )
    for path, name in (
        (Path(runner).resolve(), "evaluation runner"),
        (Path(protocol_test).resolve(), "evaluation protocol test"),
    ):
        if not path.is_file() or path.is_symlink():
            raise PopulationCrossplayError(f"{name} is missing after rebuild")
    return {
        **evidence,
        "command": command,
        "elapsed_seconds": elapsed,
        "stdout_sha256": semantic_sha256(completed.stdout),
        "stderr_sha256": semantic_sha256(completed.stderr),
        "runner_sha256": file_sha256(Path(runner).resolve()),
        "protocol_test_sha256": file_sha256(Path(protocol_test).resolve()),
    }


def _stable_build_identity(evidence: dict[str, object]) -> dict[str, object]:
    fields = (
        "build_directory",
        "cmake_cache_sha256",
        "source_directory",
        "build_type",
        "c_compiler",
        "cxx_compiler",
        "runner_sha256",
        "protocol_test_sha256",
    )
    if not isinstance(evidence, dict) or any(field not in evidence for field in fields):
        raise PopulationCrossplayError("evaluation build evidence is incomplete")
    return {field: evidence[field] for field in fields}


def _lower_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_run_manifest_contract(
    manifest: dict[str, object],
    *,
    source_commit: str,
    runtime: dict[str, object],
    build: dict[str, object],
    runner_sha256: str,
    protocol_test: dict[str, object],
    inventory: dict[str, object],
    descriptions: dict[str, object],
    root_domain_probe: dict[str, object],
    output: Path,
) -> None:
    expected_fields = {
        "contract_id",
        "schema_version",
        "source_commit",
        "clean_worktree",
        "started_at",
        "invocation",
        "runtime",
        "build",
        "runner",
        "policy_inventory",
        "runner_descriptions",
        "root_domains",
        "orchestration",
        "resource_gates",
        "isolation",
        "manifest_sha256",
    }
    if not isinstance(manifest, dict) or set(manifest) != expected_fields:
        raise PopulationCrossplayError("run manifest fields differ")
    try:
        started = datetime.fromisoformat(manifest["started_at"])
    except (TypeError, ValueError) as error:
        raise PopulationCrossplayError("run manifest timestamp is invalid") from error
    invocation = manifest["invocation"]
    expected_invocation_fields = {
        "argv",
        "cwd",
        "stage",
        "runner",
        "protocol_test",
        "output",
        "evaluation_workers",
    }
    build_evidence = manifest["build"]
    expected_build_fields = {
        "build_directory",
        "cmake_cache_sha256",
        "source_directory",
        "build_type",
        "c_compiler",
        "cxx_compiler",
        "command",
        "elapsed_seconds",
        "stdout_sha256",
        "stderr_sha256",
        "runner_sha256",
        "protocol_test_sha256",
    }
    build_elapsed = (
        build_evidence.get("elapsed_seconds")
        if isinstance(build_evidence, dict)
        else None
    )
    if (
        started.tzinfo is None
        or manifest.get("contract_id") != RUN_CONTRACT_ID
        or manifest.get("schema_version") != 1
        or manifest.get("source_commit") != source_commit
        or manifest.get("clean_worktree") is not True
        or not isinstance(invocation, dict)
        or set(invocation) != expected_invocation_fields
        or not isinstance(invocation["argv"], list)
        or not invocation["argv"]
        or any(not isinstance(value, str) for value in invocation["argv"])
        or invocation["cwd"] != str(ROOT)
        or invocation["stage"] != "development"
        or invocation["runner"] != str(Path(protocol_test["path"]).with_name(
            "duel_evaluation_runner"
        ))
        or invocation["protocol_test"] != protocol_test["path"]
        or invocation["output"] != str(output)
        or invocation["evaluation_workers"] != EVALUATION_WORKERS
        or manifest.get("runtime") != runtime
        or not isinstance(build_evidence, dict)
        or set(build_evidence) != expected_build_fields
        or _stable_build_identity(build_evidence) != _stable_build_identity(build)
        or build_evidence.get("command") != build.get("command")
        or isinstance(build_elapsed, bool)
        or not isinstance(build_elapsed, (int, float))
        or not math.isfinite(build_elapsed)
        or build_elapsed < 0.0
        or not _lower_sha256(build_evidence.get("stdout_sha256"))
        or not _lower_sha256(build_evidence.get("stderr_sha256"))
        or manifest.get("runner")
        != {
            "sha256": runner_sha256,
            "protocol": descriptions["protocol"],
            "root_domain_probe": root_domain_probe,
            "protocol_test": protocol_test,
        }
        or manifest.get("policy_inventory") != inventory
        or manifest.get("runner_descriptions") != descriptions
        or manifest.get("root_domains")
        != {
            DEVELOPMENT_EVALUATION_SET: [
                DEVELOPMENT_ROOT_START,
                DEVELOPMENT_ROOT_START + DEVELOPMENT_ROOT_COUNT,
            ],
            CONFIRMATION_EVALUATION_SET: [
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_START + CONFIRMATION_ROOT_COUNT,
            ],
        }
        or manifest.get("orchestration")
        != {
            "evaluation_workers": EVALUATION_WORKERS,
            "root_batch_size": ROOT_BATCH_SIZE,
            "seat_control": "same-root-double-seat",
            "common_random_numbers_across_modes": True,
            "tasks": [
                task.manifest(stage="development") for task in development_tasks()
            ],
        }
        or manifest.get("resource_gates")
        != {
            "decision_p95_ns_at_most": 500_000_000,
            "decision_max_ns_strictly_less_than": 5_000_000_000,
            "peak_rss_kb_strictly_less_than": 4 * 1024 * 1024,
        }
        or manifest.get("isolation")
        != {
            "training_performed": False,
            "self_play_generated": False,
            "demonstration_payloads_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
            "network_used": False,
        }
    ):
        raise PopulationCrossplayError("run manifest contract differs")
    identity = {
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    }
    if manifest.get("manifest_sha256") != semantic_sha256(identity):
        raise PopulationCrossplayError("run manifest SHA256 differs")


def _runtime_probe() -> dict[str, object]:
    try:
        import torch
    except ImportError as error:
        raise PopulationCrossplayError(
            "pinned DGX PyTorch runtime is unavailable"
        ) from error
    completed = subprocess.run(
        ["clang++-17", "--version"],
        capture_output=True,
        text=True,
    )
    clang_version = completed.stdout.splitlines()[0] if completed.stdout else ""
    interfaces = sorted(name for _, name in socket.if_nameindex())
    if (
        platform.machine() != EXPECTED_MACHINE
        or platform.python_version() != EXPECTED_PYTHON
        or torch.__version__ != EXPECTED_TORCH
        or os.environ.get(IMAGE_ID_ENV) != PINNED_IMAGE_ID
        or not Path("/.dockerenv").is_file()
        or interfaces != ["lo"]
        or completed.returncode != 0
        or "clang version 17." not in clang_version
    ):
        raise PopulationCrossplayError("pinned DGX runtime contract differs")
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError as error:
        raise PopulationCrossplayError(
            "pinned DGX Torch thread contract could not be applied"
        ) from error
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise PopulationCrossplayError("pinned DGX Torch thread contract differs")
    return {
        "image": PINNED_IMAGE,
        "image_id": PINNED_IMAGE_ID,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "clang": clang_version,
        "container_attestation": {
            "dockerenv": True,
            "declared_image_id_environment": IMAGE_ID_ENV,
            "network_interfaces": interfaces,
        },
        "torch_intra_op_threads": 1,
        "torch_inter_op_threads": 1,
        "process_umask": "0077",
        "network_required": False,
    }


def _probe_runner_root_domains(runner: Path) -> dict[str, object]:
    domains = (
        (
            DEVELOPMENT_EVALUATION_SET,
            DEVELOPMENT_ROOT_START,
            DEVELOPMENT_ROOT_COUNT,
        ),
        (
            CONFIRMATION_EVALUATION_SET,
            CONFIRMATION_ROOT_START,
            CONFIRMATION_ROOT_COUNT,
        ),
    )
    evidence = {}
    for evaluation_set, root_start, root_count in domains:
        expected = f"runner accepts {evaluation_set} roots only"
        probes = {
            "zero_count": (root_start, 0),
            "lower_boundary": (root_start - 1, 1),
            "upper_boundary": (root_start + root_count - 1, 2),
        }
        evidence[evaluation_set] = {}
        for name, (probe_start, probe_count) in probes.items():
            completed = subprocess.run(
                [
                    str(runner),
                    "--evaluation-set",
                    evaluation_set,
                    "--root-start",
                    str(probe_start),
                    "--root-count",
                    str(probe_count),
                ],
                capture_output=True,
                text=True,
            )
            if (
                completed.returncode == 0
                or completed.stdout.strip()
                or completed.stderr.strip() != expected
            ):
                raise PopulationCrossplayError(
                    f"runner root-domain probe differs for {evaluation_set}/{name}"
                )
            evidence[evaluation_set][name] = {
                "root_start": probe_start,
                "root_count": probe_count,
                "rejected_without_reading_roots": True,
            }
    result = {"domains": evidence, "fresh_roots_read": False}
    result["probe_sha256"] = semantic_sha256(result)
    return result


def _run_protocol_test(path: Path) -> dict[str, object]:
    path = Path(path).resolve()
    if not path.is_file() or path.is_symlink():
        raise PopulationCrossplayError(
            "evaluation protocol test is missing or symlinked"
        )
    completed = subprocess.run([str(path)], capture_output=True, text=True)
    if (
        completed.returncode != 0
        or completed.stdout.strip()
        or completed.stderr.strip()
    ):
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise PopulationCrossplayError(
            f"evaluation protocol test failed or emitted output: {detail}"
        )
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "passed": True,
    }


def _read_sealed(path: Path, field: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise PopulationCrossplayError(f"sealed input is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PopulationCrossplayError(f"sealed input is invalid: {path}") from error
    if not isinstance(value, dict):
        raise PopulationCrossplayError(f"sealed input is not an object: {path}")
    identity = {key: item for key, item in value.items() if key != field}
    if value.get(field) != semantic_sha256(identity):
        raise PopulationCrossplayError(f"sealed input {field} differs: {path}")
    return value


def _cell_path(output: Path, stage: str, task: ComparisonTask) -> Path:
    return output / stage / task.mode / task.slug / "report.json"


def _ensure_private_directory(output: Path, directory: Path) -> None:
    try:
        relative = directory.relative_to(output)
    except ValueError as error:
        raise PopulationCrossplayError(
            "population cross-play output escaped its root"
        ) from error
    current = output
    for part in relative.parts:
        current /= part
        current.mkdir(mode=0o700, exist_ok=True)
        if current.is_symlink() or not current.is_dir():
            raise PopulationCrossplayError(
                "population cross-play output directory is unsafe"
            )
        current.chmod(0o700)


def _write_private_json(output: Path, path: Path, value: object) -> None:
    _ensure_private_directory(output, path.parent)
    write_json_once(path, value)
    path.chmod(0o600)


def _remove_completed_scratch(output: Path, directory: Path) -> None:
    try:
        directory.relative_to(output)
    except ValueError as error:
        raise PopulationCrossplayError(
            "population cross-play scratch escaped its output root"
        ) from error
    if directory.is_symlink() or not directory.is_dir():
        raise PopulationCrossplayError("population cross-play scratch is unsafe")
    shutil.rmtree(directory)
    current = directory.parent
    while current != output:
        if current.is_symlink() or not current.is_dir():
            raise PopulationCrossplayError("population scratch parent is unsafe")
        if any(current.iterdir()):
            break
        current.rmdir()
        current = current.parent


def _evaluate_task(
    *,
    runner: Path,
    output: Path,
    task: ComparisonTask,
    stage: str,
    runner_sha256: str,
    expected_protocol: dict[str, object],
) -> PairObservation:
    evaluation_set, root_start, root_count = (
        (
            DEVELOPMENT_EVALUATION_SET,
            DEVELOPMENT_ROOT_START,
            DEVELOPMENT_ROOT_COUNT,
        )
        if stage == "development"
        else (
            CONFIRMATION_EVALUATION_SET,
            CONFIRMATION_ROOT_START,
            CONFIRMATION_ROOT_COUNT,
        )
    )
    candidate, candidate_id = task_endpoint(task.candidate, task.mode)
    opponent, opponent_id = task_endpoint(task.opponent, task.mode)
    scratch = output / ".failures" / stage / task.mode / task.slug
    if scratch.exists() or scratch.is_symlink():
        raise PopulationCrossplayError(
            f"cross-play failure scratch already exists: {scratch}"
        )
    _ensure_private_directory(output, scratch)
    last_progress = 0

    def progress(completed: int, total: int, elapsed: float) -> None:
        nonlocal last_progress
        now = time.monotonic_ns()
        if completed == total or now - last_progress >= 30_000_000_000:
            print(
                f"{stage}/{task.mode}/{task.slug} roots={completed}/{total} "
                f"elapsed={elapsed:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            last_progress = now

    started = time.monotonic()
    try:
        payload = run_validation(
            runner,
            candidate,
            candidate_id,
            opponent,
            opponent_id,
            evaluation_set=evaluation_set,
            root_start=root_start,
            root_count=root_count,
            root_batch_size=ROOT_BATCH_SIZE,
            workers=EVALUATION_WORKERS,
            progress=progress,
            scratch_dir=scratch,
            candidate_logits=task.mode == "raw",
            opponent_logits=task.mode == "raw" and task.opponent not in ANCHORS,
        )
    except EvaluationError as error:
        raise PopulationCrossplayError(
            f"evaluation failed for {stage}/{task.mode}/{task.slug}: {error}"
        ) from error
    report = seal_evaluation_report(payload)
    observation = validate_cell_report(
        report,
        task,
        stage=stage,
        expected_runner_sha256=runner_sha256,
        expected_protocol=expected_protocol,
    )
    path = _cell_path(output, stage, task)
    if path.exists():
        raise PopulationCrossplayError(
            f"cross-play cell output already exists: {path}"
        )
    _write_private_json(output, path, report)
    _remove_completed_scratch(output, scratch)
    print(
        f"completed {stage}/{task.mode}/{task.slug} "
        f"score={observation.paired_mean:.6f} "
        f"elapsed={time.monotonic() - started:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    return observation


def _task_evidence(
    task: ComparisonTask, observation: PairObservation, *, stage: str
) -> dict[str, object]:
    return {
        **task.manifest(stage=stage),
        **observation_evidence(observation),
    }


def _revalidate_development(
    *,
    output: Path,
    run_manifest: dict[str, object],
    development: dict[str, object],
    plan: dict[str, object],
    runner_sha256: str,
    expected_protocol: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    expected_fields = {
        "contract_id",
        "schema_version",
        "verdict",
        "source_commit",
        "started_at",
        "finished_at",
        "elapsed_seconds",
        "run_manifest_sha256",
        "runtime",
        "runner",
        "identity_checks",
        "policy_identity",
        "evaluation",
        "matrices",
        "recommended_training_parent",
        "interpretation_limits",
        "isolation",
        "report_sha256",
    }
    if set(development) != expected_fields:
        raise PopulationCrossplayError("sealed Development report fields differ")
    try:
        started = datetime.fromisoformat(development["started_at"])
        finished = datetime.fromisoformat(development["finished_at"])
    except (TypeError, ValueError) as error:
        raise PopulationCrossplayError(
            "sealed Development timestamps are invalid"
        ) from error
    elapsed = development["elapsed_seconds"]
    if (
        started.tzinfo is None
        or finished.tzinfo is None
        or finished < started
        or isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(elapsed)
        or elapsed < 0.0
        or abs((finished - started).total_seconds() - elapsed) > 1e-6
    ):
        raise PopulationCrossplayError("sealed Development timing differs")
    expected_identity_checks = {
        "pre_inventory_sha256": run_manifest["policy_inventory"][
            "inventory_sha256"
        ],
        "post_inventory_sha256": run_manifest["policy_inventory"][
            "inventory_sha256"
        ],
        "pre_description_sha256": run_manifest["runner_descriptions"][
            "description_sha256"
        ],
        "post_description_sha256": run_manifest["runner_descriptions"][
            "description_sha256"
        ],
        "unchanged": True,
    }
    if (
        development.get("contract_id") != DEVELOPMENT_REPORT_CONTRACT_ID
        or development.get("schema_version") != 1
        or development.get("verdict") != "VALID"
        or development.get("source_commit") != run_manifest.get("source_commit")
        or development.get("run_manifest_sha256")
        != run_manifest.get("manifest_sha256")
        or development.get("runtime") != run_manifest.get("runtime")
        or development.get("runner")
        != {"sha256": runner_sha256, "protocol": expected_protocol}
        or development.get("identity_checks") != expected_identity_checks
        or development.get("policy_identity")
        != {
            "inventory": run_manifest["policy_inventory"],
            "runner_descriptions": run_manifest["runner_descriptions"],
        }
        or development.get("interpretation_limits")
        != {
            "complete_game_nash": False,
            "complete_game_exploitability": False,
            "nashconv": False,
            "selection_or_release_evidence": False,
            "restricted_population_only": True,
        }
        or development.get("isolation") != run_manifest.get("isolation")
    ):
        raise PopulationCrossplayError("sealed Development identity differs")

    observations = []
    cell_evidence = []
    tasks = development_tasks()
    for task in tasks:
        report = _read_sealed(
            _cell_path(output, "development", task), "report_sha256"
        )
        observation = validate_cell_report(
            report,
            task,
            stage="development",
            expected_runner_sha256=runner_sha256,
            expected_protocol=expected_protocol,
        )
        observations.append(observation)
        cell_evidence.append(
            _task_evidence(task, observation, stage="development")
        )
    expected_evaluation = {
        "evaluation_set": DEVELOPMENT_EVALUATION_SET,
        "root_start": DEVELOPMENT_ROOT_START,
        "root_count": DEVELOPMENT_ROOT_COUNT,
        "games_per_comparison": DEVELOPMENT_ROOT_COUNT * 2,
        "comparison_count": len(tasks),
        "game_count": len(tasks) * DEVELOPMENT_ROOT_COUNT * 2,
        "missing_comparisons": 0,
        "invalid_comparisons": 0,
        "cells": cell_evidence,
        "cell_evidence_sha256": semantic_sha256(cell_evidence),
    }
    raw_analysis = analyze_mode("raw", observations)
    bundle_analysis = analyze_mode("bundle", observations)
    recommendation = recommended_training_parent(raw_analysis)
    if (
        development.get("evaluation") != expected_evaluation
        or development.get("matrices")
        != {"raw": raw_analysis, "bundle": bundle_analysis}
        or development.get("recommended_training_parent") != recommendation
    ):
        raise PopulationCrossplayError("sealed Development analysis differs")
    expected_plan = build_confirmation_plan(
        development_report_sha256=development["report_sha256"],
        raw_analysis=raw_analysis,
        bundle_analysis=bundle_analysis,
    )
    if plan != expected_plan:
        raise PopulationCrossplayError("sealed confirmation plan was not reproduced")
    return raw_analysis, bundle_analysis


def _create_output_root(output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise PopulationCrossplayError(
            "formal population cross-play output root exists"
        )
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)


def _development_files() -> set[Path]:
    return {
        Path("run-manifest.json"),
        Path("development/report.json"),
        Path("confirmation/plan.json"),
        *(
            Path(task.manifest(stage="development")["output"])
            for task in development_tasks()
        ),
    }


def _validate_private_output_tree(
    output: Path, expected_files: set[Path], *, label: str
) -> None:
    expected_directories = set()
    for path in expected_files:
        parent = path.parent
        while parent != Path("."):
            expected_directories.add(parent)
            parent = parent.parent
    if (
        output.is_symlink()
        or not output.is_dir()
        or stat.S_IMODE(output.stat().st_mode) != 0o700
    ):
        raise PopulationCrossplayError("formal output root permissions differ")
    observed_files = set()
    observed_directories = set()
    for path in output.rglob("*"):
        relative = path.relative_to(output)
        if path.is_symlink():
            raise PopulationCrossplayError("formal output tree contains a symlink")
        mode = stat.S_IMODE(path.stat().st_mode)
        if path.is_file():
            observed_files.add(relative)
            if relative not in expected_files or mode != 0o600:
                raise PopulationCrossplayError(
                    "formal output file inventory or permissions differ"
                )
        elif path.is_dir():
            observed_directories.add(relative)
            if relative not in expected_directories or mode != 0o700:
                raise PopulationCrossplayError(
                    "formal output directory inventory or permissions differ"
                )
        else:
            raise PopulationCrossplayError("formal output tree contains a special file")
    if observed_files != expected_files or observed_directories != expected_directories:
        raise PopulationCrossplayError(f"formal {label} output tree is incomplete")


def _validate_development_tree(output: Path) -> None:
    _validate_private_output_tree(
        output, _development_files(), label="Development"
    )


def _validate_confirmation_tree(
    output: Path, tasks: tuple[ComparisonTask, ...]
) -> None:
    expected_files = {
        *_development_files(),
        Path("confirmation/report.json"),
        *(
            Path(task.manifest(stage="confirmation")["output"])
            for task in tasks
        ),
    }
    _validate_private_output_tree(
        output, expected_files, label="Confirmation"
    )


def _development(arguments: argparse.Namespace) -> dict[str, object]:
    started = datetime.now(timezone.utc)
    source_commit = _require_clean_source()
    if arguments.evaluation_workers != EVALUATION_WORKERS:
        raise PopulationCrossplayError(
            "formal population cross-play requires exactly 3 evaluation workers"
        )
    output = _resolve_formal_output(arguments.output)
    runner = Path(arguments.runner).resolve()
    protocol_path = Path(arguments.protocol_test).resolve()
    runtime = _runtime_probe()
    build = _rebuild_evaluation_tools(arguments.runner, arguments.protocol_test)
    runner_sha256 = file_sha256(runner)
    protocol_test = _run_protocol_test(protocol_path)
    if (
        build["runner_sha256"] != runner_sha256
        or build["protocol_test_sha256"] != protocol_test["sha256"]
    ):
        raise PopulationCrossplayError("rebuilt evaluation tool identity differs")
    inventory_pre = validate_inventory()
    descriptions_pre = describe_inventory(runner)
    root_domain_probe = _probe_runner_root_domains(runner)
    if descriptions_pre["runner_sha256"] != runner_sha256:
        raise PopulationCrossplayError("runner identity changed during preflight")
    _create_output_root(output)
    tasks = development_tasks()
    run_manifest: dict[str, object] = {
        "contract_id": RUN_CONTRACT_ID,
        "schema_version": 1,
        "source_commit": source_commit,
        "clean_worktree": True,
        "started_at": started.isoformat(),
        "invocation": {
            "argv": list(sys.argv),
            "cwd": str(ROOT),
            "stage": "development",
            "runner": str(runner),
            "protocol_test": str(protocol_path),
            "output": str(output),
            "evaluation_workers": EVALUATION_WORKERS,
        },
        "runtime": runtime,
        "build": build,
        "runner": {
            "sha256": runner_sha256,
            "protocol": descriptions_pre["protocol"],
            "root_domain_probe": root_domain_probe,
            "protocol_test": protocol_test,
        },
        "policy_inventory": inventory_pre,
        "runner_descriptions": descriptions_pre,
        "root_domains": {
            DEVELOPMENT_EVALUATION_SET: [
                DEVELOPMENT_ROOT_START,
                DEVELOPMENT_ROOT_START + DEVELOPMENT_ROOT_COUNT,
            ],
            CONFIRMATION_EVALUATION_SET: [
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_START + CONFIRMATION_ROOT_COUNT,
            ],
        },
        "orchestration": {
            "evaluation_workers": EVALUATION_WORKERS,
            "root_batch_size": ROOT_BATCH_SIZE,
            "seat_control": "same-root-double-seat",
            "common_random_numbers_across_modes": True,
            "tasks": [task.manifest(stage="development") for task in tasks],
        },
        "resource_gates": {
            "decision_p95_ns_at_most": 500_000_000,
            "decision_max_ns_strictly_less_than": 5_000_000_000,
            "peak_rss_kb_strictly_less_than": 4 * 1024 * 1024,
        },
        "isolation": {
            "training_performed": False,
            "self_play_generated": False,
            "demonstration_payloads_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
            "network_used": False,
        },
    }
    run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
    _validate_run_manifest_contract(
        run_manifest,
        source_commit=source_commit,
        runtime=runtime,
        build=build,
        runner_sha256=runner_sha256,
        protocol_test=protocol_test,
        inventory=inventory_pre,
        descriptions=descriptions_pre,
        root_domain_probe=root_domain_probe,
        output=output,
    )
    _write_private_json(output, output / "run-manifest.json", run_manifest)

    observations = []
    cell_evidence = []
    for task in tasks:
        observation = _evaluate_task(
            runner=runner,
            output=output,
            task=task,
            stage="development",
            runner_sha256=runner_sha256,
            expected_protocol=descriptions_pre["protocol"],
        )
        observations.append(observation)
        cell_evidence.append(
            _task_evidence(task, observation, stage="development")
        )

    inventory_post = validate_inventory()
    descriptions_post = describe_inventory(runner)
    if (
        inventory_post != inventory_pre
        or descriptions_post != descriptions_pre
        or file_sha256(runner) != runner_sha256
        or file_sha256(protocol_path) != protocol_test["sha256"]
        or _stable_build_identity(_rebuild_evaluation_tools(runner, protocol_path))
        != _stable_build_identity(build)
        or _git("rev-parse", "HEAD") != source_commit
        or _git("status", "--porcelain")
    ):
        raise PopulationCrossplayError(
            "source, runner, or policy identity changed during development"
        )
    raw_analysis = analyze_mode("raw", observations)
    bundle_analysis = analyze_mode("bundle", observations)
    recommendation = recommended_training_parent(raw_analysis)
    finished = datetime.now(timezone.utc)
    report: dict[str, object] = {
        "contract_id": DEVELOPMENT_REPORT_CONTRACT_ID,
        "schema_version": 1,
        "verdict": "VALID",
        "source_commit": source_commit,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "run_manifest_sha256": run_manifest["manifest_sha256"],
        "runtime": runtime,
        "runner": {
            "sha256": runner_sha256,
            "protocol": descriptions_pre["protocol"],
        },
        "identity_checks": {
            "pre_inventory_sha256": inventory_pre["inventory_sha256"],
            "post_inventory_sha256": inventory_post["inventory_sha256"],
            "pre_description_sha256": descriptions_pre["description_sha256"],
            "post_description_sha256": descriptions_post["description_sha256"],
            "unchanged": True,
        },
        "policy_identity": {
            "inventory": inventory_pre,
            "runner_descriptions": descriptions_pre,
        },
        "evaluation": {
            "evaluation_set": DEVELOPMENT_EVALUATION_SET,
            "root_start": DEVELOPMENT_ROOT_START,
            "root_count": DEVELOPMENT_ROOT_COUNT,
            "games_per_comparison": DEVELOPMENT_ROOT_COUNT * 2,
            "comparison_count": len(tasks),
            "game_count": len(tasks) * DEVELOPMENT_ROOT_COUNT * 2,
            "missing_comparisons": 0,
            "invalid_comparisons": 0,
            "cells": cell_evidence,
            "cell_evidence_sha256": semantic_sha256(cell_evidence),
        },
        "matrices": {
            "raw": raw_analysis,
            "bundle": bundle_analysis,
        },
        "recommended_training_parent": recommendation,
        "interpretation_limits": {
            "complete_game_nash": False,
            "complete_game_exploitability": False,
            "nashconv": False,
            "selection_or_release_evidence": False,
            "restricted_population_only": True,
        },
        "isolation": run_manifest["isolation"],
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_private_json(output, output / "development/report.json", report)
    plan = build_confirmation_plan(
        development_report_sha256=report["report_sha256"],
        raw_analysis=raw_analysis,
        bundle_analysis=bundle_analysis,
    )
    _write_private_json(output, output / "confirmation/plan.json", plan)
    _validate_development_tree(output)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(
        json.dumps(
            {
                "confirmation_plan_sha256": plan["plan_sha256"],
                "confirmation_task_count": len(plan["tasks"]),
                "confirmation_roots_read": False,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return report


def _confirmation(arguments: argparse.Namespace) -> dict[str, object]:
    started = datetime.now(timezone.utc)
    source_commit = _require_clean_source()
    if arguments.evaluation_workers != EVALUATION_WORKERS:
        raise PopulationCrossplayError(
            "formal population cross-play requires exactly 3 evaluation workers"
        )
    output = _resolve_formal_output(arguments.output)
    runner = Path(arguments.runner).resolve()
    protocol_path = Path(arguments.protocol_test).resolve()
    runtime = _runtime_probe()
    build = _rebuild_evaluation_tools(arguments.runner, arguments.protocol_test)
    runner_sha256 = file_sha256(runner)
    protocol_test = _run_protocol_test(protocol_path)
    if (
        build["runner_sha256"] != runner_sha256
        or build["protocol_test_sha256"] != protocol_test["sha256"]
    ):
        raise PopulationCrossplayError("rebuilt evaluation tool identity differs")
    if not output.is_dir() or output.is_symlink():
        raise PopulationCrossplayError(
            "development output root is missing or symlinked"
        )
    _validate_development_tree(output)
    run_manifest = _read_sealed(output / "run-manifest.json", "manifest_sha256")
    development = _read_sealed(
        output / "development/report.json", "report_sha256"
    )
    plan = _read_sealed(output / "confirmation/plan.json", "plan_sha256")
    if (
        run_manifest.get("contract_id") != RUN_CONTRACT_ID
        or development.get("contract_id") != DEVELOPMENT_REPORT_CONTRACT_ID
        or plan.get("contract_id") != CONFIRMATION_PLAN_CONTRACT_ID
        or run_manifest.get("source_commit") != source_commit
        or development.get("source_commit") != source_commit
        or development.get("run_manifest_sha256")
        != run_manifest.get("manifest_sha256")
        or plan.get("development_report_sha256")
        != development.get("report_sha256")
        or run_manifest.get("runner", {}).get("sha256") != runner_sha256
        or run_manifest.get("runner", {}).get("protocol_test") != protocol_test
        or run_manifest.get("runtime") != runtime
        or _stable_build_identity(run_manifest.get("build"))
        != _stable_build_identity(build)
    ):
        raise PopulationCrossplayError("sealed development identity differs")
    inventory_pre = validate_inventory()
    descriptions_pre = describe_inventory(runner)
    root_domain_probe = _probe_runner_root_domains(runner)
    if (
        inventory_pre != run_manifest.get("policy_inventory")
        or descriptions_pre != run_manifest.get("runner_descriptions")
        or root_domain_probe
        != run_manifest.get("runner", {}).get("root_domain_probe")
    ):
        raise PopulationCrossplayError(
            "confirmation policy or runner identity differs from development"
        )
    _validate_run_manifest_contract(
        run_manifest,
        source_commit=source_commit,
        runtime=runtime,
        build=build,
        runner_sha256=runner_sha256,
        protocol_test=protocol_test,
        inventory=inventory_pre,
        descriptions=descriptions_pre,
        root_domain_probe=root_domain_probe,
        output=output,
    )
    _revalidate_development(
        output=output,
        run_manifest=run_manifest,
        development=development,
        plan=plan,
        runner_sha256=runner_sha256,
        expected_protocol=descriptions_pre["protocol"],
    )
    tasks = confirmation_tasks(plan)
    if not tasks:
        result = {
            "status": "NOT_READ",
            "reason": plan.get("empty_reason"),
            "confirmation_plan_sha256": plan["plan_sha256"],
            "confirmation_roots_read": False,
        }
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return result
    report_path = output / "confirmation/report.json"
    if report_path.exists() or any(
        _cell_path(output, "confirmation", task).exists() for task in tasks
    ):
        raise PopulationCrossplayError("confirmation output already exists")
    observations = []
    cell_evidence = []
    for task in tasks:
        observation = _evaluate_task(
            runner=runner,
            output=output,
            task=task,
            stage="confirmation",
            runner_sha256=runner_sha256,
            expected_protocol=descriptions_pre["protocol"],
        )
        observations.append(observation)
        cell_evidence.append(
            _task_evidence(task, observation, stage="confirmation")
        )
    inventory_post = validate_inventory()
    descriptions_post = describe_inventory(runner)
    if (
        inventory_post != inventory_pre
        or descriptions_post != descriptions_pre
        or file_sha256(runner) != runner_sha256
        or file_sha256(protocol_path) != protocol_test["sha256"]
        or _stable_build_identity(_rebuild_evaluation_tools(runner, protocol_path))
        != _stable_build_identity(build)
        or _git("rev-parse", "HEAD") != source_commit
        or _git("status", "--porcelain")
    ):
        raise PopulationCrossplayError(
            "source, runner, or policy identity changed during confirmation"
        )
    analysis = analyze_confirmation(plan, observations)
    finished = datetime.now(timezone.utc)
    report: dict[str, object] = {
        "contract_id": CONFIRMATION_REPORT_CONTRACT_ID,
        "schema_version": 1,
        "verdict": "VALID",
        "source_commit": source_commit,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "run_manifest_sha256": run_manifest["manifest_sha256"],
        "development_report_sha256": development["report_sha256"],
        "confirmation_plan_sha256": plan["plan_sha256"],
        "runtime": runtime,
        "build": build,
        "runner_sha256": runner_sha256,
        "evaluation": {
            "evaluation_set": CONFIRMATION_EVALUATION_SET,
            "root_start": CONFIRMATION_ROOT_START,
            "root_count": CONFIRMATION_ROOT_COUNT,
            "comparison_count": len(tasks),
            "game_count": len(tasks) * CONFIRMATION_ROOT_COUNT * 2,
            "missing_comparisons": 0,
            "invalid_comparisons": 0,
            "cells": cell_evidence,
            "cell_evidence_sha256": semantic_sha256(cell_evidence),
        },
        "analysis": analysis,
        "identity_checks": {
            "pre_inventory_sha256": inventory_pre["inventory_sha256"],
            "post_inventory_sha256": inventory_post["inventory_sha256"],
            "pre_description_sha256": descriptions_pre["description_sha256"],
            "post_description_sha256": descriptions_post["description_sha256"],
            "unchanged": True,
        },
        "isolation": {
            **run_manifest["isolation"],
            "confirmation_read": True,
        },
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_private_json(output, report_path, report)
    _validate_confirmation_tree(output, tasks)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


def main() -> int:
    os.umask(0o077)
    arguments = parser().parse_args()
    try:
        if arguments.stage == "development":
            _development(arguments)
        else:
            _confirmation(arguments)
        return 0
    except (
        OSError,
        subprocess.CalledProcessError,
        PopulationCrossplayError,
    ) as error:
        print(f"population cross-play failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

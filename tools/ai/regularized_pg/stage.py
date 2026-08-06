from __future__ import annotations

import gc
import hashlib
import json
import os
import resource
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .artifacts import (
    RegularizedArtifactError,
    canonical_sha256,
    file_sha256,
    prepare_empty_preflight_root,
    seal_payload,
    validate_sealed_payload,
    write_private_bytes_once,
    write_private_json_once,
)
from .contract import frozen_contract
from .experiment import compare_parent_runtime, load_parent
from .preflight import (
    _trajectory_semantic_sha256,
    run_deterministic_resume_probe,
    validate_value_probe,
    write_value_probe,
)
from .rollout import collect_regularized_rollouts
from .runtime import collect_runtime_attestation


HOST_ATTESTATION_ENV = "SEVEN_WONDERS_DUEL_HOST_ATTESTATION"


class RegularizedStageError(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(repository_root, *arguments):
    return subprocess.run(
        ["git", *arguments],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _require_clean_source(repository_root) -> str:
    status = _git(
        repository_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    if status:
        raise RegularizedStageError(
            "formal regularized PG stage requires a clean source commit"
        )
    return _git(repository_root, "rev-parse", "HEAD")


def _host_attestation() -> dict[str, object]:
    try:
        value = json.loads(os.environ[HOST_ATTESTATION_ENV])
        captured = datetime.fromisoformat(value["captured_at"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RegularizedStageError(
            "formal stage requires a valid host isolation attestation"
        ) from error
    expected_fields = {
        "schema_version",
        "captured_at",
        "comfyui_active",
        "comfyui_enabled",
        "comfyui_processes",
        "other_training_processes",
    }
    if (
        not isinstance(value, dict)
        or set(value) != expected_fields
        or value["schema_version"] != 1
        or captured.tzinfo is None
        or value["comfyui_active"] != "inactive"
        or value["comfyui_enabled"] != "disabled"
        or value["comfyui_processes"] != []
        or value["other_training_processes"] != []
    ):
        raise RegularizedStageError("host isolation attestation differs")
    return {**value, "attestation_sha256": canonical_sha256(value)}


def _rebuild_tools(repository_root, build_root):
    command = [
        "cmake",
        "--build",
        str(build_root),
        "--target",
        "duel_evaluation_runner",
        "duel_evaluation_protocol_test",
        "--parallel",
        "2",
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=repository_root,
        capture_output=True,
    )
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout)[-4000:].decode(errors="replace")
        raise RegularizedStageError(f"evaluation tool rebuild failed: {detail}")
    return {
        "command": command,
        "elapsed_seconds": elapsed,
        "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(),
        "stderr_sha256": hashlib.sha256(completed.stderr).hexdigest(),
    }


def _file_inventory(root: Path, relative: Path):
    directory = root / relative
    files = []
    directories = []
    for path in sorted(directory.rglob("*")):
        item = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise RegularizedStageError("formal output inventory contains a symlink")
        if path.is_dir():
            directories.append({"path": item, "mode": path.stat().st_mode & 0o777})
        elif path.is_file():
            files.append(
                {
                    "path": item,
                    "mode": path.stat().st_mode & 0o777,
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
            )
        else:
            raise RegularizedStageError("formal output contains a special file")
    return {"directories": directories, "files": files}


def _write_failure(output: Path, work: Path | None, error: Exception) -> None:
    failures = output / ".failures"
    failures.mkdir(mode=0o700, exist_ok=True)
    failures.chmod(0o700)
    label = datetime.now(timezone.utc).strftime("preflight-%Y%m%dT%H%M%S%fZ")
    target = failures / label
    if work is not None and work.exists():
        os.replace(work, target)
    else:
        target.mkdir(mode=0o700)
    write_private_json_once(
        output,
        target / "error.json",
        seal_payload(
            {
                "contract_id": "regularized-pg-failure-v1",
                "stage": "preflight",
                "error_type": type(error).__name__,
                "error": str(error),
                "recorded_at": _utc_now(),
            }
        ),
    )


def validate_preflight_tree(output_root):
    output = Path(output_root).resolve()
    if {path.name for path in output.iterdir()} != {"run-manifest.json", "runtime"}:
        raise RegularizedStageError("preflight top-level inventory differs")
    for path in output.rglob("*"):
        if path.is_symlink():
            raise RegularizedStageError("preflight tree contains a symlink")
        mode = path.stat().st_mode & 0o777
        if path.is_dir() and mode != 0o700:
            raise RegularizedStageError("preflight directory mode differs")
        if path.is_file() and mode != 0o600:
            raise RegularizedStageError("preflight file mode differs")
    try:
        run_manifest = validate_sealed_payload(
            json.loads((output / "run-manifest.json").read_text())
        )
        preflight = validate_sealed_payload(
            json.loads((output / "runtime/preflight.json").read_text())
        )
    except (OSError, json.JSONDecodeError, RegularizedArtifactError) as error:
        raise RegularizedStageError("preflight sealed report is unreadable") from error
    if (
        run_manifest.get("contract_id") != "regularized-pg-run-v1"
        or run_manifest.get("stage") != "preflight"
        or preflight.get("contract_id") != "regularized-pg-preflight-v1"
        or preflight.get("status") != "VALID"
        or run_manifest.get("preflight_report_sha256") != preflight["report_sha256"]
        or run_manifest.get("runtime_inventory")
        != _file_inventory(output, Path("runtime"))
    ):
        raise RegularizedStageError("preflight report linkage differs")
    validate_value_probe(output)
    inventory = (output / "runtime/package-inventory.txt").read_bytes()
    if (
        hashlib.sha256(inventory).hexdigest()
        != preflight["runtime"]["packages"]["inventory_sha256"]
    ):
        raise RegularizedStageError("preflight package inventory differs")
    return preflight


def _run_preflight(repository_root, build_root):
    repository_root = Path(repository_root).resolve()
    build_root = Path(build_root).resolve()
    output = prepare_empty_preflight_root(repository_root)
    source_commit = _require_clean_source(repository_root)
    host_attestation = _host_attestation()
    work = Path(tempfile.mkdtemp(prefix=".preflight-work-", dir=output))
    work.chmod(0o700)
    started = time.monotonic()
    try:
        build = _rebuild_tools(repository_root, build_root)
        runtime = collect_runtime_attestation(repository_root, build_root)
        if runtime.report["source"]["dirty_entries"]:
            raise RegularizedStageError("runtime observed a dirty source tree")
        parent = load_parent(repository_root)
        contract = frozen_contract()
        diagnostic = contract["diagnostic"]
        rollout_arguments = {
            "policy_path": parent.policy_path,
            "update": 0,
            "policy_id": contract["parent"]["raw_policy_id"],
            "master_seed": diagnostic["master_seed"],
            "game_count": diagnostic["worker_identity_games"],
        }
        one_worker = collect_regularized_rollouts(**rollout_arguments, workers=1)
        eight_workers = collect_regularized_rollouts(
            **rollout_arguments, workers=diagnostic["actor_workers"]
        )
        one_hash = _trajectory_semantic_sha256(one_worker.trajectories)
        eight_hash = _trajectory_semantic_sha256(eight_workers.trajectories)
        if one_hash != eight_hash or one_worker.games != eight_workers.games:
            raise RegularizedStageError("worker-count rollout identity differs")
        games_per_second = (
            diagnostic["worker_identity_games"] / eight_workers.elapsed_seconds
        )
        worker_rss_bytes = eight_workers.peak_worker_rss_kb * 1024
        if (
            games_per_second < diagnostic["minimum_games_per_second"]
            or worker_rss_bytes > diagnostic["maximum_worker_rss_bytes"]
        ):
            raise RegularizedStageError("rollout throughput or RSS gate failed")
        worker_identity = {
            "contract_id": "regularized-pg-worker-identity-v1",
            "task_count": diagnostic["worker_identity_games"],
            "trajectory_sha256": one_hash,
            "workers_1": {
                "elapsed_seconds": one_worker.elapsed_seconds,
                "peak_worker_rss_kb": one_worker.peak_worker_rss_kb,
                "serialized_bytes": one_worker.serialized_bytes,
                "uncompressed_state_bytes": one_worker.uncompressed_state_bytes,
            },
            "workers_8": {
                "elapsed_seconds": eight_workers.elapsed_seconds,
                "games_per_second": games_per_second,
                "peak_worker_rss_kb": eight_workers.peak_worker_rss_kb,
                "serialized_bytes": eight_workers.serialized_bytes,
                "uncompressed_state_bytes": eight_workers.uncompressed_state_bytes,
            },
        }
        del one_worker, eight_workers
        gc.collect()
        value_batch = collect_regularized_rollouts(
            policy_path=parent.policy_path,
            update=0,
            policy_id=contract["parent"]["raw_policy_id"],
            master_seed=diagnostic["master_seed"],
            game_count=diagnostic["value_probe_games"],
            workers=diagnostic["actor_workers"],
        )
        value_manifest = write_value_probe(work, value_batch.trajectories)
        cases = tuple(
            (decision.information_state, decision.legal_actions)
            for trajectory in value_batch.trajectories
            for decision in trajectory.decisions
        )
        parity = compare_parent_runtime(parent, cases, cuda_device="cuda:0")
        del cases, value_batch
        gc.collect()
        with tempfile.TemporaryDirectory(
            prefix=".resume-probe-", dir=work
        ) as resume_directory:
            resume = run_deterministic_resume_probe(
                parent,
                runtime.report,
                Path(resume_directory),
                device="cuda:0",
            )
        maximum_cuda = max(
            parity["peak_cuda_allocation_bytes"],
            resume["peak_cuda_allocation_bytes"],
        )
        if maximum_cuda >= diagnostic["maximum_cuda_allocation_bytes"]:
            raise RegularizedStageError("CUDA allocation gate failed")
        write_private_bytes_once(
            work,
            Path("runtime/package-inventory.txt"),
            runtime.package_inventory,
        )
        report = seal_payload(
            {
                "contract_id": "regularized-pg-preflight-v1",
                "schema_version": 1,
                "status": "VALID",
                "stage": "preflight",
                "source_commit": source_commit,
                "contract": contract,
                "contract_sha256": canonical_sha256(contract),
                "host_attestation": host_attestation,
                "build": build,
                "runtime": runtime.report,
                "parent": {
                    **contract["parent"],
                    "bundle_policy_id": parent.manifest["policy_id"],
                },
                "worker_identity": worker_identity,
                "value_probe": value_manifest,
                "parent_runtime_parity": parity,
                "deterministic_resume": resume,
                "resource_gates": {
                    "minimum_games_per_second": diagnostic["minimum_games_per_second"],
                    "observed_games_per_second": games_per_second,
                    "maximum_worker_rss_bytes": diagnostic["maximum_worker_rss_bytes"],
                    "observed_worker_rss_bytes": worker_rss_bytes,
                    "maximum_cuda_allocation_bytes": diagnostic[
                        "maximum_cuda_allocation_bytes"
                    ],
                    "observed_cuda_allocation_bytes": maximum_cuda,
                },
                "isolation": {
                    "network": "none",
                    "history_pool": {"policies": []},
                    "evaluation_roots_read": [],
                    "selection_validation_test_read": False,
                    "rng_namespace": "training-diagnostic-v1",
                },
                "elapsed_seconds": time.monotonic() - started,
                "peak_main_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "next_stage": "calibration-review-required",
            }
        )
        write_private_json_once(work, Path("runtime/preflight.json"), report)
        runtime_inventory = _file_inventory(work, Path("runtime"))
        run_manifest = seal_payload(
            {
                "contract_id": "regularized-pg-run-v1",
                "schema_version": 1,
                "stage": "preflight",
                "started_at": _utc_now(),
                "source_commit": source_commit,
                "output": str(output),
                "build_root": str(build_root),
                "preflight_report_sha256": report["report_sha256"],
                "runtime_inventory": runtime_inventory,
                "forbidden_evaluation_sets": [
                    "selection",
                    "neural-validation",
                    "test-v1",
                ],
            }
        )
        write_private_json_once(work, Path("run-manifest.json"), run_manifest)
        validate_preflight_tree(work)
        os.replace(work / "runtime", output / "runtime")
        os.replace(work / "run-manifest.json", output / "run-manifest.json")
        work.rmdir()
        return validate_preflight_tree(output)
    except Exception as error:
        _write_failure(output, work, error)
        if isinstance(error, RegularizedStageError):
            raise
        raise RegularizedStageError(f"preflight failed: {error}") from error


def run_stage(stage, repository_root, build_root):
    if stage == "preflight":
        return _run_preflight(repository_root, build_root)
    raise RegularizedStageError(
        f"{stage} is unavailable until the preceding sealed review checkpoint"
    )

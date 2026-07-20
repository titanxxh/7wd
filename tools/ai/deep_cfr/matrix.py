from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from tools.ai.deep_cfr.cell import (
    CellError,
    STAGE3_REFERENCES,
    load_duel_cell,
    run_duel_cell,
    runtime_fingerprint,
)
from tools.ai.deep_cfr.solver import (
    STREAM_TAGS,
    DeepCfrConfig,
    SOLVER_SEEDS,
)


MATRIX_VERSION = 1
MATRIX_FIXTURES = tuple(STAGE3_REFERENCES)
REQUIRED_AFFINITY = tuple(range(24))
RSS_LIMIT_KB = 40 * 1024 * 1024


class MatrixError(RuntimeError):
    pass


def _canonical_hash(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as temporary:
        json.dump(
            value,
            temporary,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def matrix_cell_path(root, fixture, seed):
    if fixture not in MATRIX_FIXTURES or seed not in SOLVER_SEEDS:
        raise MatrixError("matrix cell is outside the fixed schedule")
    return Path(root) / "cells" / fixture / f"seed-{seed}"


def _config_payload(config):
    return json.loads(json.dumps(asdict(config), allow_nan=False))


def _schedule():
    return [
        {
            "index": index,
            "fixture": fixture,
            "seed": seed,
            "relative_path": f"cells/{fixture}/seed-{seed}",
        }
        for index, (fixture, seed) in enumerate(
            (fixture, seed)
            for fixture in MATRIX_FIXTURES
            for seed in SOLVER_SEEDS
        )
    ]


def _plan(config, runtime):
    config_payload = _config_payload(config)
    plan = {
        "matrix_version": MATRIX_VERSION,
        "algorithm_id": "deep_cfr",
        "config": config_payload,
        "config_sha256": _canonical_hash(config_payload),
        "random_streams": {
            "version": 1,
            "derivation": "splitmix64_v1",
            "tags": STREAM_TAGS,
        },
        "runtime": runtime_fingerprint(runtime),
        "schedule": _schedule(),
        "resources": {
            "cpu_affinity": list(REQUIRED_AFFINITY),
            "torch_threads_max": 24,
            "rss_limit_kb": RSS_LIMIT_KB,
            "execution": "single_process_sequential",
        },
    }
    plan["plan_id"] = _canonical_hash(plan)
    return plan


def _load_json(path, name):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise MatrixError(f"cannot read matrix {name}: {error}") from error


def _load_or_create_plan(root, config, runtime):
    planned = _plan(config, runtime)
    path = root / "plan.json"
    if path.exists():
        if _load_json(path, "plan") != planned:
            raise MatrixError("matrix plan does not match the existing run")
    else:
        _write_json_atomic(planned, path)
    return planned


def _empty_progress(plan):
    return {
        "matrix_version": MATRIX_VERSION,
        "plan_id": plan["plan_id"],
        "status": "running",
        "cells": {},
        "summary": {},
    }


def _load_progress(root, plan):
    path = root / "progress.json"
    if not path.exists():
        return _empty_progress(plan)
    progress = _load_json(path, "progress")
    if (
        progress.get("matrix_version") != MATRIX_VERSION
        or progress.get("plan_id") != plan["plan_id"]
        or not isinstance(progress.get("cells"), dict)
    ):
        raise MatrixError("matrix progress does not match the plan")
    return progress


def _validate_resources(config):
    affinity = tuple(sorted(os.sched_getaffinity(0)))
    if affinity != REQUIRED_AFFINITY:
        raise MatrixError(
            f"matrix requires CPU affinity 0-23, got {affinity}"
        )
    if config.torch_threads > 24:
        raise MatrixError("matrix Torch thread limit exceeds 24")


def _validated_execution(manifest, config):
    execution = manifest.get("execution")
    if not isinstance(execution, dict):
        raise MatrixError("cell execution metrics are missing")
    floating = (
        "elapsed_wall_seconds",
        "paused_wall_seconds",
        "active_wall_seconds",
        "completed_traversals_per_second",
        "visited_nodes_per_second",
    )
    counts = ("completed_traversals", "visited_nodes", "peak_rss_kb")
    if any(
        isinstance(execution.get(name), bool)
        or not isinstance(execution.get(name), (int, float))
        or not math.isfinite(execution[name])
        or execution[name] < 0
        for name in floating
    ) or any(
        isinstance(execution.get(name), bool)
        or not isinstance(execution.get(name), int)
        or execution[name] < 0
        for name in counts
    ):
        raise MatrixError("cell execution metrics are invalid")
    if (
        abs(
            execution["active_wall_seconds"]
            - (
                execution["elapsed_wall_seconds"]
                - execution["paused_wall_seconds"]
            )
        )
        > 1e-6
        or execution.get("cpu_affinity") != list(REQUIRED_AFFINITY)
        or execution.get("torch_threads") != config.torch_threads
        or execution["peak_rss_kb"] > RSS_LIMIT_KB
    ):
        raise MatrixError("cell execution violates the resource contract")
    active = execution["active_wall_seconds"]
    if active <= 0 and (
        execution["completed_traversals"] > 0
        or execution["visited_nodes"] > 0
    ):
        raise MatrixError("cell active wall time is invalid")
    if active > 0 and (
        abs(
            execution["completed_traversals_per_second"]
            - execution["completed_traversals"] / active
        )
        > 1e-9
        or abs(
            execution["visited_nodes_per_second"]
            - execution["visited_nodes"] / active
        )
        > 1e-9
    ):
        raise MatrixError("cell throughput does not match its counters")
    return execution


def _summary(cells):
    executions = [cell["execution"] for cell in cells.values()]
    elapsed = sum(item["elapsed_wall_seconds"] for item in executions)
    paused = sum(item["paused_wall_seconds"] for item in executions)
    active = sum(item["active_wall_seconds"] for item in executions)
    traversals = sum(item["completed_traversals"] for item in executions)
    nodes = sum(item["visited_nodes"] for item in executions)
    return {
        "completed_cells": len(executions),
        "elapsed_wall_seconds": elapsed,
        "paused_wall_seconds": paused,
        "active_wall_seconds": active,
        "completed_traversals": traversals,
        "visited_nodes": nodes,
        "completed_traversals_per_second": (
            traversals / active if active > 0 else 0.0
        ),
        "visited_nodes_per_second": nodes / active if active > 0 else 0.0,
        "peak_rss_kb": max(
            (item["peak_rss_kb"] for item in executions), default=0
        ),
    }


def _quarantine(path):
    index = 1
    while True:
        target = path.with_name(f"{path.name}.invalid-{index}")
        if not target.exists():
            os.replace(path, target)
            return target
        index += 1


def _run_matrix(
    root,
    config,
    runtime,
    *,
    cell_runner=None,
    cell_loader=None,
    control=None,
):
    if not isinstance(config, DeepCfrConfig):
        raise MatrixError("matrix requires a DeepCfrConfig")
    _validate_resources(config)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = _load_or_create_plan(root, config, runtime)
    progress = _load_progress(root, plan)
    progress["status"] = "running"
    progress.pop("failed_cell", None)
    _write_json_atomic(progress, root / "progress.json")
    runner = cell_runner or run_duel_cell
    loader = cell_loader or load_duel_cell
    if control is not None:
        control.start(plan["plan_id"])
    try:
        return _execute_cells(
            root,
            config,
            runtime,
            plan,
            progress,
            runner,
            loader,
            control,
        )
    finally:
        if control is not None:
            control.finish()


def _execute_cells(
    root,
    config,
    runtime,
    plan,
    progress,
    runner,
    loader,
    control,
):
    for cell in plan["schedule"]:
        fixture = cell["fixture"]
        seed = cell["seed"]
        path = root / cell["relative_path"]
        if control is not None:
            control.set_active_cell(cell["relative_path"])
        artifact = None
        recovered = False
        if path.exists():
            try:
                artifact = loader(path, runtime)
                recovered = True
            except CellError:
                _quarantine(path)
        try:
            if artifact is None:
                if control is None:
                    artifact = runner(
                        fixture, seed, config, path, runtime
                    )
                else:
                    artifact = runner(
                        fixture,
                        seed,
                        config,
                        path,
                        runtime,
                        pause_reader=control.paused_seconds,
                    )
            execution = _validated_execution(artifact.manifest, config)
            cell_id = artifact.manifest.get("cell_id")
            policy_hash = artifact.manifest.get("policy_sha256")
            algorithm_hash = artifact.manifest.get(
                "algorithm_metrics_sha256"
            )
            if any(
                not isinstance(value, str)
                or len(value) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in value
                )
                for value in (cell_id, policy_hash, algorithm_hash)
            ):
                raise MatrixError("cell hashes are invalid")
        except Exception:
            progress["status"] = "failed"
            progress["failed_cell"] = {
                "index": cell["index"],
                "fixture": fixture,
                "seed": seed,
            }
            progress["summary"] = _summary(progress["cells"])
            _write_json_atomic(progress, root / "progress.json")
            raise
        key = f"{fixture}/seed-{seed}"
        progress["cells"][key] = {
            "index": cell["index"],
            "fixture": fixture,
            "seed": seed,
            "relative_path": cell["relative_path"],
            "cell_id": cell_id,
            "policy_sha256": policy_hash,
            "algorithm_metrics_sha256": algorithm_hash,
            "recovered": recovered,
            "execution": execution,
        }
        progress["summary"] = _summary(progress["cells"])
        _write_json_atomic(progress, root / "progress.json")
        if (
            control is not None
            and control.stop_after_cell_requested()
        ):
            progress["status"] = "stopped_after_cell"
            _write_json_atomic(progress, root / "progress.json")
            return progress
    if len(progress["cells"]) != len(plan["schedule"]):
        raise MatrixError("matrix did not complete the fixed schedule")
    progress["status"] = "complete"
    progress["summary"] = _summary(progress["cells"])
    _write_json_atomic(progress, root / "progress.json")
    return progress


def run_matrix(
    root,
    config,
    runtime,
    *,
    cell_runner=None,
    cell_loader=None,
    control=None,
):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise MatrixError(
                f"matrix is already running: {root}"
            ) from error
        try:
            return _run_matrix(
                root,
                config,
                runtime,
                cell_runner=cell_runner,
                cell_loader=cell_loader,
                control=control,
            )
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)

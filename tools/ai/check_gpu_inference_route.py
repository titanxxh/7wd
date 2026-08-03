#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.check_frozen_policy_bundle import ContractModel, create_bundle  # noqa: E402
from tools.ai.neural_search import bundle  # noqa: E402
from tools.ai.neural_search.gpu_owner import GpuInferenceOwner  # noqa: E402
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402


GUIDE_FLOAT_ABSOLUTE_TOLERANCE = 1.0e-4
GUIDE_FLOAT_FIELDS = frozenset({"prior", "search_prior", "value_mean"})


class GuideParityError(RuntimeError):
    pass


def _trace_path(path: tuple[object, ...]) -> str:
    result = "trace"
    for component in path:
        if isinstance(component, int):
            result += f"[{component}]"
        else:
            result += f".{component}"
    return result


def _compare_search_trace_value(
    expected: object,
    actual: object,
    path: tuple[object, ...],
    *,
    model_float: bool = False,
) -> float:
    location = _trace_path(path)
    if model_float:
        if (
            isinstance(expected, bool)
            or isinstance(actual, bool)
            or not isinstance(expected, (int, float))
            or not isinstance(actual, (int, float))
        ):
            raise GuideParityError(f"{location} is not a numeric model output")
        expected_float = float(expected)
        actual_float = float(actual)
        if not math.isfinite(expected_float) or not math.isfinite(actual_float):
            raise GuideParityError(f"{location} is not finite")
        difference = abs(expected_float - actual_float)
        if difference > GUIDE_FLOAT_ABSOLUTE_TOLERANCE:
            raise GuideParityError(
                f"{location} differs by {difference}, above "
                f"{GUIDE_FLOAT_ABSOLUTE_TOLERANCE}"
            )
        return difference
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise GuideParityError(f"{location} object fields differ")
        maximum = 0.0
        for key, value in expected.items():
            maximum = max(
                maximum,
                _compare_search_trace_value(
                    value,
                    actual[key],
                    (*path, key),
                    model_float=key in GUIDE_FLOAT_FIELDS,
                ),
            )
        return maximum
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise GuideParityError(f"{location} list shape differs")
        maximum = 0.0
        for index, value in enumerate(expected):
            maximum = max(
                maximum,
                _compare_search_trace_value(value, actual[index], (*path, index)),
            )
        return maximum
    if type(expected) is not type(actual) or expected != actual:
        raise GuideParityError(f"{location} differs: {expected!r} != {actual!r}")
    return 0.0


def compare_search_traces(
    expected: dict[str, object], actual: dict[str, object]
) -> float:
    return _compare_search_trace_value(expected, actual, ())


def validate_search_parity(
    cpu: dict[str, object],
    reports: list[dict[str, object]],
    *,
    simulations: int,
) -> dict[str, float]:
    root_actions = len(cpu["trace"]["root_actions"])
    if len(reports) != 2 or any(
        not report.get("ok")
        or report.get("decisions") != 1
        or report.get("root_actions") != root_actions
        or report.get("visits") != simulations
        or report.get("action") != cpu.get("action")
        for report in reports
    ):
        raise GuideParityError(
            f"GPU guide client contract differs: cpu={cpu!r} gpu={reports!r}"
        )
    cpu_gpu = [
        compare_search_traces(cpu["trace"], report["trace"])
        for report in reports
    ]
    gpu_client = compare_search_traces(reports[0]["trace"], reports[1]["trace"])
    return {
        "maximum_cpu_gpu": max(cpu_gpu),
        "maximum_gpu_client": gpu_client,
    }


class OwnerThread:
    def __init__(self, owner: GpuInferenceOwner) -> None:
        self.owner = owner
        self.result = None
        self.error = None
        self.thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        try:
            self.result = self.owner.serve()
        except BaseException as error:
            self.error = error

    def start(self) -> None:
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.owner.socket_path.exists():
            if not self.thread.is_alive():
                raise RuntimeError(f"GPU owner stopped before ready: {self.error}")
            if time.monotonic() >= deadline:
                raise RuntimeError("GPU owner did not create its socket")
            time.sleep(0.01)

    def join(self) -> dict[str, object]:
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise RuntimeError("GPU owner did not stop after its clients")
        if self.error is not None:
            raise RuntimeError(f"GPU owner failed: {self.error}")
        return self.result

    def stop(self) -> None:
        self.owner.stop()


def run_cpu(runner: str, bundle_path: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            runner,
            "--mode",
            "bundle-search-contract",
            "--policy-bundle",
            str(bundle_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return json.loads(result.stdout)


def gpu_command(runner: str, bundle_path: Path, socket_path: Path) -> list[str]:
    return [
        runner,
        "--mode",
        "bundle-gpu-guide",
        "--policy-bundle",
        str(bundle_path),
        "--inference-socket",
        str(socket_path),
    ]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("runner", type=Path)
    result.add_argument("--bundle", type=Path)
    result.add_argument("--output", type=Path)
    return result


def write_report_once(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(report, indent=2, sort_keys=True))
        target.write("\n")


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    runner = str(arguments.runner.resolve())
    with tempfile.TemporaryDirectory(prefix="duel-gpu-route-") as temporary:
        root = Path(temporary)
        if arguments.bundle is None:
            bundle_path = root / "bundle"
            create_bundle(bundle_path, ContractModel())
        else:
            bundle_path = arguments.bundle.resolve()
        bundle_manifest = bundle.load_bundle(bundle_path)
        cpu = run_cpu(runner, bundle_path)
        socket_path = root / "owner.sock"
        owner = GpuInferenceOwner(
            socket_path=socket_path,
            model_path=bundle_path / bundle.MODEL_FILE,
            expected_clients=2,
            maximum_batch_size=2,
            batch_delay_ms=10,
        )
        owner_thread = OwnerThread(owner)
        owner_thread.start()
        processes = [
            subprocess.Popen(
                gpu_command(runner, bundle_path, socket_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(2)
        ]
        reports = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=120)
            if process.returncode:
                raise RuntimeError(
                    f"GPU guide runner failed: stdout={stdout!r} stderr={stderr!r}"
                )
            reports.append(json.loads(stdout))
        stats = owner_thread.join()
        try:
            trace_differences = validate_search_parity(
                cpu,
                reports,
                simulations=bundle.SEARCH_CONTRACT["simulations"],
            )
        except GuideParityError as error:
            raise RuntimeError(
                f"CPU/GPU search parity differs: {error}; "
                f"cpu={cpu!r} gpu={reports!r}"
            ) from error
        if stats["maximum_batch_size"] != 2 or stats["requests"] < 2:
            raise RuntimeError(f"GPU owner did not batch across actors: {stats!r}")
        missing_socket = root / "missing-client.sock"
        missing_owner = GpuInferenceOwner(
            socket_path=missing_socket,
            model_path=bundle_path / bundle.MODEL_FILE,
            expected_clients=2,
            maximum_batch_size=2,
        )
        missing_thread = OwnerThread(missing_owner)
        missing_thread.start()
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.connect(str(missing_socket))
        connection.close()
        stop_started = time.monotonic()
        missing_thread.stop()
        missing_stats = missing_thread.join()
        stop_seconds = time.monotonic() - stop_started
        if (
            not missing_stats["stopped"]
            or missing_stats["accepted_clients"] >= 2
            or stop_seconds > 2
        ):
            raise RuntimeError(
                f"GPU owner did not stop after a missing client: {missing_stats!r}"
            )
        report = {
            "contract_id": "neural-search-cpu-gpu-guide-parity-v2",
            "schema_version": 1,
            "run_seed": RUN_SEED,
            "diagnostic_only": True,
            "bundle_sha256": bundle_manifest["bundle_sha256"],
            "ok": True,
            "clients": 2,
            "requests": stats["requests"],
            "batches": stats["batches"],
            "maximum_batch_size": stats["maximum_batch_size"],
            "action": cpu["action"],
            "gpu_client_traces_within_tolerance": True,
            "trace_discrete_equal": True,
            "trace_within_tolerance": True,
            "trace_float_fields": sorted(GUIDE_FLOAT_FIELDS),
            "trace_float_absolute_tolerance": GUIDE_FLOAT_ABSOLUTE_TOLERANCE,
            "maximum_cpu_gpu_float_absolute_difference": trace_differences[
                "maximum_cpu_gpu"
            ],
            "maximum_gpu_client_float_absolute_difference": trace_differences[
                "maximum_gpu_client"
            ],
            "missing_client_stop_seconds": stop_seconds,
        }
        report["report_sha256"] = semantic_sha256(report)
        if arguments.output is not None:
            write_report_once(arguments.output, report)
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

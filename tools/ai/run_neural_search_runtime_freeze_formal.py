#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.anchored_strength import (  # noqa: E402
    validate_offline_evidence,
)
from tools.ai.neural_search.bundle import load_bundle  # noqa: E402
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.frozen_export import (  # noqa: E402
    BENCHMARK_SAMPLES,
    BENCHMARK_WARMUP,
    MAXIMUM_PEAK_RSS_KB,
    benchmark_passes,
    latency_metrics,
    resource_passes,
)
from tools.ai.neural_search.frozen_strength import (  # noqa: E402
    validate_export_evidence,
)
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    MappedPreferenceCorpus,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.runtime_freeze import (  # noqa: E402
    LOCK_CONTRACT_ID,
    MAXIMUM_SECONDS,
    REPORT_CONTRACT_ID,
    RUN_CONTRACT_ID,
    STRENGTH_ROOT_DOMAINS,
    RuntimeFreezeError,
    validate_runtime_contracts,
    validate_v19_screen_boundary,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.probe_anchored_structured_policy import PARENT_BUNDLE  # noqa: E402
from tools.ai.probe_structured_action_policy import (  # noqa: E402
    BGA_SPLIT_PATH,
    CORPUS_ROOT,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_PREFERENCE_SHA256,
    PREFERENCE_ROOT,
    _control_batches,
    _sealed_json,
    _source_identity,
    _write_json_once,
)
from tools.ai.run_neural_search_anchored_formal import (  # noqa: E402
    AUDIT_PREFERENCE_ROOT,
    EXPECTED_AUDIT_PREFERENCE_SHA256,
    _audit_batches,
    _file_sha256,
    _runner_check,
)
from tools.ai.run_neural_search_frozen_export import _parity  # noqa: E402
from tools.ai.run_neural_search_seat_router import _sealed  # noqa: E402


V7_ROOT = ROOT / "artifacts/ai-training/rapid-v18-formal/seed-20260805-v7"
V19_EXPORT_ROOT = (
    ROOT / "artifacts/ai-training/rapid-v19-frozen-export/seed-20260805-v1"
)
V19_SCREEN_ROOT = (
    ROOT / "artifacts/ai-training/rapid-v19-strength/seed-20260805-v1/screen"
)
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v20-runtime-freeze/seed-20260805-v1"
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--v7-root", type=Path, default=V7_ROOT)
    result.add_argument("--v19-export-root", type=Path, default=V19_EXPORT_ROOT)
    result.add_argument("--v19-screen-root", type=Path, default=V19_SCREEN_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return result


def _deadline(started: float) -> None:
    if time.monotonic() - started > MAXIMUM_SECONDS:
        raise RuntimeFreezeError("Rapid v20 formal exceeded 120 seconds")


def _benchmark(
    original: torch.jit.ScriptModule,
    runtime: torch.jit.ScriptModule,
    batch: dict[str, torch.Tensor],
) -> dict[str, object]:
    if batch["information"].shape[0] != BENCHMARK_SAMPLES:
        raise RuntimeFreezeError("Rapid v20 benchmark batch differs")
    samples = {"raw": [], "runtime_frozen": []}
    with torch.inference_mode():
        for module in (original, runtime):
            for index in range(BENCHMARK_WARMUP):
                module(
                    batch["information"][index : index + 1],
                    batch["legal"][index : index + 1],
                )
        for index in range(BENCHMARK_SAMPLES):
            information = batch["information"][index : index + 1]
            legal = batch["legal"][index : index + 1]
            for name, module in (("raw", original), ("runtime_frozen", runtime)):
                measured = time.perf_counter_ns()
                module(information, legal)
                samples[name].append(time.perf_counter_ns() - measured)
    raw_metrics = latency_metrics(samples["raw"])
    runtime_metrics = latency_metrics(samples["runtime_frozen"])
    gate_input: dict[str, object] = {
        "original": raw_metrics,
        "frozen": runtime_metrics,
        "p95_speedup": (
            float(raw_metrics["p95_ns"]) / float(runtime_metrics["p95_ns"])
        ),
    }
    report: dict[str, object] = {
        "contract_id": "rapid-v20-runtime-freeze-forward-benchmark-v1",
        "schema_version": 1,
        "device": "cpu",
        "torch_threads": 1,
        "warmup": BENCHMARK_WARMUP,
        "sample_stream": "structured-action-prototype-v2:bga-control:first-256",
        "raw": raw_metrics,
        "runtime_frozen": runtime_metrics,
        "p95_speedup": gate_input["p95_speedup"],
        "samples_ns": samples,
        "passed": benchmark_passes(gate_input),
    }
    report["report_sha256"] = semantic_sha256(report)
    if report["passed"] is not True:
        raise RuntimeFreezeError("Rapid v20 runtime benchmark gate failed")
    return report


def _runtime_contract(runner: Path, bundle: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            str(runner),
            "--mode",
            "bundle-runtime-contract",
            "--policy-bundle",
            str(bundle),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise RuntimeFreezeError("Rapid v20 runtime contract is invalid")
    return value


def _runner_root_domains(
    runner: Path, candidate: Path, parent: Path
) -> dict[str, object]:
    domains = {}
    for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS:
        result = subprocess.run(
            [
                str(runner),
                "--candidate-bundle",
                str(candidate),
                "--opponent-bundle",
                str(parent),
                "--evaluation-set",
                evaluation_set,
                "--root-start",
                str(root_start),
                "--root-count",
                "0",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        expected = f"runner accepts {evaluation_set} roots only"
        if result.returncode == 0 or result.stderr.strip() != expected:
            raise RuntimeFreezeError(
                f"Rapid v20 runner {evaluation_set} root domain differs"
            )
        domains[evaluation_set] = {
            "root_start": root_start,
            "root_count": root_count,
            "zero_count_rejected": True,
        }
    return {"ok": True, "domains": domains}


def _terminal(
    *,
    source: dict[str, object],
    started: float,
    inputs: dict[str, object],
    runtime_lock: dict[str, object] | None,
    parity: dict[str, object] | None,
    benchmark: dict[str, object] | None,
    runner: dict[str, object] | None,
    verdict: str,
    reason: str,
) -> dict[str, object]:
    elapsed_seconds = time.monotonic() - started
    snapshot = runtime_snapshot()
    report: dict[str, object] = {
        "contract_id": REPORT_CONTRACT_ID,
        "run_contract_id": RUN_CONTRACT_ID,
        "schema_version": 1,
        **source,
        "inputs": inputs,
        "runtime_lock": runtime_lock,
        "parity": parity,
        "benchmark": benchmark,
        "runner": runner,
        "isolation": {
            "replay_refetched": False,
            "new_logical_games_generated": False,
            "training_run": False,
            "new_policy_saved": False,
            "v18_game_payload_read": False,
            "v19_game_payload_read": False,
            "strength_roots_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
        },
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "maximum_seconds": MAXIMUM_SECONDS,
            "deadline_passed": elapsed_seconds <= MAXIMUM_SECONDS,
            "maximum_peak_rss_kb": MAXIMUM_PEAK_RSS_KB,
            "peak_rss_passed": resource_passes(snapshot),
            "snapshot": snapshot,
        },
        "verdict": verdict,
        "reason": reason,
    }
    report["report_sha256"] = semantic_sha256(report)
    return report


def _run(arguments: argparse.Namespace) -> int:
    output = arguments.output.resolve()
    started = time.monotonic()
    source = _source_identity()
    if output.exists():
        raise RuntimeFreezeError("Rapid v20 formal output exists")
    output.mkdir(parents=True, mode=0o700)
    inputs: dict[str, object] = {}
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        runner_path = arguments.runner.resolve()
        if not runner_path.is_file() or runner_path.is_symlink():
            raise RuntimeFreezeError("Rapid v20 runner is not a regular file")
        parent_path = PARENT_BUNDLE.resolve()
        v7_root = arguments.v7_root.resolve()
        candidate_path = v7_root / "bundle"
        parent_bundle = load_bundle(parent_path)
        candidate_bundle = load_bundle(candidate_path)
        v7_report = _sealed(v7_root / "report.json", "report_sha256")
        candidate_lock = _sealed(
            v7_root / "candidate-lock.json", "lock_sha256"
        )
        audit_report = _sealed(
            v7_root / "audit-report.json", "report_sha256"
        )
        checkpoint = _sealed(
            v7_root / "logical-checkpoint.json", "checkpoint_sha256"
        )
        offline = validate_offline_evidence(
            report=v7_report,
            candidate_lock=candidate_lock,
            audit_report=audit_report,
            checkpoint=checkpoint,
            parent_bundle=parent_bundle,
            candidate_bundle=candidate_bundle,
        )
        v19_root = arguments.v19_export_root.resolve()
        v19_bundle = load_bundle(v19_root / "bundle")
        v19 = validate_export_evidence(
            report=_sealed(v19_root / "report.json", "report_sha256"),
            export_lock=_sealed(v19_root / "export-lock.json", "lock_sha256"),
            parity=_sealed(v19_root / "parity-report.json", "report_sha256"),
            benchmark=_sealed(
                v19_root / "benchmark-report.json", "report_sha256"
            ),
            runner_report=_sealed(
                v19_root / "runner-report.json", "report_sha256"
            ),
            parent_bundle=parent_bundle,
            candidate_bundle=v19_bundle,
        )
        v19_screen_sha256 = validate_v19_screen_boundary(
            _sealed(
                arguments.v19_screen_root.resolve()
                / "rapid-v19-screen-report.json",
                "report_sha256",
            )
        )
        inputs = {
            **offline,
            "v19_export_report_sha256": v19["export_report_sha256"],
            "v19_export_lock_sha256": v19["export_lock_sha256"],
            "v19_screen_report_sha256": v19_screen_sha256,
            "runner_sha256": _file_sha256(runner_path),
        }
        split = _sealed_json(BGA_SPLIT_PATH, EXPECTED_BGA_SPLIT_SHA256)
        _sealed_json(CORPUS_ROOT / "manifest.json", EXPECTED_CORPUS_SHA256)
        _sealed_json(PREFERENCE_ROOT / "manifest.json", EXPECTED_PREFERENCE_SHA256)
        _sealed_json(
            AUDIT_PREFERENCE_ROOT / "manifest.json",
            EXPECTED_AUDIT_PREFERENCE_SHA256,
        )
        corpus = MappedDemonstrationCorpus(CORPUS_ROOT)
        controls = _control_batches(
            corpus=corpus,
            bga_split=split,
            preferences=MappedPreferenceCorpus(PREFERENCE_ROOT),
            device=torch.device("cpu"),
        )
        audits = _audit_batches(
            corpus=corpus,
            bga_split=split,
            preferences=MappedPreferenceCorpus(AUDIT_PREFERENCE_ROOT),
            device=torch.device("cpu"),
        )
        original = torch.jit.load(
            str(candidate_path / "policy.ts"), map_location="cpu"
        ).eval()
        runtime_frozen = torch.jit.freeze(
            torch.jit.load(
                str(candidate_path / "policy.ts"), map_location="cpu"
            ).eval()
        )
        parity = _parity(original, runtime_frozen, (controls, audits))
        parity["runtime_model_transform"] = "torch-jit-freeze-v1"
        parity["report_sha256"] = semantic_sha256(parity)
        _write_json_once(output / "parity-report.json", parity)
        _deadline(started)
        benchmark = _benchmark(original, runtime_frozen, controls["bga"][0])
        _write_json_once(output / "benchmark-report.json", benchmark)
        _deadline(started)
        candidate_runtime = _runtime_contract(runner_path, candidate_path)
        parent_runtime = _runtime_contract(runner_path, parent_path)
        validate_runtime_contracts(
            candidate=candidate_runtime,
            parent=parent_runtime,
            candidate_bundle_sha256=str(candidate_bundle["bundle_sha256"]),
            candidate_policy_id=str(candidate_bundle["policy_id"]),
            parent_bundle_sha256=str(parent_bundle["bundle_sha256"]),
            parent_policy_id=str(parent_bundle["policy_id"]),
        )
        runner_evidence = {
            "runner_sha256": inputs["runner_sha256"],
            "runtime_contracts": {
                "candidate": candidate_runtime,
                "parent": parent_runtime,
            },
            "checks": {
                mode: _runner_check(runner_path, mode, candidate_path)
                for mode in (
                    "bundle-contract",
                    "bundle-search-contract",
                    "bundle-route-parity",
                )
            },
            "root_domains": _runner_root_domains(
                runner_path, candidate_path, parent_path
            ),
        }
        runner_evidence["report_sha256"] = semantic_sha256(runner_evidence)
        _write_json_once(output / "runner-report.json", runner_evidence)
        runtime_lock: dict[str, object] = {
            "contract_id": LOCK_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": source["source_commit"],
            "candidate_bundle_sha256": candidate_bundle["bundle_sha256"],
            "candidate_policy_sha256": candidate_bundle["model"]["sha256"],
            "candidate_policy_id": candidate_bundle["policy_id"],
            "parent_bundle_sha256": parent_bundle["bundle_sha256"],
            "runtime_model_transform": "torch-jit-freeze-v1",
            "v19_export_report_sha256": v19["export_report_sha256"],
            "v19_screen_report_sha256": v19_screen_sha256,
            "parity_report_sha256": parity["report_sha256"],
            "benchmark_report_sha256": benchmark["report_sha256"],
            "runner_report_sha256": runner_evidence["report_sha256"],
            "strength_status": "unread",
        }
        runtime_lock["lock_sha256"] = semantic_sha256(runtime_lock)
        _write_json_once(output / "runtime-lock.json", runtime_lock)
        _deadline(started)
        if not resource_passes(runtime_snapshot()):
            raise RuntimeFreezeError("Rapid v20 formal exceeded 8 GiB RSS")
        report = _terminal(
            source=source,
            started=started,
            inputs=inputs,
            runtime_lock=runtime_lock,
            parity=parity,
            benchmark=benchmark,
            runner=runner_evidence,
            verdict="GO",
            reason="identity-preserving runtime freeze passed all formal gates",
        )
        _write_json_once(output / "report.json", report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        if not (output / "report.json").exists():
            report = _terminal(
                source=source,
                started=started,
                inputs=inputs,
                runtime_lock=None,
                parity=None,
                benchmark=None,
                runner=None,
                verdict="INVALID",
                reason=str(error),
            )
            _write_json_once(output / "report.json", report)
            print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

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
    EXPECTED_AUDIT_REPORT_SHA256,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_LOCK_SHA256,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_MODEL_STATE_SHA256,
    EXPECTED_OFFLINE_REPORT_SHA256,
    validate_offline_evidence,
)
from tools.ai.neural_search.bundle import (  # noqa: E402
    ANCHORED_STRUCTURED_MODEL_ARCHITECTURE,
    SEARCH_CONTRACT,
    create_manifest,
    load_bundle,
    write_manifest,
)
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.frozen_export import (  # noqa: E402
    BENCHMARK_SAMPLES,
    BENCHMARK_WARMUP,
    EXPORT_LOCK_CONTRACT_ID,
    MAXIMUM_PEAK_RSS_KB,
    MAXIMUM_SECONDS,
    REPORT_CONTRACT_ID,
    RUN_CONTRACT_ID,
    STRENGTH_ROOT_DOMAINS,
    FrozenExportError,
    benchmark_passes,
    latency_metrics,
    resource_passes,
)
from tools.ai.neural_search.model import MASKED_LOGIT  # noqa: E402
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    MappedPreferenceCorpus,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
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
from tools.ai.run_neural_search_seat_router import _sealed  # noqa: E402


V7_ROOT = ROOT / "artifacts/ai-training/rapid-v18-formal/seed-20260805-v7"
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v19-frozen-export/seed-20260805-v1"
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--v7-root", type=Path, default=V7_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return result


def _deadline(started: float) -> None:
    if time.monotonic() - started > MAXIMUM_SECONDS:
        raise FrozenExportError("Rapid v19 frozen export exceeded 120 seconds")


def _parity(
    original: torch.jit.ScriptModule,
    frozen: torch.jit.ScriptModule,
    groups: tuple[dict[str, tuple[dict[str, torch.Tensor], ...]], ...],
) -> dict[str, object]:
    states = 0
    maximum_absolute_error = 0.0
    with torch.inference_mode():
        for group in groups:
            for partition in ("bga", "preference"):
                for batch in group[partition]:
                    information = batch["information"]
                    legal = batch["legal"]
                    original_logits, original_value = original(information, legal)
                    frozen_logits, frozen_value = frozen(information, legal)
                    if not torch.equal(original_logits, frozen_logits):
                        raise FrozenExportError("frozen export logits are not bit exact")
                    if not torch.equal(original_value, frozen_value):
                        raise FrozenExportError("frozen export value is not bit exact")
                    if not torch.equal(
                        original_logits.argmax(dim=1), frozen_logits.argmax(dim=1)
                    ):
                        raise FrozenExportError("frozen export argmax differs")
                    if not bool(
                        torch.all(frozen_logits[~legal] == MASKED_LOGIT).item()
                    ):
                        raise FrozenExportError("frozen export illegal mask differs")
                    maximum_absolute_error = max(
                        maximum_absolute_error,
                        float((original_logits - frozen_logits).abs().max().item()),
                    )
                    states += int(information.shape[0])
    if states != 8_192:
        raise FrozenExportError("frozen export parity state count differs")
    return {
        "states": states,
        "logits_bit_exact": True,
        "value_bit_exact": True,
        "argmax_exact": True,
        "illegal_mask_exact": True,
        "maximum_absolute_error": maximum_absolute_error,
    }


def _benchmark(
    original: torch.jit.ScriptModule,
    frozen: torch.jit.ScriptModule,
    batch: dict[str, torch.Tensor],
) -> dict[str, object]:
    if batch["information"].shape[0] != BENCHMARK_SAMPLES:
        raise FrozenExportError("frozen export benchmark batch differs")
    samples = {"original": [], "frozen": []}
    with torch.inference_mode():
        for module in (original, frozen):
            for index in range(BENCHMARK_WARMUP):
                module(
                    batch["information"][index : index + 1],
                    batch["legal"][index : index + 1],
                )
        for index in range(BENCHMARK_SAMPLES):
            information = batch["information"][index : index + 1]
            legal = batch["legal"][index : index + 1]
            for name, module in (("original", original), ("frozen", frozen)):
                started = time.perf_counter_ns()
                module(information, legal)
                samples[name].append(time.perf_counter_ns() - started)
    original_metrics = latency_metrics(samples["original"])
    frozen_metrics = latency_metrics(samples["frozen"])
    report: dict[str, object] = {
        "contract_id": "rapid-v19-frozen-forward-benchmark-v1",
        "schema_version": 1,
        "device": "cpu",
        "torch_threads": 1,
        "warmup": BENCHMARK_WARMUP,
        "sample_stream": "structured-action-prototype-v2:bga-control:first-256",
        "original": original_metrics,
        "frozen": frozen_metrics,
        "p95_speedup": (
            float(original_metrics["p95_ns"]) / float(frozen_metrics["p95_ns"])
        ),
        "samples_ns": samples,
    }
    report["passed"] = benchmark_passes(report)
    report["report_sha256"] = semantic_sha256(report)
    if report["passed"] is not True:
        raise FrozenExportError("frozen export benchmark gate failed")
    return report


def _runner_root_domains(
    runner: Path, bundle: Path, parent_bundle: Path
) -> dict[str, object]:
    domains = {}
    for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS:
        result = subprocess.run(
            [
                str(runner),
                "--candidate-bundle",
                str(bundle),
                "--opponent-bundle",
                str(parent_bundle),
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
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        expected = f"runner accepts {evaluation_set} roots only"
        if result.returncode == 0 or result.stderr.strip() != expected:
            raise FrozenExportError(
                f"frozen export runner {evaluation_set} root domain differs"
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
    bundle: dict[str, object] | None,
    export_lock: dict[str, object] | None,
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
        "bundle": bundle,
        "export_lock": export_lock,
        "parity": parity,
        "benchmark": benchmark,
        "runner": runner,
        "isolation": {
            "replay_refetched": False,
            "new_logical_games_generated": False,
            "training_run": False,
            "v18_game_payload_read": False,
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
        raise FrozenExportError("Rapid v19 frozen export output exists")
    output.mkdir(parents=True, mode=0o700)
    inputs: dict[str, object] = {}
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        runner_path = arguments.runner.resolve()
        if not runner_path.is_file() or runner_path.is_symlink():
            raise FrozenExportError("Rapid v19 runner is not a regular file")
        v7_root = arguments.v7_root.resolve()
        parent_path = PARENT_BUNDLE.resolve()
        original_path = v7_root / "bundle"
        original_bundle = load_bundle(original_path)
        parent_bundle = load_bundle(parent_path)
        v7_report = _sealed(v7_root / "report.json", "report_sha256")
        candidate_lock = _sealed(
            v7_root / "candidate-lock.json", "lock_sha256"
        )
        audit_report = _sealed(v7_root / "audit-report.json", "report_sha256")
        checkpoint = _sealed(
            v7_root / "logical-checkpoint.json", "checkpoint_sha256"
        )
        frozen_inputs = validate_offline_evidence(
            report=v7_report,
            candidate_lock=candidate_lock,
            audit_report=audit_report,
            checkpoint=checkpoint,
            parent_bundle=parent_bundle,
            candidate_bundle=original_bundle,
        )
        inputs = {
            **frozen_inputs,
            "original_policy_sha256": original_bundle["model"]["sha256"],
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
            str(original_path / "policy.ts"), map_location="cpu"
        ).eval()
        frozen = torch.jit.freeze(
            torch.jit.load(
                str(original_path / "policy.ts"), map_location="cpu"
            ).eval()
        )
        building = output / f"bundle.building-{os.getpid()}"
        bundle_root = output / "bundle"
        building.mkdir(mode=0o700)
        frozen_policy = building / "policy.ts"
        torch.jit.save(frozen, str(frozen_policy))
        os.chmod(frozen_policy, 0o600)
        training = original_bundle["training"]
        manifest = create_manifest(
            frozen_policy,
            generation=training["generation"],
            run_seed=training["run_seed"],
            checkpoint_sha256=training["checkpoint_sha256"],
            training_mix_sha256=training["training_mix_sha256"],
            search_contract=SEARCH_CONTRACT,
            model_architecture=ANCHORED_STRUCTURED_MODEL_ARCHITECTURE,
        )
        manifest_path = write_manifest(building, manifest)
        os.chmod(manifest_path, 0o600)
        os.rename(building, bundle_root)
        bundle = load_bundle(bundle_root)
        reloaded = torch.jit.load(
            str(bundle_root / "policy.ts"), map_location="cpu"
        ).eval()
        parity = _parity(original, reloaded, (controls, audits))
        parity["report_sha256"] = semantic_sha256(parity)
        _write_json_once(output / "parity-report.json", parity)
        benchmark = _benchmark(original, reloaded, controls["bga"][0])
        _write_json_once(output / "benchmark-report.json", benchmark)
        runner_evidence = {
            "runner_sha256": inputs["runner_sha256"],
            "checks": {
                mode: _runner_check(runner_path, mode, bundle_root)
                for mode in (
                    "bundle-contract",
                    "bundle-search-contract",
                    "bundle-route-parity",
                )
            },
            "root_domains": _runner_root_domains(
                runner_path, bundle_root, parent_path
            ),
        }
        runner_evidence["report_sha256"] = semantic_sha256(runner_evidence)
        _write_json_once(output / "runner-report.json", runner_evidence)
        export_lock: dict[str, object] = {
            "contract_id": EXPORT_LOCK_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": source["source_commit"],
            "offline_report_sha256": EXPECTED_OFFLINE_REPORT_SHA256,
            "candidate_lock_sha256": EXPECTED_CANDIDATE_LOCK_SHA256,
            "audit_report_sha256": EXPECTED_AUDIT_REPORT_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "original_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "original_model_state_sha256": EXPECTED_MODEL_STATE_SHA256,
            "frozen_bundle_sha256": bundle["bundle_sha256"],
            "frozen_policy_sha256": bundle["model"]["sha256"],
            "frozen_policy_id": bundle["policy_id"],
            "parity_report_sha256": parity["report_sha256"],
            "benchmark_report_sha256": benchmark["report_sha256"],
            "runner_report_sha256": runner_evidence["report_sha256"],
            "strength_status": "unread",
        }
        export_lock["lock_sha256"] = semantic_sha256(export_lock)
        _write_json_once(output / "export-lock.json", export_lock)
        _deadline(started)
        if not resource_passes(runtime_snapshot()):
            raise FrozenExportError("Rapid v19 frozen export exceeded 8 GiB RSS")
        report = _terminal(
            source=source,
            started=started,
            inputs=inputs,
            bundle=bundle,
            export_lock=export_lock,
            parity=parity,
            benchmark=benchmark,
            runner=runner_evidence,
            verdict="GO",
            reason="bit-exact frozen export passed parity, latency, and runner gates",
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
                bundle=None,
                export_lock=None,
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

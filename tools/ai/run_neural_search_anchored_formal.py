#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.anchored_strength import STRENGTH_ROOT_DOMAINS
from tools.ai.neural_search.bundle import (
    ANCHORED_STRUCTURED_MODEL_ARCHITECTURE,
    SEARCH_CONTRACT,
    create_manifest,
    load_bundle,
    write_manifest,
)
from tools.ai.neural_search.demonstrations import MappedDemonstrationCorpus
from tools.ai.neural_search.model import export_torchscript
from tools.ai.neural_search.preference_distillation import (
    MappedPreferenceCorpus,
    _load_bundle_model,
)
from tools.ai.neural_search.runtime import configure_fp32_tf32, runtime_snapshot
from tools.ai.neural_search.split import semantic_sha256
from tools.ai.neural_search.warmstart import semantic_state_sha256
from tools.ai.probe_anchored_structured_policy import (
    EXPECTED_BASELINE,
    PARENT_BUNDLE,
    AnchoredStructuredProbeRecipe,
    _evaluate_baseline,
    _evaluate_candidate,
    _reproducible_view,
    _run_once,
)
from tools.ai.probe_structured_action_policy import (
    BGA_SPLIT_PATH,
    CONTROL_CHUNK_SIZE,
    CONTROL_SAMPLES,
    CORPUS_ROOT,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_PREFERENCE_SHA256,
    PREFERENCE_ROOT,
    RUN_SEED,
    StructuredProbeError,
    _control_batches,
    _demonstration_sampler,
    _preference_rows,
    _sealed_json,
    _source_identity,
    _to_device,
    _write_json_once,
)


PROTOTYPE_REPORT = ROOT / (
    "artifacts/ai-training/rapid-v18-expert-weighted-anchored-prototype/"
    "seed-20260805-v1/report.json"
)
AUDIT_PREFERENCE_ROOT = ROOT / (
    "artifacts/ai-training/rapid-v15-one-step-preference/"
    "seed-20260803-v1/teacher/audit-index"
)
EXPECTED_PROTOTYPE_REPORT_SHA256 = (
    "f7c6fc4bf8599338539c056c08a7bd60a13c1ea0f79dcea2bdbae349c2d51e3f"
)
EXPECTED_SELECTED_MODEL_STATE_SHA256 = (
    "2814504b04c029f0ba7eaa3bb1eba37b5e34d40cf95239d6f5a44e0e57d4ce55"
)
EXPECTED_AUDIT_PREFERENCE_SHA256 = (
    "91c6bb5576fd5d41f4ca1a84db23083eceb0d7c8b6193099f43fa3c45ae6dc5c"
)
REPORT_CONTRACT_ID = "rapid-v18-anchored-formal-offline-report-v1"
CANDIDATE_LOCK_CONTRACT_ID = "rapid-v18-anchored-candidate-lock-v1"
CHECKPOINT_CONTRACT_ID = "rapid-v18-anchored-logical-checkpoint-v1"
MAXIMUM_SECONDS = 600
AUDIT_SAMPLES = 2_048
PROTOTYPE_CONTINUOUS_TOLERANCE = 1.0e-5
PROTOTYPE_SCALE_TOLERANCE = 2.0e-5
FORMAL_RECIPE = AnchoredStructuredProbeRecipe(
    contract_id="rapid-v18-expert-weighted-anchored-formal-v1",
    expert_loss_weight=0.625,
    preference_loss_weight=0.375,
    preference_stream="rapid-v18-expert-weighted-anchored:teacher-update",
    verdict_subject="formal expert-weighted anchored structured residual",
    pretrain_pairwise_accuracy_tolerance=1.0 / 2_048,
)


def _sealed_report(path: Path, expected: str) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    claimed = value.get("report_sha256")
    actual = semantic_sha256(
        {key: item for key, item in value.items() if key != "report_sha256"}
    )
    if claimed != expected or actual != expected:
        raise StructuredProbeError(f"formal input report identity differs: {path}")
    return value


def _deadline(started: float) -> None:
    if time.monotonic() - started > MAXIMUM_SECONDS:
        raise StructuredProbeError("formal anchored stage missed 600-second deadline")


def _audit_batches(
    *,
    corpus: MappedDemonstrationCorpus,
    bga_split: Mapping[str, object],
    preferences: MappedPreferenceCorpus,
    device: torch.device,
) -> dict[str, tuple[dict[str, torch.Tensor], ...]]:
    sampler = _demonstration_sampler(
        corpus,
        bga_split,
        "audit",
        stream="rapid-v18-formal:bga-audit",
    )
    references = sampler.sample_batch(0, AUDIT_SAMPLES)
    bga_chunks = []
    for start in range(0, AUDIT_SAMPLES, CONTROL_CHUNK_SIZE):
        batch = corpus.batch(references[start : start + CONTROL_CHUNK_SIZE])
        bga_chunks.append(
            {
                "information": _to_device(batch.information_state, device),
                "legal": _to_device(batch.legal_mask, device),
                "action": _to_device(batch.expert_action, device),
            }
        )
    rows = _preference_rows(
        preferences,
        partition="audit",
        start_counter=0,
        rows_per_generation=AUDIT_SAMPLES // 4,
        stream="rapid-v18-formal:teacher-audit",
    )
    preference_chunks = []
    for start in range(0, len(rows), CONTROL_CHUNK_SIZE):
        batch = preferences.batch(rows[start : start + CONTROL_CHUNK_SIZE])
        preference_chunks.append(
            {
                "information": _to_device(batch.information_state, device),
                "legal": _to_device(batch.legal_mask, device),
                "teacher": _to_device(batch.teacher_action, device),
                "actions": _to_device(batch.preference_actions, device),
                "ranks": _to_device(batch.rank_ordinals, device),
                "totals": _to_device(batch.totals, device),
                "mask": _to_device(batch.preference_mask, device),
            }
        )
    return {"bga": tuple(bga_chunks), "preference": tuple(preference_chunks)}


def _audit_gates(
    baseline: Mapping[str, object], candidate: Mapping[str, object]
) -> dict[str, bool]:
    gates = {
        "teacher_pairwise_loss": candidate["teacher"]["pairwise_loss"]
        <= baseline["teacher"]["pairwise_loss"] * 0.98,
        "teacher_pairwise_accuracy": candidate["teacher"]["pairwise_accuracy"]
        >= baseline["teacher"]["pairwise_accuracy"] + 0.005,
        "teacher_top1_accuracy": candidate["teacher"]["top1_accuracy"]
        >= baseline["teacher"]["top1_accuracy"] + 0.0025,
        "bga_nll": candidate["bga"]["nll"]
        <= baseline["bga"]["nll"] + 0.005,
        "bga_accuracy": candidate["bga"]["accuracy"]
        >= baseline["bga"]["accuracy"] - 0.0025,
        "bga_reference_kl": candidate["bga"]["reference_kl"] <= 0.025,
        "teacher_reference_kl": candidate["teacher"]["reference_kl"] <= 0.025,
        "teacher_argmax_changed_min": candidate["teacher"]["argmax_changed"]
        >= 0.005,
        "teacher_argmax_changed_max": candidate["teacher"]["argmax_changed"]
        <= 0.10,
    }
    gates["passed"] = all(gates.values())
    return gates


def _prototype_behavior_matches(
    actual: Mapping[str, object], prototype: Mapping[str, object]
) -> bool:
    if (
        actual["selected"] is None
        or prototype["selected"] is None
        or actual["selected"]["update"] != prototype["selected"]["update"]
        or len(actual["endpoints"]) != len(prototype["endpoints"])
    ):
        return False
    for partition in ("bga", "teacher"):
        if actual["pretrain_control"][partition]["samples"] != prototype[
            "pretrain_control"
        ][partition]["samples"]:
            return False
    pretrain_fields = {
        "bga": (("nll", 1.0e-4), ("accuracy", 1.0 / 2_048)),
        "teacher": (
            ("pairwise_loss", 1.0e-4),
            (
                "pairwise_accuracy",
                FORMAL_RECIPE.pretrain_pairwise_accuracy_tolerance,
            ),
            ("top1_accuracy", 1.0 / 2_048),
        ),
    }
    for partition, fields in pretrain_fields.items():
        for name, tolerance in fields:
            if (
                abs(
                    float(actual["pretrain_control"][partition][name])
                    - float(prototype["pretrain_control"][partition][name])
                )
                > tolerance
            ):
                return False
    for actual_endpoint, prototype_endpoint in zip(
        actual["endpoints"], prototype["endpoints"], strict=True
    ):
        if (
            actual_endpoint["update"] != prototype_endpoint["update"]
            or actual_endpoint["gates"] != prototype_endpoint["gates"]
            or abs(
                float(actual_endpoint["residual_scale"])
                - float(prototype_endpoint["residual_scale"])
            )
            > PROTOTYPE_SCALE_TOLERANCE
        ):
            return False
        for partition, continuous, discrete in (
            (
                "bga",
                ("nll", "reference_kl"),
                ("accuracy", "argmax_changed", "samples"),
            ),
            (
                "teacher",
                ("pairwise_loss", "reference_kl"),
                ("top1_accuracy", "argmax_changed", "samples"),
            ),
        ):
            if any(
                abs(
                    float(actual_endpoint[partition][name])
                    - float(prototype_endpoint[partition][name])
                )
                > PROTOTYPE_CONTINUOUS_TOLERANCE
                for name in continuous
            ) or any(
                actual_endpoint[partition][name]
                != prototype_endpoint[partition][name]
                for name in discrete
            ):
                return False
        if (
            abs(
                float(actual_endpoint["teacher"]["pairwise_accuracy"])
                - float(prototype_endpoint["teacher"]["pairwise_accuracy"])
            )
            > 1.0 / 2_048
        ):
            return False
    return True


def _parity(
    eager,
    scripted,
    partitions: Sequence[Mapping[str, Sequence[Mapping[str, torch.Tensor]]]],
) -> dict[str, object]:
    eager = eager.to("cpu").eval()
    scripted = scripted.to("cpu").eval()
    states = 0
    maximum_absolute_error = 0.0
    with torch.inference_mode():
        for partition in partitions:
            for kind in ("bga", "preference"):
                for batch in partition[kind]:
                    information = batch["information"].to("cpu")
                    legal = batch["legal"].to("cpu")
                    eager_logits, eager_value = eager(information, legal)
                    scripted_logits, scripted_value = scripted(information, legal)
                    if not torch.equal(eager_logits, scripted_logits) or not torch.equal(
                        eager_value, scripted_value
                    ):
                        raise StructuredProbeError(
                            "formal eager/TorchScript parity differs"
                        )
                    if not bool(torch.all(eager_logits[~legal] == -1.0e9).item()):
                        raise StructuredProbeError("formal illegal logit differs")
                    if not torch.equal(
                        eager_logits.argmax(dim=1), scripted_logits.argmax(dim=1)
                    ):
                        raise StructuredProbeError("formal argmax parity differs")
                    if eager_logits.numel():
                        maximum_absolute_error = max(
                            maximum_absolute_error,
                            float(
                                (eager_logits - scripted_logits)
                                .abs()
                                .max()
                                .item()
                            ),
                        )
                    states += int(information.shape[0])
    return {
        "states": states,
        "logits_bit_exact": True,
        "value_bit_exact": True,
        "argmax_exact": True,
        "illegal_mask_exact": True,
        "maximum_absolute_error": maximum_absolute_error,
    }


def _runner_check(runner: Path, mode: str, bundle: Path) -> dict[str, object]:
    result = subprocess.run(
        [str(runner), "--mode", mode, "--policy-bundle", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    )
    value = json.loads(result.stdout)
    if value.get("ok") is not True:
        raise StructuredProbeError(f"formal runner {mode} check failed")
    return value


def _runner_root_domains(runner: Path, bundle: Path) -> dict[str, object]:
    domains = {}
    for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS:
        result = subprocess.run(
            [
                str(runner),
                "--candidate-bundle",
                str(bundle),
                "--opponent-bundle",
                str(PARENT_BUNDLE),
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
            raise StructuredProbeError(
                f"formal runner {evaluation_set} root domain differs"
            )
        domains[evaluation_set] = {
            "root_start": root_start,
            "root_count": root_count,
            "zero_count_rejected": True,
        }
    return {"ok": True, "domains": domains}


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _terminal_report(
    *,
    source: Mapping[str, object],
    started: float,
    inputs: Mapping[str, object],
    runs: Sequence[Mapping[str, object]],
    candidate_lock: Mapping[str, object],
    audit: Mapping[str, object],
    bundle: Mapping[str, object] | None,
    verification: Mapping[str, object] | None,
    verdict: str,
    reason: str,
) -> dict[str, object]:
    report: dict[str, object] = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": 1,
        **source,
        "inputs": dict(inputs),
        "recipe": {
            "contract_id": FORMAL_RECIPE.contract_id,
            "expert_loss_weight": FORMAL_RECIPE.expert_loss_weight,
            "preference_loss_weight": FORMAL_RECIPE.preference_loss_weight,
            "preference_stream": FORMAL_RECIPE.preference_stream,
            "pretrain_pairwise_accuracy_tolerance": (
                FORMAL_RECIPE.pretrain_pairwise_accuracy_tolerance
            ),
            "selected_update": 64,
        },
        "runs": list(runs),
        "candidate_lock": dict(candidate_lock),
        "audit": dict(audit),
        "bundle": dict(bundle) if bundle is not None else None,
        "verification": dict(verification) if verification is not None else None,
        "isolation": {
            "update_payload_read": True,
            "control_payload_read": True,
            "audit_payload_read_after_candidate_lock": True,
            "strength_roots_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
            "replay_refetched": False,
            "new_logical_games_generated": False,
        },
        "runtime": {
            "elapsed_seconds": time.monotonic() - started,
            "maximum_seconds": MAXIMUM_SECONDS,
            "snapshot": runtime_snapshot(),
        },
        "verdict": verdict,
        "reason": reason,
    }
    report["report_sha256"] = semantic_sha256(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    runner = arguments.runner.resolve()
    if output.exists():
        raise StructuredProbeError("formal anchored output already exists")
    started = time.monotonic()
    source = _source_identity()
    if not runner.is_file() or runner.is_symlink():
        raise StructuredProbeError("formal anchored runner is not a regular file")
    output.mkdir(parents=True, mode=0o700)
    try:
        if not torch.cuda.is_available():
            raise StructuredProbeError("formal anchored training requires CUDA")
        torch.use_deterministic_algorithms(True)
        configure_fp32_tf32()
        prototype = _sealed_report(
            PROTOTYPE_REPORT, EXPECTED_PROTOTYPE_REPORT_SHA256
        )
        bga_split = _sealed_json(BGA_SPLIT_PATH, EXPECTED_BGA_SPLIT_SHA256)
        _sealed_json(CORPUS_ROOT / "manifest.json", EXPECTED_CORPUS_SHA256)
        _sealed_json(PREFERENCE_ROOT / "manifest.json", EXPECTED_PREFERENCE_SHA256)
        corpus = MappedDemonstrationCorpus(CORPUS_ROOT)
        preferences = MappedPreferenceCorpus(PREFERENCE_ROOT)
        device = torch.device("cuda")
        controls = _control_batches(
            corpus=corpus,
            bga_split=bga_split,
            preferences=preferences,
            device=device,
        )
        parent = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
        baseline = _evaluate_baseline(parent, controls)
        if baseline != EXPECTED_BASELINE:
            raise StructuredProbeError("formal anchored baseline identity differs")
        runs = []
        models = []
        for repetition in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            evidence, model = _run_once(
                corpus=corpus,
                bga_split=bga_split,
                preferences=preferences,
                controls=controls,
                baseline=baseline,
                device=device,
                repetition=repetition,
                probe_started=started,
                recipe=FORMAL_RECIPE,
            )
            runs.append(evidence)
            models.append(model)
        reproduction_diagnostic = {
            "internal_reproducible": _reproducible_view(runs[0])
            == _reproducible_view(runs[1]),
            "prototype_exact": _reproducible_view(runs[0])
            == _reproducible_view(prototype["runs"][0]),
            "prototype_behavior_matches": _prototype_behavior_matches(
                runs[0], prototype["runs"][0]
            ),
            "prototype_continuous_tolerance": PROTOTYPE_CONTINUOUS_TOLERANCE,
            "prototype_scale_tolerance": PROTOTYPE_SCALE_TOLERANCE,
            "actual_run_view_sha256": semantic_sha256(
                _reproducible_view(runs[0])
            ),
            "prototype_run_view_sha256": semantic_sha256(
                _reproducible_view(prototype["runs"][0])
            ),
            "expected_selected_model_state_sha256": (
                EXPECTED_SELECTED_MODEL_STATE_SHA256
            ),
            "runs": [
                {
                    "pretrain_state_sha256": run["pretrain_state_sha256"],
                    "pretrain_control": run["pretrain_control"],
                    "selected": run["selected"],
                    "endpoint_state_sha256": {
                        str(endpoint["update"]): endpoint["model_state_sha256"]
                        for endpoint in run["endpoints"]
                    },
                    "endpoint_metrics": {
                        str(endpoint["update"]): {
                            "bga": endpoint["bga"],
                            "teacher": endpoint["teacher"],
                            "residual_scale": endpoint["residual_scale"],
                        }
                        for endpoint in run["endpoints"]
                    },
                }
                for run in runs
            ],
            "prototype": {
                "pretrain_state_sha256": prototype["runs"][0][
                    "pretrain_state_sha256"
                ],
                "pretrain_control": prototype["runs"][0]["pretrain_control"],
                "selected": prototype["runs"][0]["selected"],
                "endpoint_state_sha256": {
                    str(endpoint["update"]): endpoint["model_state_sha256"]
                    for endpoint in prototype["runs"][0]["endpoints"]
                },
            },
        }
        reproduction_diagnostic["diagnostic_sha256"] = semantic_sha256(
            reproduction_diagnostic
        )
        _write_json_once(
            output / "reproduction-diagnostic.json", reproduction_diagnostic
        )
        if (
            not reproduction_diagnostic["internal_reproducible"]
            or not reproduction_diagnostic["prototype_behavior_matches"]
            or any(
                run["selected"] is None
                or run["selected"]["update"] != 64
                for run in runs
            )
        ):
            raise StructuredProbeError("formal anchored reproduction differs")
        candidate_lock: dict[str, object] = {
            "contract_id": CANDIDATE_LOCK_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": source["source_commit"],
            "prototype_report_sha256": EXPECTED_PROTOTYPE_REPORT_SHA256,
            "candidate_model_state_sha256": runs[0]["selected"][
                "model_state_sha256"
            ],
            "selected_update": 64,
            "recipe_contract_id": FORMAL_RECIPE.contract_id,
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
            "preference_index_sha256": EXPECTED_PREFERENCE_SHA256,
        }
        candidate_lock["lock_sha256"] = semantic_sha256(candidate_lock)
        _write_json_once(output / "candidate-lock.json", candidate_lock)
        _deadline(started)

        _sealed_json(
            AUDIT_PREFERENCE_ROOT / "manifest.json",
            EXPECTED_AUDIT_PREFERENCE_SHA256,
        )
        audit_preferences = MappedPreferenceCorpus(AUDIT_PREFERENCE_ROOT)
        audit_batches = _audit_batches(
            corpus=corpus,
            bga_split=bga_split,
            preferences=audit_preferences,
            device=device,
        )
        audit_parent = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
        audit_baseline = _evaluate_baseline(audit_parent, audit_batches)
        audit_candidates = [
            _evaluate_candidate(model, audit_batches) for model in models
        ]
        audit_gates = [
            _audit_gates(audit_baseline, candidate)
            for candidate in audit_candidates
        ]
        audit_reproducible = audit_candidates[0] == audit_candidates[1]
        audit: dict[str, object] = {
            "preference_manifest_sha256": EXPECTED_AUDIT_PREFERENCE_SHA256,
            "bga_stream": "rapid-v18-formal:bga-audit",
            "preference_stream": "rapid-v18-formal:teacher-audit",
            "samples": {"bga": AUDIT_SAMPLES, "preference": AUDIT_SAMPLES},
            "baseline": audit_baseline,
            "candidates": audit_candidates,
            "gates": audit_gates,
            "reproducible": audit_reproducible,
        }
        audit["report_sha256"] = semantic_sha256(audit)
        _write_json_once(output / "audit-report.json", audit)
        inputs = {
            "prototype_report_sha256": EXPECTED_PROTOTYPE_REPORT_SHA256,
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
            "preference_index_sha256": EXPECTED_PREFERENCE_SHA256,
            "audit_preference_index_sha256": EXPECTED_AUDIT_PREFERENCE_SHA256,
            "runner_sha256": _file_sha256(runner),
        }
        if not audit_reproducible or not all(gate["passed"] for gate in audit_gates):
            report = _terminal_report(
                source=source,
                started=started,
                inputs=inputs,
                runs=runs,
                candidate_lock=candidate_lock,
                audit=audit,
                bundle=None,
                verification=None,
                verdict="NO-GO",
                reason="formal anchored candidate failed the frozen audit",
            )
            _write_json_once(output / "report.json", report)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        training_mix = {
            "contract_id": FORMAL_RECIPE.contract_id,
            "expert_loss_weight": FORMAL_RECIPE.expert_loss_weight,
            "preference_loss_weight": FORMAL_RECIPE.preference_loss_weight,
            "reference_kl_weight": 4.0,
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
            "preference_index_sha256": EXPECTED_PREFERENCE_SHA256,
        }
        training_mix_sha256 = semantic_sha256(training_mix)
        checkpoint: dict[str, object] = {
            "contract_id": CHECKPOINT_CONTRACT_ID,
            "schema_version": 1,
            "candidate_lock_sha256": candidate_lock["lock_sha256"],
            "audit_report_sha256": audit["report_sha256"],
            "model_state_sha256": semantic_state_sha256(models[1].state_dict()),
            "parent_state_sha256": semantic_state_sha256(
                models[1].parent.state_dict()
            ),
            "residual_state_sha256": semantic_state_sha256(
                models[1].residual.state_dict()
            ),
            "residual_scale": float(models[1].residual_scale().detach().cpu()),
            "training_mix_sha256": training_mix_sha256,
        }
        checkpoint["checkpoint_sha256"] = semantic_sha256(checkpoint)
        _write_json_once(output / "logical-checkpoint.json", checkpoint)
        _write_json_once(
            output / "training-mix.json",
            {**training_mix, "training_mix_sha256": training_mix_sha256},
        )
        building = output / f"bundle.building-{os.getpid()}"
        bundle_root = output / "bundle"
        building.mkdir(mode=0o700)
        policy = export_torchscript(models[1], building / "policy.ts")
        os.chmod(policy, 0o600)
        manifest = create_manifest(
            policy,
            generation=1,
            run_seed=RUN_SEED,
            checkpoint_sha256=checkpoint["checkpoint_sha256"],
            training_mix_sha256=training_mix_sha256,
            search_contract=SEARCH_CONTRACT,
            model_architecture=ANCHORED_STRUCTURED_MODEL_ARCHITECTURE,
        )
        manifest_path = write_manifest(building, manifest)
        os.chmod(manifest_path, 0o600)
        os.rename(building, bundle_root)
        bundle = load_bundle(bundle_root)
        scripted = torch.jit.load(str(bundle_root / "policy.ts"), map_location="cpu")
        if semantic_state_sha256(scripted.state_dict()) != checkpoint["model_state_sha256"]:
            raise StructuredProbeError("formal TorchScript state identity differs")
        parity = _parity(models[1], scripted, (controls, audit_batches))
        if parity["states"] != 8_192:
            raise StructuredProbeError("formal parity state count differs")
        runner_checks = {
            mode: _runner_check(runner, mode, bundle_root)
            for mode in (
                "bundle-contract",
                "bundle-search-contract",
                "bundle-route-parity",
            )
        }
        verification = {
            "parity": parity,
            "runner_checks": runner_checks,
            "root_domains": _runner_root_domains(runner, bundle_root),
            "torchscript_state_sha256": semantic_state_sha256(
                scripted.state_dict()
            ),
        }
        _deadline(started)
        report = _terminal_report(
            source=source,
            started=started,
            inputs=inputs,
            runs=runs,
            candidate_lock=candidate_lock,
            audit=audit,
            bundle=bundle,
            verification=verification,
            verdict="GO",
            reason="formal anchored bundle passed reproduction, audit, and runner gates",
        )
        _write_json_once(output / "report.json", report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        failure = {
            "contract_id": REPORT_CONTRACT_ID,
            "schema_version": 1,
            **source,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise


if __name__ == "__main__":
    raise SystemExit(main())

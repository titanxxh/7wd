#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import tools.ai.probe_human_outcome_family_prior as family_probe  # noqa: E402
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.group_centered_age_family_prior import (  # noqa: E402
    ACTIVE_FAMILY_COUNT,
    ARGMAX_RESERVE,
    BISECTION_STEPS,
    CONTRACT_ID,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    FISHER_RIDGE,
    MAXIMUM_SCALE,
    REPORT_CONTRACT_ID,
    TARGET_RAW_UPDATE_KL,
    TOTAL_DEADLINE_SECONDS,
    TOTAL_FAMILY_COUNT,
    GroupCenteredAgeFamilyPriorError,
    add_alpha_indicators,
    age_family_natural_directions,
    centered_evaluation_view,
    confirmation_gates,
    contextual_mean_parent_kl,
    group_actor_centered_residual,
    margin_preserving_row_metrics,
    scale_age_family_directions,
)
from tools.ai.neural_search.outcome_values import (  # noqa: E402
    EXPECTED_DEMONSTRATION_MANIFEST_SHA256,
    MappedOutcomeValueIndex,
)
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    _load_bundle_model,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.structured_model import (  # noqa: E402
    EXPECTED_ACTION_DESCRIPTOR_SHA256,
    create_action_descriptors,
)
from tools.ai.neural_search.warmstart import semantic_state_sha256  # noqa: E402


PINNED_IMAGE = family_probe.PINNED_IMAGE
PINNED_IMAGE_ID = family_probe.PINNED_IMAGE_ID
PARENT_BUNDLE = family_probe.PARENT_BUNDLE
CORPUS_ROOT = family_probe.CORPUS_ROOT
OUTCOME_ROOT = family_probe.OUTCOME_ROOT
EXPECTED_PARENT_MANIFEST_FILE_SHA256 = (
    family_probe.EXPECTED_PARENT_MANIFEST_FILE_SHA256
)
EXPECTED_PARENT_POLICY_SHA256 = family_probe.EXPECTED_PARENT_POLICY_SHA256
EXPECTED_CORPUS_MANIFEST_FILE_SHA256 = (
    family_probe.EXPECTED_CORPUS_MANIFEST_FILE_SHA256
)
EXPECTED_OUTCOME_MANIFEST_SHA256 = family_probe.EXPECTED_OUTCOME_MANIFEST_SHA256
EXPECTED_OUTCOME_MANIFEST_FILE_SHA256 = (
    family_probe.EXPECTED_OUTCOME_MANIFEST_FILE_SHA256
)
EXPECTED_PARTITIONS = {
    "update": {"groups": 329, "games": 984, "samples": 118_347},
    "confirmation": {"groups": 64, "games": 165, "samples": 19_264},
}
INFERENCE_BATCH_SIZE = family_probe.INFERENCE_BATCH_SIZE


class GroupCenteredAgeFamilyProbeError(RuntimeError):
    pass


def _write_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


def _write_bytes_once(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(payload)


def _f32_bytes(value: object) -> bytes:
    return np.asarray(value, dtype="<f4").tobytes(order="C")


def _sha256_array(value: np.ndarray) -> str:
    if not value.flags.c_contiguous:
        value = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(value)).hexdigest()


def _partition_rows(outcome: MappedOutcomeValueIndex, name: str) -> dict:
    source_name = "audit" if name == "confirmation" else name
    result = family_probe._partition_rows(outcome, source_name)
    expected = EXPECTED_PARTITIONS[name]
    if (
        result["group_count"] != expected["groups"]
        or len(result["rows"]) != expected["samples"]
    ):
        raise GroupCenteredAgeFamilyProbeError(
            f"group-centered {name} partition differs"
        )
    return result


def _row_metrics(
    statistics: Mapping[str, np.ndarray], labels: object, delta: np.ndarray
) -> dict[str, np.ndarray]:
    return add_alpha_indicators(
        margin_preserving_row_metrics(
            family_mass=statistics["family_mass"],
            family_max_logit=statistics["family_max_logit"],
            chosen_family=statistics["chosen_family"],
            expert_is_family_top=statistics["expert_is_family_top"],
            parent_expert_log_probability=statistics[
                "parent_expert_log_probability"
            ],
            age=labels.age,
            delta=delta,
        )
    )


def _views(
    *,
    statistics: Mapping[str, np.ndarray],
    labels: object,
    partition: Mapping[str, object],
    residual: np.ndarray,
    delta: np.ndarray,
    bootstrap: bool,
) -> dict[str, object]:
    rows = _row_metrics(statistics, labels, delta)
    macro = centered_evaluation_view(
        row_metrics=rows,
        residual=residual,
        actor=labels.actor,
        age=labels.age,
        weights=partition["weights"],
        group_index=partition["group_index"] if bootstrap else None,
        group_count=partition["group_count"] if bootstrap else None,
    )
    micro = centered_evaluation_view(
        row_metrics=rows,
        residual=residual,
        actor=labels.actor,
        age=labels.age,
        weights=np.full(len(labels.actor), 1.0 / len(labels.actor)),
    )
    return {"macro": macro, "micro": micro}


def _run_update_once(
    *,
    repetition: int,
    corpus: MappedDemonstrationCorpus,
    partition: Mapping[str, object],
    labels: object,
    action_family: torch.Tensor,
    device: torch.device,
    probe_started: float,
) -> tuple[dict[str, object], np.ndarray]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    parent_state = semantic_state_sha256(model.state_dict())
    value_state = semantic_state_sha256(model.value.state_dict())
    if (
        parent_state != EXPECTED_PARENT_MODEL_STATE_SHA256
        or value_state != EXPECTED_FROZEN_VALUE_STATE_SHA256
    ):
        raise GroupCenteredAgeFamilyProbeError(
            "group-centered parent state differs"
        )
    statistics = family_probe._extract_partition(
        corpus=corpus,
        rows=partition["rows"],
        labels=labels,
        partition="update",
        repetition=repetition,
        model=model,
        action_family=action_family,
        device=device,
        probe_started=probe_started,
    )
    state_unchanged = semantic_state_sha256(model.state_dict()) == parent_state
    residual, means, centering_error = group_actor_centered_residual(
        target=labels.target_return,
        actor=labels.actor,
        group_index=partition["group_index"],
        weights=partition["weights"],
        group_count=partition["group_count"],
    )
    directions, direction_metadata = age_family_natural_directions(
        family_mass=statistics["family_mass"],
        chosen_family=statistics["chosen_family"],
        residual=residual,
        age=labels.age,
        weights=partition["weights"],
    )
    raw_delta, scale = scale_age_family_directions(
        family_mass=statistics["family_mass"],
        age=labels.age,
        directions=directions,
        weights=partition["weights"],
    )
    delta42 = np.zeros((4, TOTAL_FAMILY_COUNT), dtype="<f4")
    delta42[:, :ACTIVE_FAMILY_COUNT] = raw_delta.astype(np.float32)
    deploy_delta = delta42[:, :ACTIVE_FAMILY_COUNT].astype(np.float64)
    canonical_raw_update_kl = contextual_mean_parent_kl(
        family_mass=statistics["family_mass"],
        age=labels.age,
        delta=deploy_delta,
        weights=partition["weights"],
    )
    if abs(canonical_raw_update_kl - TARGET_RAW_UPDATE_KL) > 1e-8:
        raise GroupCenteredAgeFamilyProbeError(
            "group-centered canonical delta missed target KL"
        )
    scale["canonical_float32_raw_update_kl"] = canonical_raw_update_kl
    views = _views(
        statistics=statistics,
        labels=labels,
        partition=partition,
        residual=residual,
        delta=deploy_delta,
        bootstrap=False,
    )
    delta_hash = hashlib.sha256(_f32_bytes(delta42)).hexdigest()
    integrity = {
        "parent_state_unchanged": state_unchanged,
        "parent_state_sha256": parent_state,
        "value_state_sha256": value_state,
        "inactive_family_delta_zero": bool(np.all(delta42[:, -1] == 0.0)),
        "group_actor_residual_max_absolute_mean": centering_error,
        "argmax_family_changed_count": views["macro"][
            "argmax_family_changed_count"
        ],
    }
    integrity["passed"] = bool(
        integrity["parent_state_unchanged"]
        and integrity["inactive_family_delta_zero"]
        and integrity["group_actor_residual_max_absolute_mean"] <= 1e-12
        and integrity["argmax_family_changed_count"] == 0
    )
    result = {
        "repetition": repetition,
        "statistics_sha256": family_probe._statistics_hash(statistics),
        "group_actor_means_sha256": _sha256_array(
            means.astype("<f8", copy=False)
        ),
        "direction": direction_metadata,
        "scale": scale,
        "age_family_delta_sha256": delta_hash,
        "age_family_delta_min": float(delta42.min()),
        "age_family_delta_max": float(delta42.max()),
        "update": views,
        "integrity": integrity,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del model, statistics
    torch.cuda.empty_cache()
    return result, delta42


def _reproducible_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def _confirmation_once(
    *,
    corpus: MappedDemonstrationCorpus,
    partition: Mapping[str, object],
    labels: object,
    action_family: torch.Tensor,
    device: torch.device,
    delta42: np.ndarray,
    probe_started: float,
) -> dict[str, object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    parent_state = semantic_state_sha256(model.state_dict())
    value_state = semantic_state_sha256(model.value.state_dict())
    statistics = family_probe._extract_partition(
        corpus=corpus,
        rows=partition["rows"],
        labels=labels,
        partition="audit",
        repetition=1,
        model=model,
        action_family=action_family,
        device=device,
        probe_started=probe_started,
    )
    state_unchanged = semantic_state_sha256(model.state_dict()) == parent_state
    residual, means, centering_error = group_actor_centered_residual(
        target=labels.target_return,
        actor=labels.actor,
        group_index=partition["group_index"],
        weights=partition["weights"],
        group_count=partition["group_count"],
    )
    views = _views(
        statistics=statistics,
        labels=labels,
        partition=partition,
        residual=residual,
        delta=delta42[:, :ACTIVE_FAMILY_COUNT].astype(np.float64),
        bootstrap=True,
    )
    gates = confirmation_gates(views["macro"], views["micro"])
    integrity = {
        "parent_state_unchanged": state_unchanged,
        "parent_state_sha256": parent_state,
        "value_state_sha256": value_state,
        "age_family_delta_sha256": hashlib.sha256(
            _f32_bytes(delta42)
        ).hexdigest(),
        "group_actor_means_sha256": _sha256_array(
            means.astype("<f8", copy=False)
        ),
        "group_actor_residual_max_absolute_mean": centering_error,
        "argmax_family_changed_count": views["macro"][
            "argmax_family_changed_count"
        ],
    }
    integrity["passed"] = bool(
        integrity["parent_state_unchanged"]
        and parent_state == EXPECTED_PARENT_MODEL_STATE_SHA256
        and value_state == EXPECTED_FROZEN_VALUE_STATE_SHA256
        and integrity["group_actor_residual_max_absolute_mean"] <= 1e-12
        and integrity["argmax_family_changed_count"] == 0
    )
    gates["integrity"] = integrity["passed"]
    gates["passed"] = bool(gates["passed"] and gates["integrity"])
    result = {
        "statistics_sha256": family_probe._statistics_hash(statistics),
        **views,
        "integrity": integrity,
        "gates": gates,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del model, statistics
    torch.cuda.empty_cache()
    return result


def run_probe(*, output: Path) -> int:
    output = output.resolve()
    if output.exists():
        raise GroupCenteredAgeFamilyProbeError(
            "group-centered output exists"
        )
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    started = time.monotonic()
    confirmation_read = False
    try:
        source = family_probe._source_identity()
        if not torch.cuda.is_available():
            raise GroupCenteredAgeFamilyProbeError(
                "group-centered probe requires CUDA"
            )
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        if (
            family_probe._sha256_file(PARENT_BUNDLE / "manifest.json")
            != EXPECTED_PARENT_MANIFEST_FILE_SHA256
            or family_probe._sha256_file(PARENT_BUNDLE / "policy.ts")
            != EXPECTED_PARENT_POLICY_SHA256
            or family_probe._sha256_file(CORPUS_ROOT / "manifest.json")
            != EXPECTED_CORPUS_MANIFEST_FILE_SHA256
        ):
            raise GroupCenteredAgeFamilyProbeError(
                "group-centered frozen input differs"
            )
        family_probe._sealed_manifest(
            OUTCOME_ROOT / "manifest.json",
            EXPECTED_OUTCOME_MANIFEST_SHA256,
            EXPECTED_OUTCOME_MANIFEST_FILE_SHA256,
        )
        descriptors = create_action_descriptors()
        if descriptors.contract_sha256 != EXPECTED_ACTION_DESCRIPTOR_SHA256:
            raise GroupCenteredAgeFamilyProbeError(
                "group-centered action descriptor differs"
            )
        device = torch.device("cuda")
        action_family = descriptors.kind.to(device)
        corpus = MappedDemonstrationCorpus(CORPUS_ROOT, verify_hashes=True)
        outcome = MappedOutcomeValueIndex(
            OUTCOME_ROOT,
            expected_demonstration_manifest_sha256=(
                EXPECTED_DEMONSTRATION_MANIFEST_SHA256
            ),
            verify_hashes=True,
        )
        partitions = {
            name: _partition_rows(outcome, name)
            for name in ("update", "confirmation")
        }
        labels = {
            name: outcome.batch_rows(partition["rows"])
            for name, partition in partitions.items()
        }
        runs = []
        deltas = []
        for repetition in (1, 2):
            run, delta = _run_update_once(
                repetition=repetition,
                corpus=corpus,
                partition=partitions["update"],
                labels=labels["update"],
                action_family=action_family,
                device=device,
                probe_started=started,
            )
            runs.append(run)
            deltas.append(delta)
        delta_bytes_match = _f32_bytes(deltas[0]) == _f32_bytes(deltas[1])
        reproducible = bool(
            delta_bytes_match
            and _reproducible_view(runs[0]) == _reproducible_view(runs[1])
        )
        confirmation = None
        if reproducible:
            confirmation = _confirmation_once(
                corpus=corpus,
                partition=partitions["confirmation"],
                labels=labels["confirmation"],
                action_family=action_family,
                device=device,
                delta42=deltas[0],
                probe_started=started,
            )
            confirmation_read = True
        if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
            raise GroupCenteredAgeFamilyProbeError(
                "group-centered probe missed total deadline"
            )
    except Exception as error:
        failure = {
            "contract_id": CONTRACT_ID,
            "schema_version": 1,
            "error_type": type(error).__name__,
            "error": str(error),
            "confirmation_model_outputs_read": confirmation_read,
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise

    if not reproducible:
        verdict = "INVALID"
        reason = "two update repetitions were not bit-exact"
    elif confirmation is None:
        verdict = "INVALID"
        reason = "confirmation was not evaluated after candidate lock"
    elif not confirmation["gates"]["passed"]:
        verdict = "NO-GO"
        reason = "group-centered prior failed preregistered confirmation gates"
    else:
        verdict = "GO"
        reason = "group-centered prior passed preregistered confirmation gates"

    candidate_files = None
    if verdict == "GO":
        payload = _f32_bytes(deltas[0])
        _write_bytes_once(output / "age_family_delta.f32", payload)
        candidate_files = {
            "age_family_delta": {
                "file": "age_family_delta.f32",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        }

    peak_cuda = max(run["peak_cuda_bytes"] for run in runs)
    if confirmation is not None:
        peak_cuda = max(peak_cuda, confirmation["peak_cuda_bytes"])
    report: dict[str, object] = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": 1,
        **source,
        "runtime_identity": {
            "image": PINNED_IMAGE,
            "image_id": PINNED_IMAGE_ID,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
        },
        "inputs": {
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
            "demonstration_manifest_sha256": (
                EXPECTED_DEMONSTRATION_MANIFEST_SHA256
            ),
            "outcome_manifest_sha256": EXPECTED_OUTCOME_MANIFEST_SHA256,
            "action_descriptor_sha256": EXPECTED_ACTION_DESCRIPTOR_SHA256,
            "partition_reference_sha256": {
                name: partition["identity_sha256"]
                for name, partition in partitions.items()
            },
        },
        "isolation": {
            "replay_refetched": False,
            "policy_payload_modified": False,
            "development_control_model_outputs_read": False,
            "confirmation_labels_indexed_before_candidate_lock": True,
            "confirmation_model_outputs_read_before_candidate_lock": False,
            "confirmation_model_outputs_read": confirmation_read,
            "self_play_read": False,
            "one_step_read": False,
            "search_visits_read": False,
            "strength_roots_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
        },
        "config": {
            "active_family_count": ACTIVE_FAMILY_COUNT,
            "total_family_count": TOTAL_FAMILY_COUNT,
            "age_count": 4,
            "fisher_ridge": FISHER_RIDGE,
            "target_raw_update_kl": TARGET_RAW_UPDATE_KL,
            "maximum_scale": MAXIMUM_SCALE,
            "bisection_steps": BISECTION_STEPS,
            "argmax_reserve": ARGMAX_RESERVE,
            "inference_batch_size": INFERENCE_BATCH_SIZE,
            "partition_counts": EXPECTED_PARTITIONS,
            "first_progress_deadline_seconds": (
                FIRST_PROGRESS_DEADLINE_SECONDS
            ),
            "total_deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "reproducible": reproducible,
        "delta_bytes_match": delta_bytes_match,
        "runs": runs,
        "confirmation": confirmation,
        "candidate_files": candidate_files,
        "runtime": {
            "elapsed_seconds": time.monotonic() - started,
            "snapshot": runtime_snapshot(),
            "peak_cuda_bytes": peak_cuda,
        },
        "verdict": verdict,
        "reason": reason,
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_json_once(output / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        return run_probe(output=arguments.output)
    except (
        GroupCenteredAgeFamilyPriorError,
        GroupCenteredAgeFamilyProbeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"group-centered age-family probe failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

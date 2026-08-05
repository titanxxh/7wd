#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.generate import load_material  # noqa: E402
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.outcome_values import (  # noqa: E402
    EXPECTED_DEMONSTRATION_MANIFEST_SHA256,
    MappedOutcomeValueIndex,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.structured_outcome_value import (  # noqa: E402
    CONTRACT_ID,
    FEATURE_CONTRACT_SHA256,
    FEATURE_COUNT,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    MATERIAL_SHA256,
    OBSERVATION_WIDTH,
    REPORT_CONTRACT_ID,
    RIDGE_LAMBDA,
    STANDARD_DEVIATION_FLOOR,
    STANDARDIZED_CLIP,
    TOTAL_DEADLINE_SECONDS,
    StructuredOutcomeValueError,
    evaluation_view,
    extract_structured_features,
    feature_contract,
    fit_structured_baselines,
    view_gates,
)


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
CORPUS_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
OUTCOME_ROOT = ROOT / ("artifacts/ai-training/rapid-v22-human-outcome-value-index-v1")
EXPECTED_CORPUS_MANIFEST_FILE_SHA256 = (
    "7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53"
)
EXPECTED_OUTCOME_MANIFEST_SHA256 = (
    "f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd"
)
EXPECTED_OUTCOME_MANIFEST_FILE_SHA256 = (
    "2ea3c1c91d9b206366dc3d6f220c5ae655afc4799809fcede1ff7d16d110c078"
)
EXPECTED_PARTITIONS = {
    "update": {"groups": 329, "games": 984, "samples": 118_347},
    "control": {"groups": 64, "games": 226, "samples": 27_686},
    "audit": {"groups": 64, "games": 165, "samples": 19_264},
}
FEATURE_BATCH_SIZE = 2_048
STATISTICS_BATCH_SIZE = 4_096


class StructuredValueProbeError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    if not value.flags.c_contiguous:
        value = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(value)).hexdigest()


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


def _source_identity() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise StructuredValueProbeError("structured value probe requires clean source")
    return {"source_commit": commit, "clean_worktree": True}


def _sealed_manifest(path: Path, semantic: str, file_hash: str) -> dict:
    if _sha256_file(path) != file_hash:
        raise StructuredValueProbeError(f"structured manifest file differs: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("manifest_sha256") != semantic
        or semantic_sha256(identity) != semantic
    ):
        raise StructuredValueProbeError(
            f"structured manifest semantic identity differs: {path}"
        )
    return value


def _partition_rows(outcome: MappedOutcomeValueIndex, partition: str) -> dict:
    games = [
        game for game in outcome.manifest["games"] if game["partition"] == partition
    ]
    group_rows: dict[str, int] = {}
    for game in games:
        group_id = str(game["group_id"])
        group_rows[group_id] = group_rows.get(group_id, 0) + int(game["decisions"])
    rows = []
    weights = []
    group_count = len(group_rows)
    for game in games:
        start = int(game["row_start"])
        decisions = int(game["decisions"])
        group_id = str(game["group_id"])
        rows.append(np.arange(start, start + decisions, dtype=np.int64))
        weights.append(
            np.full(
                decisions,
                1.0 / (group_count * group_rows[group_id]),
                dtype=np.float64,
            )
        )
    result_rows = np.concatenate(rows)
    result_weights = np.concatenate(weights)
    expected = EXPECTED_PARTITIONS[partition]
    if (
        group_count != expected["groups"]
        or len(games) != expected["games"]
        or len(result_rows) != expected["samples"]
        or len(np.unique(result_rows)) != len(result_rows)
        or not np.isclose(result_weights.sum(), 1.0, rtol=0.0, atol=1.0e-12)
    ):
        raise StructuredValueProbeError(f"structured {partition} row contract differs")
    reference_identity = {
        "partition": partition,
        "groups": group_count,
        "games": len(games),
        "samples": len(result_rows),
        "rows_sha256": _sha256_array(result_rows.astype("<i8", copy=False)),
        "weights_sha256": _sha256_array(result_weights.astype("<f8", copy=False)),
        "group_rows": dict(sorted(group_rows.items())),
    }
    return {
        "rows": result_rows,
        "weights": result_weights,
        "identity": reference_identity,
        "identity_sha256": semantic_sha256(reference_identity),
    }


def _extract_partition(
    *,
    corpus: MappedDemonstrationCorpus,
    rows: np.ndarray,
    labels: object,
    partition: str,
    repetition: int,
    probe_started: float,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.empty((len(rows), FEATURE_COUNT), dtype=np.float32)
    starter = np.empty(len(rows), dtype=np.int64)
    for offset in range(0, len(rows), FEATURE_BATCH_SIZE):
        stop = min(offset + FEATURE_BATCH_SIZE, len(rows))
        information = corpus.information_rows(
            rows[offset:stop], width=OBSERVATION_WIDTH
        )
        chunk, chunk_starter = extract_structured_features(
            information,
            labels.actor[offset:stop],
            labels.age[offset:stop],
        )
        features[offset:stop] = chunk
        starter[offset:stop] = chunk_starter
        if offset == 0:
            elapsed = time.monotonic() - probe_started
            print(
                json.dumps(
                    {
                        "progress": "structured_features",
                        "repetition": repetition,
                        "partition": partition,
                        "rows": stop,
                        "elapsed_seconds": elapsed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if (
                repetition == 1
                and partition == "update"
                and (elapsed > FIRST_PROGRESS_DEADLINE_SECONDS)
            ):
                raise StructuredValueProbeError(
                    "structured value probe missed first progress deadline"
                )
    if not np.all(np.isfinite(features)) or not np.all(np.isin(starter, (0, 1))):
        raise StructuredValueProbeError(
            f"structured {partition} feature output differs"
        )
    return features, starter


def _weighted_standardizer(
    features: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    mean = np.zeros(FEATURE_COUNT, dtype=np.float64)
    second = np.zeros(FEATURE_COUNT, dtype=np.float64)
    for offset in range(0, len(features), STATISTICS_BATCH_SIZE):
        stop = min(offset + STATISTICS_BATCH_SIZE, len(features))
        chunk = features[offset:stop].astype(np.float64)
        chunk_weight = weights[offset:stop, None]
        mean += np.sum(chunk * chunk_weight, axis=0, dtype=np.float64)
        second += np.sum(np.square(chunk) * chunk_weight, axis=0, dtype=np.float64)
    variance = np.maximum(0.0, second - np.square(mean))
    deviation = np.sqrt(variance)
    inverse_scale = np.ones(FEATURE_COUNT, dtype=np.float64)
    np.divide(
        1.0,
        deviation,
        out=inverse_scale,
        where=deviation >= STANDARD_DEVIATION_FLOOR,
    )
    mean32 = mean.astype("<f4")
    inverse32 = inverse_scale.astype("<f4")
    if not np.all(np.isfinite(mean32)) or not np.all(np.isfinite(inverse32)):
        raise StructuredValueProbeError("structured standardizer is non-finite")
    metadata = {
        "constant_features": int(np.sum(deviation < STANDARD_DEVIATION_FLOOR)),
        "minimum_nonconstant_std": float(
            deviation[deviation >= STANDARD_DEVIATION_FLOOR].min()
        ),
        "maximum_std": float(deviation.max()),
        "mean_sha256": hashlib.sha256(_f32_bytes(mean32)).hexdigest(),
        "inverse_scale_sha256": hashlib.sha256(_f32_bytes(inverse32)).hexdigest(),
    }
    return mean32, inverse32, metadata


def _standardize(
    features: np.ndarray, mean: np.ndarray, inverse_scale: np.ndarray
) -> np.ndarray:
    standardized = np.empty_like(features)
    for offset in range(0, len(features), STATISTICS_BATCH_SIZE):
        stop = min(offset + STATISTICS_BATCH_SIZE, len(features))
        standardized[offset:stop] = np.clip(
            (features[offset:stop] - mean) * inverse_scale,
            -STANDARDIZED_CLIP,
            STANDARDIZED_CLIP,
        )
    if not np.all(np.isfinite(standardized)):
        raise StructuredValueProbeError("structured standardized feature is non-finite")
    return standardized


def _fit_ridge(
    *,
    features: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    mean, inverse_scale, standardizer = _weighted_standardizer(features, weights)
    standardized = _standardize(features, mean, inverse_scale)
    target_mean = float(np.dot(weights, target.astype(np.float64)))
    bias = np.asarray([target_mean], dtype="<f4")
    centered_target = target.astype(np.float32) - bias[0]

    x = torch.from_numpy(standardized).to(device)
    square_root_weight = torch.from_numpy(np.sqrt(weights).astype(np.float32)).to(
        device
    )
    weighted_x = x * square_root_weight.unsqueeze(1)
    weighted_y = torch.from_numpy(centered_target).to(device) * square_root_weight
    gram = weighted_x.transpose(0, 1) @ weighted_x
    gram = (gram + gram.transpose(0, 1)) * 0.5
    gram.diagonal().add_(RIDGE_LAMBDA)
    right = weighted_x.transpose(0, 1) @ weighted_y
    factor, info = torch.linalg.cholesky_ex(gram)
    if int(info.item()) != 0:
        raise StructuredValueProbeError("structured ridge Cholesky failed")
    weight = torch.cholesky_solve(right.unsqueeze(1), factor).squeeze(1)
    weight_array = weight.detach().cpu().numpy().astype("<f4", copy=False)
    if weight_array.shape != (FEATURE_COUNT,) or not np.all(np.isfinite(weight_array)):
        raise StructuredValueProbeError("structured ridge parameter differs")
    parameter_bytes = b"".join(
        (
            _f32_bytes(mean),
            _f32_bytes(inverse_scale),
            _f32_bytes(weight_array),
            _f32_bytes(bias),
        )
    )
    metadata = {
        "standardizer": standardizer,
        "target_mean_float64": target_mean,
        "weight_l2": float(np.linalg.norm(weight_array.astype(np.float64))),
        "parameter_sha256": hashlib.sha256(parameter_bytes).hexdigest(),
        "cholesky_info": int(info.item()),
        "parameter_bytes": len(parameter_bytes),
    }
    del x, square_root_weight, weighted_x, weighted_y, gram, right, factor, weight
    torch.cuda.empty_cache()
    return {
        "mean": mean,
        "inverse_scale": inverse_scale,
        "weight": weight_array,
        "bias": bias,
    }, metadata


def _predict(features: np.ndarray, parameters: Mapping[str, np.ndarray]) -> np.ndarray:
    standardized = _standardize(
        features, parameters["mean"], parameters["inverse_scale"]
    )
    raw = standardized @ parameters["weight"] + parameters["bias"][0]
    prediction = np.clip(raw, -1.0, 1.0).astype("<f4", copy=False)
    if not np.all(np.isfinite(prediction)):
        raise StructuredValueProbeError("structured prediction is non-finite")
    return prediction


def _run_once(
    *,
    repetition: int,
    corpus: MappedDemonstrationCorpus,
    partitions: Mapping[str, Mapping[str, object]],
    labels: Mapping[str, object],
    device: torch.device,
    probe_started: float,
) -> tuple[dict[str, object], dict[str, np.ndarray], object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    update_features, update_starter = _extract_partition(
        corpus=corpus,
        rows=partitions["update"]["rows"],
        labels=labels["update"],
        partition="update",
        repetition=repetition,
        probe_started=probe_started,
    )
    control_features, control_starter = _extract_partition(
        corpus=corpus,
        rows=partitions["control"]["rows"],
        labels=labels["control"],
        partition="control",
        repetition=repetition,
        probe_started=probe_started,
    )
    feature_hashes = {
        "update": _sha256_array(update_features),
        "control": _sha256_array(control_features),
    }
    baselines = fit_structured_baselines(
        labels["update"].target_return,
        labels["update"].actor,
        labels["update"].age,
        update_starter,
        partitions["update"]["weights"],
    )
    parameters, fit = _fit_ridge(
        features=update_features,
        target=labels["update"].target_return,
        weights=partitions["update"]["weights"],
        device=device,
    )
    prediction = _predict(control_features, parameters)
    macro = evaluation_view(
        prediction,
        labels["control"].target_return,
        labels["control"].actor,
        labels["control"].age,
        control_starter,
        partitions["control"]["weights"],
        baselines,
    )
    micro = evaluation_view(
        prediction,
        labels["control"].target_return,
        labels["control"].actor,
        labels["control"].age,
        control_starter,
        np.full(len(prediction), 1.0 / len(prediction), dtype=np.float64),
        baselines,
    )
    gates = {
        "macro": view_gates(macro, audit=False),
        "micro": view_gates(micro, audit=False),
    }
    gates["integrity"] = bool(
        fit["cholesky_info"] == 0
        and fit["weight_l2"] > 0.0
        and FEATURE_CONTRACT_SHA256 == feature_contract()["contract_sha256"]
    )
    gates["passed"] = bool(
        gates["macro"]["passed"] and gates["micro"]["passed"] and gates["integrity"]
    )
    selected = (
        {
            "parameter_sha256": fit["parameter_sha256"],
            "control_prediction_sha256": hashlib.sha256(
                _f32_bytes(prediction)
            ).hexdigest(),
        }
        if gates["passed"]
        else None
    )
    result = {
        "repetition": repetition,
        "feature_sha256": feature_hashes,
        "starter_self_rate": {
            "update": float(update_starter.mean()),
            "control": float(control_starter.mean()),
        },
        "baselines": baselines.as_dict(),
        "fit": fit,
        "control": {"macro": macro, "micro": micro},
        "gates": gates,
        "selected": selected,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del update_features, control_features, prediction
    torch.cuda.empty_cache()
    return result, parameters, baselines


def _reproducible_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def _audit_once(
    *,
    corpus: MappedDemonstrationCorpus,
    partition: Mapping[str, object],
    labels: object,
    parameters: Mapping[str, np.ndarray],
    baselines: object,
    probe_started: float,
) -> dict[str, object]:
    features, starter = _extract_partition(
        corpus=corpus,
        rows=partition["rows"],
        labels=labels,
        partition="audit",
        repetition=1,
        probe_started=probe_started,
    )
    prediction = _predict(features, parameters)
    macro = evaluation_view(
        prediction,
        labels.target_return,
        labels.actor,
        labels.age,
        starter,
        partition["weights"],
        baselines,
    )
    micro = evaluation_view(
        prediction,
        labels.target_return,
        labels.actor,
        labels.age,
        starter,
        np.full(len(prediction), 1.0 / len(prediction), dtype=np.float64),
        baselines,
    )
    gates = {
        "macro": view_gates(macro, audit=True),
        "micro": view_gates(micro, audit=True),
    }
    gates["passed"] = bool(gates["macro"]["passed"] and gates["micro"]["passed"])
    return {
        "feature_sha256": _sha256_array(features),
        "prediction_sha256": hashlib.sha256(_f32_bytes(prediction)).hexdigest(),
        "starter_self_rate": float(starter.mean()),
        "macro": macro,
        "micro": micro,
        "gates": gates,
    }


def run_probe(*, output: Path) -> int:
    output = output.resolve()
    if output.exists():
        raise StructuredValueProbeError("structured value probe output exists")
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    started = time.monotonic()
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise StructuredValueProbeError("structured value probe requires CUDA")
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        if (
            _sha256_file(CORPUS_ROOT / "manifest.json")
            != EXPECTED_CORPUS_MANIFEST_FILE_SHA256
        ):
            raise StructuredValueProbeError("structured frozen corpus differs")
        _sealed_manifest(
            OUTCOME_ROOT / "manifest.json",
            EXPECTED_OUTCOME_MANIFEST_SHA256,
            EXPECTED_OUTCOME_MANIFEST_FILE_SHA256,
        )
        if load_material().get("material_sha256") != MATERIAL_SHA256:
            raise StructuredValueProbeError("structured material identity differs")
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
            for name in ("update", "control", "audit")
        }
        labels = {
            name: outcome.batch_rows(partition["rows"])
            for name, partition in partitions.items()
        }
        device = torch.device("cuda")
        runs = []
        parameters = []
        baselines = []
        for repetition in (1, 2):
            run, fitted, fitted_baselines = _run_once(
                repetition=repetition,
                corpus=corpus,
                partitions=partitions,
                labels=labels,
                device=device,
                probe_started=started,
            )
            runs.append(run)
            parameters.append(fitted)
            baselines.append(fitted_baselines)
        reproducible = _reproducible_view(runs[0]) == _reproducible_view(runs[1])
        parameter_bytes_match = all(
            _f32_bytes(parameters[0][key]) == _f32_bytes(parameters[1][key])
            for key in ("mean", "inverse_scale", "weight", "bias")
        )
        reproducible = bool(reproducible and parameter_bytes_match)
        audit = None
        audit_read = False
        if reproducible and runs[0]["selected"] is not None:
            audit = _audit_once(
                corpus=corpus,
                partition=partitions["audit"],
                labels=labels["audit"],
                parameters=parameters[0],
                baselines=baselines[0],
                probe_started=started,
            )
            audit_read = True
        if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
            raise StructuredValueProbeError(
                "structured value probe missed total deadline"
            )
    except Exception as error:
        failure = {
            "contract_id": CONTRACT_ID,
            "schema_version": 1,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise

    if not reproducible:
        verdict = "INVALID"
        reason = "two structured ridge repetitions were not bit-exact"
    elif runs[0]["selected"] is None:
        verdict = "NO-GO"
        reason = "structured ridge failed preregistered control gates"
    elif audit is None or not audit["gates"]["passed"]:
        verdict = "NO-GO"
        reason = "structured ridge failed preregistered audit confirmation"
    else:
        verdict = "GO"
        reason = "structured ridge passed control and audit"

    candidate_files = None
    if verdict == "GO":
        candidate_files = {}
        for key, filename in (
            ("mean", "feature_mean.f32"),
            ("inverse_scale", "feature_inverse_scale.f32"),
            ("weight", "value_weight.f32"),
            ("bias", "value_bias.f32"),
        ):
            payload = _f32_bytes(parameters[0][key])
            _write_bytes_once(output / filename, payload)
            candidate_files[key] = {
                "file": filename,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }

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
            "demonstration_manifest_sha256": (EXPECTED_DEMONSTRATION_MANIFEST_SHA256),
            "outcome_manifest_sha256": EXPECTED_OUTCOME_MANIFEST_SHA256,
            "material_sha256": MATERIAL_SHA256,
            "partition_reference_sha256": {
                name: partition["identity_sha256"]
                for name, partition in partitions.items()
            },
        },
        "feature_contract": feature_contract(),
        "isolation": {
            "replay_refetched": False,
            "policy_payload_modified": False,
            "event_history_read_by_projector": False,
            "expert_action_read": False,
            "legal_mask_read": False,
            "audit_labels_indexed": True,
            "audit_observation_feature_read_before_selection": False,
            "audit_model_outputs_read": audit_read,
            "self_play_terminal_returns_read": False,
            "one_step_value_read": False,
            "strength_roots_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
        },
        "config": {
            "feature_count": FEATURE_COUNT,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "statistics_batch_size": STATISTICS_BATCH_SIZE,
            "ridge_lambda": RIDGE_LAMBDA,
            "standard_deviation_floor": STANDARD_DEVIATION_FLOOR,
            "standardized_clip": STANDARDIZED_CLIP,
            "deployment_transform": "clip[-1,1]",
            "solver": "symmetric-positive-definite-cholesky",
            "partition_counts": EXPECTED_PARTITIONS,
            "group_weighting": "equal-total-weight-per-group",
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "total_deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "reproducible": reproducible,
        "parameter_bytes_match": parameter_bytes_match,
        "runs": runs,
        "audit": audit,
        "candidate_files": candidate_files,
        "runtime": {
            "elapsed_seconds": time.monotonic() - started,
            "snapshot": runtime_snapshot(),
            "peak_cuda_bytes": max(run["peak_cuda_bytes"] for run in runs),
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
        OSError,
        RuntimeError,
        StructuredOutcomeValueError,
        StructuredValueProbeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"structured value probe failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

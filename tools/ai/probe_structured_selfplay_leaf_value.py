#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.bundle import INFORMATION_STATE_SIZE  # noqa: E402
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
)
from tools.ai.neural_search.runtime import (  # noqa: E402
    configure_fp32_tf32,
    runtime_snapshot,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.structured_outcome_value import (  # noqa: E402
    FEATURE_CONTRACT_SHA256,
    FEATURE_COUNT,
    OBSERVATION_WIDTH,
    RIDGE_LAMBDA,
    STANDARD_DEVIATION_FLOOR,
    STANDARDIZED_CLIP,
    StructuredBaselines,
    evaluation_view,
    extract_structured_features,
    fit_structured_baselines,
)
from tools.ai.neural_search.structured_selfplay_value import (  # noqa: E402
    CALIBRATION_FOLDS,
    CONTRACT_ID,
    EXPECTED_PARTITION_COUNTS,
    EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256,
    EXPECTED_SELF_PLAY_SHA256,
    FEATURE_BATCH_SIZE,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GENERATIONS,
    REPORT_CONTRACT_ID,
    RUN_SEED,
    SCHEMA_VERSION,
    TOTAL_DEADLINE_SECONDS,
    PartitionSpan,
    StructuredSelfPlayValueError,
    calibrated_prediction,
    confirmation_gates,
    fit_public_age_scale,
    fit_structured_ridge,
    generation_partition_span,
    pair_mse_gain_summary,
    parameter_payload,
    predict_structured_ridge,
)


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
SELF_PLAY_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations"
)
PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
EXPECTED_PARENT_MANIFEST_FILE_SHA256 = (
    "3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61"
)
EXPECTED_PARENT_POLICY_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)


class StructuredSelfPlayValueProbeError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(value: object) -> str:
    array = np.asarray(value)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(array)).hexdigest()


def _write_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


def _write_bytes_once(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(payload)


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
        raise StructuredSelfPlayValueProbeError(
            "structured self-play value probe requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _sealed_manifest(path: Path, *, generation: int) -> dict[str, object]:
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
        or _sha256_file(path)
        != EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256[generation]
    ):
        raise StructuredSelfPlayValueProbeError(
            f"structured self-play generation {generation} manifest file differs"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("manifest_sha256") != EXPECTED_SELF_PLAY_SHA256[generation]
        or semantic_sha256(identity) != EXPECTED_SELF_PLAY_SHA256[generation]
    ):
        raise StructuredSelfPlayValueProbeError(
            f"structured self-play generation {generation} manifest identity differs"
        )
    return value


def _generation_root(generation: int) -> Path:
    return SELF_PLAY_ROOT / f"generation-{generation:06d}" / "self-play"


def _validate_data_file(root: Path, descriptor: Mapping[str, object]) -> Path:
    path = root / str(descriptor["file"])
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
        or path.stat().st_size != descriptor["bytes"]
        or _sha256_file(path) != descriptor["sha256"]
    ):
        raise StructuredSelfPlayValueProbeError(
            f"structured self-play data file differs: {path}"
        )
    return path


@dataclass
class MappedPartitionSpan:
    span: PartitionSpan
    information: np.memmap
    actor: np.memmap
    target: np.memmap


def _map_span(
    *, root: Path, manifest: Mapping[str, object], span: PartitionSpan
) -> MappedPartitionSpan:
    files = manifest["training_shard"]["files"]
    information_path = root / files["information_state"]["file"]
    actor_path = root / files["actor"]["file"]
    target_path = root / files["terminal_return"]["file"]
    information = np.memmap(
        information_path,
        dtype="<i2",
        mode="r",
        offset=span.row_start * INFORMATION_STATE_SIZE * 2,
        shape=(span.rows, INFORMATION_STATE_SIZE),
    )
    actor = np.memmap(
        actor_path,
        dtype="i1",
        mode="r",
        offset=span.row_start,
        shape=(span.rows,),
    )
    target = np.memmap(
        target_path,
        dtype="i1",
        mode="r",
        offset=span.row_start,
        shape=(span.rows,),
    )
    return MappedPartitionSpan(span, information, actor, target)


@dataclass
class ExtractedPartition:
    features: np.ndarray
    target: np.ndarray
    actor: np.ndarray
    age: np.ndarray
    starter_self: np.ndarray
    weights: np.ndarray
    generation: np.ndarray
    pair_index: np.ndarray
    fold: np.ndarray


def _extract_partition(
    *,
    mapped: Mapping[int, MappedPartitionSpan],
    partition: str,
    repetition: int,
    probe_started: float,
) -> ExtractedPartition:
    expected = EXPECTED_PARTITION_COUNTS[partition]
    total_rows = sum(item.span.rows for item in mapped.values())
    if total_rows != expected["rows"]:
        raise StructuredSelfPlayValueProbeError(
            f"structured self-play {partition} total rows differ"
        )
    features = np.empty((total_rows, FEATURE_COUNT), dtype=np.float32)
    target = np.empty(total_rows, dtype=np.float32)
    actor = np.empty(total_rows, dtype=np.int64)
    age = np.empty(total_rows, dtype=np.int64)
    starter_self = np.empty(total_rows, dtype=np.int64)
    weights = np.empty(total_rows, dtype=np.float64)
    generation_array = np.empty(total_rows, dtype=np.int64)
    pair_array = np.empty(total_rows, dtype=np.int64)
    fold = np.empty(total_rows, dtype=np.int64)
    pair_count = expected["pairs"]
    output_offset = 0
    first_progress = False
    pair_ordinal = 0
    for generation in GENERATIONS:
        item = mapped[generation]
        span = item.span
        local_weights = np.empty(span.rows, dtype=np.float64)
        local_pair = np.empty(span.rows, dtype=np.int64)
        local_fold = np.empty(span.rows, dtype=np.int64)
        local_cursor = 0
        generation_pair_ordinal: dict[int, int] = {}
        for game in span.games:
            relative_start = int(game["row_start"]) - span.row_start
            decisions = int(game["decisions"])
            if relative_start != local_cursor:
                raise StructuredSelfPlayValueProbeError(
                    f"structured self-play {partition} local span differs"
                )
            pair = int(game["pair_index"])
            if pair not in generation_pair_ordinal:
                generation_pair_ordinal[pair] = pair_ordinal
                pair_ordinal += 1
            row_weight = 1.0 / (pair_count * 2.0 * decisions)
            game_slice = slice(relative_start, relative_start + decisions)
            local_weights[game_slice] = row_weight
            local_pair[game_slice] = generation_pair_ordinal[pair]
            local_fold[game_slice] = pair % CALIBRATION_FOLDS
            local_cursor += decisions
        if local_cursor != span.rows:
            raise StructuredSelfPlayValueProbeError(
                f"structured self-play {partition} mapped span differs"
            )
        for local in range(0, span.rows, FEATURE_BATCH_SIZE):
            count = min(FEATURE_BATCH_SIZE, span.rows - local)
            source = slice(local, local + count)
            stop = output_offset + count
            information = np.asarray(
                item.information[source, :OBSERVATION_WIDTH], dtype=np.float32
            )
            batch_actor = np.asarray(item.actor[source], dtype=np.int64)
            batch_age = np.asarray(information[:, 6], dtype=np.int64)
            batch_features, batch_starter = extract_structured_features(
                information, batch_actor, batch_age
            )
            features[output_offset:stop] = batch_features
            target[output_offset:stop] = np.asarray(
                item.target[source], dtype=np.float32
            )
            actor[output_offset:stop] = batch_actor
            age[output_offset:stop] = batch_age
            starter_self[output_offset:stop] = batch_starter
            weights[output_offset:stop] = local_weights[source]
            generation_array[output_offset:stop] = generation
            pair_array[output_offset:stop] = local_pair[source]
            fold[output_offset:stop] = local_fold[source]
            output_offset = stop
            if not first_progress:
                elapsed = time.monotonic() - probe_started
                print(
                    json.dumps(
                        {
                            "progress": "structured_selfplay_features",
                            "partition": partition,
                            "repetition": repetition,
                            "rows": count,
                            "elapsed_seconds": elapsed,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                if repetition == 1 and elapsed > FIRST_PROGRESS_DEADLINE_SECONDS:
                    raise StructuredSelfPlayValueProbeError(
                        "structured self-play value missed first progress deadline"
                    )
                first_progress = True
    if (
        output_offset != total_rows
        or pair_ordinal != pair_count
        or not np.array_equal(np.unique(pair_array), np.arange(pair_count))
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise StructuredSelfPlayValueProbeError(
            f"structured self-play {partition} extracted arrays differ"
        )
    return ExtractedPartition(
        features,
        target,
        actor,
        age,
        starter_self,
        weights,
        generation_array,
        pair_array,
        fold,
    )


def _compact_view(view: Mapping[str, object]) -> dict[str, object]:
    return json.loads(json.dumps(view, sort_keys=True))


def _run_update_once(
    *,
    repetition: int,
    mapped: Mapping[int, MappedPartitionSpan],
    device: torch.device,
    probe_started: float,
) -> tuple[
    dict[str, object], dict[str, np.ndarray], np.ndarray, StructuredBaselines
]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    data = _extract_partition(
        mapped=mapped,
        partition="update",
        repetition=repetition,
        probe_started=probe_started,
    )
    feature_sha256 = _sha256_array(data.features)
    label_sha256 = {
        "target": _sha256_array(data.target.astype("<f4", copy=False)),
        "actor": _sha256_array(data.actor.astype("<i8", copy=False)),
        "age": _sha256_array(data.age.astype("<i8", copy=False)),
        "starter_self": _sha256_array(
            data.starter_self.astype("<i8", copy=False)
        ),
        "weights": _sha256_array(data.weights.astype("<f8", copy=False)),
        "pair_index": _sha256_array(
            data.pair_index.astype("<i8", copy=False)
        ),
    }
    oof_prediction = np.empty(len(data.target), dtype="<f4")
    fold_fit = []
    for fold_id in range(CALIBRATION_FOLDS):
        training = data.fold != fold_id
        heldout = ~training
        training_weights = data.weights[training].copy()
        training_weights /= training_weights.sum()
        parameters, metadata = fit_structured_ridge(
            features=data.features[training],
            target=data.target[training],
            weights=training_weights,
            device=device,
        )
        oof_prediction[heldout] = predict_structured_ridge(
            data.features[heldout], parameters
        )
        fold_fit.append(
            {
                "fold": fold_id,
                "training_rows": int(training.sum()),
                "heldout_rows": int(heldout.sum()),
                **metadata,
            }
        )
        del parameters
    age_scale = fit_public_age_scale(
        prediction=oof_prediction,
        target=data.target,
        age=data.age,
        weights=data.weights,
    )
    parameters, final_fit = fit_structured_ridge(
        features=data.features,
        target=data.target,
        weights=data.weights,
        device=device,
    )
    raw_update = predict_structured_ridge(data.features, parameters)
    calibrated_update = calibrated_prediction(raw_update, data.age, age_scale)
    calibrated_oof = calibrated_prediction(oof_prediction, data.age, age_scale)
    baselines = fit_structured_baselines(
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        data.weights,
    )
    oof_view = evaluation_view(
        calibrated_oof,
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        data.weights,
        baselines,
    )
    update_view = evaluation_view(
        calibrated_update,
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        data.weights,
        baselines,
    )
    payload = parameter_payload(parameters, age_scale)
    result = {
        "repetition": repetition,
        "feature_sha256": feature_sha256,
        "label_sha256": label_sha256,
        "fold_fit": fold_fit,
        "oof_prediction_sha256": _sha256_array(oof_prediction),
        "age_scale": [float(value) for value in age_scale],
        "age_scale_sha256": _sha256_array(age_scale),
        "final_fit": final_fit,
        "final_raw_update_prediction_sha256": _sha256_array(raw_update),
        "final_calibrated_update_prediction_sha256": _sha256_array(
            calibrated_update
        ),
        "parameter_payload_sha256": hashlib.sha256(payload).hexdigest(),
        "parameter_payload_bytes": len(payload),
        "baselines": baselines.as_dict(),
        "oof": _compact_view(oof_view),
        "update": _compact_view(update_view),
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del data, oof_prediction, raw_update, calibrated_update, calibrated_oof
    torch.cuda.empty_cache()
    return result, parameters, age_scale, baselines


def _reproducible_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def _audit_once(
    *,
    mapped: Mapping[int, MappedPartitionSpan],
    parameters: Mapping[str, np.ndarray],
    age_scale: np.ndarray,
    baselines: StructuredBaselines,
    probe_started: float,
) -> dict[str, object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    data = _extract_partition(
        mapped=mapped,
        partition="audit",
        repetition=1,
        probe_started=probe_started,
    )
    raw = predict_structured_ridge(data.features, parameters)
    prediction = calibrated_prediction(raw, data.age, age_scale)
    macro = evaluation_view(
        prediction,
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        data.weights,
        baselines,
    )
    micro_weights = np.full(
        len(data.target), 1.0 / len(data.target), dtype=np.float64
    )
    micro = evaluation_view(
        prediction,
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        micro_weights,
        baselines,
    )
    zero_macro = evaluation_view(
        np.zeros_like(prediction),
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        data.weights,
        baselines,
    )
    generations = {}
    for generation in GENERATIONS:
        selected = data.generation == generation
        generations[str(generation)] = evaluation_view(
            prediction[selected],
            data.target[selected],
            data.actor[selected],
            data.age[selected],
            data.starter_self[selected],
            data.weights[selected],
            baselines,
        )
    pair_gain = pair_mse_gain_summary(
        prediction=prediction,
        target=data.target,
        actor=data.actor,
        age=data.age,
        starter_self=data.starter_self,
        weights=data.weights,
        pair_index=data.pair_index,
        baselines=baselines,
    )
    integrity = {
        "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
        "feature_sha256": _sha256_array(data.features),
        "raw_prediction_sha256": _sha256_array(raw),
        "prediction_sha256": _sha256_array(prediction),
        "parameter_payload_sha256": hashlib.sha256(
            parameter_payload(parameters, age_scale)
        ).hexdigest(),
        "rows": len(data.target),
        "pairs": len(np.unique(data.pair_index)),
        "weights_sum": float(data.weights.sum()),
        "finite": bool(np.all(np.isfinite(prediction))),
        "bounded": bool(np.all((prediction >= -1.0) & (prediction <= 1.0))),
    }
    integrity["passed"] = bool(
        integrity["feature_contract_sha256"]
        == "3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e"
        and integrity["rows"] == EXPECTED_PARTITION_COUNTS["audit"]["rows"]
        and integrity["pairs"] == EXPECTED_PARTITION_COUNTS["audit"]["pairs"]
        and abs(integrity["weights_sum"] - 1.0) <= 1e-12
        and integrity["finite"]
        and integrity["bounded"]
    )
    gates = confirmation_gates(
        macro=macro,
        micro=micro,
        generations=generations,
        pair_gain=pair_gain,
        integrity=integrity["passed"],
    )
    result = {
        "feature_sha256": integrity["feature_sha256"],
        "raw_prediction_sha256": integrity["raw_prediction_sha256"],
        "prediction_sha256": integrity["prediction_sha256"],
        "macro": macro,
        "micro": micro,
        "zero_macro": zero_macro,
        "generations": generations,
        "pair_mse_gain": pair_gain,
        "integrity": integrity,
        "gates": gates,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del data, raw, prediction
    torch.cuda.empty_cache()
    return result


def run_probe(*, output: Path) -> int:
    output = output.resolve()
    if output.exists():
        raise StructuredSelfPlayValueProbeError(
            "structured self-play value output exists"
        )
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    started = time.monotonic()
    audit_read = False
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise StructuredSelfPlayValueProbeError(
                "structured self-play value probe requires CUDA"
            )
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        configure_fp32_tf32()
        if (
            _sha256_file(PARENT_BUNDLE / "manifest.json")
            != EXPECTED_PARENT_MANIFEST_FILE_SHA256
            or _sha256_file(PARENT_BUNDLE / "policy.ts")
            != EXPECTED_PARENT_POLICY_SHA256
        ):
            raise StructuredSelfPlayValueProbeError(
                "structured self-play value parent binding differs"
            )
        manifests = {}
        spans = {"update": {}, "audit": {}}
        data_descriptors = {}
        for generation in GENERATIONS:
            root = _generation_root(generation)
            manifest = _sealed_manifest(root / "manifest.json", generation=generation)
            manifests[generation] = manifest
            for partition in ("update", "audit"):
                spans[partition][generation] = generation_partition_span(
                    manifest, generation=generation, partition=partition
                )
            files = manifest["training_shard"]["files"]
            data_descriptors[generation] = {}
            for name in ("information_state", "actor", "terminal_return"):
                _validate_data_file(root, files[name])
                data_descriptors[generation][name] = dict(files[name])
        update_mapped = {
            generation: _map_span(
                root=_generation_root(generation),
                manifest=manifests[generation],
                span=spans["update"][generation],
            )
            for generation in GENERATIONS
        }
        device = torch.device("cuda")
        runs = []
        parameter_sets = []
        age_scales = []
        baseline_sets = []
        for repetition in (1, 2):
            run, parameters, age_scale, baselines = _run_update_once(
                repetition=repetition,
                mapped=update_mapped,
                device=device,
                probe_started=started,
            )
            runs.append(run)
            parameter_sets.append(parameters)
            age_scales.append(age_scale)
            baseline_sets.append(baselines)
        payloads = [
            parameter_payload(parameters, age_scale)
            for parameters, age_scale in zip(parameter_sets, age_scales)
        ]
        parameter_bytes_match = payloads[0] == payloads[1]
        reproducible = bool(
            parameter_bytes_match
            and _reproducible_view(runs[0]) == _reproducible_view(runs[1])
        )
        audit = None
        if reproducible:
            audit_mapped = {
                generation: _map_span(
                    root=_generation_root(generation),
                    manifest=manifests[generation],
                    span=spans["audit"][generation],
                )
                for generation in GENERATIONS
            }
            audit_read = True
            audit = _audit_once(
                mapped=audit_mapped,
                parameters=parameter_sets[0],
                age_scale=age_scales[0],
                baselines=baseline_sets[0],
                probe_started=started,
            )
        if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
            raise StructuredSelfPlayValueProbeError(
                "structured self-play value probe missed total deadline"
            )
    except Exception as error:
        failure = {
            "contract_id": CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            "error_type": type(error).__name__,
            "error": str(error),
            "audit_payload_read": audit_read,
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise

    if not reproducible:
        verdict = "INVALID"
        reason = "two update repetitions were not bit-exact"
    elif audit is None:
        verdict = "INVALID"
        reason = "audit was not evaluated after candidate lock"
    elif not audit["gates"]["passed"]:
        verdict = "NO-GO"
        reason = "structured self-play value failed preregistered audit gates"
    else:
        verdict = "GO"
        reason = "structured self-play value passed preregistered audit gates"

    candidate_files = None
    if verdict == "GO":
        payload = payloads[0]
        _write_bytes_once(output / "structured_value.f32", payload)
        candidate_files = {
            "structured_value": {
                "file": "structured_value.f32",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        }
    peak_cuda = max(run["peak_cuda_bytes"] for run in runs)
    if audit is not None:
        peak_cuda = max(peak_cuda, audit["peak_cuda_bytes"])
    report: dict[str, object] = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        **source,
        "runtime_identity": {
            "image": PINNED_IMAGE,
            "image_id": PINNED_IMAGE_ID,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
            "cudnn_conv_fp32_precision": (
                torch.backends.cudnn.conv.fp32_precision
            ),
        },
        "inputs": {
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
            "frozen_value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
            "parent_manifest_file_sha256": EXPECTED_PARENT_MANIFEST_FILE_SHA256,
            "parent_policy_sha256": EXPECTED_PARENT_POLICY_SHA256,
            "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
            "self_play_manifest_sha256": EXPECTED_SELF_PLAY_SHA256,
            "self_play_manifest_file_sha256": (
                EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256
            ),
            "partition_identity_sha256": {
                partition: {
                    str(generation): spans[partition][generation].identity_sha256
                    for generation in GENERATIONS
                }
                for partition in ("update", "audit")
            },
            "data_descriptors": data_descriptors,
        },
        "isolation": {
            "replay_refetched": False,
            "self_play_generated": False,
            "development_control_read_in_formal": False,
            "audit_rows_indexed_before_candidate_lock": False,
            "audit_payload_read_after_candidate_lock": audit_read,
            "strength_roots_read": False,
            "recovery_supervised_heldout_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
        },
        "config": {
            "run_seed": RUN_SEED,
            "feature_count": FEATURE_COUNT,
            "observation_width": OBSERVATION_WIDTH,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "ridge_lambda": RIDGE_LAMBDA,
            "standard_deviation_floor": STANDARD_DEVIATION_FLOOR,
            "standardized_clip": STANDARDIZED_CLIP,
            "calibration_folds": CALIBRATION_FOLDS,
            "fold_assignment": "pair_index_mod_5",
            "age_scale": "OOF weighted least-squares clipped to [0,1]",
            "partition_counts": EXPECTED_PARTITION_COUNTS,
            "weighting": (
                "generation/pair equal; games within pair equal; rows within game equal"
            ),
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
        OSError,
        RuntimeError,
        StructuredSelfPlayValueError,
        StructuredSelfPlayValueProbeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"structured self-play value probe failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

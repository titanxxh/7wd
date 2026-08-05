#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from tools.ai.neural_search.current_parent_on_policy_value import (  # noqa: E402
    CALIBRATION_FOLDS,
    CONTRACT_ID,
    CONTROL_PAIRS,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    REPORT_CONTRACT_ID,
    SCHEMA_VERSION,
    TOTAL_DEADLINE_SECONDS,
    UPDATE_PAIRS,
    stage_a_gates,
)
from tools.ai.neural_search.on_policy_value_collection import (  # noqa: E402
    ACTOR_COUNT,
    COLLECTIONS,
    CONTRACT_ID as COLLECTION_CONTRACT_ID,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_POLICY_SHA256,
    EXPECTED_RUNNER_SHA256,
    RUN_SEED,
    root_collision_proof,
    root_schedule,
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
    FEATURE_BATCH_SIZE,
    calibrated_prediction,
    fit_public_age_scale,
    fit_structured_ridge,
    pair_mse_gain_summary,
    parameter_payload,
    predict_structured_ridge,
)


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
COLLECTION_ROOT = ROOT / (
    "artifacts/ai-training/rapid-v27-current-parent-on-policy-value/stage-a-v1"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v27-current-parent-on-policy-value/"
    "stage-a-probe-v1"
)


class CurrentParentOnPolicyValueProbeError(RuntimeError):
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
        raise CurrentParentOnPolicyValueProbeError(
            "current-parent value probe requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _load_manifest() -> tuple[dict[str, object], str]:
    path = COLLECTION_ROOT / "manifest.json"
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise CurrentParentOnPolicyValueProbeError(
            "current-parent value collection manifest is missing or exposed"
        )
    file_hash = _sha256_file(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    claimed = manifest.get("manifest_sha256")
    identity = {
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    }
    collision = root_collision_proof()
    if (
        claimed != semantic_sha256(identity)
        or manifest.get("contract_id") != COLLECTION_CONTRACT_ID
        or manifest.get("schema_version") != 1
        or manifest.get("collection") != "stage-a"
        or manifest.get("collection_token") != COLLECTIONS["stage-a"]["token"]
        or manifest.get("run_seed") != RUN_SEED
        or manifest.get("source_bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or manifest.get("source_policy_sha256")
        != EXPECTED_PARENT_POLICY_SHA256
        or manifest.get("runner_sha256") != EXPECTED_RUNNER_SHA256
        or manifest.get("root_collision_proof", {}).get("proof_sha256")
        != collision["proof_sha256"]
        or manifest.get("execution", {}).get("actor_count") != ACTOR_COUNT
        or manifest.get("execution", {}).get("use_bfloat16") is not False
        or manifest.get("execution", {}).get("resource_gates", {}).get("passed")
        is not True
        or manifest.get("admission", {}).get("complete") is not True
        or manifest.get("admission", {}).get("games")
        != COLLECTIONS["stage-a"]["games"]
        or manifest.get("admission", {}).get("pairs")
        != COLLECTIONS["stage-a"]["pairs"]
    ):
        raise CurrentParentOnPolicyValueProbeError(
            "current-parent value collection identity differs"
        )
    expected_schedule = root_schedule("stage-a")
    actual_schedule = tuple(
        (int(game["pair_index"]), int(game["seat_swap"]), int(game["root_seed"]))
        for game in sorted(
            manifest["training_shard"]["games"],
            key=lambda game: int(game["row_start"]),
        )
    )
    if actual_schedule != expected_schedule:
        raise CurrentParentOnPolicyValueProbeError(
            "current-parent value collection schedule differs"
        )
    return manifest, file_hash


@dataclass(frozen=True)
class Span:
    partition: str
    row_start: int
    rows: int
    pairs: int
    games: tuple[Mapping[str, object], ...]
    identity_sha256: str


def _partition_span(
    manifest: Mapping[str, object], *, partition: str
) -> Span:
    if partition == "update":
        lower, upper = 0, UPDATE_PAIRS
    elif partition == "control":
        lower, upper = UPDATE_PAIRS, UPDATE_PAIRS + CONTROL_PAIRS
    else:
        raise CurrentParentOnPolicyValueProbeError(
            "current-parent value partition is invalid"
        )
    selected = tuple(
        sorted(
            (
                {
                    "pair_index": int(game["pair_index"]),
                    "seat_swap": int(game["seat_swap"]),
                    "root_seed": int(game["root_seed"]),
                    "row_start": int(game["row_start"]),
                    "decisions": int(game["decisions"]),
                }
                for game in manifest["training_shard"]["games"]
                if lower <= int(game["pair_index"]) < upper
            ),
            key=lambda game: game["row_start"],
        )
    )
    pairs = upper - lower
    if len(selected) != pairs * 2:
        raise CurrentParentOnPolicyValueProbeError(
            f"current-parent value {partition} game count differs"
        )
    cursor = selected[0]["row_start"]
    for pair in range(lower, upper):
        pair_games = [game for game in selected if game["pair_index"] == pair]
        if (
            [game["seat_swap"] for game in pair_games] != [0, 1]
            or len({game["root_seed"] for game in pair_games}) != 1
        ):
            raise CurrentParentOnPolicyValueProbeError(
                f"current-parent value {partition} pair differs"
            )
    for game in selected:
        if game["row_start"] != cursor or game["decisions"] < 1:
            raise CurrentParentOnPolicyValueProbeError(
                f"current-parent value {partition} row span differs"
            )
        cursor += game["decisions"]
    identity = {
        "partition": partition,
        "pair_bounds": [lower, upper],
        "row_start": selected[0]["row_start"],
        "rows": cursor - selected[0]["row_start"],
        "games": selected,
    }
    return Span(
        partition=partition,
        row_start=identity["row_start"],
        rows=identity["rows"],
        pairs=pairs,
        games=selected,
        identity_sha256=semantic_sha256(identity),
    )


@dataclass
class MappedSpan:
    span: Span
    information: np.memmap
    actor: np.memmap
    target: np.memmap


def _map_span(manifest: Mapping[str, object], span: Span) -> MappedSpan:
    files = manifest["training_shard"]["files"]
    paths = {}
    for name in ("information_state", "actor", "terminal_return"):
        descriptor = files[name]
        path = COLLECTION_ROOT / descriptor["file"]
        if (
            not path.is_file()
            or path.is_symlink()
            or stat.S_IMODE(path.stat().st_mode) != 0o600
            or path.stat().st_size != descriptor["bytes"]
            or _sha256_file(path) != descriptor["sha256"]
        ):
            raise CurrentParentOnPolicyValueProbeError(
                f"current-parent value data file differs: {path}"
            )
        paths[name] = path
    information = np.memmap(
        paths["information_state"],
        dtype="<i2",
        mode="r",
        offset=span.row_start * INFORMATION_STATE_SIZE * 2,
        shape=(span.rows, INFORMATION_STATE_SIZE),
    )
    actor = np.memmap(
        paths["actor"],
        dtype="i1",
        mode="r",
        offset=span.row_start,
        shape=(span.rows,),
    )
    target = np.memmap(
        paths["terminal_return"],
        dtype="i1",
        mode="r",
        offset=span.row_start,
        shape=(span.rows,),
    )
    return MappedSpan(span, information, actor, target)


@dataclass
class Extracted:
    features: np.ndarray
    target: np.ndarray
    actor: np.ndarray
    age: np.ndarray
    starter_self: np.ndarray
    weights: np.ndarray
    pair_index: np.ndarray
    fold: np.ndarray


def _extract(
    *, mapped: MappedSpan, repetition: int, probe_started: float
) -> Extracted:
    span = mapped.span
    features = np.empty((span.rows, FEATURE_COUNT), dtype=np.float32)
    target = np.asarray(mapped.target, dtype=np.float32).copy()
    actor = np.asarray(mapped.actor, dtype=np.int64).copy()
    age = np.empty(span.rows, dtype=np.int64)
    starter_self = np.empty(span.rows, dtype=np.int64)
    weights = np.empty(span.rows, dtype=np.float64)
    pair_index = np.empty(span.rows, dtype=np.int64)
    fold = np.empty(span.rows, dtype=np.int64)
    cursor = 0
    pair_ordinal = {}
    for game in span.games:
        relative = int(game["row_start"]) - span.row_start
        decisions = int(game["decisions"])
        if relative != cursor:
            raise CurrentParentOnPolicyValueProbeError(
                f"current-parent value {span.partition} local rows differ"
            )
        pair = int(game["pair_index"])
        if pair not in pair_ordinal:
            pair_ordinal[pair] = len(pair_ordinal)
        selected = slice(relative, relative + decisions)
        weights[selected] = 1.0 / (span.pairs * 2.0 * decisions)
        pair_index[selected] = pair_ordinal[pair]
        fold[selected] = pair % CALIBRATION_FOLDS
        cursor += decisions
    if cursor != span.rows:
        raise CurrentParentOnPolicyValueProbeError(
            f"current-parent value {span.partition} span differs"
        )
    first_progress = False
    for offset in range(0, span.rows, FEATURE_BATCH_SIZE):
        stop = min(offset + FEATURE_BATCH_SIZE, span.rows)
        information = np.asarray(
            mapped.information[offset:stop, :OBSERVATION_WIDTH],
            dtype=np.float32,
        )
        batch_age = np.asarray(information[:, 6], dtype=np.int64)
        batch_features, batch_starter = extract_structured_features(
            information, actor[offset:stop], batch_age
        )
        features[offset:stop] = batch_features
        age[offset:stop] = batch_age
        starter_self[offset:stop] = batch_starter
        if not first_progress:
            elapsed = time.monotonic() - probe_started
            print(
                json.dumps(
                    {
                        "progress": "rapid-v27-stage-a-features",
                        "partition": span.partition,
                        "repetition": repetition,
                        "rows": stop - offset,
                        "elapsed_seconds": elapsed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if repetition == 1 and elapsed > FIRST_PROGRESS_DEADLINE_SECONDS:
                raise CurrentParentOnPolicyValueProbeError(
                    "current-parent value missed first progress deadline"
                )
            first_progress = True
    if (
        not np.all(np.isin(target, (-1.0, 1.0)))
        or not math.isclose(float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
        or not np.array_equal(np.unique(pair_index), np.arange(span.pairs))
    ):
        raise CurrentParentOnPolicyValueProbeError(
            f"current-parent value {span.partition} extracted arrays differ"
        )
    return Extracted(
        features, target, actor, age, starter_self, weights, pair_index, fold
    )


def _run_update_once(
    *,
    repetition: int,
    mapped: MappedSpan,
    device: torch.device,
    probe_started: float,
) -> tuple[dict[str, object], dict[str, np.ndarray], np.ndarray, StructuredBaselines]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    data = _extract(
        mapped=mapped, repetition=repetition, probe_started=probe_started
    )
    oof = np.empty(len(data.target), dtype="<f4")
    folds = []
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
        oof[heldout] = predict_structured_ridge(
            data.features[heldout], parameters
        )
        folds.append(
            {
                "fold": fold_id,
                "training_rows": int(training.sum()),
                "heldout_rows": int(heldout.sum()),
                **metadata,
            }
        )
    age_scale = fit_public_age_scale(
        prediction=oof,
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
    update_prediction = calibrated_prediction(
        predict_structured_ridge(data.features, parameters),
        data.age,
        age_scale,
    )
    oof_calibrated = calibrated_prediction(oof, data.age, age_scale)
    baselines = fit_structured_baselines(
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        data.weights,
    )
    run = {
        "repetition": repetition,
        "feature_sha256": _sha256_array(data.features),
        "target_sha256": _sha256_array(data.target),
        "weights_sha256": _sha256_array(data.weights),
        "fold_fit": folds,
        "oof_prediction_sha256": _sha256_array(oof),
        "age_scale": [float(value) for value in age_scale],
        "age_scale_sha256": _sha256_array(age_scale),
        "final_fit": final_fit,
        "update_prediction_sha256": _sha256_array(update_prediction),
        "parameter_payload_sha256": hashlib.sha256(
            parameter_payload(parameters, age_scale)
        ).hexdigest(),
        "baselines": baselines.as_dict(),
        "oof": evaluation_view(
            oof_calibrated,
            data.target,
            data.actor,
            data.age,
            data.starter_self,
            data.weights,
            baselines,
        ),
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del data, oof, oof_calibrated, update_prediction
    torch.cuda.empty_cache()
    return run, parameters, age_scale, baselines


def _reproducible_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def _control_once(
    *,
    mapped: MappedSpan,
    parameters: Mapping[str, np.ndarray],
    age_scale: np.ndarray,
    baselines: StructuredBaselines,
    probe_started: float,
) -> dict[str, object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    data = _extract(mapped=mapped, repetition=1, probe_started=probe_started)
    prediction = calibrated_prediction(
        predict_structured_ridge(data.features, parameters), data.age, age_scale
    )
    macro = evaluation_view(
        prediction,
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        data.weights,
        baselines,
    )
    micro = evaluation_view(
        prediction,
        data.target,
        data.actor,
        data.age,
        data.starter_self,
        np.full(len(data.target), 1.0 / len(data.target), dtype=np.float64),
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
        "prediction_sha256": _sha256_array(prediction),
        "rows": len(data.target),
        "pairs": len(np.unique(data.pair_index)),
        "weights_sum": float(data.weights.sum()),
        "finite": bool(np.all(np.isfinite(prediction))),
        "bounded": bool(np.all((prediction >= -1.0) & (prediction <= 1.0))),
    }
    integrity["passed"] = bool(
        integrity["feature_contract_sha256"]
        == "3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e"
        and integrity["pairs"] == CONTROL_PAIRS
        and abs(integrity["weights_sum"] - 1.0) <= 1e-12
        and integrity["finite"]
        and integrity["bounded"]
    )
    gates = stage_a_gates(
        macro=macro,
        micro=micro,
        pair_gain=pair_gain,
        integrity=integrity["passed"],
    )
    result = {
        "macro": macro,
        "micro": micro,
        "pair_mse_gain": pair_gain,
        "integrity": integrity,
        "gates": gates,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del data, prediction
    torch.cuda.empty_cache()
    return result


def run_probe(*, output: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise CurrentParentOnPolicyValueProbeError(
            "current-parent value probe output differs from preregistration"
        )
    if output.exists():
        raise CurrentParentOnPolicyValueProbeError(
            "current-parent value probe output exists"
        )
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    started = time.monotonic()
    control_read = False
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise CurrentParentOnPolicyValueProbeError(
                "current-parent value probe requires CUDA"
            )
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        configure_fp32_tf32()
        manifest, manifest_file_sha256 = _load_manifest()
        if (
            manifest.get("clean_worktree") is not True
            or manifest.get("source_commit") != source["source_commit"]
        ):
            raise CurrentParentOnPolicyValueProbeError(
                "current-parent value collection source differs from probe source"
            )
        update_span = _partition_span(manifest, partition="update")
        control_span = _partition_span(manifest, partition="control")
        update_mapped = _map_span(manifest, update_span)
        device = torch.device("cuda")
        runs = []
        parameter_sets = []
        scales = []
        baseline_sets = []
        for repetition in (1, 2):
            run, parameters, scale, baselines = _run_update_once(
                repetition=repetition,
                mapped=update_mapped,
                device=device,
                probe_started=started,
            )
            runs.append(run)
            parameter_sets.append(parameters)
            scales.append(scale)
            baseline_sets.append(baselines)
        payloads = [
            parameter_payload(parameters, scale)
            for parameters, scale in zip(parameter_sets, scales)
        ]
        parameter_bytes_match = payloads[0] == payloads[1]
        reproducible = bool(
            parameter_bytes_match
            and _reproducible_view(runs[0]) == _reproducible_view(runs[1])
        )
        control = None
        if reproducible:
            control_read = True
            control = _control_once(
                mapped=_map_span(manifest, control_span),
                parameters=parameter_sets[0],
                age_scale=scales[0],
                baselines=baseline_sets[0],
                probe_started=started,
            )
        if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
            raise CurrentParentOnPolicyValueProbeError(
                "current-parent value probe missed total deadline"
            )
    except Exception as error:
        failure = {
            "contract_id": CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            "error_type": type(error).__name__,
            "error": str(error),
            "control_read": control_read,
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise

    if not reproducible:
        verdict = "INVALID"
        reason = "two Stage A update repetitions were not bit-exact"
    elif control is None:
        verdict = "INVALID"
        reason = "Stage A control was not evaluated after endpoint lock"
    elif not control["gates"]["passed"]:
        verdict = "NO-GO"
        reason = "current-parent value failed Stage A development gates"
    else:
        verdict = "DEVELOPMENT-GO"
        reason = "current-parent value passed Stage A development gates"
    peak_cuda = max(run["peak_cuda_bytes"] for run in runs)
    if control is not None:
        peak_cuda = max(peak_cuda, control["peak_cuda_bytes"])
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
            "collection_manifest_sha256": manifest["manifest_sha256"],
            "collection_manifest_file_sha256": manifest_file_sha256,
            "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
            "update_partition_sha256": update_span.identity_sha256,
            "control_partition_sha256": control_span.identity_sha256,
        },
        "isolation": {
            "replay_refetched": False,
            "old_self_play_fit": False,
            "control_read_before_endpoint_lock": False,
            "control_read": control_read,
            "stage_b_generated": False,
            "strength_roots_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
        },
        "config": {
            "run_seed": RUN_SEED,
            "update_pairs": UPDATE_PAIRS,
            "control_pairs": CONTROL_PAIRS,
            "calibration_folds": CALIBRATION_FOLDS,
            "feature_count": FEATURE_COUNT,
            "ridge_lambda": RIDGE_LAMBDA,
            "standard_deviation_floor": STANDARD_DEVIATION_FLOOR,
            "standardized_clip": STANDARDIZED_CLIP,
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "total_deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "reproducible": reproducible,
        "parameter_bytes_match": parameter_bytes_match,
        "runs": runs,
        "control": control,
        "candidate_files": None,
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
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args(argv)
    try:
        return run_probe(output=arguments.output)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"current-parent on-policy value probe failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import stat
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


from tools.ai.neural_search.antithetic_ranked_value import (  # noqa: E402
    CONTRACT_ID,
    EXPECTED_PARTITION_COUNTS,
    EXPECTED_PARTITION_ROWS,
    FEATURE_BATCH_SIZE,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GENERATIONS,
    PARTITION_BOUNDS,
    REPORT_CONTRACT_ID,
    RUN_SEED,
    SCHEMA_VERSION,
    TOTAL_DEADLINE_SECONDS,
    AntitheticRankedValueError,
    RankedGame,
    RankedPartition,
    build_contrast_strata,
    canonical_sha256,
    combine_ranked_evaluations,
    development_gates,
    evaluate_ranked_partition,
    fit_ranked_endpoint,
    fit_v26_endpoint,
    ranked_prediction,
    reproducible_view,
    sha256_array,
    v26_prediction,
)
from tools.ai.neural_search.bundle import INFORMATION_STATE_SIZE  # noqa: E402
from tools.ai.neural_search.runtime import (  # noqa: E402
    configure_fp32_tf32,
    runtime_snapshot,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.structured_outcome_value import (  # noqa: E402
    FEATURE_CONTRACT_SHA256,
    FEATURE_COUNT,
    OBSERVATION_WIDTH,
    extract_structured_features,
)
from tools.ai.neural_search.structured_selfplay_value import (  # noqa: E402
    EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256,
    EXPECTED_SELF_PLAY_SHA256,
    EXPECTED_SOURCE_BUNDLES,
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
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_PARENT_MANIFEST_FILE_SHA256 = (
    "3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61"
)
EXPECTED_PARENT_POLICY_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v32-antithetic-ranked-leaf-value/development-v1"
)


class AntitheticRankedValueProbeError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_private_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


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
        raise AntitheticRankedValueProbeError(
            "ranked value development requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _generation_root(generation: int) -> Path:
    return SELF_PLAY_ROOT / f"generation-{generation:06d}" / "self-play"


def _sealed_manifest(generation: int) -> dict[str, object]:
    path = _generation_root(generation) / "manifest.json"
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
        or _sha256_file(path) != EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256[generation]
    ):
        raise AntitheticRankedValueProbeError(
            f"ranked value generation {generation} manifest file differs"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("manifest_sha256") != EXPECTED_SELF_PLAY_SHA256[generation]
        or semantic_sha256(identity) != EXPECTED_SELF_PLAY_SHA256[generation]
        or value.get("collection_generation") != generation
        or value.get("source_bundle_sha256") != EXPECTED_SOURCE_BUNDLES[generation]
        or value.get("admission", {}).get("games") != 256
    ):
        raise AntitheticRankedValueProbeError(
            f"ranked value generation {generation} manifest identity differs"
        )
    return value


def _validate_file(root: Path, descriptor: Mapping[str, object]) -> Path:
    path = root / str(descriptor.get("file"))
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
        or path.stat().st_size != descriptor.get("bytes")
        or _sha256_file(path) != descriptor.get("sha256")
    ):
        raise AntitheticRankedValueProbeError(
            f"ranked value data file differs: {path}"
        )
    return path


def _input_identity(manifests: Mapping[int, Mapping[str, object]]) -> dict[str, object]:
    parent_manifest = PARENT_BUNDLE / "manifest.json"
    parent_policy = PARENT_BUNDLE / "policy.ts"
    parent = json.loads(parent_manifest.read_text(encoding="utf-8"))
    if (
        _sha256_file(parent_manifest) != EXPECTED_PARENT_MANIFEST_FILE_SHA256
        or parent.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256
        or parent.get("model", {}).get("sha256") != EXPECTED_PARENT_POLICY_SHA256
        or _sha256_file(parent_policy) != EXPECTED_PARENT_POLICY_SHA256
        or FEATURE_CONTRACT_SHA256
        != "3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e"
    ):
        raise AntitheticRankedValueProbeError("ranked value parent/input binding differs")
    return {
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "parent_manifest_file_sha256": EXPECTED_PARENT_MANIFEST_FILE_SHA256,
        "parent_policy_sha256": EXPECTED_PARENT_POLICY_SHA256,
        "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
        "self_play": {
            str(generation): {
                "manifest_sha256": manifests[generation]["manifest_sha256"],
                "manifest_file_sha256": EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256[
                    generation
                ],
                "source_bundle_sha256": manifests[generation][
                    "source_bundle_sha256"
                ],
            }
            for generation in GENERATIONS
        },
    }


def _extract_partition(
    *,
    manifests: Mapping[int, Mapping[str, object]],
    partition: str,
    repetition: int,
    formal_started: float,
    progress_events: list[dict[str, object]],
) -> RankedPartition:
    expected = EXPECTED_PARTITION_COUNTS[partition]
    lower, upper = PARTITION_BOUNDS[partition]
    pairs_per_generation = upper - lower
    features = np.empty((expected["rows"], FEATURE_COUNT), dtype=np.float32)
    target = np.empty(expected["rows"], dtype=np.float32)
    actor = np.empty(expected["rows"], dtype=np.int64)
    age = np.empty(expected["rows"], dtype=np.int64)
    starter_self = np.empty(expected["rows"], dtype=np.int64)
    generation_array = np.empty(expected["rows"], dtype=np.int64)
    pair_index_array = np.empty(expected["rows"], dtype=np.int64)
    pair_key_array = np.empty(expected["rows"], dtype=np.int64)
    seat_swap_array = np.empty(expected["rows"], dtype=np.int8)
    weights = np.empty(expected["rows"], dtype=np.float64)
    output_games: list[RankedGame] = []
    output_offset = 0
    progress_printed = False
    for generation in GENERATIONS:
        root = _generation_root(generation)
        manifest = manifests[generation]
        shard = manifest["training_shard"]
        files = shard["files"]
        rows = int(shard["rows"])
        information = np.memmap(
            _validate_file(root, files["information_state"]),
            dtype="<i2",
            mode="r",
            shape=(rows, INFORMATION_STATE_SIZE),
        )
        mapped_actor = np.memmap(
            _validate_file(root, files["actor"]),
            dtype="i1",
            mode="r",
            shape=(rows,),
        )
        mapped_target = np.memmap(
            _validate_file(root, files["terminal_return"]),
            dtype="i1",
            mode="r",
            shape=(rows,),
        )
        shard_games = {
            (int(game["pair_index"]), int(game["seat_swap"])): game
            for game in shard["games"]
        }
        manifest_games = {
            (int(game["pair_index"]), int(game["seat_swap"])): game
            for game in manifest["games"]
        }
        expected_keys = {
            (pair_index, seat_swap)
            for pair_index in range(lower, upper)
            for seat_swap in (0, 1)
        }
        if not expected_keys <= set(shard_games) or not expected_keys <= set(
            manifest_games
        ):
            raise AntitheticRankedValueProbeError(
                f"ranked value {partition} pair coverage differs"
            )
        generation_start = output_offset
        for pair_index in range(lower, upper):
            for seat_swap in (0, 1):
                descriptor = shard_games[(pair_index, seat_swap)]
                source = manifest_games[(pair_index, seat_swap)]
                row_start = int(descriptor["row_start"])
                decisions = int(descriptor["decisions"])
                if (
                    decisions < 1
                    or int(source["root_seed"]) != int(descriptor["root_seed"])
                    or int(source["decisions"]) != decisions
                    or tuple(int(value) for value in source["returns"])
                    not in ((-1, 1), (1, -1))
                ):
                    raise AntitheticRankedValueProbeError(
                        f"ranked value {partition} game descriptor differs"
                    )
                source_slice = slice(row_start, row_start + decisions)
                destination = slice(output_offset, output_offset + decisions)
                game_actor = np.asarray(mapped_actor[source_slice], dtype=np.int64)
                game_target = np.asarray(mapped_target[source_slice], dtype=np.float32)
                game_information = np.asarray(
                    information[source_slice, :OBSERVATION_WIDTH], dtype=np.float32
                )
                game_age = np.asarray(game_information[:, 6], dtype=np.int64)
                game_features, game_starter = extract_structured_features(
                    game_information, game_actor, game_age
                )
                returns = tuple(int(value) for value in source["returns"])
                if not np.array_equal(
                    game_target, np.asarray(returns, dtype=np.float32)[game_actor]
                ):
                    raise AntitheticRankedValueProbeError(
                        f"ranked value {partition} terminal label differs"
                    )
                pair_key = (generation - 1) * 128 + pair_index
                features[destination] = game_features
                target[destination] = game_target
                actor[destination] = game_actor
                age[destination] = game_age
                starter_self[destination] = game_starter
                generation_array[destination] = generation
                pair_index_array[destination] = pair_index
                pair_key_array[destination] = pair_key
                seat_swap_array[destination] = seat_swap
                weights[destination] = 1.0 / (
                    len(GENERATIONS)
                    * pairs_per_generation
                    * 2.0
                    * decisions
                )
                output_games.append(
                    RankedGame(
                        generation=generation,
                        pair_index=pair_index,
                        pair_key=pair_key,
                        seat_swap=seat_swap,
                        row_start=output_offset,
                        decisions=decisions,
                        returns=returns,
                    )
                )
                output_offset += decisions
                if not progress_printed and output_offset - generation_start >= FEATURE_BATCH_SIZE:
                    elapsed = time.monotonic() - formal_started
                    print(
                        json.dumps(
                            {
                                "progress": "rapid-v32-features",
                                "partition": partition,
                                "repetition": repetition,
                                "rows": output_offset,
                                "elapsed_seconds": elapsed,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    progress_events.append(
                        {
                            "partition": partition,
                            "repetition": repetition,
                            "rows": output_offset,
                            "elapsed_seconds": elapsed,
                        }
                    )
                    if repetition == 1 and partition == "update" and elapsed >= FIRST_PROGRESS_DEADLINE_SECONDS:
                        raise AntitheticRankedValueProbeError(
                            "ranked value missed first progress deadline"
                        )
                    progress_printed = True
        generation_rows = output_offset - generation_start
        if generation_rows != EXPECTED_PARTITION_ROWS[partition][generation]:
            raise AntitheticRankedValueProbeError(
                f"ranked value {partition} generation {generation} rows differ"
            )
    if (
        output_offset != expected["rows"]
        or len(output_games) != expected["games"]
        or not math.isclose(float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise AntitheticRankedValueProbeError(
            f"ranked value {partition} extraction differs"
        )
    identity = {
        "partition": partition,
        "rows": len(target),
        "features_sha256": sha256_array(features),
        "target_sha256": sha256_array(target),
        "actor_sha256": sha256_array(actor),
        "age_sha256": sha256_array(age),
        "starter_self_sha256": sha256_array(starter_self),
        "generation_sha256": sha256_array(generation_array),
        "pair_index_sha256": sha256_array(pair_index_array),
        "pair_key_sha256": sha256_array(pair_key_array),
        "seat_swap_sha256": sha256_array(seat_swap_array),
        "weights_sha256": sha256_array(weights),
    }
    return RankedPartition(
        name=partition,
        features=features,
        target=target,
        actor=actor,
        age=age,
        starter_self=starter_self,
        generation=generation_array,
        pair_index=pair_index_array,
        pair_key=pair_key_array,
        seat_swap=seat_swap_array,
        weights=weights,
        games=tuple(output_games),
        identity_sha256=canonical_sha256(identity),
    )


def _run_once(
    *,
    repetition: int,
    manifests: Mapping[int, Mapping[str, object]],
    device: torch.device,
    formal_started: float,
) -> dict[str, object]:
    started = time.monotonic()
    progress_events: list[dict[str, object]] = []
    torch.cuda.reset_peak_memory_stats()
    update = _extract_partition(
        manifests=manifests,
        partition="update",
        repetition=repetition,
        formal_started=formal_started,
        progress_events=progress_events,
    )
    update_strata = build_contrast_strata(update)
    candidate_parameters, candidate_fit = fit_ranked_endpoint(
        update, update_strata, device
    )
    baseline_parameters, baseline_fit = fit_v26_endpoint(update, device)
    update_candidate = ranked_prediction(update, candidate_parameters)
    update_baseline = v26_prediction(update, baseline_parameters)
    partitions = {}
    arrays = {}
    partition_identity = {"update": update.identity_sha256}
    for name in ("control_a", "control_b"):
        data = _extract_partition(
            manifests=manifests,
            partition=name,
            repetition=repetition,
            formal_started=formal_started,
            progress_events=progress_events,
        )
        strata = build_contrast_strata(data)
        candidate = ranked_prediction(data, candidate_parameters)
        baseline = v26_prediction(data, baseline_parameters)
        partitions[name], arrays[name] = evaluate_ranked_partition(
            data, strata, candidate, baseline
        )
        partition_identity[name] = data.identity_sha256
    combined, _ = combine_ranked_evaluations(
        arrays["control_a"], arrays["control_b"]
    )
    return {
        "repetition": repetition,
        "recipe": {
            "run_seed": RUN_SEED,
            "rank_objective": "weighted_softplus_negative_margin_plus_0.5_l2",
            "rank_l2": 0.1,
            "newton_steps": 12,
            "phase_count": 4,
            "calibration_folds": 5,
        },
        "partitions": partition_identity,
        "update": {
            "discordant_roots": len({item.pair_key for item in update_strata}),
            "contrasts": len(update_strata),
            "candidate_fit": candidate_fit,
            "baseline_fit": baseline_fit,
            "candidate_prediction_sha256": sha256_array(update_candidate),
            "baseline_prediction_sha256": sha256_array(update_baseline),
        },
        "control_a": partitions["control_a"],
        "control_b": partitions["control_b"],
        "combined": combined,
        "progress_events": progress_events,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }


def run_development(*, output: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise AntitheticRankedValueProbeError(
            "ranked value output differs from preregistration"
        )
    if output.exists():
        raise AntitheticRankedValueProbeError("ranked value output exists")
    if not torch.cuda.is_available():
        raise AntitheticRankedValueProbeError("ranked value requires visible CUDA")
    source = _source_identity()
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise AntitheticRankedValueProbeError("stale ranked value build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    configure_fp32_tf32()
    manifests = {generation: _sealed_manifest(generation) for generation in GENERATIONS}
    inputs = _input_identity(manifests)
    device = torch.device("cuda")
    first = _run_once(
        repetition=1,
        manifests=manifests,
        device=device,
        formal_started=started,
    )
    torch.cuda.empty_cache()
    second = _run_once(
        repetition=2,
        manifests=manifests,
        device=device,
        formal_started=started,
    )
    reproducible = reproducible_view(first) == reproducible_view(second)
    integrity = bool(
        FEATURE_CONTRACT_SHA256
        == "3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e"
        and first["update"]["discordant_roots"] == 176
        and first["update"]["contrasts"] == 5_136
        and first["control_a"]["counts"]["discordant_pairs"] == 40
        and first["control_a"]["counts"]["contrasts"] == 1_201
        and first["control_b"]["counts"]["discordant_pairs"] == 37
        and first["control_b"]["counts"]["contrasts"] == 1_076
    )
    gates = development_gates(
        first["control_a"],
        first["control_b"],
        first["combined"],
        age_scale=first["update"]["candidate_fit"]["age_scale"],
        reproducible=reproducible,
        integrity=integrity,
    )
    elapsed = time.monotonic() - started
    if elapsed >= TOTAL_DEADLINE_SECONDS:
        raise AntitheticRankedValueProbeError("ranked value exceeded total deadline")
    verdict = "GO" if gates["passed"] else "NO-GO"
    report = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "mechanism_contract_id": CONTRACT_ID,
        **source,
        "verdict": verdict,
        "candidate_use": "formal-independent-audit-only" if verdict == "GO" else "forbidden",
        "selected": None,
        "runtime": {
            "image": PINNED_IMAGE,
            "image_id": PINNED_IMAGE_ID,
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
            "conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "snapshot": runtime_snapshot(),
        },
        "inputs": inputs,
        "repetitions": [first, second],
        "reproducible": reproducible,
        "integrity": integrity,
        "gates": gates,
        "first_progress_seconds": first["progress_events"][0]["elapsed_seconds"],
        "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
        "fresh_strength_roots_read": False,
        "forbidden_inputs_read": [],
        "elapsed_seconds": elapsed,
        "deadline_seconds": TOTAL_DEADLINE_SECONDS,
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_private_json_once(building / "report.json", report)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    os.rename(building, output)
    print(
        json.dumps(
            {
                "ok": True,
                "verdict": verdict,
                "output": str(output),
                "report_sha256": report["report_sha256"],
                "reproducible": reproducible,
                "elapsed_seconds": elapsed,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if verdict == "GO" else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the preregistered Rapid v32 ranked leaf-value development."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AntitheticRankedValueError, AntitheticRankedValueProbeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error

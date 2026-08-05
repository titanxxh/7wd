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
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.bundle import (  # noqa: E402
    ACTION_COUNT,
    INFORMATION_STATE_SIZE,
)
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.family_outcome_prior import (  # noqa: E402
    ACTIVE_FAMILY_COUNT,
    BISECTION_STEPS,
    BOOTSTRAP_REPLICATES,
    CONTRACT_ID,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    FISHER_RIDGE,
    MAXIMUM_SCALE,
    REPORT_CONTRACT_ID,
    TARGET_UPDATE_KL,
    TOTAL_DEADLINE_SECONDS,
    TOTAL_FAMILY_COUNT,
    FamilyOutcomePriorError,
    candidate_row_metrics,
    control_gates,
    evaluation_view,
    fit_age_actor_baseline,
    mean_parent_kl,
    natural_gradient_direction,
    outcome_residual,
    scale_to_trust_region,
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


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
CORPUS_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
OUTCOME_ROOT = ROOT / ("artifacts/ai-training/rapid-v22-human-outcome-value-index-v1")
EXPECTED_PARENT_MANIFEST_FILE_SHA256 = (
    "3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61"
)
EXPECTED_PARENT_POLICY_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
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
INFERENCE_BATCH_SIZE = 512


class FamilyPriorProbeError(RuntimeError):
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


def _f32_bytes(value: object) -> bytes:
    return np.asarray(value, dtype="<f4").tobytes(order="C")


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
        raise FamilyPriorProbeError("family prior probe requires clean source")
    return {"source_commit": commit, "clean_worktree": True}


def _sealed_manifest(path: Path, semantic: str, file_hash: str) -> dict:
    if _sha256_file(path) != file_hash:
        raise FamilyPriorProbeError(f"family prior manifest file differs: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("manifest_sha256") != semantic
        or semantic_sha256(identity) != semantic
    ):
        raise FamilyPriorProbeError(
            f"family prior manifest semantic identity differs: {path}"
        )
    return value


def _partition_rows(outcome: MappedOutcomeValueIndex, partition: str) -> dict:
    games = [
        game for game in outcome.manifest["games"] if game["partition"] == partition
    ]
    group_rows: dict[str, int] = {}
    group_order: list[str] = []
    for game in games:
        group_id = str(game["group_id"])
        if group_id not in group_rows:
            group_rows[group_id] = 0
            group_order.append(group_id)
        group_rows[group_id] += int(game["decisions"])
    group_to_index = {group: index for index, group in enumerate(group_order)}
    rows = []
    weights = []
    group_index = []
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
        group_index.append(np.full(decisions, group_to_index[group_id], dtype=np.int64))
    result_rows = np.concatenate(rows)
    result_weights = np.concatenate(weights)
    result_group = np.concatenate(group_index)
    expected = EXPECTED_PARTITIONS[partition]
    if (
        group_count != expected["groups"]
        or len(games) != expected["games"]
        or len(result_rows) != expected["samples"]
        or len(np.unique(result_rows)) != len(result_rows)
        or not np.isclose(result_weights.sum(), 1.0, rtol=0.0, atol=1e-12)
        or not np.array_equal(np.unique(result_group), np.arange(group_count))
    ):
        raise FamilyPriorProbeError(f"family prior {partition} rows differ")
    identity = {
        "partition": partition,
        "groups": group_count,
        "games": len(games),
        "samples": len(result_rows),
        "rows_sha256": _sha256_array(result_rows.astype("<i8", copy=False)),
        "weights_sha256": _sha256_array(result_weights.astype("<f8", copy=False)),
        "group_index_sha256": _sha256_array(result_group.astype("<i8", copy=False)),
        "group_rows": dict(sorted(group_rows.items())),
    }
    return {
        "rows": result_rows,
        "weights": result_weights,
        "group_index": result_group,
        "group_count": group_count,
        "identity_sha256": semantic_sha256(identity),
    }


def _policy_rows(corpus: MappedDemonstrationCorpus, rows: np.ndarray):
    information = corpus.information_rows(rows, width=INFORMATION_STATE_SIZE)
    expert = np.asarray(corpus.expert_action[rows], dtype=np.int64)
    legal = np.zeros((len(rows), ACTION_COUNT), dtype=np.bool_)
    for index, row in enumerate(rows):
        start = int(corpus.legal_offsets[row])
        stop = int(corpus.legal_offsets[row + 1])
        legal[index, corpus.legal_actions[start:stop]] = True
    if not np.all(legal[np.arange(len(rows)), expert]):
        raise FamilyPriorProbeError("family prior expert action is illegal")
    return information, legal, expert


def _extract_partition(
    *,
    corpus: MappedDemonstrationCorpus,
    rows: np.ndarray,
    labels: object,
    partition: str,
    repetition: int,
    model: object,
    action_family: torch.Tensor,
    device: torch.device,
    probe_started: float,
) -> dict[str, np.ndarray]:
    count = len(rows)
    family_mass = np.empty((count, ACTIVE_FAMILY_COUNT), dtype=np.float32)
    family_max = np.empty((count, ACTIVE_FAMILY_COUNT), dtype=np.float32)
    chosen_family = np.empty(count, dtype=np.int64)
    expert_is_family_top = np.empty(count, dtype=np.bool_)
    parent_expert_log_probability = np.empty(count, dtype=np.float32)
    starter_self = np.empty(count, dtype=np.int64)
    action_ids = torch.arange(ACTION_COUNT, device=device)
    family_row = action_family.unsqueeze(0)
    active_family = action_family < ACTIVE_FAMILY_COUNT
    value_zero = True
    with torch.inference_mode():
        for offset in range(0, count, INFERENCE_BATCH_SIZE):
            stop = min(offset + INFERENCE_BATCH_SIZE, count)
            information, legal, expert = _policy_rows(corpus, rows[offset:stop])
            if (
                not np.array_equal(
                    information[:, 2].astype(np.int64),
                    labels.actor[offset:stop] + 1,
                )
                or not np.array_equal(
                    information[:, 4].astype(np.int64),
                    labels.actor[offset:stop] + 5,
                )
                or not np.array_equal(
                    information[:, 6].astype(np.int64),
                    labels.age[offset:stop],
                )
            ):
                raise FamilyPriorProbeError(
                    "family prior viewer/actor/age identity differs"
                )
            starter = information[:, 7].astype(np.int64) - 4
            if not np.all(np.isin(starter, (0, 1))):
                raise FamilyPriorProbeError("family prior starter identity differs")
            starter_self[offset:stop] = (starter == labels.actor[offset:stop]).astype(
                np.int64
            )

            information_tensor = torch.from_numpy(information).to(device)
            legal_tensor = torch.from_numpy(legal).to(device)
            expert_tensor = torch.from_numpy(expert).to(device)
            logits, value = model(information_tensor, legal_tensor)
            value_zero = value_zero and bool(torch.all(value == 0.0).item())
            if bool(torch.any(legal_tensor[:, ~active_family]).item()):
                raise FamilyPriorProbeError(
                    "family prior inactive payment family became legal"
                )
            log_probability = F.log_softmax(logits, dim=1)
            probability = log_probability.exp()
            batch = stop - offset
            mass = torch.zeros(
                (batch, ACTIVE_FAMILY_COUNT),
                dtype=probability.dtype,
                device=device,
            )
            mass.scatter_add_(
                1,
                action_family[active_family].unsqueeze(0).expand(batch, -1),
                probability[:, active_family],
            )
            maximum = torch.full(
                (batch, ACTIVE_FAMILY_COUNT),
                model.masked_logit,
                dtype=logits.dtype,
                device=device,
            )
            maximum.scatter_reduce_(
                1,
                action_family[active_family].unsqueeze(0).expand(batch, -1),
                logits[:, active_family],
                reduce="amax",
                include_self=True,
            )
            selected_family = action_family[expert_tensor]
            if bool(torch.any(selected_family >= ACTIVE_FAMILY_COUNT).item()):
                raise FamilyPriorProbeError("family prior expert uses inactive family")
            expert_logit = logits.gather(1, expert_tensor.unsqueeze(1)).squeeze(1)
            same_family = family_row == selected_family.unsqueeze(1)
            better = (
                same_family
                & legal_tensor
                & (
                    (logits > expert_logit.unsqueeze(1))
                    | (
                        (logits == expert_logit.unsqueeze(1))
                        & (action_ids.unsqueeze(0) < expert_tensor.unsqueeze(1))
                    )
                )
            )
            family_mass[offset:stop] = mass.cpu().numpy()
            family_max[offset:stop] = maximum.cpu().numpy()
            chosen_family[offset:stop] = selected_family.cpu().numpy()
            expert_is_family_top[offset:stop] = (~better.any(dim=1)).cpu().numpy()
            parent_expert_log_probability[offset:stop] = (
                log_probability.gather(1, expert_tensor.unsqueeze(1))
                .squeeze(1)
                .cpu()
                .numpy()
            )
            if offset == 0:
                elapsed = time.monotonic() - probe_started
                print(
                    json.dumps(
                        {
                            "progress": "parent_family_statistics",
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
                    raise FamilyPriorProbeError(
                        "family prior missed first progress deadline"
                    )
    if (
        not value_zero
        or not np.all(np.isfinite(family_mass))
        or not np.allclose(family_mass.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
        or not np.all(np.isfinite(family_max))
        or not np.all(np.isfinite(parent_expert_log_probability))
    ):
        raise FamilyPriorProbeError(
            f"family prior {partition} inference contract differs"
        )
    return {
        "family_mass": family_mass,
        "family_max_logit": family_max,
        "chosen_family": chosen_family,
        "expert_is_family_top": expert_is_family_top,
        "parent_expert_log_probability": parent_expert_log_probability,
        "starter_self": starter_self,
    }


def _statistics_hash(statistics: Mapping[str, np.ndarray]) -> str:
    identity = {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": _sha256_array(value),
        }
        for name, value in sorted(statistics.items())
    }
    return semantic_sha256(identity)


def _row_metrics(statistics: Mapping[str, np.ndarray], delta: np.ndarray) -> dict:
    return candidate_row_metrics(
        family_mass=statistics["family_mass"],
        family_max_logit=statistics["family_max_logit"],
        chosen_family=statistics["chosen_family"],
        expert_is_family_top=statistics["expert_is_family_top"],
        parent_expert_log_probability=statistics["parent_expert_log_probability"],
        delta=delta,
    )


def _views(
    *,
    statistics: Mapping[str, np.ndarray],
    labels: object,
    partition: Mapping[str, object],
    baseline: object,
    delta: np.ndarray,
    bootstrap: bool,
) -> dict[str, object]:
    rows = _row_metrics(statistics, delta)
    macro = evaluation_view(
        row_metrics=rows,
        target=labels.target_return,
        actor=labels.actor,
        age=labels.age,
        starter_self=statistics["starter_self"],
        weights=partition["weights"],
        baseline=baseline,
        group_index=partition["group_index"] if bootstrap else None,
        group_count=partition["group_count"] if bootstrap else None,
    )
    micro = evaluation_view(
        row_metrics=rows,
        target=labels.target_return,
        actor=labels.actor,
        age=labels.age,
        starter_self=statistics["starter_self"],
        weights=np.full(len(labels.actor), 1.0 / len(labels.actor)),
        baseline=baseline,
    )
    return {"macro": macro, "micro": micro}


def _run_once(
    *,
    repetition: int,
    corpus: MappedDemonstrationCorpus,
    partitions: Mapping[str, Mapping[str, object]],
    labels: Mapping[str, object],
    action_family: torch.Tensor,
    device: torch.device,
    probe_started: float,
) -> tuple[dict[str, object], np.ndarray, object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    parent_state = semantic_state_sha256(model.state_dict())
    value_state = semantic_state_sha256(model.value.state_dict())
    if (
        parent_state != EXPECTED_PARENT_MODEL_STATE_SHA256
        or value_state != EXPECTED_FROZEN_VALUE_STATE_SHA256
    ):
        raise FamilyPriorProbeError("family prior parent state differs")
    update = _extract_partition(
        corpus=corpus,
        rows=partitions["update"]["rows"],
        labels=labels["update"],
        partition="update",
        repetition=repetition,
        model=model,
        action_family=action_family,
        device=device,
        probe_started=probe_started,
    )
    control = _extract_partition(
        corpus=corpus,
        rows=partitions["control"]["rows"],
        labels=labels["control"],
        partition="control",
        repetition=repetition,
        model=model,
        action_family=action_family,
        device=device,
        probe_started=probe_started,
    )
    state_unchanged = semantic_state_sha256(model.state_dict()) == parent_state
    baseline = fit_age_actor_baseline(
        labels["update"].target_return,
        labels["update"].actor,
        labels["update"].age,
        partitions["update"]["weights"],
    )
    residual = outcome_residual(
        labels["update"].target_return,
        labels["update"].actor,
        labels["update"].age,
        baseline,
    )
    residual_cell_error = 0.0
    for age in range(4):
        for actor in (0, 1):
            selected = (labels["update"].age == age) & (labels["update"].actor == actor)
            cell_weight = partitions["update"]["weights"][selected]
            residual_cell_error = max(
                residual_cell_error,
                abs(
                    float(np.dot(cell_weight, residual[selected]))
                    / float(cell_weight.sum())
                ),
            )
    if residual_cell_error > 1e-12:
        raise FamilyPriorProbeError("family prior residual is not centered")
    direction, direction_meta = natural_gradient_direction(
        update["family_mass"],
        update["chosen_family"],
        residual,
        partitions["update"]["weights"],
    )
    delta, scale = scale_to_trust_region(
        update["family_mass"], direction, partitions["update"]["weights"]
    )
    delta42 = np.zeros(TOTAL_FAMILY_COUNT, dtype="<f4")
    delta42[:ACTIVE_FAMILY_COUNT] = delta.astype(np.float32)
    deploy_delta = delta42[:ACTIVE_FAMILY_COUNT].astype(np.float64)
    canonical_update_kl = mean_parent_kl(
        update["family_mass"],
        deploy_delta,
        partitions["update"]["weights"],
    )
    if abs(canonical_update_kl - TARGET_UPDATE_KL) > 1e-8:
        raise FamilyPriorProbeError("family prior canonical delta missed target KL")
    scale["canonical_float32_update_kl"] = canonical_update_kl
    delta_hash = hashlib.sha256(_f32_bytes(delta42)).hexdigest()
    update_views = _views(
        statistics=update,
        labels=labels["update"],
        partition=partitions["update"],
        baseline=baseline,
        delta=deploy_delta,
        bootstrap=False,
    )
    control_views = _views(
        statistics=control,
        labels=labels["control"],
        partition=partitions["control"],
        baseline=baseline,
        delta=deploy_delta,
        bootstrap=True,
    )
    gates = control_gates(control_views["macro"], control_views["micro"], audit=False)
    integrity = {
        "parent_state_unchanged": state_unchanged,
        "parent_state_sha256": parent_state,
        "value_state_sha256": value_state,
        "inactive_family_delta_zero": bool(delta42[-1] == 0.0),
        "residual_cell_max_absolute_mean": residual_cell_error,
    }
    integrity["passed"] = bool(
        integrity["parent_state_unchanged"]
        and integrity["inactive_family_delta_zero"]
        and residual_cell_error <= 1e-12
    )
    gates["integrity"] = integrity["passed"]
    gates["passed"] = bool(gates["passed"] and gates["integrity"])
    selected = (
        {"family_delta_sha256": delta_hash, "scale": scale["scale"]}
        if gates["passed"]
        else None
    )
    result = {
        "repetition": repetition,
        "statistics_sha256": {
            "update": _statistics_hash(update),
            "control": _statistics_hash(control),
        },
        "baseline": baseline.as_dict(),
        "direction": direction_meta,
        "scale": scale,
        "family_delta_sha256": delta_hash,
        "family_delta_min": float(delta42.min()),
        "family_delta_max": float(delta42.max()),
        "update": update_views,
        "control": control_views,
        "integrity": integrity,
        "gates": gates,
        "selected": selected,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del model, update, control
    torch.cuda.empty_cache()
    return result, delta42, baseline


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
    action_family: torch.Tensor,
    device: torch.device,
    delta42: np.ndarray,
    baseline: object,
    probe_started: float,
) -> dict[str, object]:
    model = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    parent_state = semantic_state_sha256(model.state_dict())
    statistics = _extract_partition(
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
    views = _views(
        statistics=statistics,
        labels=labels,
        partition=partition,
        baseline=baseline,
        delta=delta42[:ACTIVE_FAMILY_COUNT].astype(np.float64),
        bootstrap=True,
    )
    gates = control_gates(views["macro"], views["micro"], audit=True)
    integrity = {
        "parent_state_unchanged": (
            semantic_state_sha256(model.state_dict()) == parent_state
        ),
        "parent_state_sha256": parent_state,
        "family_delta_sha256": hashlib.sha256(_f32_bytes(delta42)).hexdigest(),
    }
    integrity["passed"] = integrity["parent_state_unchanged"]
    gates["integrity"] = integrity["passed"]
    gates["passed"] = bool(gates["passed"] and gates["integrity"])
    return {
        "statistics_sha256": _statistics_hash(statistics),
        **views,
        "integrity": integrity,
        "gates": gates,
    }


def run_probe(*, output: Path) -> int:
    output = output.resolve()
    if output.exists():
        raise FamilyPriorProbeError("family prior output exists")
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    started = time.monotonic()
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise FamilyPriorProbeError("family prior probe requires CUDA")
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        if (
            _sha256_file(PARENT_BUNDLE / "manifest.json")
            != EXPECTED_PARENT_MANIFEST_FILE_SHA256
            or _sha256_file(PARENT_BUNDLE / "policy.ts")
            != EXPECTED_PARENT_POLICY_SHA256
            or _sha256_file(CORPUS_ROOT / "manifest.json")
            != EXPECTED_CORPUS_MANIFEST_FILE_SHA256
        ):
            raise FamilyPriorProbeError("family prior frozen input differs")
        _sealed_manifest(
            OUTCOME_ROOT / "manifest.json",
            EXPECTED_OUTCOME_MANIFEST_SHA256,
            EXPECTED_OUTCOME_MANIFEST_FILE_SHA256,
        )
        descriptors = create_action_descriptors()
        if descriptors.contract_sha256 != EXPECTED_ACTION_DESCRIPTOR_SHA256:
            raise FamilyPriorProbeError("family prior action descriptor differs")
        action_family = descriptors.kind.to(torch.device("cuda"))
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
        deltas = []
        baselines = []
        for repetition in (1, 2):
            run, delta, baseline = _run_once(
                repetition=repetition,
                corpus=corpus,
                partitions=partitions,
                labels=labels,
                action_family=action_family,
                device=device,
                probe_started=started,
            )
            runs.append(run)
            deltas.append(delta)
            baselines.append(baseline)
        reproducible = _reproducible_view(runs[0]) == _reproducible_view(runs[1])
        delta_bytes_match = _f32_bytes(deltas[0]) == _f32_bytes(deltas[1])
        reproducible = bool(reproducible and delta_bytes_match)
        audit = None
        audit_read = False
        if reproducible and runs[0]["selected"] is not None:
            audit = _audit_once(
                corpus=corpus,
                partition=partitions["audit"],
                labels=labels["audit"],
                action_family=action_family,
                device=device,
                delta42=deltas[0],
                baseline=baselines[0],
                probe_started=started,
            )
            audit_read = True
        if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
            raise FamilyPriorProbeError("family prior missed total deadline")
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
        reason = "two family-prior repetitions were not bit-exact"
    elif runs[0]["selected"] is None:
        verdict = "NO-GO"
        reason = "family prior failed preregistered control gates"
    elif audit is None or not audit["gates"]["passed"]:
        verdict = "NO-GO"
        reason = "family prior failed preregistered audit confirmation"
    else:
        verdict = "GO"
        reason = "family prior passed control and audit"

    candidate_files = None
    if verdict == "GO":
        payload = _f32_bytes(deltas[0])
        _write_bytes_once(output / "family_delta.f32", payload)
        candidate_files = {
            "family_delta": {
                "file": "family_delta.f32",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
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
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
            "demonstration_manifest_sha256": (EXPECTED_DEMONSTRATION_MANIFEST_SHA256),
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
            "audit_labels_indexed": True,
            "audit_model_outputs_read_before_selection": False,
            "audit_model_outputs_read": audit_read,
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
            "inference_batch_size": INFERENCE_BATCH_SIZE,
            "fisher_ridge": FISHER_RIDGE,
            "target_update_kl": TARGET_UPDATE_KL,
            "maximum_scale": MAXIMUM_SCALE,
            "bisection_steps": BISECTION_STEPS,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "partition_counts": EXPECTED_PARTITIONS,
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "total_deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "reproducible": reproducible,
        "delta_bytes_match": delta_bytes_match,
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
        FamilyOutcomePriorError,
        FamilyPriorProbeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"family prior probe failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import asdict
from typing import Sequence

import torch

from .demonstrations import MappedDemonstrationCorpus
from .model import DenseResMlp
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import DemonstrationGame, DemonstrationReference, DemonstrationSampler
from .split import RUN_SEED, semantic_sha256
from .teacher_distillation import (
    ADAM_BETAS,
    BATCH_SIZE,
    BGA_DIAGNOSTIC_SAMPLES,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_G1_SELF_PLAY_SHA256,
    EXPECTED_WARM_START_CHECKPOINT_SHA256,
    EXPECTED_WARM_START_MANIFEST_SHA256,
    EXPERT_BATCH_SIZE,
    GRADIENT_CLIP,
    LEARNING_RATE,
    REFERENCE_KL_WEIGHT,
    TEACHER_BATCH_SIZE,
    TEACHER_POLICY,
    TEACHER_POLICY_HASH,
    UPDATES,
    WEIGHT_DECAY,
    MappedTeacherCorpus,
    PolicyMetric,
    TeacherDistillationError,
    _metric_batches,
    create_pair_split,
    teacher_distillation_step,
)
from .warmstart import policy_parameters, semantic_state_sha256


CROSSFIT_CONTRACT_ID = "rapid-v10-one-step-crossfit-v1"
CROSSFIT_PROFILE_ID = "one-step-crossfit-kl4"
CROSSFIT_PAIR_SPLIT_CONTRACT_ID = "one-step-crossfit-paired-split-v1"
CROSSFIT_BGA_SPLIT_CONTRACT_ID = "one-step-crossfit-bga-split-v1"
EXPECTED_V9_REPORT_SHA256 = (
    "9066bfbe3c587456dab32ff723c07b762d075b295f179b6739b64f851b5bf93c"
)
EXPECTED_V9_PAIR_SPLIT_SHA256 = (
    "f5bd6d9b94bbb9bcf732897bc3fe7aed98c6d2a0d9b66720f13a2f1b8c4a03e5"
)
HISTORICAL_TEACHER_PAIRS = 64
CROSSFIT_UPDATE_PAIRS = 32
CROSSFIT_CONTROL_PAIRS = 16
CROSSFIT_AUDIT_PAIRS = 16
HISTORICAL_BGA_GROUPS = 64
CROSSFIT_CONTROL_GROUPS = 64
CROSSFIT_AUDIT_GROUPS = 64
CROSSFIT_UPDATE_GROUPS = 265
SCREEN_EVALUATION_SET = "learner-one-step-crossfit-v1-screen"
SCREEN_ROOT_START = 52_352
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-one-step-crossfit-v1-confirmation"
CONFIRMATION_ROOT_START = 52_480
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60


def _rank(domain: str, identity: str) -> tuple[bytes, str]:
    return hashlib.sha256(f"{domain}:{identity}".encode()).digest(), identity


def _pair_identity(pair: dict[str, object]) -> dict[str, object]:
    return {
        "pair_index": pair["pair_index"],
        "root_seed": pair["root_seed"],
        "games": [
            {
                "seat_swap": game["seat_swap"],
                "file": game["file"],
                "bytes": game["bytes"],
                "sha256": game["sha256"],
                "decisions": game["decisions"],
                "transcript_hash": game["transcript_hash"],
            }
            for game in pair["games"]
        ],
    }


def partition_crossfit_pairs(
    pairs: Sequence[dict[str, object]],
    historical_indices: set[int],
) -> dict[str, list[dict[str, object]]]:
    remaining = [
        pair for pair in pairs if int(pair["pair_index"]) not in historical_indices
    ]
    remaining.sort(
        key=lambda pair: _rank("one-step-crossfit-v1:partition", str(pair["root_seed"]))
    )
    if len(remaining) != 64:
        raise TeacherDistillationError("crossfit teacher remainder count differs")
    return {
        "update": remaining[:CROSSFIT_UPDATE_PAIRS],
        "control": remaining[
            CROSSFIT_UPDATE_PAIRS : CROSSFIT_UPDATE_PAIRS + CROSSFIT_CONTROL_PAIRS
        ],
        "audit": remaining[CROSSFIT_UPDATE_PAIRS + CROSSFIT_CONTROL_PAIRS :],
    }


def create_crossfit_pair_split(
    generation_manifest: dict[str, object],
) -> dict[str, object]:
    historical_split = create_pair_split(generation_manifest)
    if historical_split.get("manifest_sha256") != EXPECTED_V9_PAIR_SPLIT_SHA256:
        raise TeacherDistillationError("Rapid v9 historical teacher split differs")
    historical_indices = {
        int(pair["pair_index"]) for pair in historical_split["collection"]
    }
    if len(historical_indices) != HISTORICAL_TEACHER_PAIRS:
        raise TeacherDistillationError("Rapid v9 historical pair count differs")

    pairs: dict[int, dict[str, object]] = {}
    for game in generation_manifest.get("games", []):
        pair_index = game.get("pair_index")
        root_seed = game.get("root_seed")
        seat_swap = game.get("seat_swap")
        if (
            not isinstance(pair_index, int)
            or isinstance(pair_index, bool)
            or not isinstance(root_seed, int)
            or isinstance(root_seed, bool)
            or seat_swap not in (0, 1)
        ):
            raise TeacherDistillationError("crossfit teacher pair identity is invalid")
        pair = pairs.setdefault(
            pair_index,
            {"pair_index": pair_index, "root_seed": root_seed, "games": []},
        )
        if pair["root_seed"] != root_seed:
            raise TeacherDistillationError("crossfit teacher root seed differs")
        pair["games"].append(game)
    if len(pairs) != 128:
        raise TeacherDistillationError("crossfit teacher input lacks 128 pairs")
    for pair in pairs.values():
        pair["games"] = sorted(pair["games"], key=lambda item: item["seat_swap"])
        if [game["seat_swap"] for game in pair["games"]] != [0, 1]:
            raise TeacherDistillationError("crossfit teacher pair lacks both seats")

    partitions = partition_crossfit_pairs(list(pairs.values()), historical_indices)
    update = partitions["update"]
    control = partitions["control"]
    audit = partitions["audit"]
    remaining = update + control + audit
    expected = {
        "update": (CROSSFIT_UPDATE_PAIRS, 7_920),
        "control": (CROSSFIT_CONTROL_PAIRS, 4_024),
        "audit": (CROSSFIT_AUDIT_PAIRS, 3_900),
    }
    for name, partition in (
        ("update", update),
        ("control", control),
        ("audit", audit),
    ):
        count = sum(
            int(game["decisions"]) for pair in partition for game in pair["games"]
        )
        if (len(partition), count) != expected[name]:
            raise TeacherDistillationError(f"crossfit teacher {name} count differs")

    split: dict[str, object] = {
        "contract_id": CROSSFIT_PAIR_SPLIT_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "source_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
        "historical_split_manifest_sha256": EXPECTED_V9_PAIR_SPLIT_SHA256,
        "partition_domain": "one-step-crossfit-v1:partition",
        "historical": [_pair_identity(pair) for pair in historical_split["collection"]],
        "collection": [_pair_identity(pair) for pair in remaining],
        "update": [_pair_identity(pair) for pair in update],
        "control": [_pair_identity(pair) for pair in control],
        "audit": [_pair_identity(pair) for pair in audit],
        # The v9 private index format has update/diagnostic storage partitions.
        # Control/audit remain separately identified and are never sampled together.
        "diagnostic": [_pair_identity(pair) for pair in control + audit],
    }
    split["manifest_sha256"] = semantic_sha256(split)
    return split


def partition_crossfit_bga_groups(groups: Sequence[str]) -> dict[str, list[str]]:
    unique_groups = sorted(set(groups))
    if len(unique_groups) != 457:
        raise TeacherDistillationError("crossfit BGA group count differs")
    historical = sorted(
        unique_groups,
        key=lambda group_id: _rank("expert-only-internal-group-v1", group_id),
    )[:HISTORICAL_BGA_GROUPS]
    historical_set = set(historical)
    remaining = [
        group_id for group_id in unique_groups if group_id not in historical_set
    ]
    remaining.sort(
        key=lambda group_id: _rank("one-step-crossfit-v1:partition", group_id)
    )
    return {
        "historical": historical,
        "control": remaining[:CROSSFIT_CONTROL_GROUPS],
        "audit": remaining[
            CROSSFIT_CONTROL_GROUPS : CROSSFIT_CONTROL_GROUPS + CROSSFIT_AUDIT_GROUPS
        ],
        "update": remaining[CROSSFIT_CONTROL_GROUPS + CROSSFIT_AUDIT_GROUPS :],
    }


def create_crossfit_bga_split(
    corpus_manifest: dict[str, object],
) -> dict[str, object]:
    if (
        corpus_manifest.get("manifest_sha256") != EXPECTED_CORPUS_SHA256
        or len(corpus_manifest.get("games", [])) != 1_375
    ):
        raise TeacherDistillationError("crossfit BGA corpus identity differs")
    games_by_group: dict[str, list[dict[str, object]]] = {}
    for game in corpus_manifest["games"]:
        group_id = str(game["group_id"])
        games_by_group.setdefault(group_id, []).append(game)
    if len(games_by_group) != 457:
        raise TeacherDistillationError("crossfit BGA group count differs")
    groups = sorted(games_by_group)
    partitions = partition_crossfit_bga_groups(groups)
    historical = partitions["historical"]
    control = partitions["control"]
    audit = partitions["audit"]
    update = partitions["update"]

    def descriptor(group_id: str) -> dict[str, object]:
        group_games = games_by_group[group_id]
        return {
            "group_id": group_id,
            "games": len(group_games),
            "decisions": sum(int(game["decisions"]) for game in group_games),
        }

    expected = {
        "historical": (64, 219, 26_238),
        "control": (64, 160, 19_153),
        "audit": (64, 232, 27_719),
        "update": (265, 764, 92_187),
    }
    for name, group_ids in partitions.items():
        group_games = [
            game for group_id in group_ids for game in games_by_group[group_id]
        ]
        observed = (
            len(group_ids),
            len(group_games),
            sum(int(game["decisions"]) for game in group_games),
        )
        if observed != expected[name]:
            raise TeacherDistillationError(f"crossfit BGA {name} count differs")
    if len(set().union(*map(set, partitions.values()))) != 457:
        raise TeacherDistillationError("crossfit BGA partitions overlap")

    split: dict[str, object] = {
        "contract_id": CROSSFIT_BGA_SPLIT_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "corpus_manifest_sha256": EXPECTED_CORPUS_SHA256,
        "historical_domain": "expert-only-internal-group-v1",
        "partition_domain": "one-step-crossfit-v1:partition",
        "partitions": {
            name: [descriptor(group_id) for group_id in group_ids]
            for name, group_ids in partitions.items()
        },
    }
    split["manifest_sha256"] = semantic_sha256(split)
    return split


def _bga_sampler(
    corpus: MappedDemonstrationCorpus,
    split: dict[str, object],
    partition: str,
) -> DemonstrationSampler:
    if partition not in ("update", "control", "audit"):
        raise TeacherDistillationError("crossfit BGA sampler partition is invalid")
    group_ids = {str(group["group_id"]) for group in split["partitions"][partition]}
    games = [
        DemonstrationGame(
            str(game["group_id"]), str(game["game_id"]), int(game["decisions"])
        )
        for game in corpus.manifest["games"]
        if str(game["group_id"]) in group_ids
    ]
    sampler = DemonstrationSampler(
        games,
        run_seed=RUN_SEED,
        stream=f"one-step-crossfit-v1-bga-{partition}",
    )
    expected_groups = {
        "update": CROSSFIT_UPDATE_GROUPS,
        "control": CROSSFIT_CONTROL_GROUPS,
        "audit": CROSSFIT_AUDIT_GROUPS,
    }
    if sampler.group_count != expected_groups[partition]:
        raise TeacherDistillationError("crossfit BGA sampler count differs")
    return sampler


def _teacher_references(
    teacher: MappedTeacherCorpus,
    pair_split: dict[str, object],
    partition: str,
) -> tuple[DemonstrationReference, ...]:
    if partition not in ("control", "audit"):
        raise TeacherDistillationError("crossfit teacher probe partition is invalid")
    pair_indices = {int(pair["pair_index"]) for pair in pair_split[partition]}
    result = []
    seen_pairs = set()
    for game in teacher.manifest["games"]:
        pair_index = int(game["pair_index"])
        if pair_index not in pair_indices:
            continue
        if game["partition"] != "diagnostic":
            raise TeacherDistillationError("crossfit teacher probe entered update data")
        seen_pairs.add(pair_index)
        result.extend(
            DemonstrationReference(str(game["root_seed"]), str(game["game_id"]), offset)
            for offset in range(int(game["decisions"]))
        )
    if seen_pairs != pair_indices:
        raise TeacherDistillationError("crossfit teacher probe pair set differs")
    return tuple(result)


def _evaluate_probe(
    *,
    model: DenseResMlp,
    reference_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    bga_sampler: DemonstrationSampler,
    teacher: MappedTeacherCorpus,
    teacher_references: Sequence[DemonstrationReference],
    device: torch.device,
    chunk_size: int = 512,
) -> dict[str, PolicyMetric]:
    demonstration = corpus.batch(bga_sampler.sample_batch(0, BGA_DIAGNOSTIC_SAMPLES))
    bga = _metric_batches(
        model=model,
        reference_model=reference_model,
        batches=[
            (
                demonstration.information_state,
                demonstration.legal_mask,
                demonstration.expert_action,
            )
        ],
        device=device,
    )

    def teacher_batches():
        for start in range(0, len(teacher_references), chunk_size):
            batch = teacher.batch(teacher_references[start : start + chunk_size])
            yield batch.information_state, batch.legal_mask, batch.teacher_action

    teacher_metric = _metric_batches(
        model=model,
        reference_model=reference_model,
        batches=teacher_batches(),
        device=device,
    )
    return {"bga": bga, "teacher": teacher_metric}


def control_gates(
    baseline: dict[str, object],
    candidate: dict[str, object],
    *,
    value_frozen: bool,
) -> dict[str, bool]:
    gates = {
        "teacher_nll": candidate["teacher"]["nll"] <= baseline["teacher"]["nll"] - 0.02,
        "teacher_accuracy": candidate["teacher"]["accuracy"]
        >= baseline["teacher"]["accuracy"] + 0.005,
        "bga_nll": candidate["bga"]["nll"] <= baseline["bga"]["nll"] + 0.002,
        "bga_accuracy": candidate["bga"]["accuracy"]
        >= baseline["bga"]["accuracy"] - 0.001,
        "teacher_kl": candidate["teacher"]["g0_legal_kl"] <= 0.01,
        "bga_kl": candidate["bga"]["g0_legal_kl"] <= 0.01,
        "teacher_argmax_changed": 0.01
        <= candidate["teacher"]["argmax_changed"]
        <= 0.08,
        "value_frozen": value_frozen,
    }
    return {**gates, "passed": all(gates.values())}


def audit_gates(audit: dict[str, object]) -> dict[str, bool]:
    baseline = audit["baseline"]
    candidate = audit["candidate"]
    gates = {
        "teacher_nll": candidate["teacher"]["nll"] <= baseline["teacher"]["nll"] - 0.02,
        "teacher_accuracy": candidate["teacher"]["accuracy"]
        >= baseline["teacher"]["accuracy"] + 0.01,
        "bga_nll": candidate["bga"]["nll"] <= baseline["bga"]["nll"] + 0.005,
        "bga_accuracy": candidate["bga"]["accuracy"]
        >= baseline["bga"]["accuracy"] - 0.0025,
        "teacher_kl": candidate["teacher"]["g0_legal_kl"] <= 0.02,
        "bga_kl": candidate["bga"]["g0_legal_kl"] <= 0.02,
        "teacher_argmax_changed": 0.01
        <= candidate["teacher"]["argmax_changed"]
        <= 0.10,
        "value_frozen": audit["value_state_sha256"]
        == EXPECTED_FROZEN_VALUE_STATE_SHA256,
    }
    return {**gates, "passed": all(gates.values())}


def select_endpoint(trajectory: Sequence[dict[str, object]]) -> int | None:
    eligible = [record for record in trajectory if record["control_gates"]["passed"]]
    if not eligible:
        return None
    selected = min(
        eligible,
        key=lambda record: (
            record["control"]["teacher"]["nll"],
            record["control"]["bga"]["nll"],
            record["update"],
        ),
    )
    return int(selected["update"])


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return copy.deepcopy(value)


def train_crossfit_trajectory(
    *,
    parent_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    bga_split: dict[str, object],
    teacher: MappedTeacherCorpus,
    pair_split: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise TeacherDistillationError("formal crossfit distillation requires CUDA")
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    reference_model = copy.deepcopy(parent_model).to(device).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    model = copy.deepcopy(parent_model).to(device)
    optimizer = torch.optim.AdamW(
        policy_parameters(model),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    bga_update = _bga_sampler(corpus, bga_split, "update")
    bga_control = _bga_sampler(corpus, bga_split, "control")
    teacher_update = teacher.sampler(
        "update", stream="one-step-crossfit-v1-teacher-update"
    )
    teacher_control = _teacher_references(teacher, pair_split, "control")
    value_before = semantic_state_sha256(model.value.state_dict())
    baseline_metrics = _evaluate_probe(
        model=reference_model,
        reference_model=reference_model,
        corpus=corpus,
        bga_sampler=bga_control,
        teacher=teacher,
        teacher_references=teacher_control,
        device=device,
    )
    baseline = {name: asdict(metric) for name, metric in baseline_metrics.items()}
    trajectory = []
    best_rank = None
    best_model_state = None
    best_optimizer_state = None
    started = time.monotonic()
    for update in range(UPDATES):
        expert = corpus.batch(
            bga_update.sample_batch(update * EXPERT_BATCH_SIZE, EXPERT_BATCH_SIZE)
        )
        teacher_batch = teacher.batch(
            teacher_update.sample_batch(update * TEACHER_BATCH_SIZE, TEACHER_BATCH_SIZE)
        )
        metric = teacher_distillation_step(
            model=model,
            reference_model=reference_model,
            optimizer=optimizer,
            expert_information=torch.from_numpy(expert.information_state).to(device),
            expert_legal=torch.from_numpy(expert.legal_mask).to(device),
            expert_action=torch.from_numpy(expert.expert_action).to(device),
            teacher_information=torch.from_numpy(teacher_batch.information_state).to(
                device
            ),
            teacher_legal=torch.from_numpy(teacher_batch.legal_mask).to(device),
            teacher_action=torch.from_numpy(teacher_batch.teacher_action).to(device),
        )
        control_metrics = _evaluate_probe(
            model=model,
            reference_model=reference_model,
            corpus=corpus,
            bga_sampler=bga_control,
            teacher=teacher,
            teacher_references=teacher_control,
            device=device,
        )
        control = {name: asdict(value) for name, value in control_metrics.items()}
        value_state = semantic_state_sha256(model.value.state_dict())
        gates = control_gates(
            baseline,
            control,
            value_frozen=(
                value_before == value_state == EXPECTED_FROZEN_VALUE_STATE_SHA256
            ),
        )
        record = {
            "update": update + 1,
            "training": asdict(metric),
            "control": control,
            "control_gates": gates,
        }
        trajectory.append(record)
        if gates["passed"]:
            rank = (
                control["teacher"]["nll"],
                control["bga"]["nll"],
                update + 1,
            )
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_model_state = _cpu_state(model.state_dict())
                best_optimizer_state = _cpu_state(optimizer.state_dict())
    selected_update = select_endpoint(trajectory)
    if selected_update is None:
        if best_model_state is not None or best_optimizer_state is not None:
            raise TeacherDistillationError("crossfit endpoint selection state differs")
        selected_model_hash = None
        selected_optimizer_hash = None
        selected_value_hash = None
        selected_model = None
        selected_optimizer = None
    else:
        if best_model_state is None or best_optimizer_state is None:
            raise TeacherDistillationError("crossfit endpoint snapshot is missing")
        model.load_state_dict(best_model_state)
        optimizer.load_state_dict(best_optimizer_state)
        selected_model_hash = semantic_state_sha256(model.state_dict())
        selected_optimizer_hash = semantic_state_sha256(optimizer.state_dict())
        selected_value_hash = semantic_state_sha256(model.value.state_dict())
        selected_model = model
        selected_optimizer = optimizer
        if selected_value_hash != EXPECTED_FROZEN_VALUE_STATE_SHA256:
            raise TeacherDistillationError("crossfit selected value state differs")
    elapsed = time.monotonic() - started
    return {
        "model": selected_model,
        "optimizer": selected_optimizer,
        "control_baseline": baseline,
        "trajectory": trajectory,
        "eligible_updates": [
            int(record["update"])
            for record in trajectory
            if record["control_gates"]["passed"]
        ],
        "selected_update": selected_update,
        "model_state_sha256": selected_model_hash,
        "optimizer_state_sha256": selected_optimizer_hash,
        "value_state_before_sha256": value_before,
        "value_state_after_sha256": selected_value_hash,
        "progress": {
            "maximum_updates": UPDATES,
            "selected_update": selected_update,
            "expert_samples": UPDATES * EXPERT_BATCH_SIZE,
            "teacher_samples": UPDATES * TEACHER_BATCH_SIZE,
        },
        "runtime": {
            "elapsed_seconds": elapsed,
            "samples": UPDATES * BATCH_SIZE,
            "samples_per_second": UPDATES * BATCH_SIZE / elapsed,
            "snapshot": runtime_snapshot(),
        },
    }


def evaluate_crossfit_audit(
    *,
    parent_model: DenseResMlp,
    candidate_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    bga_split: dict[str, object],
    teacher: MappedTeacherCorpus,
    pair_split: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    reference_model = copy.deepcopy(parent_model).to(device).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    bga_audit = _bga_sampler(corpus, bga_split, "audit")
    teacher_audit = _teacher_references(teacher, pair_split, "audit")
    baseline_metrics = _evaluate_probe(
        model=reference_model,
        reference_model=reference_model,
        corpus=corpus,
        bga_sampler=bga_audit,
        teacher=teacher,
        teacher_references=teacher_audit,
        device=device,
    )
    candidate_metrics = _evaluate_probe(
        model=candidate_model,
        reference_model=reference_model,
        corpus=corpus,
        bga_sampler=bga_audit,
        teacher=teacher,
        teacher_references=teacher_audit,
        device=device,
    )
    audit = {
        "baseline": {name: asdict(metric) for name, metric in baseline_metrics.items()},
        "candidate": {
            name: asdict(metric) for name, metric in candidate_metrics.items()
        },
        "value_state_sha256": semantic_state_sha256(candidate_model.value.state_dict()),
    }
    audit["qualification_gates"] = audit_gates(audit)
    return audit


def create_crossfit_training_mix(
    *,
    pair_split_sha256: str,
    bga_split_sha256: str,
    sidecar_manifest_sha256: str,
    teacher_index_manifest_sha256: str,
) -> dict[str, object]:
    digests = (
        pair_split_sha256,
        bga_split_sha256,
        sidecar_manifest_sha256,
        teacher_index_manifest_sha256,
    )
    if any(
        len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for digest in digests
    ):
        raise TeacherDistillationError("crossfit training identity is invalid")
    mix: dict[str, object] = {
        "contract_id": CROSSFIT_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile_id": CROSSFIT_PROFILE_ID,
        "inputs": {
            "warm_start_manifest_sha256": EXPECTED_WARM_START_MANIFEST_SHA256,
            "warm_start_checkpoint_sha256": EXPECTED_WARM_START_CHECKPOINT_SHA256,
            "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "g0_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
            "rapid_v9_report_sha256": EXPECTED_V9_REPORT_SHA256,
            "rapid_v9_pair_split_sha256": EXPECTED_V9_PAIR_SPLIT_SHA256,
            "teacher_policy": TEACHER_POLICY,
            "teacher_policy_hash": TEACHER_POLICY_HASH,
            "pair_split_manifest_sha256": pair_split_sha256,
            "bga_split_manifest_sha256": bga_split_sha256,
            "sidecar_manifest_sha256": sidecar_manifest_sha256,
            "teacher_index_manifest_sha256": teacher_index_manifest_sha256,
        },
        "configuration": {
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "maximum_updates": UPDATES,
            "batch_size": BATCH_SIZE,
            "expert_batch_size": EXPERT_BATCH_SIZE,
            "teacher_batch_size": TEACHER_BATCH_SIZE,
            "expert_weight": 0.5,
            "teacher_weight": 0.5,
            "reference_kl_weight": REFERENCE_KL_WEIGHT,
            "trainable": "all_policy_path_parameters",
            "value_head": "frozen_zero",
            "device": "cuda",
            "dtype": "float32",
        },
        "endpoint_selection": {
            "probe_every_updates": 1,
            "teacher_nll_improvement": 0.02,
            "teacher_accuracy_improvement": 0.005,
            "maximum_bga_nll_increase": 0.002,
            "maximum_bga_accuracy_decrease": 0.001,
            "maximum_kl": 0.01,
            "teacher_argmax_changed": [0.01, 0.08],
            "rank": ["teacher_nll_ascending", "bga_nll_ascending", "update_ascending"],
        },
        "final_audit": {
            "teacher_nll_improvement": 0.02,
            "teacher_accuracy_improvement": 0.01,
            "maximum_bga_nll_increase": 0.005,
            "maximum_bga_accuracy_decrease": 0.0025,
            "maximum_kl": 0.02,
            "teacher_argmax_changed": [0.01, 0.10],
        },
        "samplers": {
            "expert_update": "one-step-crossfit-v1-bga-update",
            "bga_control": "one-step-crossfit-v1-bga-control",
            "bga_audit": "one-step-crossfit-v1-bga-audit",
            "teacher_update": "one-step-crossfit-v1-teacher-update",
            "teacher_control": "all_16_control_pairs",
            "teacher_audit": "all_16_audit_pairs",
        },
    }
    mix["manifest_sha256"] = semantic_sha256(mix)
    return mix

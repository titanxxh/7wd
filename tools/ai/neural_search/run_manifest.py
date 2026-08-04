from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .actor_sweep import ACTOR_COUNTS, FORMAL_PROBE_SECONDS, select_actor_count
from .bundle import (
    ACTION_COUNT,
    BELIEF_PROPOSAL_CONTRACT,
    INFORMATION_STATE_SIZE,
    RAPID_SEARCH_CONTRACT,
    RNG_CONTRACT,
    TARGET_CONTRACT,
    repository_contracts,
)
from .learner import LearnerConfig
from .model import HIDDEN_SIZE, MODEL_ARCHITECTURE, RESIDUAL_BLOCKS, parameter_count
from .rapid import (
    MILESTONE_GENERATIONS,
    RAPID_CONFIRMATION_ROOTS,
    RAPID_CONFIRMATION_START,
    RAPID_FIRST_PHASE_MAXIMUM_SECONDS,
    RAPID_MAXIMUM_SECONDS,
    RAPID_RUN_CONTRACT_ID,
    RAPID_STAGE_DEADLINE_MINUTES,
    RAPID_STAGE_START_MINUTES,
    RAPID_TREND_ROOTS,
    RAPID_TREND_START,
)
from .split import RECOVERY_HELDOUT_GROUPS, RUN_SEED, TRAIN_GROUPS, semantic_sha256
from .warmstart import WarmStartConfig, initialize_model


RUNTIME_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)


class RunManifestError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, object]:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise RunManifestError(f"run input is missing or symlinked: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RunManifestError(f"run input is invalid JSON: {path}") from error


def _sealed(path: Path, field: str) -> dict[str, object]:
    value = _json(path)
    claimed = value.get(field)
    identity = {key: item for key, item in value.items() if key != field}
    if claimed != semantic_sha256(identity):
        raise RunManifestError(f"run input {field} differs: {path}")
    return value


def _parse_started_at(value: str) -> datetime:
    try:
        started = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise RunManifestError("rapid run start time is not ISO-8601") from error
    if started.tzinfo is None:
        raise RunManifestError("rapid run start time must include a timezone")
    return started.astimezone(timezone.utc)


def create_rapid_run_manifest(
    *,
    source_commit: str,
    started_at: str,
    prepared_at: str,
    preflight_path: Path,
    precision_path: Path,
    compile_path: Path,
    actor_sweep_path: Path,
    resume_smoke_path: Path,
    split_path: Path,
    corpus_path: Path,
) -> dict[str, object]:
    if len(source_commit) != 40 or any(
        character not in "0123456789abcdef" for character in source_commit
    ):
        raise RunManifestError("rapid source commit is invalid")
    started = _parse_started_at(started_at)
    prepared = _parse_started_at(prepared_at)
    if prepared < started or prepared > started + timedelta(
        seconds=RAPID_FIRST_PHASE_MAXIMUM_SECONDS
    ):
        raise RunManifestError("first-phase gates finished outside the 30-minute window")
    preflight = _json(preflight_path)
    precision = _sealed(precision_path, "report_sha256")
    compile_report = _sealed(compile_path, "report_sha256")
    actors = _sealed(actor_sweep_path, "report_sha256")
    resume = _sealed(resume_smoke_path, "report_sha256")
    split = _sealed(split_path, "manifest_sha256")
    corpus = _sealed(corpus_path, "manifest_sha256")
    if (
        preflight.get("source", {}).get("commit") != source_commit
        or preflight.get("image", {}).get("id") != RUNTIME_IMAGE_ID
        or preflight.get("open_spiel", {}).get("num_distinct_actions") != 4512
        or preflight.get("open_spiel", {}).get("information_state_tensor_size")
        != 18_134
        or not preflight.get("torch", {}).get("cuda_available")
        or not preflight.get("torch", {}).get("bf16_supported")
        or preflight.get("ctest", {}).get("failed") != 0
        or preflight.get("ctest", {}).get("excluded_project_tests")
        != ["duel_mccfr_subgame_test"]
    ):
        raise RunManifestError("DGX preflight does not match the rapid contract")
    if (
        precision.get("selected_precision") not in ("bfloat16", "float32_tf32")
        or precision.get("bf16_qualified")
        != (precision.get("selected_precision") == "bfloat16")
        or compile_report.get("selected_execution") not in ("compiled", "eager")
        or compile_report.get("precision") != precision.get("selected_precision")
        or compile_report.get("compile_qualified")
        != (compile_report.get("selected_execution") == "compiled")
        or actors.get("actor_counts") != list(ACTOR_COUNTS)
        or actors.get("probe_mode") != "minimum-duration-complete-waves"
        or actors.get("minimum_probe_seconds") != FORMAL_PROBE_SECONDS
        or actors.get("fixed_waves_per_probe") is not None
        or actors.get("selected_actor_count") not in ACTOR_COUNTS
        or [row.get("actor_count") for row in actors.get("rows", [])]
        != list(ACTOR_COUNTS)
        or any(row.get("games_per_second", 0) <= 0 for row in actors.get("rows", []))
        or any(not row.get("stable") for row in actors.get("rows", []))
        or actors.get("selected_actor_count")
        != select_actor_count(actors.get("rows", []))
        or any(
            row.get("maximum_wave_queue_wait_p95_ms", 51) > 50
            for row in actors.get("rows", [])
        )
        or not resume.get("passed")
        or resume.get("checkpoint_seconds", 61) > 60
        or resume.get("resume_seconds", 61) > 60
        or resume.get("queue_wait_p95_ms", 51) > 50
    ):
        raise RunManifestError("first-phase execution gates did not qualify")
    if (
        split.get("train", {}).get("groups") != TRAIN_GROUPS
        or split.get("recovery_supervised_heldout", {}).get("groups")
        != RECOVERY_HELDOUT_GROUPS
        or split.get("cross_partition_group_leakage") != 0
        or split.get("selection", {}).get("sample_payloads_read")
        or split.get("recovery_supervised_heldout", {}).get("sample_payloads_read")
        or corpus.get("partition", {}).get("groups") != TRAIN_GROUPS
        or corpus.get("partition", {}).get("heldout_sample_payloads_opened")
        or corpus.get("source", {}).get("split_manifest_sha256")
        != split.get("manifest_sha256")
    ):
        raise RunManifestError("demonstration split or train corpus contract differs")
    deadline = started + timedelta(seconds=RAPID_MAXIMUM_SECONDS)
    selected_actor_row = next(
        row
        for row in actors["rows"]
        if row["actor_count"] == actors["selected_actor_count"]
    )
    manifest: dict[str, object] = {
        "contract_id": RAPID_RUN_CONTRACT_ID,
        "schema_version": 1,
        "source_commit": source_commit,
        "run_seed": RUN_SEED,
        "wall_clock": {
            "started_at": started.isoformat(),
            "first_phase_gates_completed_at": prepared.isoformat(),
            "deadline": deadline.isoformat(),
            "maximum_seconds": RAPID_MAXIMUM_SECONDS,
        },
        "runtime": {
            "image_id": RUNTIME_IMAGE_ID,
            "preflight_file_sha256": _sha256_file(preflight_path),
            "preflight_runner_sha256": preflight["evaluation_runner"]["sha256"],
            "precision_report_sha256": precision["report_sha256"],
            "selected_precision": precision["selected_precision"],
            "compile_report_sha256": compile_report["report_sha256"],
            "selected_execution": compile_report["selected_execution"],
            "actor_sweep_report_sha256": actors["report_sha256"],
            "selected_actor_count": actors["selected_actor_count"],
            "selected_actor_games_per_second": selected_actor_row[
                "games_per_second"
            ],
            "resume_smoke_report_sha256": resume["report_sha256"],
        },
        "data": {
            "split_manifest_sha256": split["manifest_sha256"],
            "demonstration_corpus_sha256": corpus["manifest_sha256"],
            "audit_manifest_sha256": corpus["source"]["audit_manifest_sha256"],
            "audit_dataset_sha256": corpus["source"]["dataset_sha256"],
            "train_groups": TRAIN_GROUPS,
            "recovery_supervised_heldout_groups": RECOVERY_HELDOUT_GROUPS,
            "heldout_payloads_opened": False,
        },
        "model": {
            "architecture": MODEL_ARCHITECTURE,
            "information_state_size": INFORMATION_STATE_SIZE,
            "action_count": ACTION_COUNT,
            "input": "float32_information_state_and_bool_legal_mask",
            "output": "masked_policy_logits_and_actor_value",
            "hidden_size": HIDDEN_SIZE,
            "residual_blocks": RESIDUAL_BLOCKS,
            "parameters": parameter_count(initialize_model()),
            "warm_start": asdict(WarmStartConfig()),
            "learner": asdict(LearnerConfig()),
        },
        "search": RAPID_SEARCH_CONTRACT,
        "belief_proposal": dict(BELIEF_PROPOSAL_CONTRACT),
        "rng": dict(RNG_CONTRACT),
        "contracts": repository_contracts(),
        "targets": dict(TARGET_CONTRACT),
        "schedule": {
            "milestone_generations": MILESTONE_GENERATIONS,
            "games_per_generation": 256,
            "learner_updates_per_generation": 64,
            "total_generations": 4,
            "total_self_play_games": 1_024,
            "total_learner_updates": 256,
            "stage_start_minutes": RAPID_STAGE_START_MINUTES,
            "stage_deadline_minutes": RAPID_STAGE_DEADLINE_MINUTES,
            "rapid_trend": {
                "root_start": RAPID_TREND_START,
                "root_count": RAPID_TREND_ROOTS,
            },
            "rapid_confirmation": {
                "root_start": RAPID_CONFIRMATION_START,
                "root_count": RAPID_CONFIRMATION_ROOTS,
                "read_once_after_g4_freeze": True,
            },
            "test_v1": {
                "root_start": 40_000,
                "root_count": 8_192,
                "read_during_rapid": False,
            },
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest

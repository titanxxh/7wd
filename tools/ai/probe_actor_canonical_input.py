#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import resource
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.actor_canonical import (  # noqa: E402
    CANONICALIZATION_CONTRACT_SHA256,
    MODEL_ARCHITECTURE,
    ActorCanonicalDenseResMlp,
    DensePolicyTrainingAdapter,
    canonicalize_actor_input,
)
from tools.ai.neural_search.actor_canonical_probe import (  # noqa: E402
    CONTRACT_ID,
    COMPILED_LOGIT_ATOL,
    EVALUATION_BATCH_SIZE,
    EXPECTED_PARTITION_GROUPS,
    EXPECTED_PARTITION_SAMPLES,
    EXPECTED_STRUCTURAL_ZERO_CELLS,
    EXPECTED_SUPPORTED_CELL_SAMPLES,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    FIRST_PROGRESS_UPDATE,
    REPORT_CONTRACT_ID,
    RUN_SEED,
    SCHEMA_VERSION,
    TOTAL_DEADLINE_SECONDS,
    TRAIN_BATCH_SIZE,
    TRAIN_UPDATES,
    ActorCanonicalProbeError,
    partition_gates,
    reproducible_view,
)
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.model import DenseResMlp  # noqa: E402
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.sampling import (  # noqa: E402
    DemonstrationGame,
    DemonstrationReference,
    DemonstrationSampler,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WarmStartConfig,
    build_optimizer,
    initialize_model,
    model_initialization_seed,
    semantic_state_sha256,
    warm_start_step,
)


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
CORPUS_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
BGA_SPLIT_PATH = ROOT / (
    "artifacts/ai-training/rapid-v15-one-step-preference/"
    "seed-20260803-v1/training/bga-split.json"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v35-actor-canonical-input/development-v1"
)
EXPECTED_CORPUS_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
EXPECTED_CORPUS_FILE_SHA256 = (
    "7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53"
)
EXPECTED_BGA_SPLIT_SHA256 = (
    "dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd"
)
EXPECTED_BGA_SPLIT_FILE_SHA256 = (
    "1d26da4c5a2987296a4dd2e9d781c75b79f7d27a4c4e081173c2ed94d176dd31"
)
UPDATE_STREAM = "rapid-v35-actor-canonical:update"
REFERENCE_HASH_CONTRACT = "rapid-v35-demonstration-references-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _private_regular_file(path: Path) -> None:
    path = Path(path)
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise ActorCanonicalProbeError(
            f"actor-canonical input is missing, symlinked, or exposed: {path}"
        )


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
        raise ActorCanonicalProbeError(
            "actor-canonical development requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _sealed_manifest(
    path: Path, *, expected_semantic: str, expected_file: str
) -> dict[str, object]:
    _private_regular_file(path)
    if _sha256_file(path) != expected_file:
        raise ActorCanonicalProbeError(
            f"actor-canonical manifest file differs: {path}"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("manifest_sha256") != expected_semantic
        or semantic_sha256(identity) != expected_semantic
    ):
        raise ActorCanonicalProbeError(
            f"actor-canonical manifest semantic identity differs: {path}"
        )
    return value


def _partition_games(
    corpus: MappedDemonstrationCorpus,
    split: Mapping[str, object],
    partition: str,
) -> tuple[dict[str, object], ...]:
    groups = split.get(partition)
    if (
        not isinstance(groups, list)
        or len(groups) != EXPECTED_PARTITION_GROUPS[partition]
        or len(groups) != len(set(groups))
    ):
        raise ActorCanonicalProbeError(
            f"actor-canonical {partition} group identity differs"
        )
    group_set = set(groups)
    games = tuple(
        sorted(
            (
                game
                for game in corpus.manifest["games"]
                if game["group_id"] in group_set
            ),
            key=lambda game: int(game["row_start"]),
        )
    )
    if {str(game["group_id"]) for game in games} != group_set:
        raise ActorCanonicalProbeError(
            f"actor-canonical {partition} corpus coverage differs"
        )
    samples = sum(int(game["decisions"]) for game in games)
    if samples != EXPECTED_PARTITION_SAMPLES[partition]:
        raise ActorCanonicalProbeError(
            f"actor-canonical {partition} sample count differs"
        )
    return games


def _all_references(
    games: Sequence[Mapping[str, object]], partition: str
) -> tuple[DemonstrationReference, ...]:
    references = tuple(
        DemonstrationReference(
            str(game["group_id"]), str(game["game_id"]), decision_offset
        )
        for game in games
        for decision_offset in range(int(game["decisions"]))
    )
    if len(references) != EXPECTED_PARTITION_SAMPLES[partition]:
        raise ActorCanonicalProbeError(
            f"actor-canonical {partition} references differ"
        )
    return references


def _training_sampler(
    games: Sequence[Mapping[str, object]],
) -> DemonstrationSampler:
    sampler = DemonstrationSampler(
        (
            DemonstrationGame(
                str(game["group_id"]),
                str(game["game_id"]),
                int(game["decisions"]),
            )
            for game in games
        ),
        run_seed=RUN_SEED,
        stream=UPDATE_STREAM,
    )
    if sampler.group_count != EXPECTED_PARTITION_GROUPS["update"]:
        raise ActorCanonicalProbeError(
            "actor-canonical update sampler group count differs"
        )
    return sampler


def _update_reference_hash(
    digest: "hashlib._Hash", references: Sequence[DemonstrationReference]
) -> None:
    for reference in references:
        digest.update(reference.group_id.encode())
        digest.update(b"\0")
        digest.update(reference.game_id.encode())
        digest.update(b"\0")
        digest.update(int(reference.decision_offset).to_bytes(4, "little"))


def _fresh_model(
    *, canonical: bool, initial_state: Mapping[str, object], device
):
    if canonical:
        model = ActorCanonicalDenseResMlp()
        model.backbone.load_state_dict(initial_state)
        model = model.to(device)
        backbone = model.backbone
    else:
        model = DenseResMlp()
        model.load_state_dict(initial_state)
        model = model.to(device)
        backbone = model
    return model, backbone


def _train_arm(
    *,
    arm: str,
    initial_state: Mapping[str, object],
    corpus: MappedDemonstrationCorpus,
    update_games: Sequence[Mapping[str, object]],
    device,
    repetition: int,
    formal_started: float,
    progress: dict[str, object],
):
    import torch

    canonical = arm == "canonical"
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    model, backbone = _fresh_model(
        canonical=canonical, initial_state=initial_state, device=device
    )
    initial_hash = semantic_state_sha256(backbone.state_dict())
    optimizer = build_optimizer(backbone, WarmStartConfig())
    training_adapter = DensePolicyTrainingAdapter(
        backbone, canonical=canonical
    ).to(device)
    compiled = torch.compile(training_adapter, fullgraph=True)
    sampler = _training_sampler(update_games)
    reference_digest = hashlib.sha256()
    reference_digest.update(REFERENCE_HASH_CONTRACT.encode())
    reference_digest.update(b"\0")
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    last_metric = None
    for update in range(TRAIN_UPDATES):
        references = sampler.sample_batch(
            update * TRAIN_BATCH_SIZE, TRAIN_BATCH_SIZE
        )
        _update_reference_hash(reference_digest, references)
        batch = corpus.batch(references)
        information = torch.from_numpy(batch.information_state).to(device)
        legal = torch.from_numpy(batch.legal_mask).to(device)
        action = torch.from_numpy(batch.expert_action).to(device)
        last_metric = warm_start_step(
            backbone,
            optimizer,
            information,
            legal,
            action,
            config=WarmStartConfig(),
            use_bfloat16=False,
            forward_model=compiled,
        )
        completed = update + 1
        if completed == FIRST_PROGRESS_UPDATE:
            elapsed = time.monotonic() - formal_started
            event = {
                "event": "training_progress",
                "repetition": repetition,
                "arm": arm,
                "updates": completed,
                "elapsed_seconds": elapsed,
            }
            print(json.dumps(event, sort_keys=True), flush=True)
            if repetition == 1 and arm == "raw" and "first_seconds" not in progress:
                progress["first_seconds"] = elapsed
                progress["event"] = event
        if time.monotonic() - formal_started >= TOTAL_DEADLINE_SECONDS:
            raise ActorCanonicalProbeError(
                "actor-canonical development exceeded total deadline"
            )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    peak_cuda = torch.cuda.max_memory_allocated()
    del compiled, optimizer, training_adapter
    torch.cuda.empty_cache()
    model.eval()
    if last_metric is None:
        raise ActorCanonicalProbeError("actor-canonical arm performed no updates")
    if any(bool(torch.count_nonzero(value).item()) for value in backbone.value.parameters()):
        raise ActorCanonicalProbeError("actor-canonical value head changed")
    return model, {
        "arm": arm,
        "canonical_input": canonical,
        "initial_state_sha256": initial_hash,
        "endpoint_state_sha256": semantic_state_sha256(backbone.state_dict()),
        "reference_sha256": reference_digest.hexdigest(),
        "updates": TRAIN_UPDATES,
        "samples": TRAIN_UPDATES * TRAIN_BATCH_SIZE,
        "final_loss": last_metric.loss,
        "final_gradient_norm": last_metric.gradient_norm,
        "elapsed_seconds": elapsed,
        "peak_cuda_bytes": peak_cuda,
    }


def _empty_accumulator() -> dict[str, object]:
    return {"nll_sum": 0.0, "correct": 0, "samples": 0}


def _add_metric(
    accumulator: dict[str, object], losses: np.ndarray, correct: np.ndarray
) -> None:
    accumulator["nll_sum"] += float(losses.astype(np.float64).sum())
    accumulator["correct"] += int(correct.sum())
    accumulator["samples"] += int(len(losses))


def _finish_metric(accumulator: Mapping[str, object]) -> dict[str, object]:
    samples = int(accumulator["samples"])
    if samples < 1:
        raise ActorCanonicalProbeError("actor-canonical metric cell is empty")
    nll = float(accumulator["nll_sum"]) / samples
    accuracy = int(accumulator["correct"]) / samples
    if not math.isfinite(nll) or not math.isfinite(accuracy):
        raise ActorCanonicalProbeError("actor-canonical metric is non-finite")
    return {"nll": nll, "accuracy": accuracy, "samples": samples}


def _evaluate_partition(
    *,
    model,
    canonical: bool,
    corpus: MappedDemonstrationCorpus,
    references: Sequence[DemonstrationReference],
    partition: str,
    device,
) -> dict[str, object]:
    import torch
    from torch.nn import functional as F

    accumulators = {
        "overall": _empty_accumulator(),
        "actor_0": _empty_accumulator(),
        "actor_1": _empty_accumulator(),
        "actor_0|starter_true": _empty_accumulator(),
        "actor_1|starter_false": _empty_accumulator(),
    }
    structural_zero_counts = {
        cell: 0 for cell in EXPECTED_STRUCTURAL_ZERO_CELLS
    }
    input_digest = hashlib.sha256()
    input_digest.update(f"rapid-v35:{partition}:payload-v1".encode())
    input_digest.update(b"\0")
    legal_exact = True
    zero_value = True
    canonical_identity = True
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(references), EVALUATION_BATCH_SIZE):
            selected = references[offset : offset + EVALUATION_BATCH_SIZE]
            batch = corpus.batch(selected)
            input_digest.update(
                np.asarray(batch.information_state, dtype="<f4").tobytes()
            )
            input_digest.update(
                np.asarray(batch.legal_mask, dtype=np.bool_).tobytes()
            )
            input_digest.update(
                np.asarray(batch.expert_action, dtype="<i8").tobytes()
            )
            information = torch.from_numpy(batch.information_state).to(device)
            legal = torch.from_numpy(batch.legal_mask).to(device)
            action = torch.from_numpy(batch.expert_action).to(device)
            information_before = information.clone()
            legal_before = legal.clone()
            logits, values = model(information, legal)
            legal_exact = bool(
                legal_exact
                and torch.equal(legal, legal_before)
                and torch.equal(information, information_before)
                and torch.all(logits[~legal] == -1.0e9).item()
                and torch.all(torch.isfinite(logits[legal])).item()
            )
            zero_value = bool(zero_value and torch.all(values == 0).item())
            if canonical:
                transformed = canonicalize_actor_input(information)
                canonical_identity = bool(
                    canonical_identity
                    and torch.all(transformed[:, 2] == 1).item()
                    and torch.equal(
                        canonicalize_actor_input(transformed), transformed
                    )
                )
            losses = F.cross_entropy(logits, action, reduction="none").cpu().numpy()
            correct = (logits.argmax(dim=1) == action).cpu().numpy()
            actor = np.asarray(batch.information_state[:, 2], dtype=np.int64) - 1
            game_start = (
                np.asarray(batch.information_state[:, 7], dtype=np.int64) - 4
            )
            if not np.all((actor == 0) | (actor == 1)) or not np.all(
                (game_start == 0) | (game_start == 1)
            ):
                raise ActorCanonicalProbeError(
                    "actor-canonical actor or game-start code differs"
                )
            _add_metric(accumulators["overall"], losses, correct)
            for actor_id in (0, 1):
                actor_mask = actor == actor_id
                _add_metric(
                    accumulators[f"actor_{actor_id}"],
                    losses[actor_mask],
                    correct[actor_mask],
                )
                for starter in (False, True):
                    cell_mask = actor_mask & ((game_start == actor) == starter)
                    cell = f"actor_{actor_id}|starter_{str(starter).lower()}"
                    if cell in accumulators:
                        _add_metric(
                            accumulators[cell],
                            losses[cell_mask],
                            correct[cell_mask],
                        )
                    else:
                        structural_zero_counts[cell] += int(cell_mask.sum())
    result = {
        "overall": _finish_metric(accumulators["overall"]),
        "actors": {
            str(actor): _finish_metric(accumulators[f"actor_{actor}"])
            for actor in (0, 1)
        },
        "cells": {
            key: _finish_metric(value)
            for key, value in accumulators.items()
            if "|" in key
        },
        "structural_zero_cells": structural_zero_counts,
        "input_sha256": input_digest.hexdigest(),
        "legal_mask_exact": legal_exact,
        "zero_value": zero_value,
        "canonical_identity": canonical_identity,
    }
    if result["overall"]["samples"] != EXPECTED_PARTITION_SAMPLES[partition]:
        raise ActorCanonicalProbeError(
            f"actor-canonical {partition} evaluation count differs"
        )
    if {
        key: int(value["samples"]) for key, value in result["cells"].items()
    } != EXPECTED_SUPPORTED_CELL_SAMPLES[partition]:
        raise ActorCanonicalProbeError(
            f"actor-canonical {partition} supported cell count differs"
        )
    if any(structural_zero_counts.values()):
        raise ActorCanonicalProbeError(
            f"actor-canonical {partition} structural zero cell is populated"
        )
    return result


def _run_repetition(
    *,
    repetition: int,
    initial_state: Mapping[str, object],
    initial_state_sha256: str,
    corpus: MappedDemonstrationCorpus,
    update_games: Sequence[Mapping[str, object]],
    control_references: Sequence[DemonstrationReference],
    device,
    formal_started: float,
    progress: dict[str, object],
):
    arms = {}
    models = {}
    for arm in ("raw", "canonical"):
        model, arm_report = _train_arm(
            arm=arm,
            initial_state=initial_state,
            corpus=corpus,
            update_games=update_games,
            device=device,
            repetition=repetition,
            formal_started=formal_started,
            progress=progress,
        )
        if arm_report["initial_state_sha256"] != initial_state_sha256:
            raise ActorCanonicalProbeError(
                "actor-canonical arms did not share initialization"
            )
        arms[arm] = arm_report
        models[arm] = model
    if arms["raw"]["reference_sha256"] != arms["canonical"]["reference_sha256"]:
        raise ActorCanonicalProbeError(
            "actor-canonical arms did not share update references"
        )
    control = {
        arm: _evaluate_partition(
            model=models[arm],
            canonical=arm == "canonical",
            corpus=corpus,
            references=control_references,
            partition="control",
            device=device,
        )
        for arm in ("raw", "canonical")
    }
    gates = partition_gates(control["raw"], control["canonical"])
    return (
        {
            "repetition": repetition,
            "repetition_contract": CONTRACT_ID,
            "initial_state_sha256": initial_state_sha256,
            "arms": arms,
            "control": control,
            "control_gates": gates,
        },
        models,
    )


def _model_parity(
    *,
    model: ActorCanonicalDenseResMlp,
    corpus: MappedDemonstrationCorpus,
    references: Sequence[DemonstrationReference],
    device,
) -> dict[str, object]:
    import torch

    batch = corpus.batch(references[:32])
    information = torch.from_numpy(batch.information_state).to(device)
    legal = torch.from_numpy(batch.legal_mask).to(device)
    model.eval()
    with torch.inference_mode():
        eager = model(information, legal)
        scripted_model = torch.jit.script(copy.deepcopy(model)).eval()
        scripted = scripted_model(information, legal)
        compiled_model = torch.compile(copy.deepcopy(model).eval(), fullgraph=True)
        compiled = compiled_model(information, legal)
    scripted_exact = torch.equal(eager[0], scripted[0]) and torch.equal(
        eager[1], scripted[1]
    )
    compiled_legal_max_abs = float(
        (eager[0][legal] - compiled[0][legal]).abs().max().item()
    )
    compiled_within_tolerance = compiled_legal_max_abs <= COMPILED_LOGIT_ATOL
    compiled_argmax_exact = torch.equal(
        eager[0].argmax(dim=1), compiled[0].argmax(dim=1)
    )
    compiled_value_exact = torch.equal(eager[1], compiled[1])
    compiled_illegal_exact = bool(torch.all(compiled[0][~legal] == -1.0e9).item())
    result = {
        "samples": 32,
        "eager_sha256": semantic_state_sha256(eager),
        "torchscript_sha256": semantic_state_sha256(scripted),
        "compiled_sha256": semantic_state_sha256(compiled),
        "torchscript_exact": scripted_exact,
        "compiled_legal_max_abs": compiled_legal_max_abs,
        "compiled_logit_atol": COMPILED_LOGIT_ATOL,
        "compiled_within_tolerance": compiled_within_tolerance,
        "compiled_argmax_exact": compiled_argmax_exact,
        "compiled_value_exact": compiled_value_exact,
        "compiled_illegal_exact": compiled_illegal_exact,
        "passed": bool(
            scripted_exact
            and compiled_within_tolerance
            and compiled_argmax_exact
            and compiled_value_exact
            and compiled_illegal_exact
        ),
    }
    del compiled_model, scripted_model
    torch.cuda.empty_cache()
    return result


def _cgroup_memory_peak() -> int | None:
    path = Path("/sys/fs/cgroup/memory.peak")
    if not path.is_file():
        return None
    value = path.read_text(encoding="ascii").strip()
    return int(value) if value.isdigit() else None


def _configure_runtime():
    import torch

    if not torch.cuda.is_available():
        raise ActorCanonicalProbeError("actor-canonical CUDA device is unavailable")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ActorCanonicalProbeError(
            "actor-canonical CUBLAS_WORKSPACE_CONFIG differs"
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    return torch.device("cuda")


def run_development(*, output: Path) -> int:
    import torch

    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise ActorCanonicalProbeError(
            "actor-canonical output differs from preregistration"
        )
    if output.exists():
        raise ActorCanonicalProbeError("actor-canonical output exists")
    source = _source_identity()
    corpus_manifest = _sealed_manifest(
        CORPUS_ROOT / "manifest.json",
        expected_semantic=EXPECTED_CORPUS_SHA256,
        expected_file=EXPECTED_CORPUS_FILE_SHA256,
    )
    bga_split = _sealed_manifest(
        BGA_SPLIT_PATH,
        expected_semantic=EXPECTED_BGA_SPLIT_SHA256,
        expected_file=EXPECTED_BGA_SPLIT_FILE_SHA256,
    )
    if bga_split.get("source_corpus_sha256") != EXPECTED_CORPUS_SHA256:
        raise ActorCanonicalProbeError(
            "actor-canonical BGA split does not bind corpus"
        )
    device = _configure_runtime()
    corpus = MappedDemonstrationCorpus(CORPUS_ROOT, verify_hashes=False)
    if corpus.manifest.get("manifest_sha256") != EXPECTED_CORPUS_SHA256:
        raise ActorCanonicalProbeError("actor-canonical mapped corpus differs")
    games = {
        partition: _partition_games(corpus, bga_split, partition)
        for partition in ("update", "control", "audit")
    }
    control_references = _all_references(games["control"], "control")

    initial_model = initialize_model(run_seed=RUN_SEED)
    initial_state = {
        name: value.detach().cpu().clone()
        for name, value in initial_model.state_dict().items()
    }
    initial_state_sha256 = semantic_state_sha256(initial_state)
    del initial_model

    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise ActorCanonicalProbeError(
            "stale actor-canonical output build root exists"
        )
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    progress: dict[str, object] = {}
    try:
        repetitions = []
        models = []
        for repetition in (1, 2):
            result, repetition_models = _run_repetition(
                repetition=repetition,
                initial_state=initial_state,
                initial_state_sha256=initial_state_sha256,
                corpus=corpus,
                update_games=games["update"],
                control_references=control_references,
                device=device,
                formal_started=started,
                progress=progress,
            )
            repetitions.append(result)
            models.append(repetition_models)
        if "first_seconds" not in progress:
            raise ActorCanonicalProbeError(
                "actor-canonical first progress event is missing"
            )
        if float(progress["first_seconds"]) >= FIRST_PROGRESS_DEADLINE_SECONDS:
            raise ActorCanonicalProbeError(
                "actor-canonical first progress missed deadline"
            )
        if reproducible_view(repetitions[0]) != reproducible_view(repetitions[1]):
            raise ActorCanonicalProbeError(
                "actor-canonical control repetitions are not bit-exact"
            )

        audit_read = bool(
            repetitions[0]["control_gates"]["passed"]
            and repetitions[1]["control_gates"]["passed"]
        )
        if audit_read:
            audit_references = _all_references(games["audit"], "audit")
            for repetition, repetition_models in zip(repetitions, models):
                audit = {
                    arm: _evaluate_partition(
                        model=repetition_models[arm],
                        canonical=arm == "canonical",
                        corpus=corpus,
                        references=audit_references,
                        partition="audit",
                        device=device,
                    )
                    for arm in ("raw", "canonical")
                }
                repetition["audit"] = audit
                repetition["audit_gates"] = partition_gates(
                    audit["raw"], audit["canonical"]
                )
            if reproducible_view(repetitions[0]) != reproducible_view(
                repetitions[1]
            ):
                raise ActorCanonicalProbeError(
                    "actor-canonical audit repetitions are not bit-exact"
                )

        parity = _model_parity(
            model=models[0]["canonical"],
            corpus=corpus,
            references=control_references,
            device=device,
        )
        if not parity["passed"]:
            raise ActorCanonicalProbeError(
                "actor-canonical eager/TorchScript/compile parity differs"
            )
        elapsed = time.monotonic() - started
        if elapsed >= TOTAL_DEADLINE_SECONDS:
            raise ActorCanonicalProbeError(
                "actor-canonical development exceeded total deadline"
            )
        reproducible = reproducible_view(repetitions[0]) == reproducible_view(
            repetitions[1]
        )
        passed = bool(
            reproducible
            and audit_read
            and repetitions[0].get("audit_gates", {}).get("passed", False)
            and repetitions[1].get("audit_gates", {}).get("passed", False)
            and parity["passed"]
        )
        verdict = "GO" if passed else "NO-GO"
        peak_cuda = max(
            int(arm["peak_cuda_bytes"])
            for repetition in repetitions
            for arm in repetition["arms"].values()
        )
        report: dict[str, object] = {
            "contract_id": REPORT_CONTRACT_ID,
            "mechanism_contract_id": CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            **source,
            "verdict": verdict,
            "candidate_use": (
                "actor-canonical-training-ticket-only"
                if verdict == "GO"
                else "forbidden"
            ),
            "selected": None,
            "inputs": {
                "demonstration_corpus_sha256": corpus_manifest["manifest_sha256"],
                "demonstration_manifest_file_sha256": EXPECTED_CORPUS_FILE_SHA256,
                "bga_split_sha256": bga_split["manifest_sha256"],
                "bga_split_file_sha256": EXPECTED_BGA_SPLIT_FILE_SHA256,
                "canonicalization_contract_sha256": CANONICALIZATION_CONTRACT_SHA256,
                "raw_model_architecture": "dense-resmlp-v1",
                "canonical_model_architecture": MODEL_ARCHITECTURE,
                "partition_groups": EXPECTED_PARTITION_GROUPS,
                "partition_samples": EXPECTED_PARTITION_SAMPLES,
                "supported_cell_samples": EXPECTED_SUPPORTED_CELL_SAMPLES,
                "structural_zero_cells": list(EXPECTED_STRUCTURAL_ZERO_CELLS),
                "payload_file_hashes_recomputed": False,
            },
            "training": {
                "run_seed": RUN_SEED,
                "model_initialization_seed": model_initialization_seed(RUN_SEED),
                "updates": TRAIN_UPDATES,
                "batch_size": TRAIN_BATCH_SIZE,
                "optimizer": "AdamW",
                "learning_rate": WarmStartConfig().learning_rate,
                "betas": [WarmStartConfig().beta1, WarmStartConfig().beta2],
                "weight_decay": WarmStartConfig().weight_decay,
                "gradient_clip": WarmStartConfig().gradient_clip,
                "update_stream": UPDATE_STREAM,
                "execution": "torch.compile-fullgraph-cuda-fp32-tf32-disabled",
            },
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "deterministic_algorithms": (
                    torch.are_deterministic_algorithms_enabled()
                ),
                "cublas_workspace_config": os.environ.get(
                    "CUBLAS_WORKSPACE_CONFIG"
                ),
                "peak_cuda_bytes": peak_cuda,
                "process_peak_rss_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "cgroup_memory_peak_bytes": _cgroup_memory_peak(),
                "snapshot": runtime_snapshot(),
            },
            "repetitions": repetitions,
            "reproducible": reproducible,
            "parity": parity,
            "audit_payload_read": audit_read,
            "bga_payload_partitions_read": (
                ["update", "control", "audit"]
                if audit_read
                else ["update", "control"]
            ),
            "recovery_heldout_read": False,
            "fresh_strength_roots_read": False,
            "selection_validation_test_read": False,
            "forbidden_inputs_read": [],
            "first_player_advantage_handling": (
                "actor-by-game-start diagnostic cells; future strength remains "
                "same-root double-seat"
            ),
            "first_progress": progress["event"],
            "first_progress_seconds": progress["first_seconds"],
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "elapsed_seconds": elapsed,
            "deadline_seconds": TOTAL_DEADLINE_SECONDS,
        }
        report["report_sha256"] = semantic_sha256(report)
        _write_private_json_once(building / "report.json", report)
        if [path.name for path in building.iterdir()] != ["report.json"]:
            raise ActorCanonicalProbeError(
                "actor-canonical output contains extra files"
            )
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
                    "audit_payload_read": audit_read,
                    "elapsed_seconds": elapsed,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0 if verdict == "GO" else 2
    except BaseException:
        if building.exists():
            shutil.rmtree(building)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the preregistered Rapid v35 actor-canonical input prototype."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ActorCanonicalProbeError as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error

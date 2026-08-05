from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .demonstrations import MappedDemonstrationCorpus
from .human_outcome_contextual_policy import sha256_array
from .outcome_values import MappedOutcomeValueIndex, OutcomeValueBatch
from .runtime import configure_fp32_tf32
from .split import semantic_sha256
from .structured_outcome_value import (
    FEATURE_CONTRACT_SHA256,
    FEATURE_COUNT,
    OBSERVATION_WIDTH,
    extract_structured_features,
)
from .warmstart import semantic_state_sha256


CONTRACT_ID = "rapid-v30-crossfit-trajectory-td-policy-v1"
DEVELOPMENT_REPORT_CONTRACT_ID = (
    "rapid-v30-crossfit-trajectory-td-policy-development-report-v1"
)
SCHEMA_VERSION = 1
RUN_SEED = 20_260_805
FULL_MODEL_SEED = 20_260_810
FOLD_COUNT = 5
VALUE_HIDDEN_SIZE = 256
VALUE_RESIDUAL_BLOCKS = 2
VALUE_UPDATES = 128
VALUE_BATCH_SIZE = 1_024
VALUE_LEARNING_RATE = 3.0e-4
VALUE_ADAM_BETAS = (0.9, 0.95)
VALUE_WEIGHT_DECAY = 1.0e-4
VALUE_GRADIENT_CLIP = 1.0
VALUE_PREDICTION_CLIP = 2.0
FEATURE_BATCH_SIZE = 2_048
PREDICTION_BATCH_SIZE = 8_192
TELESCOPING_TOLERANCE = 1.0e-6

PARTITION_COUNTS = {
    "update": {"groups": 329, "games": 984, "samples": 118_347},
    "control": {"groups": 64, "games": 226, "samples": 27_686},
    "audit": {"groups": 64, "games": 165, "samples": 19_264},
}
FOLD_COUNTS = {
    "groups": (65, 59, 64, 63, 78),
    "games": (175, 277, 179, 201, 152),
    "rows": (21_417, 33_389, 21_616, 23_932, 17_993),
}
PARTITION_DIAGNOSTICS = {
    "update": {
        "mixed_winner_groups": 122,
        "nonzero_fraction": 0.743280354,
        "residual_rms": 0.835260100,
    },
    "control": {
        "mixed_winner_groups": 25,
        "nonzero_fraction": 0.795383949,
        "residual_rms": 0.841509046,
    },
    "audit": {
        "mixed_winner_groups": 19,
        "nonzero_fraction": 0.680803571,
        "residual_rms": 0.797398630,
    },
}
EXPECTED_FEATURE_CONTRACT_SHA256 = (
    "3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e"
)


class TrajectoryTdPolicyError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrajectoryGame:
    index: int
    group_index: int
    group_id: str
    game_id: str
    global_row_start: int
    position_start: int
    decisions: int
    winner_seat: int
    residual_actor0: float
    fold: int

    @property
    def position_stop(self) -> int:
        return self.position_start + self.decisions


@dataclass(frozen=True)
class TrajectoryPartition:
    name: str
    rows: np.ndarray
    weights: np.ndarray
    group_index: np.ndarray
    game_index: np.ndarray
    group_positions: tuple[np.ndarray, ...]
    group_games: tuple[np.ndarray, ...]
    group_fold: np.ndarray
    labels: OutcomeValueBatch
    residual: np.ndarray
    games_index: tuple[TrajectoryGame, ...]
    group_count: int
    games: int
    identity_sha256: str
    diagnostics: Mapping[str, float | int]


def trajectory_fold(group_id: str) -> int:
    if not isinstance(group_id, str) or not group_id:
        raise TrajectoryTdPolicyError("trajectory group id is invalid")
    digest = hashlib.sha256(f"rapid-v30-fold:{group_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % FOLD_COUNT


def _partition_games(
    outcome: MappedOutcomeValueIndex, name: str
) -> list[Mapping[str, object]]:
    if name not in PARTITION_COUNTS:
        raise TrajectoryTdPolicyError("trajectory partition name is invalid")
    games = [
        game for game in outcome.manifest.get("games", [])
        if game.get("partition") == name
    ]
    if not games:
        raise TrajectoryTdPolicyError("trajectory partition is empty")
    return games


def build_trajectory_partition(
    outcome: MappedOutcomeValueIndex, name: str
) -> TrajectoryPartition:
    manifest_games = _partition_games(outcome, name)
    group_order: list[str] = []
    group_manifest_games: dict[str, list[Mapping[str, object]]] = {}
    for item in manifest_games:
        group_id = str(item.get("group_id", ""))
        if not group_id:
            raise TrajectoryTdPolicyError("trajectory group identity is empty")
        if group_id not in group_manifest_games:
            group_order.append(group_id)
            group_manifest_games[group_id] = []
        group_manifest_games[group_id].append(item)
    group_count = len(group_order)
    group_to_index = {group: index for index, group in enumerate(group_order)}
    group_actor0_mean: dict[str, float] = {}
    mixed_winner_groups = 0
    for group_id, games in group_manifest_games.items():
        outcomes = np.asarray(
            [1.0 if int(game.get("winner_seat", -1)) == 0 else -1.0 for game in games],
            dtype=np.float64,
        )
        if any(int(game.get("winner_seat", -1)) not in (0, 1) for game in games):
            raise TrajectoryTdPolicyError("trajectory winner seat is invalid")
        group_actor0_mean[group_id] = float(outcomes.mean())
        mixed_winner_groups += int(len(np.unique(outcomes)) == 2)

    row_chunks: list[np.ndarray] = []
    weight_chunks: list[np.ndarray] = []
    group_chunks: list[np.ndarray] = []
    game_chunks: list[np.ndarray] = []
    games: list[TrajectoryGame] = []
    position_start = 0
    for game_index, item in enumerate(manifest_games):
        group_id = str(item["group_id"])
        group_index = group_to_index[group_id]
        decisions = int(item.get("decisions", -1))
        global_start = int(item.get("row_start", -1))
        winner_seat = int(item.get("winner_seat", -1))
        if decisions < 1 or global_start < 0 or winner_seat not in (0, 1):
            raise TrajectoryTdPolicyError("trajectory game descriptor is invalid")
        actor0_result = 1.0 if winner_seat == 0 else -1.0
        residual_actor0 = actor0_result - group_actor0_mean[group_id]
        game_count = len(group_manifest_games[group_id])
        row_chunks.append(
            np.arange(global_start, global_start + decisions, dtype=np.int64)
        )
        weight_chunks.append(
            np.full(
                decisions,
                1.0 / (group_count * game_count * decisions),
                dtype=np.float64,
            )
        )
        group_chunks.append(np.full(decisions, group_index, dtype=np.int64))
        game_chunks.append(np.full(decisions, game_index, dtype=np.int64))
        games.append(
            TrajectoryGame(
                index=game_index,
                group_index=group_index,
                group_id=group_id,
                game_id=str(item.get("game_id", "")),
                global_row_start=global_start,
                position_start=position_start,
                decisions=decisions,
                winner_seat=winner_seat,
                residual_actor0=residual_actor0,
                fold=trajectory_fold(group_id),
            )
        )
        position_start += decisions

    rows = np.concatenate(row_chunks)
    weights = np.concatenate(weight_chunks)
    group_index = np.concatenate(group_chunks)
    game_index = np.concatenate(game_chunks)
    expected = PARTITION_COUNTS[name]
    if (
        group_count != expected["groups"]
        or len(games) != expected["games"]
        or len(rows) != expected["samples"]
        or len(np.unique(rows)) != len(rows)
        or not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1.0e-12)
        or not np.array_equal(np.unique(group_index), np.arange(group_count))
        or not np.array_equal(np.unique(game_index), np.arange(len(games)))
    ):
        raise TrajectoryTdPolicyError(f"trajectory {name} partition differs")

    labels = outcome.batch_rows(rows)
    residual = np.empty(len(rows), dtype=np.float64)
    for game in games:
        selected = slice(game.position_start, game.position_stop)
        actor = np.asarray(labels.actor[selected], dtype=np.int64)
        expected_target = np.where(actor == game.winner_seat, 1.0, -1.0)
        if not np.array_equal(labels.target_return[selected], expected_target):
            raise TrajectoryTdPolicyError("trajectory outcome labels differ")
        residual[selected] = np.where(
            actor == 0, game.residual_actor0, -game.residual_actor0
        )
    if not np.all(np.isfinite(residual)) or np.any(np.abs(residual) > 2.0):
        raise TrajectoryTdPolicyError("trajectory residual is invalid")

    for group in range(group_count):
        group_game_values = np.asarray(
            [game.residual_actor0 for game in games if game.group_index == group],
            dtype=np.float64,
        )
        if abs(float(group_game_values.mean())) > 1.0e-12:
            raise TrajectoryTdPolicyError("trajectory group residual is not centered")
        if not np.isclose(
            weights[group_index == group].sum(),
            1.0 / group_count,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise TrajectoryTdPolicyError("trajectory group weight differs")
    for game in games:
        expected_game_weight = 1.0 / (
            group_count * len(group_manifest_games[game.group_id])
        )
        if not np.isclose(
            weights[game.position_start : game.position_stop].sum(),
            expected_game_weight,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise TrajectoryTdPolicyError("trajectory game weight differs")

    group_positions = tuple(
        np.flatnonzero(group_index == group).astype(np.int64)
        for group in range(group_count)
    )
    group_games = tuple(
        np.asarray(
            [game.index for game in games if game.group_index == group],
            dtype=np.int64,
        )
        for group in range(group_count)
    )
    group_fold = np.asarray(
        [trajectory_fold(group_id) for group_id in group_order], dtype=np.int64
    )
    if name == "update":
        fold_groups = tuple(int(np.sum(group_fold == fold)) for fold in range(FOLD_COUNT))
        fold_games = tuple(
            int(sum(game.fold == fold for game in games))
            for fold in range(FOLD_COUNT)
        )
        fold_rows = tuple(
            int(sum(game.decisions for game in games if game.fold == fold))
            for fold in range(FOLD_COUNT)
        )
        if (
            fold_groups != tuple(FOLD_COUNTS["groups"])
            or fold_games != tuple(FOLD_COUNTS["games"])
            or fold_rows != tuple(FOLD_COUNTS["rows"])
        ):
            raise TrajectoryTdPolicyError("trajectory fold counts differ")

    nonzero_fraction = float(np.mean(residual != 0.0))
    residual_rms = float(math.sqrt(np.mean(np.square(residual))))
    diagnostics: dict[str, float | int] = {
        "mixed_winner_groups": mixed_winner_groups,
        "nonzero_fraction": nonzero_fraction,
        "residual_rms": residual_rms,
    }
    expected_diagnostic = PARTITION_DIAGNOSTICS[name]
    if (
        mixed_winner_groups != expected_diagnostic["mixed_winner_groups"]
        or not math.isclose(
            nonzero_fraction,
            float(expected_diagnostic["nonzero_fraction"]),
            rel_tol=0.0,
            abs_tol=5.0e-10,
        )
        or not math.isclose(
            residual_rms,
            float(expected_diagnostic["residual_rms"]),
            rel_tol=0.0,
            abs_tol=5.0e-10,
        )
    ):
        raise TrajectoryTdPolicyError("trajectory partition diagnostics differ")

    identity = {
        "name": name,
        "groups": group_count,
        "games": len(games),
        "samples": len(rows),
        "rows_sha256": sha256_array(rows.astype("<i8", copy=False)),
        "weights_sha256": sha256_array(weights.astype("<f8", copy=False)),
        "group_index_sha256": sha256_array(group_index.astype("<i8", copy=False)),
        "game_index_sha256": sha256_array(game_index.astype("<i8", copy=False)),
        "fold_sha256": sha256_array(group_fold.astype("<i8", copy=False)),
        "target_sha256": sha256_array(
            np.asarray(labels.target_return, dtype="<f4")
        ),
        "actor_sha256": sha256_array(np.asarray(labels.actor, dtype="<i8")),
        "age_sha256": sha256_array(np.asarray(labels.age, dtype="<i8")),
        "residual_sha256": sha256_array(residual.astype("<f8", copy=False)),
        "diagnostics": diagnostics,
    }
    return TrajectoryPartition(
        name=name,
        rows=rows,
        weights=weights,
        group_index=group_index,
        game_index=game_index,
        group_positions=group_positions,
        group_games=group_games,
        group_fold=group_fold,
        labels=labels,
        residual=residual,
        games_index=tuple(games),
        group_count=group_count,
        games=len(games),
        identity_sha256=semantic_sha256(identity),
        diagnostics=diagnostics,
    )


class GameUniformRowSampler:
    def __init__(
        self,
        partition: TrajectoryPartition,
        *,
        seed: int = RUN_SEED,
        allowed_groups: object | None = None,
    ) -> None:
        if allowed_groups is None:
            groups = np.arange(partition.group_count, dtype=np.int64)
        else:
            groups = np.asarray(allowed_groups, dtype=np.int64)
        if (
            groups.ndim != 1
            or not len(groups)
            or len(np.unique(groups)) != len(groups)
            or np.any(groups < 0)
            or np.any(groups >= partition.group_count)
        ):
            raise TrajectoryTdPolicyError("trajectory sampler groups are invalid")
        self.partition = partition
        self.allowed_groups = groups.copy()
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.rows_sampled = 0
        self.initial_state_sha256 = semantic_sha256(self.rng.bit_generator.state)

    def sample_positions(self, count: int) -> np.ndarray:
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise TrajectoryTdPolicyError("trajectory sampler count is invalid")
        group_ordinals = self.rng.integers(
            0, len(self.allowed_groups), size=count, dtype=np.int64
        )
        positions = np.empty(count, dtype=np.int64)
        for index, ordinal in enumerate(group_ordinals):
            group = int(self.allowed_groups[int(ordinal)])
            group_games = self.partition.group_games[group]
            game = self.partition.games_index[
                int(group_games[int(self.rng.integers(0, len(group_games)))])
            ]
            positions[index] = game.position_start + int(
                self.rng.integers(0, game.decisions)
            )
        self.rows_sampled += count
        return positions

    def final_state_sha256(self) -> str:
        return semantic_sha256(self.rng.bit_generator.state)


def extract_partition_features(
    corpus: MappedDemonstrationCorpus,
    partition: TrajectoryPartition,
    *,
    batch_size: int = FEATURE_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    if FEATURE_CONTRACT_SHA256 != EXPECTED_FEATURE_CONTRACT_SHA256:
        raise TrajectoryTdPolicyError("trajectory feature contract differs")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise TrajectoryTdPolicyError("trajectory feature batch size is invalid")
    features = np.empty((len(partition.rows), FEATURE_COUNT), dtype=np.float32)
    starter_self = np.empty(len(partition.rows), dtype=np.int64)
    for start in range(0, len(partition.rows), batch_size):
        stop = min(start + batch_size, len(partition.rows))
        information = corpus.information_rows(
            partition.rows[start:stop], width=OBSERVATION_WIDTH
        )
        chunk, starter = extract_structured_features(
            information,
            partition.labels.actor[start:stop],
            partition.labels.age[start:stop],
        )
        features[start:stop] = chunk
        starter_self[start:stop] = starter
    if (
        not np.all(np.isfinite(features))
        or not np.all(np.isin(starter_self, (0, 1)))
    ):
        raise TrajectoryTdPolicyError("trajectory feature output is invalid")
    return features, starter_self


class PotentialResidualBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.normalization = nn.LayerNorm(VALUE_HIDDEN_SIZE)
        self.input = nn.Linear(VALUE_HIDDEN_SIZE, VALUE_HIDDEN_SIZE)
        self.output = nn.Linear(VALUE_HIDDEN_SIZE, VALUE_HIDDEN_SIZE)

    def forward(self, value: Tensor) -> Tensor:
        residual = self.normalization(value)
        residual = F.silu(self.input(residual))
        return value + self.output(residual)


class TrajectoryPotentialMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(FEATURE_COUNT, VALUE_HIDDEN_SIZE)
        self.blocks = nn.ModuleList(
            PotentialResidualBlock() for _ in range(VALUE_RESIDUAL_BLOCKS)
        )
        self.final_normalization = nn.LayerNorm(VALUE_HIDDEN_SIZE)
        self.value = nn.Linear(VALUE_HIDDEN_SIZE, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
            raise ValueError("trajectory feature shape differs")
        hidden = F.silu(self.encoder(features))
        for block in self.blocks:
            hidden = block(hidden)
        return self.value(self.final_normalization(hidden)).squeeze(1)


@dataclass(frozen=True)
class PotentialTrainingMetric:
    update: int
    loss: float
    gradient_norm: float


def prepare_potential_model(
    *, device: torch.device, seed: int
) -> tuple[TrajectoryPotentialMlp, torch.optim.AdamW]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise TrajectoryTdPolicyError("trajectory value training requires CUDA")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    configure_fp32_tf32()
    model = TrajectoryPotentialMlp().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=VALUE_LEARNING_RATE,
        betas=VALUE_ADAM_BETAS,
        weight_decay=VALUE_WEIGHT_DECAY,
    )
    return model, optimizer


def potential_training_step(
    *,
    model: TrajectoryPotentialMlp,
    optimizer: torch.optim.AdamW,
    features: Tensor,
    target: Tensor,
    update: int,
) -> PotentialTrainingMetric:
    if (
        update < 1
        or update > VALUE_UPDATES
        or features.shape != (VALUE_BATCH_SIZE, FEATURE_COUNT)
        or target.shape != (VALUE_BATCH_SIZE,)
        or not bool(torch.all(torch.isfinite(target)).item())
    ):
        raise TrajectoryTdPolicyError("trajectory value training batch differs")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(features)
    loss = F.mse_loss(prediction, target)
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), VALUE_GRADIENT_CLIP
    )
    if not bool(torch.isfinite(loss).item()) or not bool(
        torch.isfinite(gradient_norm).item()
    ):
        raise TrajectoryTdPolicyError("trajectory value metric is non-finite")
    optimizer.step()
    return PotentialTrainingMetric(
        update=update,
        loss=float(loss.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
    )


def predict_potential(
    model: TrajectoryPotentialMlp,
    features: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = PREDICTION_BATCH_SIZE,
) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    if (
        features.ndim != 2
        or features.shape[1] != FEATURE_COUNT
        or not len(features)
        or batch_size <= 0
        or not np.all(np.isfinite(features))
    ):
        raise TrajectoryTdPolicyError("trajectory prediction features differ")
    prediction = np.empty(len(features), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            stop = min(start + batch_size, len(features))
            raw = model(torch.from_numpy(features[start:stop]).to(device))
            prediction[start:stop] = raw.detach().cpu().numpy()
    prediction = np.clip(
        prediction, -VALUE_PREDICTION_CLIP, VALUE_PREDICTION_CLIP
    ).astype("<f4", copy=False)
    if not np.all(np.isfinite(prediction)):
        raise TrajectoryTdPolicyError("trajectory prediction is non-finite")
    return prediction


def train_potential(
    *,
    partition: TrajectoryPartition,
    features: np.ndarray,
    device: torch.device,
    seed: int,
    allowed_groups: object | None = None,
) -> tuple[TrajectoryPotentialMlp, dict[str, object]]:
    if features.shape != (len(partition.rows), FEATURE_COUNT):
        raise TrajectoryTdPolicyError("trajectory value feature matrix differs")
    model, optimizer = prepare_potential_model(device=device, seed=seed)
    sampler = GameUniformRowSampler(
        partition, seed=seed, allowed_groups=allowed_groups
    )
    metrics = []
    sampled_rows = []
    for update in range(1, VALUE_UPDATES + 1):
        positions = sampler.sample_positions(VALUE_BATCH_SIZE)
        sampled_rows.append(partition.rows[positions])
        metric = potential_training_step(
            model=model,
            optimizer=optimizer,
            features=torch.from_numpy(features[positions]).to(device),
            target=torch.from_numpy(
                partition.residual[positions].astype(np.float32)
            ).to(device),
            update=update,
        )
        metrics.append({
            "update": metric.update,
            "loss": metric.loss,
            "gradient_norm": metric.gradient_norm,
        })
    sampled = np.concatenate(sampled_rows).astype("<i8", copy=False)
    return model, {
        "seed": seed,
        "updates": VALUE_UPDATES,
        "sampler": {
            "hierarchy": ["group", "game", "decision"],
            "allowed_groups_sha256": sha256_array(
                sampler.allowed_groups.astype("<i8", copy=False)
            ),
            "initial_state_sha256": sampler.initial_state_sha256,
            "final_state_sha256": sampler.final_state_sha256(),
            "sampled_global_rows_sha256": sha256_array(sampled),
            "rows_sampled": sampler.rows_sampled,
        },
        "metrics": metrics,
        "model_state_sha256": semantic_state_sha256(model.state_dict()),
        "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
    }


def weighted_prediction_metrics(
    prediction: object, target: object, weights: object
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        prediction.ndim != 1
        or target.shape != prediction.shape
        or weights.shape != prediction.shape
        or not len(prediction)
        or not np.all(np.isfinite(prediction))
        or not np.all(np.isfinite(target))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise TrajectoryTdPolicyError("trajectory metric arrays are invalid")
    weights = weights / weights.sum()
    prediction_mean = float(np.dot(weights, prediction))
    target_mean = float(np.dot(weights, target))
    prediction_centered = prediction - prediction_mean
    target_centered = target - target_mean
    prediction_variance = float(np.dot(weights, np.square(prediction_centered)))
    target_variance = float(np.dot(weights, np.square(target_centered)))
    covariance = float(np.dot(weights, prediction_centered * target_centered))
    correlation = 0.0
    if prediction_variance > 0.0 and target_variance > 0.0:
        correlation = covariance / math.sqrt(prediction_variance * target_variance)
    mse = float(np.dot(weights, np.square(prediction - target)))
    zero_mse = float(np.dot(weights, np.square(target)))
    result = {
        "mse": mse,
        "zero_mse": zero_mse,
        "mse_improvement": zero_mse - mse,
        "correlation": correlation,
        "prediction_mean": prediction_mean,
        "prediction_standard_deviation": math.sqrt(prediction_variance),
        "target_mean": target_mean,
        "target_standard_deviation": math.sqrt(target_variance),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise TrajectoryTdPolicyError("trajectory metric is non-finite")
    return result


def combined_actor_metrics(
    *,
    control_prediction: np.ndarray,
    control: TrajectoryPartition,
    audit_prediction: np.ndarray,
    audit: TrajectoryPartition,
) -> dict[str, dict[str, float]]:
    result = {}
    for actor in (0, 1):
        control_selected = np.asarray(control.labels.actor) == actor
        audit_selected = np.asarray(audit.labels.actor) == actor
        prediction = np.concatenate(
            (control_prediction[control_selected], audit_prediction[audit_selected])
        )
        target = np.concatenate(
            (control.residual[control_selected], audit.residual[audit_selected])
        )
        control_weights = control.weights[control_selected]
        audit_weights = audit.weights[audit_selected]
        control_weights = 0.5 * control_weights / control_weights.sum()
        audit_weights = 0.5 * audit_weights / audit_weights.sum()
        result[str(actor)] = weighted_prediction_metrics(
            prediction, target, np.concatenate((control_weights, audit_weights))
        )
    return result


def value_prerequisite_gates(
    *,
    update: Mapping[str, float],
    control: Mapping[str, float],
    audit: Mapping[str, float],
    combined_actor: Mapping[str, Mapping[str, float]],
    oof_exclusion_valid: bool,
    integrity_valid: bool,
) -> dict[str, bool]:
    gates = {
        "update_mse_improvement": update["mse_improvement"] >= 0.010,
        "update_correlation": update["correlation"] > 0.05,
        "control_mse_improvement": control["mse_improvement"] >= 0.005,
        "control_correlation": control["correlation"] > 0.0,
        "audit_mse_improvement": audit["mse_improvement"] >= 0.005,
        "audit_correlation": audit["correlation"] > 0.0,
        "combined_actor_0_correlation": (
            combined_actor["0"]["correlation"] > 0.0
        ),
        "combined_actor_1_correlation": (
            combined_actor["1"]["correlation"] > 0.0
        ),
        "prediction_standard_deviation": all(
            0.05 <= item["prediction_standard_deviation"] <= 1.0
            for item in (update, control, audit)
        ),
        "oof_exclusion_valid": bool(oof_exclusion_valid),
        "integrity_valid": bool(integrity_valid),
    }
    gates["passed"] = all(gates.values())
    return gates


@dataclass(frozen=True)
class TrajectoryCredit:
    raw: np.ndarray
    normalized_clipped: np.ndarray
    rms: float
    maximum_telescoping_error: float
    raw_sha256: str
    normalized_sha256: str


def trajectory_td_credit(
    partition: TrajectoryPartition, prediction: object
) -> TrajectoryCredit:
    prediction = np.asarray(prediction, dtype=np.float64)
    if (
        partition.name != "update"
        or prediction.shape != (len(partition.rows),)
        or not np.all(np.isfinite(prediction))
        or np.any(np.abs(prediction) > VALUE_PREDICTION_CLIP)
    ):
        raise TrajectoryTdPolicyError("trajectory potential input differs")
    raw = np.empty(len(prediction), dtype=np.float64)
    maximum_error = 0.0
    actor_all = np.asarray(partition.labels.actor, dtype=np.int64)
    for game in partition.games_index:
        start = game.position_start
        stop = game.position_stop
        actor = actor_all[start:stop]
        value = prediction[start:stop]
        if len(value) > 1:
            same_actor = actor[:-1] == actor[1:]
            next_current = np.where(same_actor, value[1:], -value[1:])
            raw[start : stop - 1] = next_current - value[:-1]
        terminal_current = (
            game.residual_actor0 if actor[-1] == 0 else -game.residual_actor0
        )
        raw[stop - 1] = terminal_current - value[-1]
        actor0_sign = np.where(actor == 0, 1.0, -1.0)
        actor0_first = actor0_sign[0] * value[0]
        expected = game.residual_actor0 - actor0_first
        actual = float(np.sum(actor0_sign * raw[start:stop], dtype=np.float64))
        maximum_error = max(maximum_error, abs(actual - expected))
    if not np.all(np.isfinite(raw)) or maximum_error > TELESCOPING_TOLERANCE:
        raise TrajectoryTdPolicyError("trajectory TD telescoping contract failed")
    rms = float(math.sqrt(np.dot(partition.weights, np.square(raw))))
    if not math.isfinite(rms) or rms <= 0.0:
        raise TrajectoryTdPolicyError("trajectory TD RMS is invalid")
    normalized = np.clip(raw / rms, -2.0, 2.0).astype("<f4", copy=False)
    return TrajectoryCredit(
        raw=raw,
        normalized_clipped=normalized,
        rms=rms,
        maximum_telescoping_error=maximum_error,
        raw_sha256=sha256_array(raw.astype("<f8", copy=False)),
        normalized_sha256=sha256_array(normalized),
    )


def reproducible_development_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def potential_model_identity(model: TrajectoryPotentialMlp) -> str:
    return semantic_state_sha256(model.state_dict())


def frozen_recipe() -> dict[str, object]:
    return {
        "feature_contract_sha256": EXPECTED_FEATURE_CONTRACT_SHA256,
        "fold_count": FOLD_COUNT,
        "fold_domain": "rapid-v30-fold:",
        "value_architecture": {
            "feature_count": FEATURE_COUNT,
            "hidden_size": VALUE_HIDDEN_SIZE,
            "residual_blocks": VALUE_RESIDUAL_BLOCKS,
        },
        "value_updates": VALUE_UPDATES,
        "value_batch_size": VALUE_BATCH_SIZE,
        "value_learning_rate": VALUE_LEARNING_RATE,
        "value_adam_betas": list(VALUE_ADAM_BETAS),
        "value_weight_decay": VALUE_WEIGHT_DECAY,
        "value_gradient_clip": VALUE_GRADIENT_CLIP,
        "value_prediction_clip": VALUE_PREDICTION_CLIP,
        "run_seed": RUN_SEED,
        "full_model_seed": FULL_MODEL_SEED,
        "sampler_hierarchy": ["group", "game", "decision"],
    }

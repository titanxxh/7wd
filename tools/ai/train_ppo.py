import argparse
import copy
import hashlib
import importlib
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path

import torch

from tools.ai.ppo.contract import STREAM_TAGS, collect_runtime, derive_seed, write_preflight
from tools.ai.ppo.checkpoint import (
    _canonical_hash,
    _logical_hash,
    load_checkpoint,
    save_checkpoint,
)
from tools.ai.ppo.history import HistoryPool, evaluated_history_policy, plan_rollouts
from tools.ai.ppo.learner import (
    LEARNING_RATE,
    MASTER_SEED,
    MAX_GRADIENT_NORM,
    MINIBATCH_SIZE,
    OPTIMIZER_EPOCHS,
    VALUE_COEFFICIENT,
    PpoLearner,
    build_training_batch,
)
from tools.ai.ppo.model import (
    INPUT_PREPROCESSING_VERSION,
    SharedActorCritic,
    preprocess_information_state,
)
from tools.ai.ppo.rollout import (
    Decision,
    GameTrajectory,
    TorchPolicy,
    collect_game,
)
from tools.ai.train_bc import (
    _load_split,
    _read_corpus_manifest,
    load_bc_checkpoint,
)


GAMES_PER_UPDATE = 256
DEFAULT_TORCH_THREADS = 16
VALUE_TRAIN_UPDATE = 900000
VALUE_EVAL_UPDATE = 900001
VALUE_LADDER_EVAL_UPDATE = 900002
VALUE_INDEPENDENT_EVAL_UPDATE = 900003
VALUE_INDEPENDENT_SCALE_EVAL_UPDATE = 900004
VALUE_REPLAY_EVAL_UPDATE = 900005
VALUE_BOTTLENECK_EVAL_UPDATE = 900006
VALUE_SHRINKAGE_EVAL_UPDATE = 900008
VALUE_EPOCH_LADDER = (4, 8, 16, 32)
VALUE_TRAIN_SCALE = 4
STREAMING_TRAIN_UPDATE_BASE = 910000
STREAMING_BUDGET_RUNGS = (8, 16, 32, 64)
STREAMING_EVAL_UPDATES = {
    8: (919910, 919911),
    16: (919920, 919921),
    32: (919930, 919931),
    64: (919940, 919941),
}


class _IndependentValueActorCritic(torch.nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.hidden = copy.deepcopy(parent.hidden)
        self.policy_head = copy.deepcopy(parent.policy_head)
        self.value_head = torch.nn.Sequential(
            copy.deepcopy(parent.hidden[0]),
            torch.nn.ReLU(),
            copy.deepcopy(parent.hidden[1]),
            torch.nn.ReLU(),
            copy.deepcopy(parent.value_head),
        )

    def forward(self, information_states):
        features = preprocess_information_state(information_states)
        policy_features = features
        for layer in self.hidden:
            policy_features = torch.relu(layer(policy_features))
        return (
            self.policy_head(policy_features),
            torch.tanh(self.value_head(features)).squeeze(-1),
        )


class _BottleneckValueActorCritic(torch.nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.hidden = copy.deepcopy(parent.hidden)
        self.policy_head = copy.deepcopy(parent.policy_head)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(MASTER_SEED)
            self.value_head = torch.nn.Sequential(
                torch.nn.Linear(256, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 1),
            )
        torch.nn.init.zeros_(self.value_head[-1].weight)
        torch.nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, information_states):
        features = preprocess_information_state(information_states)
        for layer in self.hidden:
            features = torch.relu(layer(features))
        return (
            self.policy_head(features),
            torch.tanh(self.value_head(features)).squeeze(-1),
        )


def _replay_value_trajectories(split, policy_id):
    indices_by_game = {}
    for index, game_id in enumerate(split.game_ids):
        indices_by_game.setdefault(game_id, []).append(index)
    trajectories = []
    for game_index, indices in enumerate(indices_by_game.values()):
        targets = {}
        terminals = {split.terminals[index] for index in indices}
        if len(terminals) != 1:
            raise ValueError("replay Value game terminal labels disagree")
        for index in indices:
            seat = split.actors[index]
            target = float(split.target_returns[index].item())
            if seat in targets and targets[seat] != target:
                raise ValueError("replay Value returns disagree within a seat")
            targets[seat] = target
        if not targets:
            raise ValueError("replay Value game has no decisions")
        if len(targets) == 1:
            seat, target = next(iter(targets.items()))
            targets[1 - seat] = -target
        if set(targets) != {0, 1} or targets[0] != -targets[1]:
            raise ValueError("replay Value game returns are not zero-sum")
        decisions = tuple(
            Decision(
                information_state=split.information_states[index],
                legal_actions=split.legal_actions[index],
                action=int(split.expert_actions[index].item()),
                old_log_probability=0.0,
                old_value=0.0,
                acting_player=split.actors[index],
                phase=split.phases[index],
                age=split.ages[index],
                policy_id=policy_id,
                game_id=game_index,
                decision_index=decision_index,
                target_return=float(split.target_returns[index].item()),
            )
            for decision_index, index in enumerate(indices)
        )
        terminal = terminals.pop()
        trajectories.append(
            GameTrajectory(
                task_id=("replay", game_index),
                game_id=game_index,
                decisions=decisions,
                returns=(targets[0], targets[1]),
                terminal_reason=(
                    "science" if terminal == "scientific" else terminal
                ),
                transcript=(),
                chance_count=0,
                player_decision_count=len(decisions),
            )
        )
    return tuple(trajectories)


def _load_replay_value_train(corpus_manifest, parent_manifest, policy_id):
    corpus_manifest = Path(corpus_manifest)
    _, games_by_id, contract = _read_corpus_manifest(corpus_manifest, "all")
    parent_dataset = parent_manifest.get("dataset", {})
    if (
        contract["manifest_sha256"]
        != parent_dataset.get("contracts", {}).get(
            "training_manifest_sha256"
        )
        or contract["train_game_ids"]
        != tuple(parent_dataset.get("train_game_ids", ()))
        or contract["train_counts"] != parent_dataset.get("train_counts")
    ):
        raise ValueError("replay Value corpus does not match parent train contract")
    train = _load_split(
        corpus_manifest.parent,
        contract["train_game_ids"],
        games_by_id,
        {},
    )
    if len(train) != contract["train_counts"]["samples"]:
        raise ValueError("replay Value train sample count mismatch")
    return _replay_value_trajectories(train, policy_id), {
        "dataset_sha256": contract["dataset_sha256"],
        "formal_heldout_samples_read": False,
        "games": contract["train_counts"]["games"],
        "groups": contract["train_counts"]["groups"],
        "manifest_sha256": contract["manifest_sha256"],
        "samples": contract["train_counts"]["samples"],
        "split_version": contract["split_version"],
    }


def history_cross_play(trajectories, games):
    if len(trajectories) != len(games):
        raise ValueError("history cross-play inputs must align")
    records = []
    for trajectory, game in zip(trajectories, games):
        if game["matchup"] != "history":
            continue
        if len(game["recorded_seats"]) != 1:
            raise ValueError("history game must record exactly one current-policy seat")
        seat = game["recorded_seats"][0]
        records.append(
            (game["opponent_policy_id"], (trajectory.returns[seat] + 1.0) / 2.0)
        )

    def summarize(scores):
        return {
            "games": len(scores),
            "mean_score": None if not scores else sum(scores) / len(scores),
            "wins_draws_losses": [
                scores.count(1.0),
                scores.count(0.5),
                scores.count(0.0),
            ],
        }

    result = summarize([score for _, score in records])
    result["by_opponent"] = {
        str(opponent): summarize(
            [score for policy_id, score in records if policy_id == opponent]
        )
        for opponent in sorted({policy_id for policy_id, _ in records})
    }
    return result


def collect_planned_update(
    game,
    model,
    update,
    policy_id,
    history_pool,
    game_count=GAMES_PER_UPDATE,
    temperature=1.0,
):
    policy = TorchPolicy(model, temperature=temperature)
    tasks, planned_games = plan_rollouts(
        update,
        policy_id,
        policy,
        game_count,
        history_pool,
        master_seed=MASTER_SEED,
    )
    trajectories = tuple(
        collect_game(game, task, master_seed=MASTER_SEED) for task in tasks
    )
    completed_games = []
    for planned, trajectory in zip(planned_games, trajectories):
        game_manifest = dict(planned)
        transcript = json.dumps(
            trajectory.transcript, separators=(",", ":")
        ).encode()
        game_manifest.update(
            {
                "terminal_reason": trajectory.terminal_reason,
                "returns": list(trajectory.returns),
                "player_decision_count": trajectory.player_decision_count,
                "recorded_decision_count": len(trajectory.decisions),
                "transcript_sha256": hashlib.sha256(transcript).hexdigest(),
            }
        )
        completed_games.append(game_manifest)
    return trajectories, completed_games


def _seat_constant_means(trajectories):
    decisions = build_training_batch(trajectories).decisions
    values = {
        seat: [
            decision.target_return
            for decision in decisions
            if decision.acting_player == seat
        ]
        for seat in (0, 1)
    }
    if any(not items for items in values.values()):
        raise ValueError("self-play Value data must cover both seats")
    return {
        seat: math.fsum(items) / len(items)
        for seat, items in values.items()
    }


def _predict_values(model, decisions, calibration=None):
    predictions = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(decisions), MINIBATCH_SIZE):
            selected = decisions[offset : offset + MINIBATCH_SIZE]
            states = torch.stack(
                [decision.information_state for decision in selected]
            ).to(torch.float32)
            _, values = model(states)
            predictions.extend(float(value) for value in values.tolist())
    if calibration is not None:
        predictions = [
            calibration["alpha"][decision.acting_player] * prediction
            + calibration["beta"][decision.acting_player]
            for prediction, decision in zip(predictions, decisions)
        ]
    if len(predictions) != len(decisions) or not all(
        math.isfinite(value) for value in predictions
    ):
        raise ValueError("self-play Value predictions must be finite and complete")
    return predictions


def _fit_seat_affine_calibration(model, trajectories):
    decisions = build_training_batch(trajectories).decisions
    predictions = _predict_values(model, decisions)
    calibration = {"alpha": {}, "beta": {}}
    for seat in (0, 1):
        pairs = [
            (prediction, decision.target_return)
            for prediction, decision in zip(predictions, decisions)
            if decision.acting_player == seat
        ]
        if not pairs:
            raise ValueError("shrinkage calibration requires both seats")
        count = len(pairs)
        mean_prediction = math.fsum(p for p, _ in pairs) / count
        mean_target = math.fsum(t for _, t in pairs) / count
        variance = math.fsum((p - mean_prediction) ** 2 for p, _ in pairs)
        alpha = (
            math.fsum(
                (p - mean_prediction) * (t - mean_target) for p, t in pairs
            )
            / variance
            if variance > 0.0
            else 0.0
        )
        beta = mean_target - alpha * mean_prediction
        if not math.isfinite(alpha) or not math.isfinite(beta):
            raise ValueError("shrinkage calibration must be finite")
        calibration["alpha"][seat] = alpha
        calibration["beta"][seat] = beta
    return calibration


def _stratified_value_metrics(model, trajectories, calibration):
    game_lengths = {
        trajectory.game_id: len(trajectory.decisions)
        for trajectory in trajectories
    }
    decisions = build_training_batch(trajectories).decisions
    predictions = _predict_values(model, decisions, calibration)

    def stratum(rows):
        count = len(rows)
        if not count:
            return {"count": 0}
        model_mse = (
            math.fsum(
                (prediction - decision.target_return) ** 2
                for prediction, decision in rows
            )
            / count
        )
        seat_values = {
            seat: [
                decision.target_return
                for _, decision in rows
                if decision.acting_player == seat
            ]
            for seat in (0, 1)
        }
        local_means = {
            seat: (math.fsum(values) / len(values) if values else 0.0)
            for seat, values in seat_values.items()
        }
        local_constant_mse = (
            math.fsum(
                (local_means[decision.acting_player] - decision.target_return)
                ** 2
                for _, decision in rows
            )
            / count
        )
        mean_p = math.fsum(prediction for prediction, _ in rows) / count
        mean_t = (
            math.fsum(decision.target_return for _, decision in rows) / count
        )
        var_p = math.fsum(
            (prediction - mean_p) ** 2 for prediction, _ in rows
        )
        var_t = math.fsum(
            (decision.target_return - mean_t) ** 2 for _, decision in rows
        )
        pearson = (
            math.fsum(
                (prediction - mean_p) * (decision.target_return - mean_t)
                for prediction, decision in rows
            )
            / math.sqrt(var_p * var_t)
            if var_p > 0.0 and var_t > 0.0
            else None
        )
        return {
            "count": count,
            "value_mse": model_mse,
            "stratum_seat_constant_value_mse": local_constant_mse,
            "pearson_r": pearson,
        }

    quartiles = {index: [] for index in range(4)}
    ages = {}
    for prediction, decision in zip(predictions, decisions):
        total = game_lengths[decision.game_id]
        progress = decision.decision_index / max(1, total - 1)
        quartiles[min(3, int(progress * 4))].append((prediction, decision))
        ages.setdefault(decision.age, []).append((prediction, decision))
    return {
        "by_progress_quartile": {
            f"q{index + 1}": stratum(rows)
            for index, rows in quartiles.items()
        },
        "by_age": {
            str(age): stratum(rows) for age, rows in sorted(ages.items())
        },
    }


def _value_metrics(model, trajectories, seat_constant_means, calibration=None):
    batch = build_training_batch(trajectories)
    decisions = batch.decisions
    predictions = _predict_values(model, decisions, calibration)
    model_errors = [
        (prediction - decision.target_return) ** 2
        for prediction, decision in zip(predictions, decisions)
    ]
    baseline_errors = [
        (
            seat_constant_means[decision.acting_player]
            - decision.target_return
        )
        ** 2
        for decision in decisions
    ]

    def mean(indices, errors):
        return math.fsum(errors[index] for index in indices) / len(indices)

    game_indices = {}
    for index, decision in enumerate(decisions):
        game_indices.setdefault(decision.game_id, []).append(index)
    game_model_errors = [
        mean(indices, model_errors) for indices in game_indices.values()
    ]
    game_baseline_errors = [
        mean(indices, baseline_errors) for indices in game_indices.values()
    ]
    all_indices = tuple(range(len(decisions)))
    return {
        "games": batch.game_count,
        "decisions": len(decisions),
        "decision_micro": {
            "value_mse": mean(all_indices, model_errors),
            "seat_constant_value_mse": mean(all_indices, baseline_errors),
        },
        "game_macro": {
            "value_mse": math.fsum(game_model_errors) / len(game_model_errors),
            "seat_constant_value_mse": math.fsum(game_baseline_errors)
            / len(game_baseline_errors),
        },
        "by_seat": {
            str(seat): {
                "count": len(indices),
                "value_mse": mean(indices, model_errors),
                "seat_constant_value_mse": mean(indices, baseline_errors),
            }
            for seat in (0, 1)
            for indices in (
                tuple(
                    index
                    for index, decision in enumerate(decisions)
                    if decision.acting_player == seat
                ),
            )
        },
    }


def _passes_value_gate(metrics):
    return (
        metrics["decision_micro"]["value_mse"]
        < metrics["decision_micro"]["seat_constant_value_mse"]
        and metrics["game_macro"]["value_mse"]
        < metrics["game_macro"]["seat_constant_value_mse"]
        and all(
            values["value_mse"] < values["seat_constant_value_mse"]
            for values in metrics["by_seat"].values()
        )
    )


def _run_replay_value_once(
    game,
    parent_model,
    parent_manifest,
    replay_trajectories,
    corpus_contract,
    game_count,
    torch_threads,
):
    model = _IndependentValueActorCritic(parent_model)
    policy_before = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("value_head.")
    }
    value_before = {
        name: value.detach().clone()
        for name, value in model.value_head.state_dict().items()
    }
    checkpoint_id = parent_manifest["checkpoint_id"]
    policy_id = int(checkpoint_id[:16], 16)
    eval_trajectories, eval_manifest = collect_planned_update(
        game,
        parent_model,
        VALUE_REPLAY_EVAL_UPDATE,
        policy_id,
        HistoryPool(),
        game_count,
    )
    replay_means = _seat_constant_means(replay_trajectories)
    eval_means = _seat_constant_means(eval_trajectories)
    learner = PpoLearner(
        model,
        master_seed=MASTER_SEED,
        torch_threads=torch_threads,
        parent_bc_checkpoint_id=checkpoint_id,
    )
    learner_metric = learner.update(replay_trajectories, value_only=True)
    if any(
        not torch.equal(value, learner.model.state_dict()[name])
        for name, value in policy_before.items()
    ):
        raise ValueError("replay Value update changed frozen policy weights")
    replay_metrics = {
        **_value_metrics(
            learner.model,
            replay_trajectories,
            replay_means,
        ),
        "corpus_manifest_sha256": corpus_contract["manifest_sha256"],
    }
    eval_metrics = {
        **_value_metrics(
            learner.model,
            eval_trajectories,
            eval_means,
        ),
        "rollout_manifest_sha256": _canonical_hash(eval_manifest),
    }
    return learner.model.eval(), {
        "eval": eval_metrics,
        "learner": {
            "illegal_probability_mass": learner_metric[
                "illegal_probability_mass"
            ],
            "maximum_gradient_norm_before_clip": learner_metric[
                "maximum_gradient_norm_before_clip"
            ],
            "optimizer_steps": learner_metric["optimizer_steps"],
            "value_loss": learner_metric["losses"]["value"],
        },
        "policy_weights_logical_sha256": _logical_hash(policy_before),
        "policy_weights_unchanged": True,
        "replay_train": replay_metrics,
        "seat_constant_means": {
            "eval": {
                str(seat): value for seat, value in eval_means.items()
            },
            "replay_train": {
                str(seat): value for seat, value in replay_means.items()
            },
        },
        "source_domains_disjoint": True,
        "trainable_value_parameters": learner_metric[
            "trainable_parameters"
        ],
        "value_head_changed": any(
            not torch.equal(value, value_before[name])
            for name, value in learner.model.value_head.state_dict().items()
        ),
        "weights_logical_sha256": _logical_hash(
            learner.model.state_dict()
        ),
    }


def run_replay_value_probe(
    game,
    parent_model,
    parent_manifest,
    corpus_manifest,
    output,
    game_count=GAMES_PER_UPDATE,
    torch_threads=DEFAULT_TORCH_THREADS,
):
    checkpoint_id = parent_manifest.get("checkpoint_id")
    if (
        parent_manifest.get("algorithm_id")
        != "behavior_cloning_policy_only_v1"
        or not isinstance(checkpoint_id, str)
        or len(checkpoint_id) != 64
        or any(value not in "0123456789abcdef" for value in checkpoint_id)
        or game_count <= 0
        or torch_threads <= 0
        or any(
            torch.count_nonzero(value).item()
            for value in parent_model.value_head.state_dict().values()
        )
    ):
        raise ValueError("replay Value parent contract is invalid")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"replay Value report already exists: {output}")
    policy_id = int(checkpoint_id[:16], 16)
    replay_trajectories, corpus_contract = _load_replay_value_train(
        corpus_manifest,
        parent_manifest,
        policy_id,
    )
    first_model, first = _run_replay_value_once(
        game,
        parent_model,
        parent_manifest,
        replay_trajectories,
        corpus_contract,
        game_count,
        torch_threads,
    )
    second_model, second = _run_replay_value_once(
        game,
        parent_model,
        parent_manifest,
        replay_trajectories,
        corpus_contract,
        game_count,
        torch_threads,
    )
    repeat_exact = (
        first == second
        and first_model.state_dict().keys() == second_model.state_dict().keys()
        and all(
            torch.equal(first_model.state_dict()[name], value)
            for name, value in second_model.state_dict().items()
        )
    )
    if not repeat_exact:
        raise ValueError("replay Value probe repeat mismatch")
    gate_passed = (
        _passes_value_gate(first["replay_train"])
        and _passes_value_gate(first["eval"])
    )
    status = "go" if first["value_head_changed"] and gate_passed else "no_go"
    report = {
        "candidate_use": "forbidden_diagnostic_only",
        "checkpoint_created": False,
        "config": {
            "constant_baseline": "split_local_by_seat",
            "eval_games": game_count,
            "eval_update_namespace": VALUE_REPLAY_EVAL_UPDATE,
            "learning_rate": LEARNING_RATE,
            "master_seed": MASTER_SEED,
            "max_gradient_norm": MAX_GRADIENT_NORM,
            "minibatch_size": MINIBATCH_SIZE,
            "optimizer_epochs": OPTIMIZER_EPOCHS,
            "value_coefficient": VALUE_COEFFICIENT,
            "value_encoder": {
                "hidden_layers": [256, 256],
                "initialization": "copy_parent_hidden_zero_value_head",
                "input_preprocessing": INPUT_PREPROCESSING_VERSION,
            },
        },
        "eval": first["eval"],
        "formal_replay_heldout_samples_read": corpus_contract[
            "formal_heldout_samples_read"
        ],
        "kind": (
            "frozen-bc-policy-replay-independent-value-pretrain-diagnostic"
        ),
        "learner": first["learner"],
        "one_step_or_ppo_development_run": False,
        "parent_bc_checkpoint_id": checkpoint_id,
        "policy_id": policy_id,
        "policy_weights_logical_sha256": first[
            "policy_weights_logical_sha256"
        ],
        "policy_weights_unchanged": first["policy_weights_unchanged"],
        "repeat_exact": True,
        "replay_corpus": corpus_contract,
        "replay_train": first["replay_train"],
        "seat_constant_means": first["seat_constant_means"],
        "self_play_value_finetune_run": False,
        "source_domains_disjoint": first["source_domains_disjoint"],
        "status": status,
        "trainable_value_parameters": first[
            "trainable_value_parameters"
        ],
        "validation_or_test_run": False,
        "value_head_changed": first["value_head_changed"],
        "version": 1,
        "weights_logical_sha256": first["weights_logical_sha256"],
    }
    report["report_sha256"] = _canonical_hash(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(
        output,
        "x",
        encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, 0o600),
    ) as target:
        target.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "eval_value_mse": first["eval"]["decision_micro"][
                    "value_mse"
                ],
                "seat_constant_eval_value_mse": first["eval"][
                    "decision_micro"
                ]["seat_constant_value_mse"],
                "status": status,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return report


def _run_self_play_value_once(
    game,
    parent_model,
    parent_manifest,
    game_count,
    torch_threads,
    budget_ladder=False,
    independent_value_encoder=False,
    independent_value_train_scale=False,
    bottleneck_value_head=False,
    shrinkage_calibration=False,
):
    independent_value = (
        independent_value_encoder
        or independent_value_train_scale
        or shrinkage_calibration
    )
    model = (
        _BottleneckValueActorCritic(parent_model)
        if bottleneck_value_head
        else _IndependentValueActorCritic(parent_model)
        if independent_value
        else copy.deepcopy(parent_model)
    )
    policy_before = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("value_head.")
    }
    value_before = {
        name: value.detach().clone()
        for name, value in model.value_head.state_dict().items()
    }
    checkpoint_id = parent_manifest["checkpoint_id"]
    policy_id = int(checkpoint_id[:16], 16)
    history_pool = HistoryPool()
    train_trajectories, train_manifest = collect_planned_update(
        game,
        model,
        VALUE_TRAIN_UPDATE,
        policy_id,
        history_pool,
        game_count * VALUE_TRAIN_SCALE
        if independent_value_train_scale
        or bottleneck_value_head
        or shrinkage_calibration
        else game_count,
    )
    eval_trajectories, eval_manifest = collect_planned_update(
        game,
        model,
        (
            VALUE_SHRINKAGE_EVAL_UPDATE
            if shrinkage_calibration
            else VALUE_BOTTLENECK_EVAL_UPDATE
            if bottleneck_value_head
            else VALUE_INDEPENDENT_SCALE_EVAL_UPDATE
            if independent_value_train_scale
            else VALUE_INDEPENDENT_EVAL_UPDATE
            if independent_value_encoder
            else VALUE_LADDER_EVAL_UPDATE
            if budget_ladder
            else VALUE_EVAL_UPDATE
        ),
        policy_id,
        history_pool,
        game_count,
    )
    train_task_ids = {trajectory.task_id for trajectory in train_trajectories}
    eval_task_ids = {trajectory.task_id for trajectory in eval_trajectories}
    if train_task_ids & eval_task_ids:
        raise ValueError("self-play Value train and eval tasks overlap")
    seat_constant_means = _seat_constant_means(train_trajectories)
    eval_seat_constant_means = (
        _seat_constant_means(eval_trajectories)
        if bottleneck_value_head
        else seat_constant_means
    )
    learner = PpoLearner(
        model,
        master_seed=MASTER_SEED,
        torch_threads=torch_threads,
        parent_bc_checkpoint_id=checkpoint_id,
    )
    target_updates = (
        tuple(epochs // OPTIMIZER_EPOCHS for epochs in VALUE_EPOCH_LADDER)
        if budget_ladder
        else (1,)
    )
    rungs = []
    cumulative_optimizer_steps = 0
    maximum_gradient_norm = 0.0
    result = None
    for update in range(1, target_updates[-1] + 1):
        learner.model.train()
        learner_metric = learner.update(train_trajectories, value_only=True)
        cumulative_optimizer_steps += learner_metric["optimizer_steps"]
        maximum_gradient_norm = max(
            maximum_gradient_norm,
            learner_metric["maximum_gradient_norm_before_clip"],
        )
        if update not in target_updates:
            continue
        if any(
            not torch.equal(value, learner.model.state_dict()[name])
            for name, value in policy_before.items()
        ):
            raise ValueError("self-play Value update changed frozen policy weights")
        calibration = (
            _fit_seat_affine_calibration(learner.model, train_trajectories)
            if shrinkage_calibration
            else None
        )
        train_metrics = {
            **_value_metrics(
                learner.model,
                train_trajectories,
                seat_constant_means,
                calibration,
            ),
            "rollout_manifest_sha256": _canonical_hash(train_manifest),
        }
        eval_metrics = {
            **_value_metrics(
                learner.model,
                eval_trajectories,
                eval_seat_constant_means,
                calibration,
            ),
            "rollout_manifest_sha256": _canonical_hash(eval_manifest),
        }
        result = {
            "eval": eval_metrics,
            "learner": {
                "illegal_probability_mass": learner_metric[
                    "illegal_probability_mass"
                ],
                "maximum_gradient_norm_before_clip": maximum_gradient_norm,
                "optimizer_steps": cumulative_optimizer_steps,
                "value_loss": learner_metric["losses"]["value"],
            },
            "policy_weights_logical_sha256": _logical_hash(policy_before),
            "policy_weights_unchanged": True,
            "seat_constant_means": (
                {
                    "eval": {
                        str(seat): value
                        for seat, value in eval_seat_constant_means.items()
                    },
                    "train": {
                        str(seat): value
                        for seat, value in seat_constant_means.items()
                    },
                }
                if bottleneck_value_head
                else {
                    str(seat): value
                    for seat, value in seat_constant_means.items()
                }
            ),
            "train": train_metrics,
            "train_eval_task_ids_disjoint": True,
            "trainable_value_parameters": learner_metric[
                "trainable_parameters"
            ],
            "value_head_changed": any(
                not torch.equal(value, value_before[name])
                for name, value in learner.model.value_head.state_dict().items()
            ),
            "weights_logical_sha256": _logical_hash(
                learner.model.state_dict()
            ),
        }
        if shrinkage_calibration:
            result["calibration"] = {
                key: {str(seat): value for seat, value in values.items()}
                for key, values in calibration.items()
            }
            result["eval_stratified"] = _stratified_value_metrics(
                learner.model, eval_trajectories, calibration
            )
        if budget_ladder:
            gate_passed = (
                _passes_value_gate(train_metrics)
                and _passes_value_gate(eval_metrics)
            )
            rungs.append(
                {
                    "eval": eval_metrics,
                    "gate_passed": gate_passed,
                    "learner": result["learner"],
                    "optimizer_epochs": update * OPTIMIZER_EPOCHS,
                    "train": train_metrics,
                    "weights_logical_sha256": result[
                        "weights_logical_sha256"
                    ],
                }
            )
            if gate_passed:
                break
    if budget_ladder:
        result["rungs"] = rungs
        result["selected_optimizer_epochs"] = (
            rungs[-1]["optimizer_epochs"] if rungs[-1]["gate_passed"] else None
        )
    return learner.model.eval(), result


def run_self_play_value_probe(
    game,
    parent_model,
    parent_manifest,
    output,
    game_count=GAMES_PER_UPDATE,
    torch_threads=DEFAULT_TORCH_THREADS,
    budget_ladder=False,
    independent_value_encoder=False,
    independent_value_train_scale=False,
    bottleneck_value_head=False,
    shrinkage_calibration=False,
):
    checkpoint_id = parent_manifest.get("checkpoint_id")
    if (
        parent_manifest.get("algorithm_id")
        != "behavior_cloning_policy_only_v1"
        or not isinstance(checkpoint_id, str)
        or len(checkpoint_id) != 64
        or any(value not in "0123456789abcdef" for value in checkpoint_id)
        or game_count <= 0
        or torch_threads <= 0
        or not isinstance(budget_ladder, bool)
        or not isinstance(independent_value_encoder, bool)
        or not isinstance(independent_value_train_scale, bool)
        or not isinstance(bottleneck_value_head, bool)
        or not isinstance(shrinkage_calibration, bool)
        or sum(
            (
                budget_ladder,
                independent_value_encoder,
                independent_value_train_scale,
                bottleneck_value_head,
                shrinkage_calibration,
            )
        )
        > 1
        or any(
            torch.count_nonzero(value).item()
            for value in parent_model.value_head.state_dict().values()
        )
    ):
        raise ValueError("self-play Value parent contract is invalid")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"self-play Value report already exists: {output}")
    first_model, first = _run_self_play_value_once(
        game,
        parent_model,
        parent_manifest,
        game_count,
        torch_threads,
        budget_ladder,
        independent_value_encoder,
        independent_value_train_scale,
        bottleneck_value_head,
        shrinkage_calibration,
    )
    second_model, second = _run_self_play_value_once(
        game,
        parent_model,
        parent_manifest,
        game_count,
        torch_threads,
        budget_ladder,
        independent_value_encoder,
        independent_value_train_scale,
        bottleneck_value_head,
        shrinkage_calibration,
    )
    repeat_exact = (
        first == second
        and first_model.state_dict().keys() == second_model.state_dict().keys()
        and all(
            torch.equal(first_model.state_dict()[name], value)
            for name, value in second_model.state_dict().items()
        )
    )
    if not repeat_exact:
        raise ValueError("self-play Value probe repeat mismatch")
    if budget_ladder:
        gate_passed = first["selected_optimizer_epochs"] is not None
    elif (
        independent_value_encoder
        or independent_value_train_scale
        or bottleneck_value_head
        or shrinkage_calibration
    ):
        gate_passed = (
            _passes_value_gate(first["train"])
            and _passes_value_gate(first["eval"])
        )
    else:
        gate_passed = _passes_value_gate(first["eval"])
    status = "go" if first["value_head_changed"] and gate_passed else "no_go"
    eval_update = (
        VALUE_SHRINKAGE_EVAL_UPDATE
        if shrinkage_calibration
        else VALUE_BOTTLENECK_EVAL_UPDATE
        if bottleneck_value_head
        else VALUE_INDEPENDENT_SCALE_EVAL_UPDATE
        if independent_value_train_scale
        else VALUE_INDEPENDENT_EVAL_UPDATE
        if independent_value_encoder
        else VALUE_LADDER_EVAL_UPDATE
        if budget_ladder
        else VALUE_EVAL_UPDATE
    )
    train_game_count = (
        game_count * VALUE_TRAIN_SCALE
        if independent_value_train_scale
        or bottleneck_value_head
        or shrinkage_calibration
        else game_count
    )
    config = {
        "eval_games": game_count,
        "eval_update_namespace": eval_update,
        "master_seed": MASTER_SEED,
        "train_games": train_game_count,
        "train_update_namespace": VALUE_TRAIN_UPDATE,
    }
    config[
        "optimizer_epoch_ladder" if budget_ladder else "optimizer_epochs"
    ] = list(VALUE_EPOCH_LADDER) if budget_ladder else OPTIMIZER_EPOCHS
    if (
        independent_value_encoder
        or independent_value_train_scale
        or shrinkage_calibration
    ):
        config["value_encoder"] = {
            "hidden_layers": [256, 256],
            "initialization": "copy_parent_hidden_zero_value_head",
            "input_preprocessing": INPUT_PREPROCESSING_VERSION,
        }
    if bottleneck_value_head:
        config["constant_baseline"] = "split_local_by_seat"
        config["value_head"] = {
            "hidden_layers": [64],
            "initialization": "seeded_linear_zero_output",
            "input_features": "frozen_bc_hidden",
        }
    if (
        independent_value_train_scale
        or bottleneck_value_head
        or shrinkage_calibration
    ):
        config["train_game_scale"] = VALUE_TRAIN_SCALE
    if shrinkage_calibration:
        config["calibration"] = "per_seat_affine_closed_form_train_only"
    report = {
        "candidate_use": "forbidden_diagnostic_only",
        "checkpoint_created": False,
        "config": config,
        "eval": first["eval"],
        "kind": (
            "frozen-bc-policy-value-shrinkage-calibration-diagnostic"
            if shrinkage_calibration
            else "frozen-bc-policy-bottleneck-value-head-diagnostic"
            if bottleneck_value_head
            else "frozen-bc-policy-independent-value-train-scale-diagnostic"
            if independent_value_train_scale
            else "frozen-bc-policy-independent-value-encoder-diagnostic"
            if independent_value_encoder
            else "frozen-bc-policy-self-play-value-budget-ladder-diagnostic"
            if budget_ladder
            else "frozen-bc-policy-self-play-value-diagnostic"
        ),
        "learner": first["learner"],
        "one_step_or_ppo_development_run": False,
        "parent_bc_checkpoint_id": checkpoint_id,
        "policy_id": int(checkpoint_id[:16], 16),
        "policy_weights_logical_sha256": first[
            "policy_weights_logical_sha256"
        ],
        "policy_weights_unchanged": first["policy_weights_unchanged"],
        "repeat_exact": True,
        "seat_constant_means": first["seat_constant_means"],
        "status": status,
        "train": first["train"],
        "train_eval_task_ids_disjoint": first[
            "train_eval_task_ids_disjoint"
        ],
        "trainable_value_parameters": first["trainable_value_parameters"],
        "validation_or_test_run": False,
        "value_head_changed": first["value_head_changed"],
        "version": 1,
        "weights_logical_sha256": first["weights_logical_sha256"],
    }
    if budget_ladder:
        report.update(
            {
                "rungs": first["rungs"],
                "selected_optimizer_epochs": first[
                    "selected_optimizer_epochs"
                ],
            }
        )
    if shrinkage_calibration:
        report.update(
            {
                "calibration": first["calibration"],
                "eval_stratified": first["eval_stratified"],
            }
        )
    report["report_sha256"] = _canonical_hash(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(
        output,
        "x",
        encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, 0o600),
    ) as target:
        target.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "eval_value_mse": first["eval"]["decision_micro"]["value_mse"],
                "seat_constant_eval_value_mse": first["eval"][
                    "decision_micro"
                ]["seat_constant_value_mse"],
                "selected_optimizer_epochs": first.get(
                    "selected_optimizer_epochs"
                ),
                "status": status,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return report


def _run_streaming_value_warmup_once(
    game,
    parent_model,
    parent_manifest,
    game_count,
    torch_threads,
    budget_rungs,
    eval_updates,
):
    model = _IndependentValueActorCritic(parent_model)
    policy_before = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("value_head.")
    }
    checkpoint_id = parent_manifest["checkpoint_id"]
    policy_id = int(checkpoint_id[:16], 16)
    learner = PpoLearner(
        model,
        master_seed=MASTER_SEED,
        torch_threads=torch_threads,
        parent_bc_checkpoint_id=checkpoint_id,
    )
    history_pool = HistoryPool()
    fresh_curve = []
    train_task_ids = set()
    train_manifest_hashes = []
    rungs = []
    cumulative_optimizer_steps = 0
    maximum_gradient_norm = 0.0
    value_loss = None
    selected_rung = None
    completed_updates = 0
    for index in range(budget_rungs[-1]):
        train_trajectories, train_manifest = collect_planned_update(
            game,
            model,
            STREAMING_TRAIN_UPDATE_BASE + index,
            policy_id,
            history_pool,
            game_count,
        )
        train_task_ids.update(
            trajectory.task_id for trajectory in train_trajectories
        )
        train_manifest_hashes.append(_canonical_hash(train_manifest))
        batch_means = _seat_constant_means(train_trajectories)
        pre_update = _value_metrics(
            learner.model, train_trajectories, batch_means
        )
        fresh_curve.append(
            {
                "seat_constant_value_mse": pre_update["decision_micro"][
                    "seat_constant_value_mse"
                ],
                "update": STREAMING_TRAIN_UPDATE_BASE + index,
                "value_mse": pre_update["decision_micro"]["value_mse"],
            }
        )
        learner.model.train()
        learner_metric = learner.update(
            train_trajectories, value_only=True, optimizer_epochs=1
        )
        cumulative_optimizer_steps += learner_metric["optimizer_steps"]
        maximum_gradient_norm = max(
            maximum_gradient_norm,
            learner_metric["maximum_gradient_norm_before_clip"],
        )
        value_loss = learner_metric["losses"]["value"]
        completed_updates = index + 1
        if completed_updates not in budget_rungs:
            continue
        if any(
            not torch.equal(value, learner.model.state_dict()[name])
            for name, value in policy_before.items()
        ):
            raise ValueError(
                "streaming Value warm-up changed frozen policy weights"
            )
        evaluations = []
        for eval_update in eval_updates[completed_updates]:
            eval_trajectories, eval_manifest = collect_planned_update(
                game,
                model,
                eval_update,
                policy_id,
                history_pool,
                game_count,
            )
            eval_task_ids = {
                trajectory.task_id for trajectory in eval_trajectories
            }
            if train_task_ids & eval_task_ids:
                raise ValueError(
                    "streaming Value train and eval tasks overlap"
                )
            eval_metrics = {
                **_value_metrics(
                    learner.model,
                    eval_trajectories,
                    _seat_constant_means(eval_trajectories),
                ),
                "rollout_manifest_sha256": _canonical_hash(eval_manifest),
            }
            evaluations.append(
                {
                    "eval_update_namespace": eval_update,
                    "gate_passed": _passes_value_gate(eval_metrics),
                    "metrics": eval_metrics,
                }
            )
        gate_passed = all(
            evaluation["gate_passed"] for evaluation in evaluations
        )
        rungs.append(
            {
                "cumulative_updates": completed_updates,
                "evaluations": evaluations,
                "gate_passed": gate_passed,
            }
        )
        if gate_passed:
            selected_rung = completed_updates
            break
    return learner.model.eval(), {
        "completed_updates": completed_updates,
        "fresh_curve": fresh_curve,
        "learner": {
            "maximum_gradient_norm_before_clip": maximum_gradient_norm,
            "optimizer_steps": cumulative_optimizer_steps,
            "value_loss": value_loss,
        },
        "policy_weights_logical_sha256": _logical_hash(policy_before),
        "policy_weights_unchanged": True,
        "rungs": rungs,
        "selected_rung": selected_rung,
        "train_eval_task_ids_disjoint": True,
        "train_manifest_hashes": train_manifest_hashes,
        "trainable_value_parameters": sum(
            parameter.numel()
            for parameter in learner.model.value_head.parameters()
        ),
        "value_head_changed": True,
        "weights_logical_sha256": _logical_hash(learner.model.state_dict()),
    }


def run_streaming_value_warmup_probe(
    game,
    parent_model,
    parent_manifest,
    output,
    game_count=GAMES_PER_UPDATE,
    torch_threads=DEFAULT_TORCH_THREADS,
    budget_rungs=STREAMING_BUDGET_RUNGS,
    eval_updates=None,
):
    if eval_updates is None:
        eval_updates = STREAMING_EVAL_UPDATES
    checkpoint_id = parent_manifest.get("checkpoint_id")
    if (
        parent_manifest.get("algorithm_id")
        != "behavior_cloning_policy_only_v1"
        or not isinstance(checkpoint_id, str)
        or len(checkpoint_id) != 64
        or any(value not in "0123456789abcdef" for value in checkpoint_id)
        or game_count <= 0
        or torch_threads <= 0
        or tuple(sorted(budget_rungs)) != tuple(budget_rungs)
        or any(rung <= 0 for rung in budget_rungs)
        or set(eval_updates) != set(budget_rungs)
        or any(len(pair) != 2 for pair in eval_updates.values())
        or any(
            torch.count_nonzero(value).item()
            for value in parent_model.value_head.state_dict().values()
        )
    ):
        raise ValueError("streaming Value warm-up contract is invalid")
    output = Path(output)
    if output.exists():
        raise FileExistsError(
            f"streaming Value warm-up report already exists: {output}"
        )
    first_model, first = _run_streaming_value_warmup_once(
        game,
        parent_model,
        parent_manifest,
        game_count,
        torch_threads,
        budget_rungs,
        eval_updates,
    )
    second_model, second = _run_streaming_value_warmup_once(
        game,
        parent_model,
        parent_manifest,
        game_count,
        torch_threads,
        budget_rungs,
        eval_updates,
    )
    repeat_exact = (
        first == second
        and first_model.state_dict().keys() == second_model.state_dict().keys()
        and all(
            torch.equal(first_model.state_dict()[name], value)
            for name, value in second_model.state_dict().items()
        )
    )
    if not repeat_exact:
        raise ValueError("streaming Value warm-up repeat mismatch")
    status = (
        "go"
        if first["selected_rung"] is not None and first["value_head_changed"]
        else "no_go"
    )
    report = {
        "candidate_use": "forbidden_diagnostic_only",
        "checkpoint_created": False,
        "completed_updates": first["completed_updates"],
        "config": {
            "budget_rungs": list(budget_rungs),
            "constant_baseline": "split_local_by_seat",
            "eval_update_namespaces": {
                str(rung): list(pair)
                for rung, pair in sorted(eval_updates.items())
            },
            "games_per_update": game_count,
            "master_seed": MASTER_SEED,
            "optimizer_epochs_per_batch": 1,
            "train_update_base": STREAMING_TRAIN_UPDATE_BASE,
            "value_encoder": {
                "hidden_layers": [256, 256],
                "initialization": "copy_parent_hidden_zero_value_head",
                "input_preprocessing": INPUT_PREPROCESSING_VERSION,
            },
        },
        "fresh_curve": first["fresh_curve"],
        "kind": "frozen-bc-policy-streaming-value-warmup-diagnostic",
        "learner": first["learner"],
        "one_step_or_ppo_development_run": False,
        "parent_bc_checkpoint_id": checkpoint_id,
        "policy_id": int(checkpoint_id[:16], 16),
        "policy_weights_logical_sha256": first[
            "policy_weights_logical_sha256"
        ],
        "policy_weights_unchanged": first["policy_weights_unchanged"],
        "repeat_exact": True,
        "rungs": first["rungs"],
        "selected_rung": first["selected_rung"],
        "status": status,
        "train_eval_task_ids_disjoint": first[
            "train_eval_task_ids_disjoint"
        ],
        "train_manifest_hashes": first["train_manifest_hashes"],
        "trainable_value_parameters": first["trainable_value_parameters"],
        "validation_or_test_run": False,
        "value_head_changed": first["value_head_changed"],
        "version": 1,
        "weights_logical_sha256": first["weights_logical_sha256"],
    }
    report["report_sha256"] = _canonical_hash(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(
        output,
        "x",
        encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, 0o600),
    ) as target:
        target.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "completed_updates": first["completed_updates"],
                "selected_rung": first["selected_rung"],
                "status": status,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return report


def _load_pyspiel(build_dir):
    python_directory = Path(build_dir).resolve() / "open_spiel-build/python"
    if str(python_directory) not in sys.path:
        sys.path.insert(0, str(python_directory))
    return importlib.import_module("pyspiel")


def _append_metric(path, metric):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(metric, sort_keys=True) + "\n")
        output.flush()
        os.fsync(output.fileno())


def run_training(
    root,
    build_dir,
    output_directory,
    target_decisions,
    resume=None,
    game_count=GAMES_PER_UPDATE,
    torch_threads=DEFAULT_TORCH_THREADS,
    evaluated_milestones=(),
    initialize_from_bc=None,
):
    if target_decisions <= 0 or game_count <= 0 or torch_threads <= 0:
        raise ValueError("target decisions, game count, and thread count must be positive")
    if resume is not None and initialize_from_bc is not None:
        raise ValueError("BC initialization and PPO resume are mutually exclusive")
    output_directory.mkdir(parents=True, exist_ok=True)
    runtime = collect_runtime(root, build_dir)
    write_preflight(runtime, output_directory / "preflight.json")
    metrics_path = output_directory / "metrics.jsonl"
    if resume is None and metrics_path.exists():
        raise FileExistsError(f"training metrics already exist: {metrics_path}")

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)
    if resume is None:
        if evaluated_milestones:
            raise ValueError("evaluated milestones require a resume checkpoint")
        random.seed(MASTER_SEED)
        torch.manual_seed(MASTER_SEED)
        parent_bc_checkpoint_id = None
        if initialize_from_bc is None:
            model = SharedActorCritic()
        else:
            model, bc_manifest = load_bc_checkpoint(initialize_from_bc, runtime)
            parent_bc_checkpoint_id = bc_manifest["checkpoint_id"]
            random.seed(MASTER_SEED)
            torch.manual_seed(MASTER_SEED)
        learner = PpoLearner(
            model,
            master_seed=MASTER_SEED,
            torch_threads=torch_threads,
            parent_bc_checkpoint_id=parent_bc_checkpoint_id,
        )
        history_pool = HistoryPool()
    else:
        if not metrics_path.is_file():
            raise FileNotFoundError(f"resume metrics are missing: {metrics_path}")
        learner = load_checkpoint(resume, runtime)
        if learner.torch_threads != torch_threads:
            raise ValueError(
                f"resume requires {learner.torch_threads} Torch threads, got {torch_threads}"
            )
        history_pool = HistoryPool.from_manifest(
            learner.history_pool_manifest, output_directory
        )
        for checkpoint, report in evaluated_milestones:
            history_pool.add_milestone(
                evaluated_history_policy(checkpoint, report, output_directory)
            )
    game = _load_pyspiel(build_dir).load_game("seven_wonders_duel")

    while learner.current_policy_decisions < target_decisions:
        rollout_started = time.perf_counter()
        policy_id = derive_seed(
            MASTER_SEED,
            STREAM_TAGS["policy"],
            learner.update_index,
        )
        trajectories, rollout_manifest = collect_planned_update(
            game,
            learner.model,
            learner.update_index,
            policy_id,
            history_pool,
            game_count,
        )
        rollout_seconds = time.perf_counter() - rollout_started
        learner_started = time.perf_counter()
        metric = learner.update(trajectories)
        learner_seconds = time.perf_counter() - learner_started
        checkpoint_started = time.perf_counter()
        checkpoint_path = (
            output_directory
            / "checkpoints"
            / f"update-{learner.update_index:06d}"
        )
        manifest = save_checkpoint(
            learner,
            checkpoint_path,
            runtime,
            history_pool=history_pool.manifest(),
            rollout_manifest=rollout_manifest,
        )
        checkpoint_seconds = time.perf_counter() - checkpoint_started
        total_seconds = rollout_seconds + learner_seconds
        metric.update(
            {
                "rollout_seconds": rollout_seconds,
                "learner_seconds": learner_seconds,
                "decisions_per_second": metric["batch_current_policy_decisions"]
                / total_seconds,
                "self_play_games": sum(
                    game["matchup"] == "self_play" for game in rollout_manifest
                ),
                "history_games": sum(
                    game["matchup"] == "history" for game in rollout_manifest
                ),
                "opponent_policy_ids": sorted(
                    {
                        game["opponent_policy_id"]
                        for game in rollout_manifest
                        if game["matchup"] == "history"
                    }
                ),
                "history_cross_play": history_cross_play(
                    trajectories, rollout_manifest
                ),
                "checkpoint_id": manifest["checkpoint_id"],
                "checkpoint_seconds": checkpoint_seconds,
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024.0,
            }
        )
        _append_metric(metrics_path, metric)
        print(json.dumps(metric, sort_keys=True), flush=True)
    return learner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-decisions", type=int)
    parser.add_argument(
        "--build-dir", type=Path, default=Path("/tmp/seven-wonders-duel-clang")
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-from-bc", type=Path)
    parser.add_argument("--self-play-value-probe-from-bc", type=Path)
    parser.add_argument(
        "--self-play-value-budget-ladder",
        action="store_true",
    )
    parser.add_argument(
        "--self-play-independent-value-encoder",
        action="store_true",
    )
    parser.add_argument(
        "--self-play-independent-value-train-scale",
        action="store_true",
    )
    parser.add_argument(
        "--replay-independent-value-pretrain",
        action="store_true",
    )
    parser.add_argument(
        "--self-play-bottleneck-value-head",
        action="store_true",
    )
    parser.add_argument(
        "--self-play-value-shrinkage-calibration",
        action="store_true",
    )
    parser.add_argument(
        "--self-play-streaming-value-warmup",
        action="store_true",
    )
    parser.add_argument(
        "--add-evaluated-milestone",
        action="append",
        default=[],
        metavar=("CHECKPOINT", "REPORT"),
        nargs=2,
        type=Path,
    )
    parser.add_argument("--torch-threads", type=int, default=DEFAULT_TORCH_THREADS)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if arguments.self_play_value_probe_from_bc is not None:
        if sum(
            (
                arguments.self_play_value_budget_ladder,
                arguments.self_play_independent_value_encoder,
                arguments.self_play_independent_value_train_scale,
                arguments.replay_independent_value_pretrain,
                arguments.self_play_bottleneck_value_head,
                arguments.self_play_value_shrinkage_calibration,
                arguments.self_play_streaming_value_warmup,
            )
        ) > 1:
            parser.error("self-play Value diagnostic modes are mutually exclusive")
        if (
            arguments.target_decisions is not None
            or arguments.resume is not None
            or arguments.initialize_from_bc is not None
            or arguments.add_evaluated_milestone
        ):
            parser.error("self-play Value probe does not accept PPO training options")
        runtime = collect_runtime(root, arguments.build_dir)
        model, manifest = load_bc_checkpoint(
            arguments.self_play_value_probe_from_bc, runtime
        )
        game = _load_pyspiel(arguments.build_dir).load_game(
            "seven_wonders_duel"
        )
        if arguments.replay_independent_value_pretrain:
            run_replay_value_probe(
                game,
                model,
                manifest,
                root / "artifacts/bga-canonical/corpus/manifest.json",
                arguments.output,
                torch_threads=arguments.torch_threads,
            )
        elif arguments.self_play_streaming_value_warmup:
            run_streaming_value_warmup_probe(
                game,
                model,
                manifest,
                arguments.output,
                torch_threads=arguments.torch_threads,
            )
        else:
            run_self_play_value_probe(
                game,
                model,
                manifest,
                arguments.output,
                torch_threads=arguments.torch_threads,
                budget_ladder=arguments.self_play_value_budget_ladder,
                independent_value_encoder=(
                    arguments.self_play_independent_value_encoder
                ),
                independent_value_train_scale=(
                    arguments.self_play_independent_value_train_scale
                ),
                bottleneck_value_head=(
                    arguments.self_play_bottleneck_value_head
                ),
                shrinkage_calibration=(
                    arguments.self_play_value_shrinkage_calibration
                ),
            )
        return
    if (
        arguments.self_play_value_budget_ladder
        or arguments.self_play_independent_value_encoder
        or arguments.self_play_independent_value_train_scale
        or arguments.replay_independent_value_pretrain
        or arguments.self_play_bottleneck_value_head
        or arguments.self_play_value_shrinkage_calibration
        or arguments.self_play_streaming_value_warmup
    ):
        parser.error(
            "self-play Value diagnostic mode requires "
            "--self-play-value-probe-from-bc"
        )
    if arguments.target_decisions is None:
        parser.error("--target-decisions is required for PPO training")
    run_training(
        root,
        arguments.build_dir,
        arguments.output,
        arguments.target_decisions,
        resume=arguments.resume,
        torch_threads=arguments.torch_threads,
        evaluated_milestones=arguments.add_evaluated_milestone,
        initialize_from_bc=arguments.initialize_from_bc,
    )


if __name__ == "__main__":
    main()

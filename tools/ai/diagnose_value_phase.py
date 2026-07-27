"""Phase-stratified Value diagnostic over existing frozen-policy experiments.

Replicates the deterministic Value trainings from the closed self-play (#22)
and replay (#23) diagnostics, then decomposes their evaluation MSE by game
age and in-game progress quartile. Diagnostic only: no checkpoint, no gate,
no formal held-out, no OneStep/Validation/Test.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch

from tools.ai.ppo.history import HistoryPool
from tools.ai.ppo.learner import PpoLearner
from tools.ai.train_ppo import (
    DEFAULT_TORCH_THREADS,
    GAMES_PER_UPDATE,
    MASTER_SEED,
    MINIBATCH_SIZE,
    VALUE_TRAIN_SCALE,
    VALUE_TRAIN_UPDATE,
    _IndependentValueActorCritic,
    _canonical_hash,
    _load_pyspiel,
    _load_replay_value_train,
    _logical_hash,
    _seat_constant_means,
    build_training_batch,
    collect_planned_update,
    collect_runtime,
    load_bc_checkpoint,
)

PHASE_EVAL_UPDATE = 900007
SELF_PLAY_REFERENCE_WEIGHTS = (
    "b5d4b4a52c646f984f6478af454d142d27542092027022a0c4ea1ee9de892065"
)
SELF_PLAY_REFERENCE_TRAIN_MANIFEST = (
    "a0a4b15020e317487c1e9c671cf65c7796bb0b48e054bd5bbb97b89a9531ca5f"
)
REPLAY_REFERENCE_WEIGHTS = (
    "b9611949f5056c467d9751c5b7f2123c670c378ec23876444f04e94d750e3a8d"
)


def _predict(model, decisions):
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
    if len(predictions) != len(decisions) or not all(
        math.isfinite(value) for value in predictions
    ):
        raise ValueError("Value predictions must be finite and complete")
    return predictions


def _pearson(predictions, targets):
    count = len(predictions)
    if count < 2:
        return None
    mean_p = math.fsum(predictions) / count
    mean_t = math.fsum(targets) / count
    var_p = math.fsum((p - mean_p) ** 2 for p in predictions)
    var_t = math.fsum((t - mean_t) ** 2 for t in targets)
    if var_p <= 0.0 or var_t <= 0.0:
        return None
    covariance = math.fsum(
        (p - mean_p) * (t - mean_t)
        for p, t in zip(predictions, targets)
    )
    return covariance / math.sqrt(var_p * var_t)


def _stratum_metrics(rows, train_seat_means):
    count = len(rows)
    predictions = [prediction for prediction, _, _ in rows]
    targets = [decision.target_return for _, decision, _ in rows]
    model_mse = (
        math.fsum(
            (prediction - target) ** 2
            for prediction, target in zip(predictions, targets)
        )
        / count
    )
    train_constant_mse = (
        math.fsum(
            (train_seat_means[decision.acting_player] - decision.target_return)
            ** 2
            for _, decision, _ in rows
        )
        / count
    )
    seat_values = {
        seat: [
            decision.target_return
            for _, decision, _ in rows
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
            (local_means[decision.acting_player] - decision.target_return) ** 2
            for _, decision, _ in rows
        )
        / count
    )
    return {
        "count": count,
        "value_mse": model_mse,
        "train_seat_constant_mse": train_constant_mse,
        "stratum_seat_constant_mse": local_constant_mse,
        "beats_train_constant": model_mse < train_constant_mse,
        "beats_stratum_constant": model_mse < local_constant_mse,
        "pearson_r": _pearson(predictions, targets),
    }


def _stratify(model, trajectories, train_seat_means):
    game_lengths = {
        trajectory.game_id: len(trajectory.decisions)
        for trajectory in trajectories
    }
    decisions = build_training_batch(trajectories).decisions
    predictions = _predict(model, decisions)
    rows = []
    for prediction, decision in zip(predictions, decisions):
        total = game_lengths[decision.game_id]
        progress = decision.decision_index / max(1, total - 1)
        quartile = min(3, int(progress * 4))
        rows.append((prediction, decision, quartile))
    report = {
        "overall": _stratum_metrics(rows, train_seat_means),
        "by_age": {},
        "by_progress_quartile": {},
        "by_age_late_half": {},
    }
    for age in sorted({decision.age for _, decision, _ in rows}):
        selected = [row for row in rows if row[1].age == age]
        report["by_age"][str(age)] = _stratum_metrics(
            selected, train_seat_means
        )
    for quartile in range(4):
        selected = [row for row in rows if row[2] == quartile]
        label = f"q{quartile + 1}"
        report["by_progress_quartile"][label] = _stratum_metrics(
            selected, train_seat_means
        )
    for age in sorted({decision.age for _, decision, _ in rows}):
        selected = [
            row
            for row in rows
            if row[1].age == age and row[2] >= 2
        ]
        if selected:
            report["by_age_late_half"][str(age)] = _stratum_metrics(
                selected, train_seat_means
            )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--build-dir", type=Path, default=Path("/tmp/seven-wonders-duel-clang")
    )
    parser.add_argument(
        "--torch-threads", type=int, default=DEFAULT_TORCH_THREADS
    )
    arguments = parser.parse_args()
    output = Path(arguments.output)
    if output.exists():
        raise FileExistsError(f"diagnostic report already exists: {output}")
    root = Path(__file__).resolve().parents[2]
    runtime = collect_runtime(root, arguments.build_dir)
    parent_model, parent_manifest = load_bc_checkpoint(
        arguments.parent, runtime
    )
    game = _load_pyspiel(arguments.build_dir).load_game("seven_wonders_duel")
    checkpoint_id = parent_manifest["checkpoint_id"]
    policy_id = int(checkpoint_id[:16], 16)

    eval_trajectories, eval_manifest = collect_planned_update(
        game,
        parent_model,
        PHASE_EVAL_UPDATE,
        policy_id,
        HistoryPool(),
        GAMES_PER_UPDATE,
    )

    self_play_train, self_play_train_manifest = collect_planned_update(
        game,
        parent_model,
        VALUE_TRAIN_UPDATE,
        policy_id,
        HistoryPool(),
        GAMES_PER_UPDATE * VALUE_TRAIN_SCALE,
    )
    self_play_model = _IndependentValueActorCritic(parent_model)
    self_play_learner = PpoLearner(
        self_play_model,
        master_seed=MASTER_SEED,
        torch_threads=arguments.torch_threads,
        parent_bc_checkpoint_id=checkpoint_id,
    )
    self_play_learner.update(self_play_train, value_only=True)
    self_play_weights = _logical_hash(self_play_learner.model.state_dict())

    replay_train, replay_contract = _load_replay_value_train(
        root / "artifacts/bga-canonical/corpus/manifest.json",
        parent_manifest,
        policy_id,
    )
    replay_model = _IndependentValueActorCritic(parent_model)
    replay_learner = PpoLearner(
        replay_model,
        master_seed=MASTER_SEED,
        torch_threads=arguments.torch_threads,
        parent_bc_checkpoint_id=checkpoint_id,
    )
    replay_learner.update(replay_train, value_only=True)
    replay_weights = _logical_hash(replay_learner.model.state_dict())

    report = {
        "kind": "value-phase-stratified-diagnostic",
        "version": 1,
        "candidate_use": "forbidden_diagnostic_only",
        "checkpoint_created": False,
        "parent_bc_checkpoint_id": checkpoint_id,
        "policy_id": policy_id,
        "eval_update_namespace": PHASE_EVAL_UPDATE,
        "eval_games": len(eval_trajectories),
        "eval_rollout_manifest_sha256": _canonical_hash(eval_manifest),
        "formal_replay_heldout_samples_read": False,
        "one_step_or_ppo_development_run": False,
        "validation_or_test_run": False,
        "replication": {
            "self_play_train_manifest_sha256": _canonical_hash(
                self_play_train_manifest
            ),
            "self_play_train_manifest_matches_issue_22": _canonical_hash(
                self_play_train_manifest
            )
            == SELF_PLAY_REFERENCE_TRAIN_MANIFEST,
            "self_play_weights_logical_sha256": self_play_weights,
            "self_play_weights_match_issue_22": self_play_weights
            == SELF_PLAY_REFERENCE_WEIGHTS,
            "replay_weights_logical_sha256": replay_weights,
            "replay_weights_match_issue_23": replay_weights
            == REPLAY_REFERENCE_WEIGHTS,
            "replay_corpus": replay_contract,
        },
        "self_play_model": {
            "train": _stratify(
                self_play_learner.model,
                self_play_train,
                _seat_constant_means(self_play_train),
            ),
            "eval": _stratify(
                self_play_learner.model,
                eval_trajectories,
                _seat_constant_means(self_play_train),
            ),
        },
        "replay_model": {
            "train": _stratify(
                replay_learner.model,
                replay_train,
                _seat_constant_means(replay_train),
            ),
            "eval": _stratify(
                replay_learner.model,
                eval_trajectories,
                _seat_constant_means(replay_train),
            ),
        },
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

    def summary(label, block):
        for split in ("train", "eval"):
            strata = block[split]
            line = {
                "model": label,
                "split": split,
                "overall": round(strata["overall"]["value_mse"], 6),
                "overall_baseline": round(
                    strata["overall"]["train_seat_constant_mse"], 6
                ),
            }
            for name, values in strata["by_progress_quartile"].items():
                line[name] = round(values["value_mse"], 6)
                line[f"{name}_local_baseline"] = round(
                    values["stratum_seat_constant_mse"], 6
                )
                line[f"{name}_r"] = (
                    None
                    if values["pearson_r"] is None
                    else round(values["pearson_r"], 4)
                )
            print(json.dumps(line, sort_keys=True), flush=True)

    summary("self_play", report["self_play_model"])
    summary("replay", report["replay_model"])
    print(
        json.dumps(
            {
                "replicated_issue_22": report["replication"][
                    "self_play_weights_match_issue_22"
                ],
                "replicated_issue_23": report["replication"][
                    "replay_weights_match_issue_23"
                ],
                "report": str(output),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

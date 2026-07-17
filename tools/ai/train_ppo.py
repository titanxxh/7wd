import argparse
import hashlib
import importlib
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import torch

from tools.ai.ppo.contract import STREAM_TAGS, collect_runtime, derive_seed, write_preflight
from tools.ai.ppo.checkpoint import load_checkpoint, save_checkpoint
from tools.ai.ppo.history import HistoryPool, evaluated_history_policy, plan_rollouts
from tools.ai.ppo.learner import MASTER_SEED, PpoLearner
from tools.ai.ppo.model import SharedActorCritic
from tools.ai.ppo.rollout import (
    TorchPolicy,
    collect_game,
)


GAMES_PER_UPDATE = 256
DEFAULT_TORCH_THREADS = 16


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
):
    policy = TorchPolicy(model)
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
):
    if target_decisions <= 0 or game_count <= 0 or torch_threads <= 0:
        raise ValueError("target decisions, game count, and thread count must be positive")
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
        learner = PpoLearner(
            SharedActorCritic(),
            master_seed=MASTER_SEED,
            torch_threads=torch_threads,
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
    parser.add_argument("--target-decisions", required=True, type=int)
    parser.add_argument(
        "--build-dir", type=Path, default=Path("/tmp/seven-wonders-duel-clang")
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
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
    run_training(
        root,
        arguments.build_dir,
        arguments.output,
        arguments.target_decisions,
        resume=arguments.resume,
        torch_threads=arguments.torch_threads,
        evaluated_milestones=arguments.add_evaluated_milestone,
    )


if __name__ == "__main__":
    main()

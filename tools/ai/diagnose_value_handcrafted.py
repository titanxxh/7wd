"""Sanity diagnostic: do hand-visible scalars predict self-play outcomes?

Fits a closed-form linear regression from the 42-dim observation header
(age, conflict position, coins, military tokens, senate influence, ...)
plus acting seat to the terminal return, on one fresh self-play batch,
and evaluates on a second fresh batch. Diagnostic only: no gate, no
checkpoint, no formal namespaces. Answers whether the frozen-policy
self-play outcome carries any linearly readable signal at all.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

from tools.ai.ppo.history import HistoryPool
from tools.ai.train_ppo import (
    DEFAULT_TORCH_THREADS,
    GAMES_PER_UPDATE,
    _canonical_hash,
    _load_pyspiel,
    build_training_batch,
    collect_planned_update,
    collect_runtime,
    load_bc_checkpoint,
)

HEADER_WIDTH = 42
NAMESPACE_BASE = 999000


def _progress(message):
    print(json.dumps({"progress": message}, ensure_ascii=False), flush=True)


def _features_targets(trajectories):
    game_lengths = {
        trajectory.game_id: len(trajectory.decisions)
        for trajectory in trajectories
    }
    decisions = build_training_batch(trajectories).decisions
    rows = []
    targets = []
    meta = []
    for decision in decisions:
        header = decision.information_state[:HEADER_WIDTH].to(torch.float32)
        seat = float(decision.acting_player)
        rows.append(torch.cat([header, torch.tensor([seat, 1.0])]))
        targets.append(decision.target_return)
        total = game_lengths[decision.game_id]
        progress = decision.decision_index / max(1, total - 1)
        meta.append(
            (decision.acting_player, min(3, int(progress * 4)), decision.age)
        )
    return torch.stack(rows), torch.tensor(targets, dtype=torch.float32), meta


def _seat_means(targets, meta):
    means = {}
    for seat in (0, 1):
        values = [
            float(target)
            for target, (acting, _, _) in zip(targets.tolist(), meta)
            if acting == seat
        ]
        means[seat] = math.fsum(values) / len(values) if values else 0.0
    return means


def _metrics(predictions, targets, meta, seat_means, selector=None):
    rows = [
        (float(prediction), float(target), entry)
        for prediction, target, entry in zip(
            predictions.tolist(), targets.tolist(), meta
        )
        if selector is None or selector(entry)
    ]
    count = len(rows)
    if not count:
        return {"count": 0}
    mse = math.fsum((p - t) ** 2 for p, t, _ in rows) / count
    baseline = (
        math.fsum((seat_means[entry[0]] - t) ** 2 for _, t, entry in rows)
        / count
    )
    mean_p = math.fsum(p for p, _, _ in rows) / count
    mean_t = math.fsum(t for _, t, _ in rows) / count
    var_p = math.fsum((p - mean_p) ** 2 for p, _, _ in rows)
    var_t = math.fsum((t - mean_t) ** 2 for _, t, _ in rows)
    pearson = (
        math.fsum((p - mean_p) * (t - mean_t) for p, t, _ in rows)
        / math.sqrt(var_p * var_t)
        if var_p > 0.0 and var_t > 0.0
        else None
    )
    return {
        "count": count,
        "value_mse": mse,
        "seat_constant_value_mse": baseline,
        "beats_seat_constant": mse < baseline,
        "pearson_r": pearson,
    }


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
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--namespace-offset", type=int, default=0)
    arguments = parser.parse_args()
    train_update = NAMESPACE_BASE + arguments.namespace_offset
    eval_update = train_update + 1
    output = Path(arguments.output)
    if output.exists():
        raise FileExistsError(f"diagnostic report already exists: {output}")
    torch.set_num_threads(arguments.torch_threads)
    root = Path(__file__).resolve().parents[2]
    _progress("loading parent checkpoint")
    runtime = collect_runtime(root, arguments.build_dir)
    parent_model, parent_manifest = load_bc_checkpoint(
        arguments.parent, runtime
    )
    game = _load_pyspiel(arguments.build_dir).load_game("seven_wonders_duel")
    checkpoint_id = parent_manifest["checkpoint_id"]
    policy_id = int(checkpoint_id[:16], 16)

    _progress(
        f"rolling out train batch update={train_update} "
        f"temperature={arguments.temperature} (256 games)"
    )
    train_trajectories, train_manifest = collect_planned_update(
        game,
        parent_model,
        train_update,
        policy_id,
        HistoryPool(),
        GAMES_PER_UPDATE,
        temperature=arguments.temperature,
    )
    _progress(
        f"rolling out eval batch update={eval_update} "
        f"temperature={arguments.temperature} (256 games)"
    )
    eval_trajectories, eval_manifest = collect_planned_update(
        game,
        parent_model,
        eval_update,
        policy_id,
        HistoryPool(),
        GAMES_PER_UPDATE,
        temperature=arguments.temperature,
    )

    _progress("fitting per-seat linear regressions on 43 features")
    train_x, train_y, train_meta = _features_targets(train_trajectories)
    eval_x, eval_y, eval_meta = _features_targets(eval_trajectories)

    def per_seat_fit(x, y, meta):
        solutions = {}
        for seat in (0, 1):
            mask = torch.tensor(
                [entry[0] == seat for entry in meta], dtype=torch.bool
            )
            solutions[seat] = torch.linalg.lstsq(
                x[mask], y[mask].unsqueeze(1)
            ).solution
        return solutions

    def per_seat_predict(x, meta, solutions):
        predictions = torch.zeros(len(meta))
        for seat in (0, 1):
            mask = torch.tensor(
                [entry[0] == seat for entry in meta], dtype=torch.bool
            )
            predictions[mask] = (x[mask] @ solutions[seat]).squeeze(1)
        return predictions

    solutions = per_seat_fit(train_x, train_y, train_meta)
    train_pred = per_seat_predict(train_x, train_meta, solutions)
    eval_pred = per_seat_predict(eval_x, eval_meta, solutions)
    if not torch.all(torch.isfinite(eval_pred)):
        raise ValueError("handcrafted predictions must be finite")

    train_means = _seat_means(train_y, train_meta)
    report = {
        "kind": "value-handcrafted-linear-sanity-diagnostic",
        "version": 1,
        "candidate_use": "forbidden_diagnostic_only",
        "checkpoint_created": False,
        "parent_bc_checkpoint_id": checkpoint_id,
        "policy_id": policy_id,
        "feature_set": "observation_header_42_plus_bias_per_seat_ols",
        "rollout_temperature": arguments.temperature,
        "train_update_namespace": train_update,
        "eval_update_namespace": eval_update,
        "train_rollout_manifest_sha256": _canonical_hash(train_manifest),
        "eval_rollout_manifest_sha256": _canonical_hash(eval_manifest),
        "train": {
            "overall": _metrics(train_pred, train_y, train_meta, train_means),
        },
        "eval": {
            "overall": _metrics(eval_pred, eval_y, eval_meta, train_means),
            "by_progress_quartile": {
                f"q{quartile + 1}": _metrics(
                    eval_pred,
                    eval_y,
                    eval_meta,
                    train_means,
                    lambda entry, q=quartile: entry[1] == q,
                )
                for quartile in range(4)
            },
            "by_age": {
                str(age): _metrics(
                    eval_pred,
                    eval_y,
                    eval_meta,
                    train_means,
                    lambda entry, a=age: entry[2] == a,
                )
                for age in sorted({entry[2] for entry in eval_meta})
            },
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
    summary = {
        "eval_overall": {
            key: report["eval"]["overall"][key]
            for key in ("value_mse", "seat_constant_value_mse", "pearson_r")
        },
        "eval_q4_r": report["eval"]["by_progress_quartile"]["q4"].get(
            "pearson_r"
        ),
        "report": str(output),
    }
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

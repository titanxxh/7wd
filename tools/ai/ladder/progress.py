"""Evaluate ladder checkpoints on fixed paired roots and plot their measured scores."""

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch

from .__main__ import emit
from .evaluation import BOTS, DOMAIN, FIRST_ROOT, ROOTS, bot_hash, evaluate
from .opponents import BOT_HASHES


S1_ACTOR_SHA256 = "e9ffc41d4d1ca24b6802ddf7ff430d3dd01ad01f7b592bcea2a7d0e2514aee4e"
S2_REVIEW_GAMES = 10_000_000


def save_actor(model, path):
    # Moving a scripted module can mutate parameters shared with its source.
    exported = torch.jit.script(deepcopy(model).eval().cpu())
    temporary = path.with_suffix(".tmp")
    torch.jit.save(exported, str(temporary))
    temporary.replace(path)


def progress_rows(board, run, stage="S1"):
    if not board.exists():
        return []
    rows = [json.loads(line) for line in board.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("run") == run and r.get("stage") == stage]


def paired_gates(rows, *, greedy_floor=None):
    by_bot = {r["opponent"]: r for r in rows}
    if not BOTS.keys() <= by_bot.keys():
        raise ValueError("all fixed opponents are required")
    keys = {(r["train_games"], r["update"], r["candidate"], r["run"]) for r in rows}
    if len(keys) != 1 or len(rows) != len(by_bot) or any(r["roots"] != ROOTS for r in rows):
        raise ValueError("inconsistent checkpoint or incomplete root coverage")
    stage = "S2" if greedy_floor is not None else "S1"
    if any(r.get("stage", stage) != stage for r in rows):
        raise ValueError("incorrect stage or missing S1 Greedy floor")
    greedy = by_bot["Greedy"]
    if greedy_floor is not None:
        one_step = by_bot["OneStep"]
        return {
            "one_step_lower": one_step["ci95"][0] > 0.5,
            "one_step_seats": min(one_step["seat_scores"]) >= 0.5,
            "random": by_bot["Random"]["score"] >= 0.95,
            "greedy_retained": greedy["score"] >= greedy_floor,
        }
    return {
        "greedy_lower": greedy["ci95"][0] > 0.5,
        "greedy_seats": min(greedy["seat_scores"]) >= 0.5,
        "random": by_bot["Random"]["score"] >= 0.95,
    }


@dataclass(frozen=True)
class Milestone:
    actor: str
    update: int
    train_games: int
    train_decisions: int
    greedy_score: float


def _check_development(row, expected_hash):
    """Check the paired sample before using a saved score as an S2 gate."""
    score = row["score"]
    wins, draws, losses = row["wdl"]
    lower, upper = row["ci95"]
    left, right = row["seat_scores"]
    if (row["domain"] != DOMAIN or row["first_root"] != FIRST_ROOT
            or row["opponent_bot_hash"] != expected_hash
            or row["roots"] != ROOTS or row["games"] != 2 * ROOTS
            or min(wins, draws, losses) < 0 or wins + draws + losses != row["games"]
            or score != (wins + 0.5 * draws) / row["games"]
            or not 0 <= lower <= score <= upper <= 1
            or not (0 <= left <= 1 and 0 <= right <= 1)
            or not math.isclose((left + right) / 2, score, abs_tol=1e-12)):
        raise ValueError(f"invalid {row['stage']} evaluation record for {row['opponent']}")


def s1_milestone(directory, board, *, bot_hashes=BOT_HASHES):
    """Identify the accepted S1 run, including its unrounded Greedy score."""
    last = json.loads((directory / "updates.jsonl").read_text().splitlines()[-1])
    update = last["update"]
    actor = directory / f"actor-{update:05}.ts"
    # Only this actor passed both the paired gates and the post-training rule audit.
    if hashlib.sha256(actor.read_bytes()).hexdigest() != S1_ACTOR_SHA256:
        raise ValueError("not the verified S1 milestone")
    fixed = [r for r in progress_rows(board, directory.name)
             if r["update"] == update and r["opponent"] in BOTS]
    for r in fixed:
        if r["candidate"] != str(actor) or r["train_games"] != last["train_games"]:
            raise ValueError("invalid S1 evaluation record")
        _check_development(r, bot_hashes[r["opponent"]])
    if not all(paired_gates(fixed).values()):
        raise ValueError("S1 gates not met")
    floor = next(r["score"] for r in fixed if r["opponent"] == "Greedy")
    return Milestone(str(actor), update, last["train_games"], last["train_decisions"], floor)


def s2_review(games, one_step_score, gates):
    if all(gates.values()):
        return "review_terminals"
    if games < S2_REVIEW_GAMES:
        return "continue"
    return "stop_loss" if one_step_score < 0.45 else "review_curve"


def rolling_reference(rows, update):
    """Replace a saturated strength comparison with the last evaluated actor."""
    if not any(r["update"] <= update and r["opponent"] in BOTS and r["score"] > 0.85
               for r in rows):
        return None
    prior = [r for r in rows if r["update"] < update and r["opponent"] in BOTS]
    if not prior:
        return None
    latest = max(prior, key=lambda r: r["update"])
    return Path(latest["candidate"])


def plot(rows, path):
    xmax = max(1, max(r["train_games"] for r in rows))
    stage = rows[0].get("stage", "S1")
    xmin = min(r["train_games"] for r in rows) if stage == "S2" else 0
    if xmin == xmax:
        xmin = 0
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 436" '
        'font-family="sans-serif" font-size="14" fill="#2C3444">',
        '<rect width="920" height="436" fill="white"/>',
        f'<text x="22" y="29" font-weight="bold">{stage} · Development (95% CI)</text>',
    ]
    for i in range(5):
        y = 360 - i * 75
        svg.append(f'<path d="M65 {y}H885" stroke="#d3dbe7"/>')
        svg.append(f'<text x="55" y="{y+5}" text-anchor="end">{i*25}%</text>')
        x = 65 + i * 205
        label = round(xmin + i * (xmax - xmin) / 4)
        svg.append(f'<text x="{x}" y="385" text-anchor="middle">{label:,}</text>')
    svg.append('<text x="475" y="418" text-anchor="middle">Training games</text>')
    series = {"Random": "#21795f", "Greedy": "#215da4", "OneStep": "#b45309"}
    if any(r["opponent"] == "TunedGreedy" for r in rows):
        series["TunedGreedy"] = "#bd3062"
    if any(r.get("milestone") for r in rows):
        series["S1"] = "#0e7490"
    if any(r.get("rolling") for r in rows):
        series["Previous"] = "#82489c"
    for i, (name, color) in enumerate(series.items()):
        x = 890 - (len(series) - i) * 108
        svg.append(f'<text x="{x}" y="29" fill="{color}" font-weight="bold">{name}</text>')
        pts = []
        for row in sorted(rows, key=lambda r: r["train_games"]):
            label = "S1" if row.get("milestone") else "Previous" if row.get("rolling") else row["opponent"]
            if label != name:
                continue
            x = 65 + 820 * (row["train_games"] - xmin) / (xmax - xmin)
            y = 360 - 300 * row["score"]
            pts.append(f"{x:.2f},{y:.2f}")
            low, high = row["ci95"]
            svg.append(f'<path d="M{x:.2f} {360-300*high:.2f}V{360-300*low:.2f}" '
                       f'stroke="{color}" stroke-width="2"/>')
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}">'
                       f'<title>{name} {row["score"]:.4f} [{low:.4f}, {high:.4f}]</title></circle>')
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>')
    path.write_text("\n".join(svg + ["</svg>\n"]))


def assess(model, run_dir, board, runner, jobs, update, games, previous=None, *, tuned=None,
           s1=None):
    run = run_dir.name
    stage = "S2" if s1 else "S1"
    if s1:
        previous = Path(s1.actor)
    candidate = run_dir / f"actor-{update:05}.ts"
    rows = progress_rows(board, run, stage)
    # Check the entire series before exporting or appending a partial result.
    # Older rows also feed the plot and the choice of rolling opponent.
    hashes = dict(BOT_HASHES)
    if tuned is not None:
        hashes[str(tuned)] = bot_hash(tuned)
    for record in rows:
        name = record["opponent"]
        if s1:
            _check_development(record, hashes.get(name))
        elif record.get("opponent_bot_hash") != hashes.get(name):
            raise ValueError(f"{name} opponent changed after evaluation")
    prior = [r for r in rows if r["update"] == update]
    if prior:
        if not candidate.exists() or any(
            r["candidate"] != str(candidate) or r["train_games"] != games for r in prior
        ):
            raise ValueError("recorded evaluation does not match this checkpoint")
        exported = torch.jit.load(str(candidate), map_location="cpu")
        weights = exported.state_dict()
        if weights.keys() != model.state_dict().keys() or not all(
            torch.equal(value.cpu(), weights[k]) for k, value in model.state_dict().items()
        ):
            raise ValueError("checkpoint changed after evaluation")
    else:
        save_actor(model, candidate)
    opponents = list(BOTS)
    if tuned is not None:
        opponents.append(tuned)
    if previous is not None:
        opponents.append(Path(previous))

    def include(opponent, rolling=False):
        if any(r["opponent"] == str(opponent) for r in prior):
            return
        if s1:
            label = "S1" if opponent == previous else "Previous" if rolling else str(opponent)
            path = run_dir / "evaluations" / f"{update:05}-{label}.jsonl.gz"
            row = evaluate(runner, candidate, opponent, jobs, games_path=path)
        else:
            row = evaluate(runner, candidate, opponent, jobs)
        row.update(stage=stage, run=run, update=update, train_games=games)
        if s1 and opponent == previous:
            row["milestone"] = True
        if rolling:
            row["rolling"] = True
        emit(board, row)
        rows.append(row)
        prior.append(row)

    for opponent in opponents:
        include(opponent)
    reference = rolling_reference(rows, update)
    if reference is not None:
        include(reference, rolling=True)
    plot(rows, run_dir / "scores.svg")
    gates = paired_gates(prior, greedy_floor=s1.greedy_score if s1 else None)
    report = {"stage": stage, "update": update, "train_games": games, "gates": gates}
    if s1:
        score = next(r["score"] for r in prior if r["opponent"] == "OneStep")
        report["review"] = s2_review(games, score, gates)
    print(json.dumps(report), flush=True)
    return gates

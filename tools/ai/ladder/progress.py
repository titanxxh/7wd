"""Evaluate S1 checkpoints on fixed paired roots and plot their measured scores."""

import json
from copy import deepcopy
from pathlib import Path

import torch

from .__main__ import emit
from .evaluation import BOTS, ROOTS, evaluate
from .opponents import TunedGreedy


def save_actor(model, path):
    # Moving a scripted module can mutate parameters shared with its source.
    exported = torch.jit.script(deepcopy(model).eval().cpu())
    temporary = path.with_suffix(".tmp")
    torch.jit.save(exported, str(temporary))
    temporary.replace(path)


def progress_rows(board, run):
    if not board.exists():
        return []
    rows = [json.loads(line) for line in board.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("run") == run and r.get("stage") == "S1"]


def paired_gates(rows):
    by_bot = {r["opponent"]: r for r in rows}
    if not BOTS.keys() <= by_bot.keys():
        raise ValueError("all fixed opponents are required")
    keys = {(r["train_games"], r["update"], r["candidate"], r["run"]) for r in rows}
    if len(keys) != 1 or len(rows) != len(by_bot) or any(r["roots"] != ROOTS for r in rows):
        raise ValueError("inconsistent checkpoint or incomplete root coverage")
    greedy = by_bot["Greedy"]
    return {
        "greedy_lower": greedy["ci95"][0] > 0.5,
        "greedy_seats": min(greedy["seat_scores"]) >= 0.5,
        "random": by_bot["Random"]["score"] >= 0.95,
    }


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
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 436" '
        'font-family="sans-serif" font-size="14" fill="#2C3444">',
        '<rect width="920" height="436" fill="white"/>',
        '<text x="63" y="29" font-weight="bold">S1 · Paired Development score (95% CI)</text>',
    ]
    for i in range(5):
        y = 360 - i * 75
        svg.append(f'<path d="M65 {y}H885" stroke="#d3dbe7"/>')
        svg.append(f'<text x="55" y="{y+5}" text-anchor="end">{i*25}%</text>')
        x = 65 + i * 205
        svg.append(f'<text x="{x}" y="385" text-anchor="middle">{round(i*xmax/4):,}</text>')
    svg.append('<text x="475" y="418" text-anchor="middle">Training games</text>')
    series = {"Random": "#21795f", "Greedy": "#215da4", "OneStep": "#b45309"}
    if any(r["opponent"] == "TunedGreedy" for r in rows):
        series["TunedGreedy"] = "#bd3062"
    if any(r.get("rolling") for r in rows):
        series["Previous"] = "#82489c"
    for i, (name, color) in enumerate(series.items()):
        x = 890 - (len(series) - i) * 108
        svg.append(f'<text x="{x}" y="29" fill="{color}" font-weight="bold">{name}</text>')
        pts = []
        for row in sorted(rows, key=lambda r: r["train_games"]):
            if ("Previous" if row.get("rolling") else row["opponent"]) != name:
                continue
            x = 65 + 820 * row["train_games"] / xmax
            y = 360 - 300 * row["score"]
            pts.append(f"{x:.2f},{y:.2f}")
            low, high = row["ci95"]
            svg.append(f'<path d="M{x:.2f} {360-300*high:.2f}V{360-300*low:.2f}" '
                       f'stroke="{color}" stroke-width="2"/>')
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}">'
                       f'<title>{name} {row["score"]:.4f} [{low:.4f}, {high:.4f}]</title></circle>')
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>')
    path.write_text("\n".join(svg + ["</svg>\n"]))


def assess(model, run_dir, board, runner, jobs, update, games, previous=None, *, tuned=None):
    run = run_dir.name
    candidate = run_dir / f"actor-{update:05}.ts"
    rows = progress_rows(board, run)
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
        for record in prior:
            if record["opponent"] == str(opponent):
                if (isinstance(opponent, TunedGreedy)
                        and record["opponent_bot_hash"] != opponent.policy_hash):
                    raise ValueError("tuned opponent changed after evaluation")
                return
        row = evaluate(runner, candidate, opponent, jobs)
        row.update(stage="S1", run=run, update=update, train_games=games)
        if rolling:
            row["rolling"] = True
        emit(board, row)
        rows.append(row)
        prior.append(row)
        plot(rows, run_dir / "scores.svg")

    for opponent in opponents:
        include(opponent)
    reference = rolling_reference(rows, update)
    if reference is not None:
        include(reference, rolling=True)
    gates = paired_gates(prior)
    print(json.dumps({"update": update, "train_games": games, "gates": gates}), flush=True)
    return gates

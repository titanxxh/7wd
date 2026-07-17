import hashlib
import json
import math
import subprocess
from pathlib import Path

from tools.ai.ppo.contract import MASK64, STREAM_TAGS, splitmix64


VALIDATION_START = 30000
VALIDATION_STOP = 30256
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260715
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
TERMINAL_REASONS = ("military", "science", "political", "civilian", "draw")
UNIFORM_POLICY_ID = 0x554E49464F524D01


class EvaluationError(RuntimeError):
    pass


def policy_id_from_checkpoint(checkpoint_id):
    _require(
        isinstance(checkpoint_id, str)
        and len(checkpoint_id) == 64
        and all(character in "0123456789abcdef" for character in checkpoint_id),
        "checkpoint ID must be a lowercase sha256",
    )
    return int(checkpoint_id[:16], 16)


def _require(condition, message):
    if not condition:
        raise EvaluationError(message)


def _field(value, name):
    if name not in value:
        raise EvaluationError(f"runner result is missing {name}")
    return value[name]


def _uint64(value, name):
    _require(
        isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MASK64,
        f"{name} must be an unsigned 64-bit integer",
    )


def _type7(values, probability):
    ordered = sorted(values)
    _require(ordered, "cannot calculate a percentile of an empty sample")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    fraction = position - lower
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _score_counts(scores):
    return [scores.count(1.0), scores.count(0.5), scores.count(0.0)]


def _bootstrap(pairs):
    count = len(pairs)
    state = BOOTSTRAP_SEED
    paired_means = []
    seat_means = [[], []]
    for _ in range(BOOTSTRAP_REPLICATES):
        totals = [0.0, 0.0]
        for _ in range(count):
            word = splitmix64(state)
            state = (state + SPLITMIX_INCREMENT) & MASK64
            index = ((word >> 11) * count) >> 53
            totals[0] += pairs[index][0]
            totals[1] += pairs[index][1]
        seat_means[0].append(totals[0] / count)
        seat_means[1].append(totals[1] / count)
        paired_means.append((totals[0] + totals[1]) / (2 * count))
    interval = lambda values: [_type7(values, 0.025), _type7(values, 0.975)]
    return interval(paired_means), [interval(values) for values in seat_means]


def _timing_summary(values, game=False):
    _require(values, "runner timing sample is empty")
    result = {"mean": math.fsum(values) / len(values), "max": max(values)}
    if not game:
        result.update({"p50": _type7(values, 0.5), "p95": _type7(values, 0.95)})
    return result


def _validate_game(item, root_seed, seat):
    _require(_field(item, "root_seed") == root_seed, "runner root seed mismatch")
    _require(_field(item, "candidate_seat") == seat, "runner seat mismatch")
    score = _field(item, "candidate_score")
    _require(score in (0.0, 0.5, 1.0), "candidate score must be win, draw, or loss")
    terminal = _field(item, "terminal_reason")
    _require(terminal in TERMINAL_REASONS, "runner terminal reason is invalid")
    winner = _field(item, "winner")
    expected_winner = -1 if score == 0.5 else (seat if score == 1.0 else 1 - seat)
    _require(winner == expected_winner, "runner winner does not match candidate score")
    _require((terminal == "draw") == (score == 0.5), "runner draw result is inconsistent")
    returns = _field(item, "returns")
    expected_return = score * 2 - 1
    _require(
        isinstance(returns, list)
        and len(returns) == 2
        and returns[seat] == expected_return
        and returns[1 - seat] == -expected_return,
        "runner returns do not match candidate score",
    )
    chance_count = _field(item, "chance_count")
    decision_count = _field(item, "player_decision_count")
    candidate_decision_count = _field(item, "candidate_decision_count")
    _require(
        isinstance(chance_count, int) and chance_count >= 0,
        "runner chance count is invalid",
    )
    _require(
        isinstance(decision_count, int) and 0 < decision_count <= 512,
        "runner player decision count is invalid",
    )
    _require(
        isinstance(candidate_decision_count, int)
        and 0 < candidate_decision_count <= decision_count,
        "runner candidate decision count is invalid",
    )
    transcript = _field(item, "transcript")
    _require(
        isinstance(transcript, list)
        and len(transcript) == chance_count + decision_count
        and len(transcript) <= 1024,
        "runner transcript length is invalid",
    )
    for entry in transcript:
        _require(
            isinstance(entry, list)
            and len(entry) == 2
            and entry[0] in (-1, 0, 1)
            and isinstance(entry[1], int)
            and 0 <= entry[1] < 4512,
            "runner transcript action is invalid",
        )
    for name in ("information_state_ns", "inference_ns", "decision_ns"):
        samples = _field(item, name)
        _require(
            isinstance(samples, list)
            and len(samples) == candidate_decision_count
            and all(isinstance(value, int) and value >= 0 for value in samples),
            f"runner {name} samples are invalid",
        )
    game_ns = _field(item, "game_ns")
    _require(isinstance(game_ns, int) and game_ns >= 0, "runner game timing is invalid")


def _canonical_game(item):
    names = (
        "root_seed",
        "candidate_seat",
        "candidate_score",
        "returns",
        "terminal_reason",
        "winner",
        "chance_count",
        "player_decision_count",
        "candidate_decision_count",
        "transcript",
    )
    return {name: item[name] for name in names}


def summarize_runner_output(payload):
    _require(isinstance(payload, dict), "runner output must be an object")
    _require(_field(payload, "protocol_version") == 1, "protocol version mismatch")
    _require(
        _field(payload, "chance_split_id") == STREAM_TAGS["chance"],
        "chance split mismatch",
    )
    _require(
        _field(payload, "policy_split_id") == STREAM_TAGS["policy"],
        "policy split mismatch",
    )
    registry_hash = _field(payload, "chance_scope_registry_sha256")
    _require(
        isinstance(registry_hash, str)
        and len(registry_hash) == 64
        and all(character in "0123456789abcdef" for character in registry_hash),
        "chance scope registry hash is invalid",
    )
    _uint64(_field(payload, "candidate_id"), "candidate ID")
    _uint64(_field(payload, "opponent_id"), "opponent ID")
    root_start = _field(payload, "root_start")
    root_count = _field(payload, "root_count")
    _require(
        isinstance(root_start, int)
        and isinstance(root_count, int)
        and root_count > 0
        and VALIDATION_START <= root_start < VALIDATION_STOP
        and root_start + root_count <= VALIDATION_STOP,
        "runner accepts Validation roots only",
    )
    games = _field(payload, "games")
    _require(
        isinstance(games, list) and len(games) == root_count * 2,
        "runner output does not contain one double-seat pair per root",
    )
    grouped = {}
    for item in games:
        _require(isinstance(item, dict), "runner game must be an object")
        key = (_field(item, "root_seed"), _field(item, "candidate_seat"))
        _require(key not in grouped, "runner output contains a duplicate game")
        grouped[key] = item
    ordered_games = []
    pairs = []
    for root_seed in range(root_start, root_start + root_count):
        pair = []
        for seat in (0, 1):
            item = grouped.get((root_seed, seat))
            _require(item is not None, "runner output has an incomplete double-seat pair")
            _validate_game(item, root_seed, seat)
            ordered_games.append(item)
            pair.append(item["candidate_score"])
        pairs.append(tuple(pair))
    paired_interval, seat_intervals = _bootstrap(pairs)
    scores = [item["candidate_score"] for item in ordered_games]
    terminal_counts = {
        reason: sum(item["terminal_reason"] == reason for item in ordered_games)
        for reason in TERMINAL_REASONS
    }
    by_seat = {}
    for seat in (0, 1):
        seat_scores = [pair[seat] for pair in pairs]
        by_seat[str(seat)] = {
            "games": len(seat_scores),
            "mean_score": math.fsum(seat_scores) / len(seat_scores),
            "wins_draws_losses": _score_counts(seat_scores),
            "confidence_interval_95": seat_intervals[seat],
        }
    canonical = {
        name: payload[name]
        for name in (
            "protocol_version",
            "chance_split_id",
            "policy_split_id",
            "chance_scope_registry_sha256",
            "candidate_id",
            "opponent_id",
            "root_start",
            "root_count",
        )
    }
    canonical["games"] = [_canonical_game(item) for item in ordered_games]
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return {
        "game_count": len(ordered_games),
        "pair_count": len(pairs),
        "wins_draws_losses": _score_counts(scores),
        "paired_mean_score": math.fsum(scores) / len(scores),
        "paired_confidence_interval_95": paired_interval,
        "paired_advantage_interval_95": [
            paired_interval[0] - 0.5,
            paired_interval[1] - 0.5,
        ],
        "by_seat": by_seat,
        "terminal_counts": terminal_counts,
        "timings_ns": {
            "information_state": _timing_summary(
                [value for item in ordered_games for value in item["information_state_ns"]]
            ),
            "inference": _timing_summary(
                [value for item in ordered_games for value in item["inference_ns"]]
            ),
            "decision": _timing_summary(
                [value for item in ordered_games for value in item["decision_ns"]]
            ),
            "game": _timing_summary(
                [item["game_ns"] for item in ordered_games], game=True
            ),
        },
        "canonical_result_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def run_validation(
    runner,
    candidate,
    candidate_id,
    opponent,
    opponent_id,
    root_start=VALIDATION_START,
    root_count=VALIDATION_STOP - VALIDATION_START,
    expected_scope_registry_sha256=None,
):
    runner = Path(runner)
    candidate = Path(candidate)
    _require(runner.is_file(), f"evaluation runner is missing: {runner}")
    _require(candidate.is_file(), f"candidate policy is missing: {candidate}")
    _uint64(candidate_id, "candidate ID")
    _uint64(opponent_id, "opponent ID")
    if opponent != "uniform":
        opponent = Path(opponent)
        _require(opponent.is_file(), f"opponent policy is missing: {opponent}")
    command = [
        str(runner),
        "--candidate",
        str(candidate),
        "--candidate-id",
        str(candidate_id),
        "--opponent",
        str(opponent),
        "--opponent-id",
        str(opponent_id),
        "--root-start",
        str(root_start),
        "--root-count",
        str(root_count),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise EvaluationError(f"evaluation runner failed: {detail}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise EvaluationError(f"evaluation runner returned invalid JSON: {error}") from error
    expected = {
        "candidate_id": candidate_id,
        "opponent_id": opponent_id,
        "root_start": root_start,
        "root_count": root_count,
    }
    for name, value in expected.items():
        _require(payload.get(name) == value, f"evaluation runner {name} mismatch")
    peak_rss_kb = payload.get("peak_rss_kb")
    _require(
        isinstance(peak_rss_kb, int) and peak_rss_kb > 0,
        "evaluation runner peak RSS is invalid",
    )
    if expected_scope_registry_sha256 is not None:
        _require(
            payload.get("chance_scope_registry_sha256")
            == expected_scope_registry_sha256,
            "evaluation runner chance scope registry mismatch",
        )
    summary = summarize_runner_output(payload)
    return {
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "protocol_version": payload["protocol_version"],
        "chance_split_id": payload["chance_split_id"],
        "policy_split_id": payload["policy_split_id"],
        "chance_scope_registry_sha256": payload["chance_scope_registry_sha256"],
        "candidate_id": candidate_id,
        "opponent_id": opponent_id,
        "root_start": root_start,
        "root_count": root_count,
        "peak_rss_kb": peak_rss_kb,
        "games": payload["games"],
        "summary": summary,
    }

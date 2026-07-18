import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from tools.ai.ppo.contract import MASK64, STREAM_TAGS, splitmix64


VALIDATION_START = 30000
VALIDATION_STOP = 30256
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260715
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
TERMINAL_REASONS = ("military", "science", "political", "civilian", "draw")
UNIFORM_POLICY_ID = 0x554E49464F524D01
BUILTIN_POLICY_TOKENS = frozenset(("uniform", "greedy:v1", "one_step:v1"))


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


def _policy_argument(value, policy_id, name):
    text = str(value)
    if text in BUILTIN_POLICY_TOKENS:
        if policy_id is not None:
            _uint64(policy_id, f"{name} ID")
        return text
    path = Path(value)
    _require(
        path.is_file(),
        f"unknown {name} token or missing policy file: {path}",
    )
    _require(policy_id is not None, f"{name} ID is required for a policy file")
    _uint64(policy_id, f"{name} ID")
    return str(path)


def _policy_metadata(payload, name):
    policy_id = _field(payload, f"{name}_id")
    _uint64(policy_id, f"{name} ID")
    token = _field(payload, f"{name}_token")
    policy_hash = _field(payload, f"{name}_policy_hash")
    _require(
        isinstance(token, str) and token,
        f"{name} token is invalid",
    )
    _require(
        isinstance(policy_hash, str)
        and len(policy_hash) == 16
        and all(character in "0123456789abcdef" for character in policy_hash)
        and int(policy_hash, 16) == policy_id,
        f"{name} policy hash is invalid",
    )
    return policy_id, token, policy_hash


def _validate_roots(root_start, root_count):
    _require(
        isinstance(root_start, int)
        and not isinstance(root_start, bool)
        and isinstance(root_count, int)
        and not isinstance(root_count, bool)
        and root_count > 0
        and VALIDATION_START <= root_start < VALIDATION_STOP
        and root_start + root_count <= VALIDATION_STOP,
        "runner accepts Validation roots only",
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
    expected_winner = -3 if score == 0.5 else (seat if score == 1.0 else 1 - seat)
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
    opponent_decision_count = _field(item, "opponent_decision_count")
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
    _require(
        isinstance(opponent_decision_count, int)
        and 0 <= opponent_decision_count <= decision_count
        and candidate_decision_count + opponent_decision_count == decision_count,
        "runner opponent decision count is invalid",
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
    for name in (
        "opponent_information_state_ns",
        "opponent_inference_ns",
        "opponent_decision_ns",
    ):
        samples = _field(item, name)
        _require(
            isinstance(samples, list)
            and len(samples) == opponent_decision_count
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
        "opponent_decision_count",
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
    _policy_metadata(payload, "candidate")
    _policy_metadata(payload, "opponent")
    root_start = _field(payload, "root_start")
    root_count = _field(payload, "root_count")
    _validate_roots(root_start, root_count)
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
            "candidate_token",
            "candidate_policy_hash",
            "opponent_id",
            "opponent_token",
            "opponent_policy_hash",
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
            "candidate": {
                "information_state": _timing_summary(
                    [
                        value
                        for item in ordered_games
                        for value in item["information_state_ns"]
                    ]
                ),
                "inference": _timing_summary(
                    [
                        value
                        for item in ordered_games
                        for value in item["inference_ns"]
                    ]
                ),
                "decision": _timing_summary(
                    [value for item in ordered_games for value in item["decision_ns"]]
                ),
            },
            "opponent": {
                "information_state": _timing_summary(
                    [
                        value
                        for item in ordered_games
                        for value in item["opponent_information_state_ns"]
                    ]
                ),
                "inference": _timing_summary(
                    [
                        value
                        for item in ordered_games
                        for value in item["opponent_inference_ns"]
                    ]
                ),
                "decision": _timing_summary(
                    [
                        value
                        for item in ordered_games
                        for value in item["opponent_decision_ns"]
                    ]
                ),
            },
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
    root_batch_size=None,
    progress=None,
):
    runner = Path(runner)
    _require(runner.is_file(), f"evaluation runner is missing: {runner}")
    _validate_roots(root_start, root_count)
    if root_batch_size is None:
        root_batch_size = root_count
    _require(
        isinstance(root_batch_size, int)
        and not isinstance(root_batch_size, bool)
        and root_batch_size > 0,
        "root batch size must be a positive integer",
    )
    candidate = _policy_argument(candidate, candidate_id, "candidate")
    opponent = _policy_argument(opponent, opponent_id, "opponent")
    _require(
        candidate != opponent
        and not (
            candidate_id is not None
            and opponent_id is not None
            and candidate_id == opponent_id
        ),
        "candidate and opponent policies must differ",
    )
    runner_sha256 = hashlib.sha256(runner.read_bytes()).hexdigest()
    command_prefix = [
        str(runner),
        "--candidate",
        candidate,
    ]
    if candidate_id is not None:
        command_prefix.extend(["--candidate-id", str(candidate_id)])
    command_prefix.extend(["--opponent", opponent])
    if opponent_id is not None:
        command_prefix.extend(["--opponent-id", str(opponent_id)])
    payloads = []
    started = time.monotonic()
    completed_roots = 0
    while completed_roots < root_count:
        batch_count = min(root_batch_size, root_count - completed_roots)
        batch_start = root_start + completed_roots
        command = [
            *command_prefix,
            "--root-start",
            str(batch_start),
            "--root-count",
            str(batch_count),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise EvaluationError(f"evaluation runner failed: {detail}")
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise EvaluationError(
                f"evaluation runner returned invalid JSON: {error}"
            ) from error
        _require(
            hashlib.sha256(runner.read_bytes()).hexdigest() == runner_sha256,
            "evaluation runner hash changed during validation",
        )
        expected = {
            "candidate_token": candidate,
            "opponent_token": opponent,
            "root_start": batch_start,
            "root_count": batch_count,
        }
        if candidate_id is not None:
            expected["candidate_id"] = candidate_id
        if opponent_id is not None:
            expected["opponent_id"] = opponent_id
        for name, value in expected.items():
            _require(
                payload.get(name) == value,
                f"evaluation runner {name} mismatch",
            )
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
        summarize_runner_output(payload)
        payloads.append(payload)
        completed_roots += batch_count
        if progress is not None:
            progress(
                completed_roots,
                root_count,
                time.monotonic() - started,
            )

    payload = dict(payloads[0])
    metadata_names = (
        "protocol_version",
        "chance_split_id",
        "policy_split_id",
        "chance_scope_registry_sha256",
        "candidate_id",
        "candidate_token",
        "candidate_policy_hash",
        "opponent_id",
        "opponent_token",
        "opponent_policy_hash",
    )
    for batch in payloads[1:]:
        for name in metadata_names:
            _require(
                batch.get(name) == payload.get(name),
                f"evaluation runner {name} changed between batches",
            )
    payload["root_start"] = root_start
    payload["root_count"] = root_count
    payload["peak_rss_kb"] = max(
        batch["peak_rss_kb"] for batch in payloads
    )
    payload["games"] = [
        game for batch in payloads for game in batch["games"]
    ]
    summary = summarize_runner_output(payload)
    return {
        "runner_sha256": runner_sha256,
        "protocol_version": payload["protocol_version"],
        "chance_split_id": payload["chance_split_id"],
        "policy_split_id": payload["policy_split_id"],
        "chance_scope_registry_sha256": payload["chance_scope_registry_sha256"],
        "candidate_id": payload["candidate_id"],
        "candidate_token": payload["candidate_token"],
        "candidate_policy_hash": payload["candidate_policy_hash"],
        "opponent_id": payload["opponent_id"],
        "opponent_token": payload["opponent_token"],
        "opponent_policy_hash": payload["opponent_policy_hash"],
        "root_start": root_start,
        "root_count": root_count,
        "peak_rss_kb": payload["peak_rss_kb"],
        "games": payload["games"],
        "summary": summary,
    }

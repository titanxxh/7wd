import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

from tools.ai.neural_search.bundle import BundleError
from tools.ai.neural_search.seat_router import load_neural_policy_bundle
from tools.ai.ppo.contract import MASK64, STREAM_TAGS, splitmix64


ROOT_DOMAINS = {
    "development": (31280, 31408),
    "tune": (31408, 31536),
    "holdout": (31536, 31664),
    "validation": (31664, 31920),
    "rapid-trend": (50000, 50032),
    "rapid-confirmation": (50128, 50192),
    "learner-ablation-v1-screen": (50256, 50272),
    "learner-ablation-v1-confirmation": (50384, 50416),
    "learner-ablation-v2-screen": (50512, 50528),
    "learner-ablation-v2-confirmation": (50640, 50672),
    "learner-replication-v1": (50800, 50864),
    "learner-recovery-v1-screen": (50928, 50944),
    "learner-recovery-v1-confirmation": (51056, 51088),
    "learner-recovery-v2-screen": (51200, 51216),
    "learner-recovery-v2-confirmation": (51328, 51360),
    "learner-multigeneration-v1-confirmation": (51456, 51488),
    "learner-multigeneration-v2-confirmation": (51584, 51616),
    "learner-multigeneration-replication-v1": (51712, 51776),
    "learner-success-conditioning-v1-screen": (51840, 51856),
    "learner-success-conditioning-v1-confirmation": (51968, 52000),
    "learner-one-step-dagger-v1-screen": (52096, 52112),
    "learner-one-step-dagger-v1-confirmation": (52224, 52256),
    "learner-one-step-crossfit-v1-screen": (52352, 52368),
    "learner-one-step-crossfit-v1-confirmation": (52480, 52512),
    "learner-one-step-halfstep-v1-screen": (52608, 52624),
    "learner-one-step-halfstep-v1-confirmation": (52736, 52768),
    "learner-seat-router-v1-screen": (52864, 52880),
    "learner-seat-router-v1-confirmation": (52992, 53024),
    "learner-residual-composition-v1-screen": (53120, 53136),
    "learner-residual-composition-v1-confirmation": (53248, 53280),
    "learner-neural-prior-heuristic-leaf-v1-screen": (53376, 53392),
    "learner-neural-prior-heuristic-leaf-v1-confirmation": (53504, 53536),
    "learner-one-step-preference-v1-screen": (53632, 53648),
    "learner-one-step-preference-v1-confirmation": (53760, 53792),
    "learner-one-step-preference-v1-replication": (53888, 53952),
    "learner-public-age-router-v1-screen": (54016, 54032),
    "learner-public-age-router-v1-confirmation": (54144, 54176),
    "learner-public-age-router-v1-replication": (54272, 54336),
    "learner-anchored-structured-v1-screen": (54400, 54416),
    "learner-anchored-structured-v1-confirmation": (54528, 54560),
    "learner-anchored-structured-v1-replication": (54656, 54720),
    "learner-anchored-frozen-v1-screen": (54784, 54800),
    "learner-anchored-frozen-v1-confirmation": (54912, 54944),
    "learner-anchored-frozen-v1-replication": (55040, 55104),
    "learner-anchored-runtime-frozen-v1-screen": (55168, 55184),
    "learner-anchored-runtime-frozen-v1-confirmation": (55296, 55328),
    "learner-anchored-runtime-frozen-v1-replication": (55424, 55488),
    "learner-population-crossplay-v1-development": (57216, 57280),
    "learner-population-crossplay-v1-confirmation": (57280, 57344),
    "learner-regularized-pg-v1-calibration": (57344, 57360),
    "learner-regularized-pg-v1-development": (57360, 57424),
    "selection": (60000, 60512),
    "neural-validation": (60512, 61536),
    "test-v1": (40000, 48192),
}
VALIDATION_START, VALIDATION_STOP = ROOT_DOMAINS["validation"]
CALIBRATION_TOKENS = frozenset(
    ("ismcts:l0", "ismcts:l1", "ismcts:l2", "ismcts:l3")
)
FINAL_SEARCH_TOKENS = frozenset()
BUILTIN_POLICY_TOKENS = frozenset(
    ("uniform", "greedy:v1", "one_step:v1")
) | CALIBRATION_TOKENS | FINAL_SEARCH_TOKENS
POLICY_KINDS = frozenset(
    (
        "builtin_stochastic",
        "builtin_deterministic",
        "torchscript_stochastic",
        "torchscript_logits_stochastic",
        "neural_search_deterministic",
    )
)
TORCHSCRIPT_POLICY_KINDS = frozenset(
    ("torchscript_stochastic", "torchscript_logits_stochastic")
)
PROTOCOL_FIELDS = (
    "protocol_version",
    "trace_hash_contract",
    "chance_split_id",
    "policy_split_id",
    "state_schema_sha256",
    "observation_schema_sha256",
    "action_registry_sha256",
    "material_sha256",
    "wonder_contract_sha256",
    "chance_scope_registry_sha256",
)
POLICY_FIELDS = (
    "id",
    "token",
    "policy_hash",
    "policy_kind",
    "policy_contract_sha256",
    "policy_canonical_bytes",
)
GAME_FIELDS = frozenset(
    (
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
        "candidate_policy_kind",
        "opponent_policy_kind",
        "candidate_verbose_trace_hash",
        "opponent_verbose_trace_hash",
        "transcript",
        "information_state_ns",
        "inference_ns",
        "decision_ns",
        "opponent_information_state_ns",
        "opponent_inference_ns",
        "opponent_decision_ns",
        "game_ns",
    )
)
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260715
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
TERMINAL_REASONS = ("military", "science", "political", "civilian", "draw")
UNIFORM_POLICY_ID = 0x554E49464F524D01
MAX_WORKERS = 24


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


def _lower_hex(value, length, name):
    _require(
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value),
        f"{name} is invalid",
    )


def _canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _canonical_sha256(value):
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _policy_argument(value, policy_id, name):
    text = str(value)
    if text in BUILTIN_POLICY_TOKENS:
        if policy_id is not None:
            _uint64(policy_id, f"{name} ID")
        return text
    path = Path(value)
    if path.is_dir():
        try:
            manifest = load_neural_policy_bundle(path)
        except (BundleError, OSError) as error:
            raise EvaluationError(
                f"invalid {name} policy bundle: {error}"
            ) from error
        expected_id = int(manifest["policy_id"])
        if policy_id is not None:
            _uint64(policy_id, f"{name} ID")
            _require(
                policy_id == expected_id,
                f"{name} ID does not match policy bundle",
            )
        return str(path.resolve())
    _require(path.is_file(), f"unknown {name} token or missing policy file: {path}")
    _require(policy_id is not None, f"{name} ID is required for a policy file")
    _uint64(policy_id, f"{name} ID")
    return str(path.resolve())


def _policy_artifact_sha256(token, name):
    if token in BUILTIN_POLICY_TOKENS:
        return None
    path = Path(token)
    if path.is_dir():
        try:
            return load_neural_policy_bundle(path)["bundle_sha256"]
        except (BundleError, OSError) as error:
            raise EvaluationError(
                f"cannot validate {name} policy bundle: {error}"
            ) from error
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise EvaluationError(f"cannot hash {name} policy file: {error}") from error


def _expected_policy_kind(token, *, logits=False):
    if token == "uniform":
        _require(not logits, "logits policy must be a TorchScript file")
        return "builtin_stochastic"
    if token in BUILTIN_POLICY_TOKENS:
        _require(not logits, "logits policy must be a TorchScript file")
        return "builtin_deterministic"
    if Path(token).is_dir():
        _require(not logits, "logits policy must be a TorchScript file")
        return "neural_search_deterministic"
    return "torchscript_logits_stochastic" if logits else "torchscript_stochastic"


def _compatible_policy_kinds(token):
    expected = _expected_policy_kind(token)
    return (
        TORCHSCRIPT_POLICY_KINDS
        if expected == "torchscript_stochastic"
        else {expected}
    )


def _validate_policy_domain(token, evaluation_set):
    if token in CALIBRATION_TOKENS:
        _require(
            evaluation_set in ("development", "tune", "holdout"),
            "ISMCTS calibration policies accept Development/Tune/Holdout roots only",
        )
    if token in FINAL_SEARCH_TOKENS:
        _require(
            evaluation_set == "validation",
            "ISMCTS final policy accepts Validation roots only",
        )


def _validate_roots(evaluation_set, root_start, root_count):
    _require(
        isinstance(evaluation_set, str) and evaluation_set in ROOT_DOMAINS,
        "unknown evaluation set",
    )
    begin, end = ROOT_DOMAINS[evaluation_set]
    _require(
        isinstance(root_start, int)
        and not isinstance(root_start, bool)
        and isinstance(root_count, int)
        and not isinstance(root_count, bool)
        and root_count > 0
        and begin <= root_start < end
        and root_count <= end - root_start,
        f"{evaluation_set} root domain mismatch",
    )


def _policy_metadata(
    payload,
    name,
    expected_token=None,
    expected_id=None,
    expected_kind=None,
):
    result = {field: _field(payload, f"{name}_{field}") for field in POLICY_FIELDS}
    policy_id = result["id"]
    token = result["token"]
    policy_hash = result["policy_hash"]
    kind = result["policy_kind"]
    contract = result["policy_contract_sha256"]
    canonical = result["policy_canonical_bytes"]
    _uint64(policy_id, f"{name} ID")
    _require(isinstance(token, str) and token, f"{name} token is invalid")
    _require(kind in POLICY_KINDS, f"{name} policy kind is invalid")
    compatible_kinds = (
        {expected_kind}
        if expected_kind is not None
        else _compatible_policy_kinds(token)
    )
    _require(kind in compatible_kinds, f"{name} policy kind mismatch")
    if kind == "neural_search_deterministic":
        _lower_hex(policy_hash, 64, f"{name} policy hash")
        _require(
            int(policy_hash[:16], 16) == policy_id,
            f"{name} policy hash is invalid",
        )
        _require(canonical is None, f"{name} policy canonical bytes must be null")
        _require(contract == policy_hash, f"{name} policy contract mismatch")
    else:
        _lower_hex(policy_hash, 16, f"{name} policy hash")
        _require(
            int(policy_hash, 16) == policy_id,
            f"{name} policy hash is invalid",
        )
    if kind != "neural_search_deterministic" and canonical is None:
        _require(contract is None, f"{name} policy contract is incomplete")
    elif kind != "neural_search_deterministic":
        _require(
            isinstance(canonical, str) and canonical,
            f"{name} policy canonical bytes are invalid",
        )
        _lower_hex(contract, 64, f"{name} policy contract")
        _require(
            hashlib.sha256(canonical.encode()).hexdigest() == contract,
            f"{name} policy contract hash mismatch",
        )
        _require(
            int(contract[:16], 16) == policy_id,
            f"{name} policy contract ID mismatch",
        )
    if token in CALIBRATION_TOKENS | FINAL_SEARCH_TOKENS:
        _require(canonical is not None, f"{name} ISMCTS policy contract is missing")
    if expected_token is not None:
        _require(token == expected_token, f"evaluation runner {name}_token mismatch")
    if expected_id is not None:
        _require(policy_id == expected_id, f"evaluation runner {name}_id mismatch")
    return result


def _protocol_metadata(payload):
    protocol_version = _field(payload, "protocol_version")
    _require(
        isinstance(protocol_version, int)
        and not isinstance(protocol_version, bool)
        and protocol_version == 2,
        "protocol version mismatch",
    )
    chance_split_id = _field(payload, "chance_split_id")
    _uint64(chance_split_id, "chance split")
    policy_split_id = _field(payload, "policy_split_id")
    _uint64(policy_split_id, "policy split")
    _require(
        _field(payload, "trace_hash_contract") == "evaluation-trace:v2",
        "trace hash contract mismatch",
    )
    _require(
        chance_split_id == STREAM_TAGS["chance"],
        "chance split mismatch",
    )
    _require(
        policy_split_id == STREAM_TAGS["policy"],
        "policy split mismatch",
    )
    for name in PROTOCOL_FIELDS[4:]:
        _lower_hex(_field(payload, name), 64, name.replace("_", " "))
    return {name: payload[name] for name in PROTOCOL_FIELDS}


def _description_metadata(
    payload,
    candidate,
    candidate_id,
    opponent,
    opponent_id,
    *,
    candidate_logits=False,
    opponent_logits=False,
):
    _require(isinstance(payload, dict), "policy description must be an object")
    expected_fields = set(PROTOCOL_FIELDS)
    for name in ("candidate", "opponent"):
        expected_fields.update(f"{name}_{field}" for field in POLICY_FIELDS)
    _require(set(payload) == expected_fields, "policy description fields mismatch")
    protocol = _protocol_metadata(payload)
    candidate_metadata = _policy_metadata(
        payload,
        "candidate",
        candidate,
        candidate_id,
        _expected_policy_kind(candidate, logits=candidate_logits),
    )
    opponent_metadata = _policy_metadata(
        payload,
        "opponent",
        opponent,
        opponent_id,
        _expected_policy_kind(opponent, logits=opponent_logits),
    )
    _require(
        candidate_metadata["id"] != opponent_metadata["id"],
        "candidate and opponent policies must differ",
    )
    return protocol, candidate_metadata, opponent_metadata


def _timing_samples(value, count, name, required):
    if not required:
        _require(value is None, f"runner {name} must be null")
        return
    _require(
        isinstance(value, list)
        and len(value) == count
        and all(
            isinstance(sample, int) and not isinstance(sample, bool) and sample >= 0
            for sample in value
        ),
        f"runner {name} samples are invalid",
    )


def _trace_hash(value, kind, name):
    if kind in ("builtin_deterministic", "neural_search_deterministic"):
        _lower_hex(value, 16, f"runner {name}")
    else:
        _require(value is None, f"runner {name} must be null")


def _validate_game(item, root_seed, seat, candidate_kind, opponent_kind):
    _require(isinstance(item, dict), "runner game must be an object")
    _require(set(item) == GAME_FIELDS, "runner game fields mismatch")
    item_root_seed = _field(item, "root_seed")
    _require(
        isinstance(item_root_seed, int)
        and not isinstance(item_root_seed, bool)
        and item_root_seed == root_seed,
        "runner root seed mismatch",
    )
    item_seat = _field(item, "candidate_seat")
    _require(
        isinstance(item_seat, int)
        and not isinstance(item_seat, bool)
        and item_seat == seat,
        "runner seat mismatch",
    )
    score = _field(item, "candidate_score")
    _require(
        not isinstance(score, bool) and score in (0.0, 0.5, 1.0),
        "candidate score must be win, draw, or loss",
    )
    terminal = _field(item, "terminal_reason")
    _require(terminal in TERMINAL_REASONS, "runner terminal reason is invalid")
    winner = _field(item, "winner")
    expected_winner = -3 if score == 0.5 else (seat if score == 1.0 else 1 - seat)
    _require(
        isinstance(winner, int)
        and not isinstance(winner, bool)
        and winner == expected_winner,
        "runner winner does not match candidate score",
    )
    _require((terminal == "draw") == (score == 0.5), "runner draw result is inconsistent")
    returns = _field(item, "returns")
    expected_return = score * 2 - 1
    _require(
        isinstance(returns, list)
        and len(returns) == 2
        and all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in returns
        )
        and returns[seat] == expected_return
        and returns[1 - seat] == -expected_return,
        "runner returns do not match candidate score",
    )
    chance_count = _field(item, "chance_count")
    decision_count = _field(item, "player_decision_count")
    candidate_decision_count = _field(item, "candidate_decision_count")
    opponent_decision_count = _field(item, "opponent_decision_count")
    _require(
        isinstance(chance_count, int)
        and not isinstance(chance_count, bool)
        and chance_count >= 0,
        "runner chance count is invalid",
    )
    _require(
        isinstance(decision_count, int)
        and not isinstance(decision_count, bool)
        and 0 < decision_count <= 512,
        "runner player decision count is invalid",
    )
    _require(
        isinstance(candidate_decision_count, int)
        and not isinstance(candidate_decision_count, bool)
        and 0 < candidate_decision_count <= decision_count,
        "runner candidate decision count is invalid",
    )
    _require(
        isinstance(opponent_decision_count, int)
        and not isinstance(opponent_decision_count, bool)
        and 0 <= opponent_decision_count <= decision_count
        and candidate_decision_count + opponent_decision_count == decision_count,
        "runner opponent decision count is invalid",
    )
    _require(
        _field(item, "candidate_policy_kind") == candidate_kind,
        "runner candidate policy kind mismatch",
    )
    _require(
        _field(item, "opponent_policy_kind") == opponent_kind,
        "runner opponent policy kind mismatch",
    )
    _trace_hash(
        _field(item, "candidate_verbose_trace_hash"),
        candidate_kind,
        "candidate verbose trace hash",
    )
    _trace_hash(
        _field(item, "opponent_verbose_trace_hash"),
        opponent_kind,
        "opponent verbose trace hash",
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
            and isinstance(entry[0], int)
            and not isinstance(entry[0], bool)
            and entry[0] in (-1, 0, 1)
            and isinstance(entry[1], int)
            and not isinstance(entry[1], bool)
            and 0 <= entry[1] < 4512,
            "runner transcript action is invalid",
        )
    candidate_torch = candidate_kind in TORCHSCRIPT_POLICY_KINDS
    opponent_torch = opponent_kind in TORCHSCRIPT_POLICY_KINDS
    _timing_samples(
        _field(item, "information_state_ns"),
        candidate_decision_count,
        "information_state_ns",
        candidate_torch,
    )
    _timing_samples(
        _field(item, "inference_ns"),
        candidate_decision_count,
        "inference_ns",
        candidate_torch,
    )
    _timing_samples(
        _field(item, "decision_ns"),
        candidate_decision_count,
        "decision_ns",
        True,
    )
    _timing_samples(
        _field(item, "opponent_information_state_ns"),
        opponent_decision_count,
        "opponent_information_state_ns",
        opponent_torch,
    )
    _timing_samples(
        _field(item, "opponent_inference_ns"),
        opponent_decision_count,
        "opponent_inference_ns",
        opponent_torch,
    )
    _timing_samples(
        _field(item, "opponent_decision_ns"),
        opponent_decision_count,
        "opponent_decision_ns",
        True,
    )
    game_ns = _field(item, "game_ns")
    _require(
        isinstance(game_ns, int) and not isinstance(game_ns, bool) and game_ns >= 0,
        "runner game timing is invalid",
    )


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
        "candidate_policy_kind",
        "opponent_policy_kind",
        "candidate_verbose_trace_hash",
        "opponent_verbose_trace_hash",
        "transcript",
    )
    return {name: item[name] for name in names}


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


def _policy_timing_summary(games, prefix, kind):
    information_name = f"{prefix}information_state_ns"
    inference_name = f"{prefix}inference_ns"
    decision_name = f"{prefix}decision_ns"
    information = None
    inference = None
    if kind in TORCHSCRIPT_POLICY_KINDS:
        information = _timing_summary(
            [sample for item in games for sample in item[information_name]]
        )
        inference = _timing_summary(
            [sample for item in games for sample in item[inference_name]]
        )
    return {
        "information_state": information,
        "inference": inference,
        "decision": _timing_summary(
            [sample for item in games for sample in item[decision_name]]
        ),
    }


def summarize_runner_output(payload):
    _require(isinstance(payload, dict), "runner output must be an object")
    _protocol_metadata(payload)
    candidate = _policy_metadata(payload, "candidate")
    opponent = _policy_metadata(payload, "opponent")
    artifact_fields = (
        "candidate_artifact_sha256",
        "opponent_artifact_sha256",
    )
    artifact_presence = [name in payload for name in artifact_fields]
    _require(
        all(artifact_presence) or not any(artifact_presence),
        "runner policy artifact identity is incomplete",
    )
    if all(artifact_presence):
        for name, metadata in (("candidate", candidate), ("opponent", opponent)):
            artifact = payload[f"{name}_artifact_sha256"]
            if (
                metadata["policy_kind"] in TORCHSCRIPT_POLICY_KINDS
                or metadata["policy_kind"] == "neural_search_deterministic"
            ):
                _lower_hex(artifact, 64, f"{name} artifact hash")
                if metadata["policy_kind"] == "neural_search_deterministic":
                    _require(
                        artifact == metadata["policy_hash"],
                        f"{name} bundle artifact hash mismatch",
                    )
            else:
                _require(artifact is None, f"{name} artifact hash must be null")
    evaluation_set = _field(payload, "evaluation_set")
    root_start = _field(payload, "root_start")
    root_count = _field(payload, "root_count")
    _validate_roots(evaluation_set, root_start, root_count)
    _validate_policy_domain(candidate["token"], evaluation_set)
    _validate_policy_domain(opponent["token"], evaluation_set)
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
            _validate_game(
                item,
                root_seed,
                seat,
                candidate["policy_kind"],
                opponent["policy_kind"],
            )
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
    canonical_names = list(PROTOCOL_FIELDS)
    for name in ("candidate", "opponent"):
        canonical_names.extend(f"{name}_{field}" for field in POLICY_FIELDS)
    canonical_names.extend(("evaluation_set", "root_start", "root_count"))
    if all(artifact_presence):
        canonical_names.extend(artifact_fields)
    canonical = {name: payload[name] for name in canonical_names}
    canonical["games"] = [_canonical_game(item) for item in ordered_games]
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
            "candidate": _policy_timing_summary(
                ordered_games, "", candidate["policy_kind"]
            ),
            "opponent": _policy_timing_summary(
                ordered_games, "opponent_", opponent["policy_kind"]
            ),
            "game": _timing_summary(
                [item["game_ns"] for item in ordered_games], game=True
            ),
        },
        "canonical_result_sha256": _canonical_sha256(canonical),
    }


def _run_json(command, description):
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise EvaluationError(f"{description} failed: {detail}")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise EvaluationError(f"{description} returned invalid JSON: {error}") from error


def _policy_command(name, token, policy_id, *, logits=False):
    expected_kind = _expected_policy_kind(token, logits=logits)
    if expected_kind == "neural_search_deterministic":
        option = f"--{name}-bundle"
    elif expected_kind == "torchscript_logits_stochastic":
        option = f"--{name}-logits"
    else:
        option = f"--{name}"
    command = [option, token]
    if policy_id is not None:
        command.extend([f"--{name}-id", str(policy_id)])
    return command


def _describe_policies(
    runner,
    candidate,
    candidate_id,
    opponent,
    opponent_id,
    *,
    candidate_logits=False,
    opponent_logits=False,
):
    command = [
        str(runner),
        "--describe-policies",
        "true",
        *_policy_command(
            "candidate", candidate, candidate_id, logits=candidate_logits
        ),
        *_policy_command(
            "opponent", opponent, opponent_id, logits=opponent_logits
        ),
    ]
    return _run_json(command, "policy description")


def _atomic_json_write(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as temporary:
        temporary.write(_canonical_bytes(value))
        temporary.write(b"\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def _read_json(path, name):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationError(f"{name} is invalid: {error}") from error


def _manifest(
    runner_sha256,
    protocol,
    candidate,
    opponent,
    evaluation_set,
    root_start,
    root_count,
    root_batch_size,
):
    return {
        "manifest_version": 1,
        "runner_sha256": runner_sha256,
        "protocol": protocol,
        "candidate": candidate,
        "opponent": opponent,
        "evaluation_set": evaluation_set,
        "root_start": root_start,
        "root_count": root_count,
        "root_batch_size": root_batch_size,
        "workers_limit": MAX_WORKERS,
        "schedule": {
            "chance_split_id": protocol["chance_split_id"],
            "policy_split_id": protocol["policy_split_id"],
            "chance_scope_registry_sha256": protocol[
                "chance_scope_registry_sha256"
            ],
        },
    }


def _prepare_scratch(scratch_dir, manifest):
    scratch_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = scratch_dir / "manifest.json"
    root_dir = scratch_dir / "roots"
    if manifest_path.exists():
        existing = _read_json(manifest_path, "evaluation manifest")
        _require(
            _canonical_bytes(existing) == _canonical_bytes(manifest),
            "evaluation manifest mismatch",
        )
        canonical_manifest = existing
    else:
        _require(
            not root_dir.exists() or not any(root_dir.iterdir()),
            "evaluation manifest is missing for existing shards",
        )
        _atomic_json_write(manifest, manifest_path)
        canonical_manifest = manifest
    root_dir.mkdir(parents=True, exist_ok=True)
    return root_dir, _canonical_sha256(canonical_manifest)


def _validate_runner_payload(payload, manifest, root_seed):
    expected_fields = set(PROTOCOL_FIELDS)
    for name in ("candidate", "opponent"):
        expected_fields.update(f"{name}_{field}" for field in POLICY_FIELDS)
    expected_fields.update(
        ("evaluation_set", "root_start", "root_count", "peak_rss_kb", "games")
    )
    _require(isinstance(payload, dict), "runner payload must be an object")
    _require(set(payload) == expected_fields, "runner payload fields mismatch")
    protocol = _protocol_metadata(payload)
    candidate = _policy_metadata(payload, "candidate")
    opponent = _policy_metadata(payload, "opponent")
    _require(protocol == manifest["protocol"], "runner protocol metadata mismatch")
    expected_candidate = {
        field: manifest["candidate"][field] for field in POLICY_FIELDS
    }
    expected_opponent = {
        field: manifest["opponent"][field] for field in POLICY_FIELDS
    }
    _require(candidate == expected_candidate, "runner candidate metadata mismatch")
    _require(opponent == expected_opponent, "runner opponent metadata mismatch")
    _require(
        payload["evaluation_set"] == manifest["evaluation_set"],
        "evaluation runner evaluation_set mismatch",
    )
    _require(payload["root_start"] == root_seed, "evaluation runner root_start mismatch")
    _require(payload["root_count"] == 1, "evaluation runner root_count mismatch")
    peak_rss_kb = payload["peak_rss_kb"]
    _require(
        isinstance(peak_rss_kb, int)
        and not isinstance(peak_rss_kb, bool)
        and peak_rss_kb > 0,
        "evaluation runner peak RSS is invalid",
    )
    summarize_runner_output(payload)
    return payload


def _shard_path(root_dir, root_seed):
    return root_dir / f"root-{root_seed:020d}.json"


def _load_shard(path, manifest, manifest_sha256, root_seed):
    shard = _read_json(path, "evaluation shard")
    _require(
        isinstance(shard, dict)
        and set(shard) == {"manifest_sha256", "payload_sha256", "payload"},
        "evaluation shard fields mismatch",
    )
    _require(
        shard["manifest_sha256"] == manifest_sha256,
        "evaluation shard manifest hash mismatch",
    )
    _lower_hex(shard["payload_sha256"], 64, "evaluation shard payload hash")
    _require(
        _canonical_sha256(shard["payload"]) == shard["payload_sha256"],
        "evaluation shard payload hash mismatch",
    )
    return _validate_runner_payload(shard["payload"], manifest, root_seed)


def _run_root(
    runner,
    runner_sha256,
    command_prefix,
    manifest,
    manifest_sha256,
    root_dir,
    root_seed,
):
    for name in ("candidate", "opponent"):
        _require(
            _policy_artifact_sha256(manifest[name]["token"], name)
            == manifest[name]["artifact_sha256"],
            f"{name} policy hash changed during validation",
        )
    payload = _run_json(
        [
            *command_prefix,
            "--evaluation-set",
            manifest["evaluation_set"],
            "--root-start",
            str(root_seed),
            "--root-count",
            "1",
        ],
        "evaluation runner",
    )
    _require(
        hashlib.sha256(runner.read_bytes()).hexdigest() == runner_sha256,
        "evaluation runner hash changed during validation",
    )
    payload = _validate_runner_payload(payload, manifest, root_seed)
    for name in ("candidate", "opponent"):
        _require(
            _policy_artifact_sha256(manifest[name]["token"], name)
            == manifest[name]["artifact_sha256"],
            f"{name} policy hash changed during validation",
        )
    shard = {
        "manifest_sha256": manifest_sha256,
        "payload_sha256": _canonical_sha256(payload),
        "payload": payload,
    }
    path = _shard_path(root_dir, root_seed)
    _atomic_json_write(shard, path)
    return _load_shard(path, manifest, manifest_sha256, root_seed)


def _evaluate_roots(
    runner,
    runner_sha256,
    command_prefix,
    manifest,
    scratch_dir,
    workers,
    progress,
):
    root_dir, manifest_sha256 = _prepare_scratch(scratch_dir, manifest)
    payloads = {}
    missing = []
    root_seeds = range(
        manifest["root_start"], manifest["root_start"] + manifest["root_count"]
    )
    expected_paths = {_shard_path(root_dir, root_seed) for root_seed in root_seeds}
    unexpected_paths = set(root_dir.glob("root-*.json")) - expected_paths
    _require(not unexpected_paths, "evaluation shard is outside the root domain")
    for root_seed in root_seeds:
        path = _shard_path(root_dir, root_seed)
        if path.exists():
            payloads[root_seed] = _load_shard(
                path, manifest, manifest_sha256, root_seed
            )
        else:
            missing.append(root_seed)
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _run_root,
                runner,
                runner_sha256,
                command_prefix,
                manifest,
                manifest_sha256,
                root_dir,
                root_seed,
            ): root_seed
            for root_seed in missing
        }
        for future in concurrent.futures.as_completed(futures):
            root_seed = futures[future]
            payloads[root_seed] = future.result()
            if progress is not None:
                progress(
                    len(payloads),
                    manifest["root_count"],
                    time.monotonic() - started,
                )
    return payloads, manifest_sha256


def _merge_payloads(
    description,
    payloads,
    evaluation_set,
    root_start,
    root_count,
    candidate_artifact_sha256,
    opponent_artifact_sha256,
):
    merged = dict(description)
    merged.update(
        {
            "evaluation_set": evaluation_set,
            "root_start": root_start,
            "root_count": root_count,
            "candidate_artifact_sha256": candidate_artifact_sha256,
            "opponent_artifact_sha256": opponent_artifact_sha256,
            "peak_rss_kb": max(item["peak_rss_kb"] for item in payloads.values()),
            "games": sorted(
                [game for item in payloads.values() for game in item["games"]],
                key=lambda item: (item["root_seed"], item["candidate_seat"]),
            ),
        }
    )
    summary = summarize_runner_output(merged)
    return merged, summary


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
    evaluation_set="validation",
    workers=1,
    scratch_dir=None,
    candidate_logits=False,
    opponent_logits=False,
):
    runner = Path(runner).resolve()
    _require(runner.is_file(), f"evaluation runner is missing: {runner}")
    _validate_roots(evaluation_set, root_start, root_count)
    if root_batch_size is None:
        root_batch_size = 1
    _require(
        isinstance(root_batch_size, int)
        and not isinstance(root_batch_size, bool)
        and root_batch_size == 1,
        "root batch size must be exactly 1",
    )
    _require(
        isinstance(workers, int)
        and not isinstance(workers, bool)
        and 1 <= workers <= MAX_WORKERS,
        "workers must be in [1,24]",
    )
    _require(
        isinstance(candidate_logits, bool) and isinstance(opponent_logits, bool),
        "TorchScript logits flags must be boolean",
    )
    candidate = _policy_argument(candidate, candidate_id, "candidate")
    opponent = _policy_argument(opponent, opponent_id, "opponent")
    _expected_policy_kind(candidate, logits=candidate_logits)
    _expected_policy_kind(opponent, logits=opponent_logits)
    _validate_policy_domain(candidate, evaluation_set)
    _validate_policy_domain(opponent, evaluation_set)
    _require(
        candidate != opponent
        and not (
            candidate_id is not None
            and opponent_id is not None
            and candidate_id == opponent_id
        ),
        "candidate and opponent policies must differ",
    )
    candidate_artifact_sha256 = _policy_artifact_sha256(candidate, "candidate")
    opponent_artifact_sha256 = _policy_artifact_sha256(opponent, "opponent")
    runner_sha256 = hashlib.sha256(runner.read_bytes()).hexdigest()
    description = _describe_policies(
        runner,
        candidate,
        candidate_id,
        opponent,
        opponent_id,
        candidate_logits=candidate_logits,
        opponent_logits=opponent_logits,
    )
    _require(
        hashlib.sha256(runner.read_bytes()).hexdigest() == runner_sha256,
        "evaluation runner hash changed during policy description",
    )
    protocol, candidate_metadata, opponent_metadata = _description_metadata(
        description,
        candidate,
        candidate_id,
        opponent,
        opponent_id,
        candidate_logits=candidate_logits,
        opponent_logits=opponent_logits,
    )
    _require(
        _policy_artifact_sha256(candidate, "candidate")
        == candidate_artifact_sha256,
        "candidate policy hash changed during policy description",
    )
    _require(
        _policy_artifact_sha256(opponent, "opponent")
        == opponent_artifact_sha256,
        "opponent policy hash changed during policy description",
    )
    if expected_scope_registry_sha256 is not None:
        _require(
            protocol["chance_scope_registry_sha256"]
            == expected_scope_registry_sha256,
            "evaluation runner chance scope registry mismatch",
        )
    manifest = _manifest(
        runner_sha256,
        protocol,
        {
            **candidate_metadata,
            "artifact_sha256": candidate_artifact_sha256,
        },
        {
            **opponent_metadata,
            "artifact_sha256": opponent_artifact_sha256,
        },
        evaluation_set,
        root_start,
        root_count,
        root_batch_size,
    )
    command_prefix = [
        str(runner),
        *_policy_command(
            "candidate", candidate, candidate_id, logits=candidate_logits
        ),
        *_policy_command(
            "opponent", opponent, opponent_id, logits=opponent_logits
        ),
    ]

    def evaluate(directory):
        payloads, manifest_sha256 = _evaluate_roots(
            runner,
            runner_sha256,
            command_prefix,
            manifest,
            Path(directory),
            workers,
            progress,
        )
        _require(
            _policy_artifact_sha256(candidate, "candidate")
            == candidate_artifact_sha256,
            "candidate policy hash changed during validation",
        )
        _require(
            _policy_artifact_sha256(opponent, "opponent")
            == opponent_artifact_sha256,
            "opponent policy hash changed during validation",
        )
        merged, summary = _merge_payloads(
            description,
            payloads,
            evaluation_set,
            root_start,
            root_count,
            candidate_artifact_sha256,
            opponent_artifact_sha256,
        )
        return {
            "runner_sha256": runner_sha256,
            "manifest_sha256": manifest_sha256,
            **merged,
            "summary": summary,
        }

    if scratch_dir is not None:
        return evaluate(scratch_dir)
    with tempfile.TemporaryDirectory(prefix="duel-evaluation-") as directory:
        return evaluate(directory)

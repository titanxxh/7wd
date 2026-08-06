import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from tools.ai.evaluate_agent import (
    _print_progress,
    build_search_profile_selection,
    evaluate_agent,
    select_search_profile,
    select_search_profile_file,
)
from tools.ai.ppo.contract import STREAM_TAGS
from tools.ai.ppo.evaluation import (
    EvaluationError,
    run_validation,
    summarize_runner_output,
)


PROTOCOL = {
    "protocol_version": 2,
    "trace_hash_contract": "evaluation-trace:v2",
    "chance_split_id": STREAM_TAGS["chance"],
    "policy_split_id": STREAM_TAGS["policy"],
    "state_schema_sha256": "1" * 64,
    "observation_schema_sha256": "2" * 64,
    "action_registry_sha256": "3" * 64,
    "material_sha256": "4" * 64,
    "wonder_contract_sha256": "5" * 64,
    "chance_scope_registry_sha256": "6" * 64,
}

BENCHMARK_CATEGORIES = {
    "baseline": 119,
    "complex_payment": 1,
    "w06": 1,
    "w13": 1,
    "w16": 1,
    "senate_influence": 1,
    "immediate_victory": 1,
}


def policy(token, kind, policy_id=None, canonical_bytes=None):
    contract = (
        hashlib.sha256(canonical_bytes.encode()).hexdigest()
        if canonical_bytes is not None
        else None
    )
    if policy_id is None:
        policy_id = int(contract[:16], 16)
    return {
        "id": policy_id,
        "token": token,
        "policy_hash": f"{policy_id:016x}",
        "policy_kind": kind,
        "policy_contract_sha256": contract,
        "policy_canonical_bytes": canonical_bytes,
    }


def policies(extra=None):
    result = {
        "uniform": policy(
            "uniform", "builtin_stochastic", 0x554E49464F524D01
        ),
        "greedy:v1": policy(
            "greedy:v1", "builtin_deterministic", 0xA35B785804E78525
        ),
        "one_step:v1": policy(
            "one_step:v1", "builtin_deterministic", 0x770259415840D80E
        ),
    }
    for profile in ("l0", "l1", "l2", "l3"):
        token = f"ismcts:{profile}"
        result[token] = policy(
            token,
            "builtin_deterministic",
            canonical_bytes=f"ismcts:v23\nprofile={token}\nfixture=v23",
        )
    if extra:
        result.update(extra)
    return result


def prefixed(metadata, name):
    return {f"{name}_{key}": value for key, value in metadata.items()}


def trace(token, root_seed, seat):
    return hashlib.sha256(f"{token}:{root_seed}:{seat}".encode()).hexdigest()[:16]


def game(
    root_seed,
    seat,
    score,
    terminal,
    candidate=None,
    opponent=None,
):
    candidate = candidate or policies()["greedy:v1"]
    opponent = opponent or policies()["uniform"]
    torchscript_kinds = (
        "torchscript_stochastic",
        "torchscript_logits_stochastic",
    )
    candidate_torch = candidate["policy_kind"] in torchscript_kinds
    opponent_torch = opponent["policy_kind"] in torchscript_kinds
    candidate_deterministic = candidate["policy_kind"] == "builtin_deterministic"
    opponent_deterministic = opponent["policy_kind"] == "builtin_deterministic"
    return {
        "root_seed": root_seed,
        "candidate_seat": seat,
        "candidate_score": score,
        "returns": [score * 2 - 1, 1 - score * 2]
        if seat == 0
        else [1 - score * 2, score * 2 - 1],
        "terminal_reason": terminal,
        "winner": -3 if score == 0.5 else (seat if score == 1 else 1 - seat),
        "chance_count": 1,
        "player_decision_count": 2,
        "candidate_decision_count": 1,
        "opponent_decision_count": 1,
        "candidate_policy_kind": candidate["policy_kind"],
        "opponent_policy_kind": opponent["policy_kind"],
        "candidate_verbose_trace_hash": trace(
            candidate["token"], root_seed, seat
        )
        if candidate_deterministic
        else None,
        "opponent_verbose_trace_hash": trace(
            opponent["token"], root_seed, 1 - seat
        )
        if opponent_deterministic
        else None,
        "transcript": [
            [-1, root_seed % 4512],
            [seat, (root_seed + seat + 1) % 4512],
            [1 - seat, (root_seed + seat + 2) % 4512],
        ],
        "information_state_ns": [10 + seat] if candidate_torch else None,
        "inference_ns": [20 + seat] if candidate_torch else None,
        "decision_ns": [30 + seat],
        "opponent_information_state_ns": [40 + seat]
        if opponent_torch
        else None,
        "opponent_inference_ns": [50 + seat] if opponent_torch else None,
        "opponent_decision_ns": [60 + seat],
        "game_ns": 100 + seat,
    }


def payload(
    candidate_token="greedy:v1",
    opponent_token="uniform",
    evaluation_set="validation",
    root_start=31664,
    root_count=1,
    policy_map=None,
):
    policy_map = policy_map or policies()
    candidate = policy_map[candidate_token]
    opponent = policy_map[opponent_token]
    terminals = ("military", "science", "political", "civilian", "draw")
    value = {
        **PROTOCOL,
        **prefixed(candidate, "candidate"),
        **prefixed(opponent, "opponent"),
        "evaluation_set": evaluation_set,
        "root_start": root_start,
        "root_count": root_count,
        "peak_rss_kb": 1234,
        "games": [],
    }
    for root_seed in range(root_start, root_start + root_count):
        for seat in (0, 1):
            score = (1.0, 0.0, 0.5)[(root_seed + seat) % 3]
            terminal = "draw" if score == 0.5 else terminals[(root_seed + seat) % 4]
            value["games"].append(
                game(root_seed, seat, score, terminal, candidate, opponent)
            )
    return value


def write_protocol_runner(path, config):
    path.with_suffix(".json").write_text(json.dumps(config))
    path.write_text(
        r"""#!/usr/bin/env python3
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

config = json.loads(Path(__file__).with_suffix('.json').read_text())
arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))

def append_log(value):
    target = config.get('invocation_log')
    if not target:
        return
    with open(target, 'a', encoding='utf-8') as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.write(f'{value}\n')

def update_counter(delta):
    target = config.get('counter_path')
    if not target:
        return
    with open(target, 'a+', encoding='utf-8') as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.seek(0)
        text = output.read()
        value = json.loads(text) if text else {'active': 0, 'maximum': 0}
        value['active'] += delta
        value['maximum'] = max(value['maximum'], value['active'])
        output.seek(0)
        output.truncate()
        json.dump(value, output)

def policy_token(name):
    for option in (f'--{name}', f'--{name}-logits', f'--{name}-bundle'):
        if option in arguments:
            return arguments[option]
    raise KeyError(name)

candidate = config['policies'][policy_token('candidate')]
opponent = config['policies'][policy_token('opponent')]

def add_policy(value, name, metadata):
    for key, item in metadata.items():
        value[f'{name}_{key}'] = item

if '--describe-policies' in arguments:
    append_log('describe')
    result = dict(config['protocol'])
    add_policy(result, 'candidate', candidate)
    add_policy(result, 'opponent', opponent)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0)

root_start = int(arguments['--root-start'])
root_count = int(arguments['--root-count'])
append_log(root_start)
required_manifest = config.get('required_manifest')
if required_manifest and not Path(required_manifest).is_file():
    print('manifest missing before root launch', file=sys.stderr)
    raise SystemExit(4)
if root_start in config.get('fail_roots', []):
    print(f'configured failure for root {root_start}', file=sys.stderr)
    raise SystemExit(5)
update_counter(1)
try:
    delay = config.get('delay_seconds', 0)
    reverse_stop = config.get('reverse_delay_stop', root_start)
    time.sleep(max(0, reverse_stop - root_start) * delay)
    scores = (1.0, 0.0, 0.5)
    terminals = ('military', 'science', 'political', 'civilian')
    games = []
    for root_seed in range(root_start, root_start + root_count):
        for seat in (0, 1):
            score = scores[(root_seed + seat) % len(scores)]
            terminal = 'draw' if score == 0.5 else terminals[(root_seed + seat) % 4]
            candidate_kind = candidate['policy_kind']
            opponent_kind = opponent['policy_kind']
            candidate_trace = None
            opponent_trace = None
            if candidate_kind == 'builtin_deterministic':
                candidate_trace = hashlib.sha256(
                    f"{candidate['token']}:{root_seed}:{seat}".encode()
                ).hexdigest()[:16]
            if opponent_kind == 'builtin_deterministic':
                opponent_trace = hashlib.sha256(
                    f"{opponent['token']}:{root_seed}:{1 - seat}".encode()
                ).hexdigest()[:16]
            games.append({
                'root_seed': root_seed,
                'candidate_seat': seat,
                'candidate_score': score,
                'returns': (
                    [score * 2 - 1, 1 - score * 2]
                    if seat == 0
                    else [1 - score * 2, score * 2 - 1]
                ),
                'terminal_reason': terminal,
                'winner': -3 if score == 0.5 else (seat if score == 1 else 1 - seat),
                'chance_count': 1,
                'player_decision_count': 2,
                'candidate_decision_count': 1,
                'opponent_decision_count': 1,
                'candidate_policy_kind': candidate_kind,
                'opponent_policy_kind': opponent_kind,
                'candidate_verbose_trace_hash': candidate_trace,
                'opponent_verbose_trace_hash': opponent_trace,
                'transcript': [
                    [-1, root_seed % 4512],
                    [seat, (root_seed + seat + 1) % 4512],
                    [1 - seat, (root_seed + seat + 2) % 4512],
                ],
                'information_state_ns': (
                    [10 + seat]
                    if candidate_kind in (
                        'torchscript_stochastic',
                        'torchscript_logits_stochastic',
                    )
                    else None
                ),
                'inference_ns': (
                    [20 + seat]
                    if candidate_kind in (
                        'torchscript_stochastic',
                        'torchscript_logits_stochastic',
                    )
                    else None
                ),
                'decision_ns': [30 + seat],
                'opponent_information_state_ns': (
                    [40 + seat]
                    if opponent_kind in (
                        'torchscript_stochastic',
                        'torchscript_logits_stochastic',
                    )
                    else None
                ),
                'opponent_inference_ns': (
                    [50 + seat]
                    if opponent_kind in (
                        'torchscript_stochastic',
                        'torchscript_logits_stochastic',
                    )
                    else None
                ),
                'opponent_decision_ns': [60 + seat],
                'game_ns': 100 + seat,
            })
    if config.get('reverse_games'):
        games.reverse()
    mutate_artifact_path = config.get('mutate_artifact_path')
    if mutate_artifact_path:
        Path(mutate_artifact_path).write_text(config['mutate_artifact_content'])
    result = dict(config['protocol'])
    add_policy(result, 'candidate', candidate)
    add_policy(result, 'opponent', opponent)
    result.update({
        'evaluation_set': arguments['--evaluation-set'],
        'root_start': root_start,
        'root_count': root_count,
        'peak_rss_kb': 1234 + root_start,
        'games': games,
    })
    print(json.dumps(result, sort_keys=True))
finally:
    update_counter(-1)
"""
    )
    os.chmod(path, 0o755)


def runner_config(policy_map=None, **values):
    result = {"protocol": copy.deepcopy(PROTOCOL), "policies": policy_map or policies()}
    result.update(values)
    return result


def canonical_sha256(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def numbered_counts(prefix, count):
    return {f"{prefix}{index}": 1 for index in range(count)}


def search_closure(policy_map):
    counterfactual_pairs = numbered_counts("pair", 5)
    profiles = {}
    for name in ("l0", "l1", "l2", "l3"):
        candidate = policy_map[f"ismcts:{name}"]
        profiles[name.upper()] = {
            "action_families": numbered_counts("action", 41),
            "executed_counterfactual_pairs": counterfactual_pairs,
            "payments": numbered_counts("payment", 4),
            "policy_contract_sha256": candidate["policy_contract_sha256"],
            "policy_id": candidate["id"],
            "prepared_input_contract": (
                "information-key+legal-actions+belief-signature-v1"
            ),
            "seats": {"0": 1, "1": 1},
            "structurally_closed_pairs": 5,
            "unique_decisions": 1,
            "viewers": {"0": 1, "1": 1},
            "wonders": numbered_counts("W", 16),
        }
    return {
        "contract": "ismcts-search-closure-v1",
        "counterexample": None,
        "observation": {
            "action_families": numbered_counts("action", 41),
            "contract": "observation-closed-v1",
            "corpus_games": 512,
            "counterexample": None,
            "counterfactual_pairs": 5,
            "cross_wonder_contracts": numbered_counts("wonder_contract", 10),
            "decision_roots": 1,
            "disclosure_transitions": numbered_counts("disclosure", 6),
            "field_families": numbered_counts("field", 1),
            "node_kinds": numbered_counts("node", 1),
            "private_action_families": numbered_counts("private_action", 5),
            "rules_visibility": "rules-visible-v1",
            "seats": {"0": 1, "1": 1},
            "viewers": {"0": 1, "1": 1},
            "wonders": numbered_counts("W", 16),
        },
        "profiles": profiles,
        "public_distinctions": 1,
    }


def calibration_input():
    policy_map = policies()
    closure = search_closure(policy_map)
    profiles = []
    closure_hash = canonical_sha256(closure)
    for index, name in enumerate(("l0", "l1", "l2", "l3")):
        token = f"ismcts:{name}"
        candidate = policy_map[token]
        opponent = policy_map["one_step:v1"]
        contract = candidate["policy_contract_sha256"]
        benchmark = {
            "benchmark_contract": "ismcts-single-decision-benchmark:v1",
            "profile": name,
            "policy_contract_sha256": contract,
            "policy_id": candidate["id"],
            "category_counts": BENCHMARK_CATEGORIES,
            "decision_count": 125,
            "p50_ms": 20.0 + index,
            "p95_ms": 50.0 + index,
            "max_ms": 70.0 + index,
            "peak_rss_bytes": 1000000 + index,
            "illegal_action_count": 0,
            "non_finite_count": 0,
            "checksum": f"{index + 1:016x}",
        }
        raw = payload(
            candidate_token=token,
            opponent_token="one_step:v1",
            evaluation_set="tune",
            root_start=31408,
            root_count=128,
        )
        raw["games"] = [
            game(
                root_seed,
                seat,
                1.0 if root_seed < 31484 else 0.0,
                ("military", "science", "political", "civilian")[
                    (root_seed + seat) % 4
                ],
                candidate,
                opponent,
            )
            for root_seed in range(31408, 31536)
            for seat in (0, 1)
        ]
        raw["candidate_artifact_sha256"] = None
        raw["opponent_artifact_sha256"] = None
        tune = {
            "report_version": 2,
            "evaluation_set": "Tune",
            "candidate": {
                "policy_id": candidate["id"],
                "policy_hash": candidate["policy_hash"],
                "token": token,
                "kind": candidate["policy_kind"],
                "policy_contract_sha256": contract,
                "policy_canonical_bytes": candidate["policy_canonical_bytes"],
                "artifact_sha256": None,
            },
            "opponent": {
                "policy_id": opponent["id"],
                "policy_hash": opponent["policy_hash"],
                "token": opponent["token"],
                "kind": opponent["policy_kind"],
                "policy_contract_sha256": opponent[
                    "policy_contract_sha256"
                ],
                "policy_canonical_bytes": opponent[
                    "policy_canonical_bytes"
                ],
                "artifact_sha256": None,
            },
            "runner": {
                "sha256": "e" * 64,
                "manifest_sha256": f"{index + 1:064x}",
                **PROTOCOL,
                "peak_rss_kb": 1234,
            },
            "evaluation_roots": [31408, 31535],
            "summary": summarize_runner_output(raw),
            "games": raw["games"],
        }
        profiles.append(
            {
                "profile": name,
                "policy_contract_sha256": contract,
                "development_qualified": True,
                "tactical_pass": True,
                "search_closure_pass": True,
                "search_closure_sha256": closure_hash,
                "benchmarks": [copy.deepcopy(benchmark) for _ in range(5)],
                "tune_report": tune,
            }
        )
    return {
        "selection_input_version": 4,
        "search_closure": closure,
        "profiles": profiles,
    }


def tune_summary(report):
    raw = {key: report["runner"][key] for key in PROTOCOL}
    for name in ("candidate", "opponent"):
        source = report[name]
        raw.update(
            prefixed(
                {
                    "id": source["policy_id"],
                    "token": source["token"],
                    "policy_hash": source["policy_hash"],
                    "policy_kind": source["kind"],
                    "policy_contract_sha256": source[
                        "policy_contract_sha256"
                    ],
                    "policy_canonical_bytes": source[
                        "policy_canonical_bytes"
                    ],
                },
                name,
            )
        )
        raw[f"{name}_artifact_sha256"] = source["artifact_sha256"]
    raw.update(
        {
            "evaluation_set": "tune",
            "root_start": 31408,
            "root_count": 128,
            "peak_rss_kb": report["runner"]["peak_rss_kb"],
            "games": report["games"],
        }
    )
    return summarize_runner_output(raw)


class AgentEvaluationTest(unittest.TestCase):
    def test_protocol_v2_metadata_nullable_timing_and_canonical_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            write_protocol_runner(runner, runner_config())
            report = run_validation(
                runner,
                "ismcts:l0",
                None,
                "uniform",
                None,
                evaluation_set="development",
                root_start=31280,
                root_count=1,
                root_batch_size=1,
                scratch_dir=root / "scratch",
            )
        candidate = policies()["ismcts:l0"]
        self.assertEqual(report["protocol_version"], 2)
        self.assertEqual(report["candidate_policy_kind"], "builtin_deterministic")
        self.assertEqual(report["opponent_policy_kind"], "builtin_stochastic")
        self.assertEqual(
            hashlib.sha256(report["candidate_policy_canonical_bytes"].encode()).hexdigest(),
            report["candidate_policy_contract_sha256"],
        )
        self.assertEqual(report["candidate_id"], int(candidate["policy_hash"], 16))
        self.assertIsNone(report["summary"]["timings_ns"]["candidate"]["inference"])
        self.assertIsNone(report["summary"]["timings_ns"]["opponent"]["inference"])
        self.assertIsNotNone(report["games"][0]["candidate_verbose_trace_hash"])
        self.assertIsNone(report["games"][0]["opponent_verbose_trace_hash"])

        timing_changed = copy.deepcopy(report)
        timing_changed["games"][0]["decision_ns"] = [999]
        timing_changed["games"][0]["game_ns"] = 999
        self.assertEqual(
            summarize_runner_output(report)["canonical_result_sha256"],
            summarize_runner_output(timing_changed)["canonical_result_sha256"],
        )
        trace_changed = copy.deepcopy(report)
        trace_changed["games"][0]["candidate_verbose_trace_hash"] = "0" * 16
        self.assertNotEqual(
            summarize_runner_output(report)["canonical_result_sha256"],
            summarize_runner_output(trace_changed)["canonical_result_sha256"],
        )

    def test_rejects_non_integer_discrete_protocol_and_game_fields(self):
        report = payload()
        report["protocol_version"] = 2.0
        with self.assertRaises(EvaluationError):
            summarize_runner_output(report)

        cases = (
            ("root_seed", 31664.0),
            ("candidate_seat", False),
            ("winner", True),
            ("returns", [True, -1.0]),
            ("transcript", [[-1, 31664 % 4512], [False, 2], [1, 3]]),
        )
        for field, value in cases:
            with self.subTest(field=field):
                report = payload()
                report["games"][0][field] = value
                with self.assertRaises(EvaluationError):
                    summarize_runner_output(report)

    def test_exact_domains_tokens_workers_and_batch_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            log = root / "invocations"
            write_protocol_runner(
                runner, runner_config(invocation_log=str(log))
            )
            cases = (
                (
                    {
                        "evaluation_set": "validation",
                        "candidate": "ismcts:l0",
                        "root_start": 31664,
                    },
                    "Development/Tune/Holdout",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "ismcts:l0",
                        "root_start": 23840,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 23968,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 24096,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "ismcts:l0",
                        "root_start": 23456,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 23584,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 23712,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 22176,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 22240,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "ismcts:l0",
                        "root_start": 23072,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 23200,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 23328,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "ismcts:l0",
                        "root_start": 22816,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 22944,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 23008,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "ismcts:l0",
                        "root_start": 20000,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "ismcts:l0",
                        "root_start": 22304,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 22432,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 22496,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "ismcts:l0",
                        "root_start": 22560,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 22688,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 22752,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 21664,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 21728,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 21536,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 21600,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:l0",
                        "root_start": 21408,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "holdout",
                        "candidate": "ismcts:l0",
                        "root_start": 21472,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "development",
                        "candidate": "greedy:v1",
                        "root_start": 20064,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "validation",
                        "candidate": "greedy:v1",
                        "root_start": 40000,
                    },
                    "root domain",
                ),
                (
                    {
                        "evaluation_set": "custom",
                        "candidate": "greedy:v1",
                        "root_start": 30000,
                    },
                    "evaluation set",
                ),
                (
                    {
                        "evaluation_set": "validation",
                        "candidate": "greedy:v1",
                        "root_start": 31664,
                        "workers": 0,
                    },
                    "workers",
                ),
                (
                    {
                        "evaluation_set": "validation",
                        "candidate": "greedy:v1",
                        "root_start": 31664,
                        "workers": 25,
                    },
                    "workers",
                ),
                (
                    {
                        "evaluation_set": "validation",
                        "candidate": "greedy:v1",
                        "root_start": 31664,
                        "root_batch_size": 2,
                    },
                    "batch size",
                ),
            )
            for index, (values, message) in enumerate(cases):
                arguments = {
                    "runner": runner,
                    "candidate": values.pop("candidate"),
                    "candidate_id": None,
                    "opponent": "uniform",
                    "opponent_id": None,
                    "root_count": 1,
                    "root_batch_size": 1,
                    "workers": 1,
                    "scratch_dir": root / f"scratch-{index}",
                    **values,
                }
                with self.subTest(message=message), self.assertRaisesRegex(
                    EvaluationError, message
                ):
                    run_validation(**arguments)
            self.assertFalse(log.exists())

    def test_rejects_unknown_missing_id_same_policy_and_bad_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            scripted = root / "policy.ts"
            scripted.write_bytes(b"policy")
            write_protocol_runner(runner, runner_config())
            common = {
                "runner": runner,
                "candidate_id": None,
                "opponent": "uniform",
                "opponent_id": None,
                "root_count": 1,
                "root_batch_size": 1,
            }
            with self.assertRaisesRegex(EvaluationError, "unknown"):
                run_validation(candidate="greedy:v2", **common)
            with self.assertRaisesRegex(EvaluationError, "candidate ID"):
                run_validation(candidate=scripted, **common)
            with self.assertRaisesRegex(EvaluationError, "must differ"):
                run_validation(
                    runner,
                    "uniform",
                    None,
                    "uniform",
                    None,
                    root_count=1,
                    root_batch_size=1,
                )
        value = payload()
        value["candidate_policy_hash"] = "bad"
        with self.assertRaisesRegex(EvaluationError, "policy hash"):
            summarize_runner_output(value)

    def test_parallel_process_limit_reverse_completion_and_manifest_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            scratch = root / "scratch"
            counter = root / "counter.json"
            write_protocol_runner(
                runner,
                runner_config(
                    counter_path=str(counter),
                    delay_seconds=0.003,
                    reverse_delay_stop=31305,
                    reverse_games=True,
                    required_manifest=str(scratch / "manifest.json"),
                ),
            )
            report = run_validation(
                runner,
                "ismcts:l0",
                None,
                "uniform",
                None,
                evaluation_set="development",
                root_start=31280,
                root_count=25,
                root_batch_size=1,
                workers=24,
                scratch_dir=scratch,
            )
            counter_value = json.loads(counter.read_text())
            manifest = json.loads((scratch / "manifest.json").read_text())
        self.assertGreater(counter_value["maximum"], 1)
        self.assertLessEqual(counter_value["maximum"], 24)
        self.assertEqual(
            [(item["root_seed"], item["candidate_seat"]) for item in report["games"]],
            [(root_seed, seat) for root_seed in range(31280, 31305) for seat in (0, 1)],
        )
        self.assertEqual(manifest["root_batch_size"], 1)
        self.assertEqual(manifest["workers_limit"], 24)

    def test_interrupted_resume_runs_only_missing_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            scratch = root / "scratch"
            log = root / "invocations"
            config = runner_config(
                invocation_log=str(log), fail_roots=[31282, 31283]
            )
            write_protocol_runner(runner, config)
            arguments = {
                "runner": runner,
                "candidate": "ismcts:l0",
                "candidate_id": None,
                "opponent": "uniform",
                "opponent_id": None,
                "evaluation_set": "development",
                "root_start": 31280,
                "root_count": 4,
                "root_batch_size": 1,
                "workers": 1,
                "scratch_dir": scratch,
            }
            with self.assertRaisesRegex(EvaluationError, "configured failure"):
                run_validation(**arguments)
            completed = {
                int(path.stem.split("-")[1])
                for path in (scratch / "roots").glob("root-*.json")
            }
            config["fail_roots"] = []
            write_protocol_runner(runner, config)
            log.write_text("")
            report = run_validation(**arguments)
            invoked = {
                int(value)
                for value in log.read_text().splitlines()
                if value != "describe"
            }
        self.assertEqual(invoked, set(range(31280, 31284)) - completed)
        self.assertEqual(report["summary"]["pair_count"], 4)

    def test_sequential_parallel_and_resumed_hashes_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            log = root / "invocations"
            write_protocol_runner(
                runner, runner_config(invocation_log=str(log))
            )
            common = {
                "runner": runner,
                "candidate": "ismcts:l0",
                "candidate_id": None,
                "opponent": "uniform",
                "opponent_id": None,
                "evaluation_set": "development",
                "root_start": 31280,
                "root_count": 4,
                "root_batch_size": 1,
            }
            sequential = run_validation(
                **common, workers=1, scratch_dir=root / "sequential"
            )
            parallel = run_validation(
                **common, workers=4, scratch_dir=root / "parallel"
            )
            roots_before = [
                value
                for value in log.read_text().splitlines()
                if value != "describe"
            ]
            resumed = run_validation(
                **common, workers=4, scratch_dir=root / "parallel"
            )
            roots_after = [
                value
                for value in log.read_text().splitlines()
                if value != "describe"
            ]
        hashes = {
            item["summary"]["canonical_result_sha256"]
            for item in (sequential, parallel, resumed)
        }
        self.assertEqual(len(hashes), 1)
        self.assertEqual(roots_before, roots_after)

    def test_resume_rejects_torchscript_file_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            scripted = root / "policy.ts"
            scripted.write_bytes(b"first")
            token = str(scripted.resolve())
            policy_map = policies(
                {token: policy(token, "torchscript_stochastic", policy_id=7)}
            )
            write_protocol_runner(runner, runner_config(policy_map))
            arguments = {
                "runner": runner,
                "candidate": scripted,
                "candidate_id": 7,
                "opponent": "uniform",
                "opponent_id": None,
                "evaluation_set": "validation",
                "root_start": 31664,
                "root_count": 1,
                "root_batch_size": 1,
                "workers": 1,
                "scratch_dir": root / "scratch",
            }
            report = run_validation(**arguments)
            scripted.write_bytes(b"second")
            with self.assertRaisesRegex(EvaluationError, "manifest|policy hash"):
                run_validation(**arguments)
            arguments["scratch_dir"] = root / "fresh"
            changed_report = run_validation(**arguments)
        self.assertEqual(
            report["candidate_artifact_sha256"],
            hashlib.sha256(b"first").hexdigest(),
        )
        self.assertNotEqual(
            report["summary"]["canonical_result_sha256"],
            changed_report["summary"]["canonical_result_sha256"],
        )

    def test_artifact_change_during_root_does_not_write_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            scripted = root / "policy.ts"
            scripted.write_bytes(b"first")
            token = str(scripted.resolve())
            policy_map = policies(
                {token: policy(token, "torchscript_stochastic", policy_id=7)}
            )
            write_protocol_runner(
                runner,
                runner_config(
                    policy_map,
                    mutate_artifact_path=token,
                    mutate_artifact_content="second",
                ),
            )
            scratch = root / "scratch"
            with self.assertRaisesRegex(EvaluationError, "policy hash changed"):
                run_validation(
                    runner,
                    scripted,
                    7,
                    "uniform",
                    None,
                    evaluation_set="validation",
                    root_start=31664,
                    root_count=1,
                    root_batch_size=1,
                    workers=1,
                    scratch_dir=scratch,
                )
            self.assertEqual(list((scratch / "roots").glob("root-*.json")), [])

    def test_rejects_corrupt_manifest_shards_and_resume_mismatches(self):
        def prepare(root):
            runner = root / "runner"
            scratch = root / "scratch"
            config = runner_config()
            write_protocol_runner(runner, config)
            arguments = {
                "runner": runner,
                "candidate": "ismcts:l0",
                "candidate_id": None,
                "opponent": "uniform",
                "opponent_id": None,
                "evaluation_set": "development",
                "root_start": 31280,
                "root_count": 1,
                "root_batch_size": 1,
                "workers": 1,
                "scratch_dir": scratch,
            }
            run_validation(**arguments)
            return runner, scratch, config, arguments

        scenarios = (
            "manifest",
            "manifest_type",
            "truncated",
            "payload",
            "out_of_range",
            "runner",
            "policy",
            "root",
            "schedule",
        )
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                runner, scratch, config, arguments = prepare(root)
                shard = next((scratch / "roots").glob("root-*.json"))
                if scenario == "manifest":
                    value = json.loads((scratch / "manifest.json").read_text())
                    value["root_count"] = 2
                    (scratch / "manifest.json").write_text(json.dumps(value))
                elif scenario == "manifest_type":
                    value = json.loads((scratch / "manifest.json").read_text())
                    value["root_count"] = 1.0
                    (scratch / "manifest.json").write_text(json.dumps(value))
                elif scenario == "truncated":
                    shard.write_text("{")
                elif scenario == "payload":
                    value = json.loads(shard.read_text())
                    score = value["payload"]["games"][0]["candidate_score"]
                    value["payload"]["games"][0]["candidate_score"] = (
                        1.0 if score == 0.0 else 0.0
                    )
                    shard.write_text(json.dumps(value))
                elif scenario == "out_of_range":
                    (scratch / "roots" / "root-00000000000000022817.json").write_bytes(
                        shard.read_bytes()
                    )
                elif scenario == "runner":
                    runner.write_text(runner.read_text() + "\n")
                elif scenario == "policy":
                    arguments["opponent"] = "one_step:v1"
                elif scenario == "root":
                    arguments["root_count"] = 2
                else:
                    config["protocol"]["chance_scope_registry_sha256"] = "f" * 64
                    write_protocol_runner(runner, config)
                with self.assertRaisesRegex(EvaluationError, "manifest|shard|hash"):
                    run_validation(**arguments)

    def test_generic_entrypoint_writes_atomic_tune_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            output = root / "reports" / "result.json"
            write_protocol_runner(runner, runner_config())
            report = evaluate_agent(
                runner,
                "ismcts:l0",
                "uniform",
                output,
                evaluation_set="tune",
                root_start=31408,
                root_count=1,
                root_batch_size=1,
                workers=1,
                scratch_dir=root / "scratch",
            )
            self.assertEqual(json.loads(output.read_text()), report)
        self.assertEqual(report["evaluation_set"], "Tune")
        self.assertEqual(report["evaluation_roots"], [31408, 31408])
        self.assertEqual(report["candidate"]["kind"], "builtin_deterministic")

    def test_generic_entrypoint_defaults_to_selected_domain_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            write_protocol_runner(runner, runner_config())
            report = evaluate_agent(
                runner,
                "ismcts:l0",
                "uniform",
                root / "result.json",
                evaluation_set="development",
                root_count=1,
                root_batch_size=1,
                workers=1,
                scratch_dir=root / "scratch",
            )

        self.assertEqual(report["evaluation_roots"], [31280, 31280])

    def test_select_search_profile_prefers_worst_seat_then_score_and_ties(self):
        limit = 4 * 1024**3
        profiles = [
            {
                "profile": "l0",
                "policy_id": 2,
                "tactical_pass": True,
                "median_p95_ms": 400.0,
                "max_p95_ms": 490.0,
                "peak_rss_bytes": limit - 1,
                "tune_paired_mean_score": 0.70,
                "tune_paired_confidence_lower": 0.51,
                "tune_seat_0_mean_score": 0.55,
                "tune_seat_1_mean_score": 0.65,
            },
            {
                "profile": "l1",
                "policy_id": 1,
                "tactical_pass": True,
                "median_p95_ms": 500.0,
                "max_p95_ms": 500.0,
                "peak_rss_bytes": limit - 1,
                "tune_paired_mean_score": 0.60,
                "tune_paired_confidence_lower": 0.51,
                "tune_seat_0_mean_score": 0.60,
                "tune_seat_1_mean_score": 0.60,
            },
            {
                "profile": "l2",
                "policy_id": 3,
                "tactical_pass": True,
                "median_p95_ms": 500.01,
                "max_p95_ms": 500.0,
                "peak_rss_bytes": limit - 1,
                "tune_paired_mean_score": 0.90,
                "tune_paired_confidence_lower": 0.80,
                "tune_seat_0_mean_score": 0.90,
                "tune_seat_1_mean_score": 0.90,
            },
            {
                "profile": "l3",
                "policy_id": 4,
                "tactical_pass": True,
                "median_p95_ms": 300.0,
                "max_p95_ms": 490.0,
                "peak_rss_bytes": limit,
                "tune_paired_mean_score": 0.90,
                "tune_paired_confidence_lower": 0.80,
                "tune_seat_0_mean_score": 0.90,
                "tune_seat_1_mean_score": 0.90,
            },
        ]
        self.assertEqual(select_search_profile(profiles)["profile"], "l1")
        profiles[0]["tune_paired_mean_score"] = 0.60
        profiles[0]["tune_seat_0_mean_score"] = 0.60
        profiles[0]["tune_seat_1_mean_score"] = 0.60
        profiles[0]["median_p95_ms"] = 500.0
        profiles[1]["median_p95_ms"] = 500.0
        self.assertEqual(select_search_profile(profiles)["profile"], "l1")
        profiles[1]["tactical_pass"] = False
        self.assertEqual(select_search_profile(profiles)["profile"], "l0")
        profiles[0]["max_p95_ms"] = 500.01
        with self.assertRaisesRegex(EvaluationError, "no eligible"):
            select_search_profile(profiles)

    def test_select_search_profile_requires_tune_confirmation(self):
        profile = {
            "profile": "l0",
            "policy_id": 1,
            "tactical_pass": True,
            "median_p95_ms": 100.0,
            "max_p95_ms": 100.0,
            "peak_rss_bytes": 1000000,
            "tune_paired_mean_score": 0.569,
            "tune_paired_confidence_lower": 0.51,
            "tune_seat_0_mean_score": 0.60,
            "tune_seat_1_mean_score": 0.60,
        }
        with self.assertRaisesRegex(EvaluationError, "no eligible"):
            select_search_profile([profile])
        profile["tune_paired_mean_score"] = 0.57
        profile["tune_paired_confidence_lower"] = 0.50
        with self.assertRaisesRegex(EvaluationError, "no eligible"):
            select_search_profile([profile])
        profile["tune_paired_confidence_lower"] = 0.500001
        profile["tune_seat_0_mean_score"] = 0.549
        with self.assertRaisesRegex(EvaluationError, "no eligible"):
            select_search_profile([profile])
        profile["tune_seat_0_mean_score"] = 0.55
        profile["tune_seat_1_mean_score"] = 0.55
        self.assertEqual(select_search_profile([profile])["profile"], "l0")

    def test_build_search_profile_selection_validates_and_sorts_input(self):
        value = calibration_input()
        expected_hash = value["profiles"][0]["tune_report"]["summary"][
            "canonical_result_sha256"
        ]
        value["profiles"].reverse()
        result = build_search_profile_selection(value)
        self.assertEqual(result["selected_profile"], "l0")
        self.assertEqual(
            [item["profile"] for item in result["profiles"]],
            ["l0", "l1", "l2", "l3"],
        )
        self.assertEqual(result["selection_rule_version"], "ismcts-selection:v4")
        self.assertEqual(result["profiles"][0]["benchmark"]["record_count"], 5)
        self.assertEqual(result["profiles"][0]["eligibility_reasons"], [])
        self.assertEqual(
            result["profiles"][0]["tune"]["canonical_result_sha256"],
            expected_hash,
        )
        self.assertEqual(result["profiles"][0]["tune"]["seat_0_mean_score"], 0.59375)
        self.assertEqual(result["profiles"][0]["tune"]["seat_1_mean_score"], 0.59375)
        self.assertGreater(
            result["profiles"][0]["tune"]["paired_confidence_interval_95"][0],
            0.50,
        )

    def test_selection_retains_but_rejects_weak_tune_evidence(self):
        value = calibration_input()
        report = value["profiles"][0]["tune_report"]
        for record in report["games"]:
            score = 1.0 if record["root_seed"] < 31478 else 0.0
            seat = record["candidate_seat"]
            record["candidate_score"] = score
            record["returns"] = (
                [score * 2 - 1, 1 - score * 2]
                if seat == 0
                else [1 - score * 2, score * 2 - 1]
            )
            record["winner"] = seat if score == 1.0 else 1 - seat
        report["summary"] = tune_summary(report)

        result = build_search_profile_selection(value)

        self.assertEqual(result["selected_profile"], "l1")
        self.assertEqual(
            result["profiles"][0]["eligibility_reasons"],
            [
                "tune_paired_mean_score",
                "tune_paired_confidence_lower",
                "tune_seat_0_mean_score",
                "tune_seat_1_mean_score",
            ],
        )
        self.assertIsNotNone(result["profiles"][0]["tune"])

    def test_selection_skips_development_ineligible_profiles(self):
        value = calibration_input()
        for profile in value["profiles"]:
            profile["development_qualified"] = profile["profile"] == "l2"
            if not profile["development_qualified"]:
                profile["benchmarks"] = []
                profile["tune_report"] = None

        result = build_search_profile_selection(value)

        self.assertEqual(result["selected_profile"], "l2")
        for profile in result["profiles"]:
            if profile["profile"] == "l2":
                self.assertTrue(profile["eligible"])
                self.assertEqual(profile["benchmark"]["record_count"], 5)
            else:
                self.assertFalse(profile["eligible"])
                self.assertEqual(profile["eligibility_reasons"], ["development"])
                self.assertIsNone(profile["benchmark"])
                self.assertIsNone(profile["tune"])

    def test_build_search_profile_selection_rejects_invalid_evidence(self):
        base = calibration_input()
        cases = {}
        version = copy.deepcopy(base)
        version["selection_input_version"] = 4.0
        cases["selection input"] = version
        development = copy.deepcopy(base)
        development["profiles"][0]["development_qualified"] = 1
        cases["Development qualification"] = development
        missing = copy.deepcopy(base)
        missing["profiles"].pop()
        cases["exactly four"] = missing
        duplicate = copy.deepcopy(base)
        duplicate["profiles"][3]["profile"] = "l2"
        cases["profile set"] = duplicate
        records = copy.deepcopy(base)
        records["profiles"][0]["benchmarks"].pop()
        cases["five benchmark"] = records
        contract = copy.deepcopy(base)
        contract["profiles"][0]["tune_report"]["candidate"][
            "policy_contract_sha256"
        ] = "f" * 64
        cases["policy contract"] = contract
        duplicate_contract = copy.deepcopy(base)
        repeated = duplicate_contract["profiles"][0]["policy_contract_sha256"]
        duplicate_contract["profiles"][1]["policy_contract_sha256"] = repeated
        for benchmark in duplicate_contract["profiles"][1]["benchmarks"]:
            benchmark["policy_contract_sha256"] = repeated
            benchmark["policy_id"] = int(repeated[:16], 16)
        source_candidate = duplicate_contract["profiles"][0]["tune_report"][
            "candidate"
        ]
        target_candidate = duplicate_contract["profiles"][1]["tune_report"][
            "candidate"
        ]
        for field in (
            "policy_id",
            "policy_hash",
            "policy_contract_sha256",
            "policy_canonical_bytes",
        ):
            target_candidate[field] = source_candidate[field]
        duplicate_contract["profiles"][1]["tune_report"][
            "summary"
        ] = tune_summary(duplicate_contract["profiles"][1]["tune_report"])
        duplicate_contract["search_closure"]["profiles"]["L1"][
            "policy_contract_sha256"
        ] = repeated
        duplicate_contract["search_closure"]["profiles"]["L1"][
            "policy_id"
        ] = int(repeated[:16], 16)
        duplicate_closure_hash = canonical_sha256(
            duplicate_contract["search_closure"]
        )
        for profile in duplicate_contract["profiles"]:
            profile["search_closure_sha256"] = duplicate_closure_hash
        cases["unique policy contracts"] = duplicate_contract
        roots = copy.deepcopy(base)
        roots["profiles"][0]["tune_report"]["evaluation_roots"] = [20576, 20639]
        cases["Tune root"] = roots
        tune_version = copy.deepcopy(base)
        tune_version["profiles"][0]["tune_report"]["report_version"] = 2.0
        cases["Tune report version"] = tune_version
        tactical = copy.deepcopy(base)
        tactical["profiles"][0]["tactical_pass"] = False
        cases["tactical"] = tactical
        closure = copy.deepcopy(base)
        closure["profiles"][0]["search_closure_pass"] = False
        cases["closure"] = closure
        closure_hash = copy.deepcopy(base)
        closure_hash["profiles"][0]["search_closure_sha256"] = "b" * 64
        cases["closure hash"] = closure_hash
        self_reported_closure = copy.deepcopy(base)
        for profile in self_reported_closure["profiles"]:
            profile["search_closure_sha256"] = "a" * 64
        cases["does not match evidence"] = self_reported_closure
        closure_counterexample = copy.deepcopy(base)
        closure_counterexample["search_closure"]["counterexample"] = {
            "first_unequal": "fixture"
        }
        cases["closure counterexample"] = closure_counterexample
        incomplete_corpus = copy.deepcopy(base)
        incomplete_corpus["search_closure"]["observation"]["corpus_games"] = 511
        incomplete_hash = canonical_sha256(incomplete_corpus["search_closure"])
        for profile in incomplete_corpus["profiles"]:
            profile["search_closure_sha256"] = incomplete_hash
        cases["512 corpus games"] = incomplete_corpus
        closure_contract = copy.deepcopy(base)
        evidence = closure_contract["search_closure"]["profiles"]["L0"]
        evidence["policy_contract_sha256"] = "f" * 64
        evidence["policy_id"] = int(("f" * 64)[:16], 16)
        evidence_hash = canonical_sha256(closure_contract["search_closure"])
        for profile in closure_contract["profiles"]:
            profile["search_closure_sha256"] = evidence_hash
        cases["closure policy contract"] = closure_contract
        summary = copy.deepcopy(base)
        summary["profiles"][0]["tune_report"]["summary"][
            "paired_mean_score"
        ] = 1.0
        cases["Tune summary"] = summary
        hidden_root = copy.deepcopy(base)
        hidden_root["profiles"][0]["tune_report"]["games"][0][
            "root_seed"
        ] = 20576
        cases["root|pair"] = hidden_root
        runner = copy.deepcopy(base)
        runner["profiles"][1]["tune_report"]["runner"]["sha256"] = "d" * 64
        cases["runner contract"] = runner
        for message, invalid in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(
                EvaluationError, message
            ):
                build_search_profile_selection(invalid)

    def test_selection_requires_tune_only_for_performance_eligible_profiles(self):
        value = calibration_input()
        value["profiles"][3]["benchmarks"][0]["p95_ms"] = 501.0
        value["profiles"][3]["benchmarks"][0]["max_ms"] = 510.0
        value["profiles"][3]["tune_report"] = None
        result = build_search_profile_selection(value)
        l3 = result["profiles"][3]
        self.assertFalse(l3["eligible"])
        self.assertEqual(l3["eligibility_reasons"], ["max_p95_ms"])
        self.assertIsNone(l3["tune"])
        missing = calibration_input()
        missing["profiles"][0]["tune_report"] = None
        with self.assertRaisesRegex(EvaluationError, "Tune report"):
            build_search_profile_selection(missing)

    def test_selection_file_is_atomic_and_rejects_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.json"
            output = root / "nested" / "selection.json"
            source.write_text(json.dumps(calibration_input()))
            result = select_search_profile_file(source, output)
            self.assertEqual(json.loads(output.read_text()), result)
            value = calibration_input()
            value["profiles"][0]["tune_report"]["evaluation_set"] = "Holdout"
            source.write_text(json.dumps(value))
            with self.assertRaisesRegex(EvaluationError, "Tune report set"):
                select_search_profile_file(source, output)
            self.assertEqual(json.loads(output.read_text()), result)

    def test_progress_line_reports_roots_games_elapsed_and_eta(self):
        output = io.StringIO()
        with redirect_stderr(output):
            _print_progress(2, 4, 10.0)
        self.assertEqual(
            output.getvalue(),
            "progress roots=2/4 games=4/8 elapsed=10.0s eta=10.0s\n",
        )


if __name__ == "__main__":
    unittest.main()

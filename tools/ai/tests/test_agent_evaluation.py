import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from tools.ai.evaluate_agent import _print_progress, evaluate_agent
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
            canonical_bytes=f"ismcts:v1\nprofile={token}\nfixture=v2",
        )
    result["ismcts:v1"] = policy(
        "ismcts:v1",
        "builtin_deterministic",
        canonical_bytes="ismcts:v1\nprofile=selected\nfixture=v2",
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
    candidate_torch = candidate["policy_kind"] == "torchscript_stochastic"
    opponent_torch = opponent["policy_kind"] == "torchscript_stochastic"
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
    root_start=30000,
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

candidate = config['policies'][arguments['--candidate']]
opponent = config['policies'][arguments['--opponent']]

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
                    if candidate_kind == 'torchscript_stochastic'
                    else None
                ),
                'inference_ns': (
                    [20 + seat]
                    if candidate_kind == 'torchscript_stochastic'
                    else None
                ),
                'decision_ns': [30 + seat],
                'opponent_information_state_ns': (
                    [40 + seat]
                    if opponent_kind == 'torchscript_stochastic'
                    else None
                ),
                'opponent_inference_ns': (
                    [50 + seat]
                    if opponent_kind == 'torchscript_stochastic'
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
                evaluation_set="tune",
                root_start=20000,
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
            ("root_seed", 30000.0),
            ("candidate_seat", False),
            ("winner", True),
            ("returns", [True, -1.0]),
            ("transcript", [[-1, 30000 % 4512], [False, 2], [1, 3]]),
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
                        "root_start": 30000,
                    },
                    "Tune/Holdout",
                ),
                (
                    {
                        "evaluation_set": "tune",
                        "candidate": "ismcts:v1",
                        "root_start": 20000,
                    },
                    "Validation",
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
                        "root_start": 30000,
                        "workers": 0,
                    },
                    "workers",
                ),
                (
                    {
                        "evaluation_set": "validation",
                        "candidate": "greedy:v1",
                        "root_start": 30000,
                        "workers": 25,
                    },
                    "workers",
                ),
                (
                    {
                        "evaluation_set": "validation",
                        "candidate": "greedy:v1",
                        "root_start": 30000,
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
                    reverse_delay_stop=20025,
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
                evaluation_set="tune",
                root_start=20000,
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
            [(root_seed, seat) for root_seed in range(20000, 20025) for seat in (0, 1)],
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
                invocation_log=str(log), fail_roots=[20002, 20003]
            )
            write_protocol_runner(runner, config)
            arguments = {
                "runner": runner,
                "candidate": "ismcts:l0",
                "candidate_id": None,
                "opponent": "uniform",
                "opponent_id": None,
                "evaluation_set": "tune",
                "root_start": 20000,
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
        self.assertEqual(invoked, set(range(20000, 20004)) - completed)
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
                "evaluation_set": "tune",
                "root_start": 20000,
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
                "root_start": 30000,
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
                    root_start=30000,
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
                "evaluation_set": "tune",
                "root_start": 20000,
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
                    value["payload"]["games"][0]["candidate_score"] = 0.0
                    shard.write_text(json.dumps(value))
                elif scenario == "out_of_range":
                    (scratch / "roots" / "root-00000000000000020001.json").write_bytes(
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
                root_start=20000,
                root_count=1,
                root_batch_size=1,
                workers=1,
                scratch_dir=root / "scratch",
            )
            self.assertEqual(json.loads(output.read_text()), report)
        self.assertEqual(report["evaluation_set"], "Tune")
        self.assertEqual(report["evaluation_roots"], [20000, 20000])
        self.assertEqual(report["candidate"]["kind"], "builtin_deterministic")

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

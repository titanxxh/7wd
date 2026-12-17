import argparse
import json
import os
import random
import shlex
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.rule_diff import CHANCE_SCOPE_REGISTRY_HASH, CppAdapter, PhpAdapter


class RuleDiffFailure(AssertionError):
    def __init__(self, component, pointer, php_value, cpp_value, step, phase, actor, chance_cursor=0):
        super().__init__(f"{component} differs at {pointer}")
        self.component = component
        self.pointer = pointer
        self.php_value = php_value
        self.cpp_value = cpp_value
        self.step = step
        self.phase = phase
        self.actor = actor
        self.chance_cursor = chance_cursor


class SeededPolicy:
    def __init__(self, seed, policy_seat):
        if policy_seat not in (0, 1):
            raise ValueError("policy_seat must be 0 or 1")
        self.policy_seat = policy_seat
        self.rng = [random.Random(seed), random.Random(seed + 1_000_003)]

    def stream(self, actor):
        if actor not in (0, 1):
            raise ValueError("seeded policy requires a player action")
        return self.rng[(actor - self.policy_seat) % 2]

    def choose(self, actor, actions):
        ordered = sorted(actions)
        if not ordered:
            raise ValueError("seeded policy requires a player action")
        return ordered[self.stream(actor).randrange(len(ordered))]


def _pointer_token(value):
    return str(value).replace("~", "~0").replace("/", "~1")


def first_difference(left, right, pointer=""):
    if type(left) is not type(right):
        return pointer or "/", left, right
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right), key=str):
            child = f"{pointer}/{_pointer_token(key)}"
            if key not in left:
                return child, "<missing>", right[key]
            if key not in right:
                return child, left[key], "<missing>"
            difference = first_difference(left[key], right[key], child)
            if difference is not None:
                return difference
        return None
    if isinstance(left, (list, tuple)):
        common = min(len(left), len(right))
        for index in range(common):
            difference = first_difference(left[index], right[index], f"{pointer}/{index}")
            if difference is not None:
                return difference
        if len(left) != len(right):
            index = common
            return f"{pointer}/{index}", left[index] if index < len(left) else "<missing>", right[index] if index < len(right) else "<missing>"
        return None
    if left != right:
        return pointer or "/", left, right
    return None


def _compare(component, php_value, cpp_value, step, phase, actor, chance_cursor):
    difference = first_difference(php_value, cpp_value)
    if difference is not None:
        pointer, left, right = difference
        raise RuleDiffFailure(component, pointer, left, right, step, phase, actor, chance_cursor)


def record_trace(root, seed, policy_seat, max_actions=512, *, checkpoint=None):
    php = PhpAdapter(root).start_recording(seed)
    policy = SeededPolicy(seed + 100000, policy_seat)
    history = []
    try:
        if checkpoint is not None:
            from tools.ai.ladder.diff_policy import choose, load_actor

            model = load_actor(checkpoint)
            cpp = CppAdapter().start(php.chance_tape)
        for _ in range(max_actions + 1):
            state = php.canonical_state()
            legal = php.legal_actions()
            if checkpoint is not None:
                where = (len(history), state["phase"], state["actor"], php.chance_cursor)
                _compare("chance_cursor", php.chance_cursor, cpp.chance_cursor, *where)
                _compare("state", state, cpp.canonical_state(), *where)
                _compare("legal_actions", sorted(legal), sorted(cpp.legal_actions()), *where)
            if state["terminal"]["reason"] != "ongoing":
                if legal:
                    raise RuntimeError("PHP terminal state exposes legal actions")
                return {
                    "chance_tape": list(php.chance_tape),
                    "history": history,
                    "terminal": state["terminal"],
                }
            if not legal:
                raise RuntimeError(
                    f"PHP nonterminal state exposes no legal actions at step={len(history)} "
                    f"phase={state['phase']} actor={state['actor']} history={history[-8:]}"
                )
            if len(history) == max_actions:
                break
            if checkpoint is None:
                action = policy.choose(state["actor"], legal)
                php.apply_action(action)
            else:
                _compare("actor", state["actor"], cpp.state.current_player(), *where)
                action = choose(model, cpp.state, policy.stream(state["actor"]))
                try:
                    cpp.apply_action(action, php.apply_action(action))
                except Exception as error:
                    raise RuleDiffFailure("transition", "/exception", None, str(error), *where) from error
            history.append(action)
        raise RuntimeError(f"PHP game exceeded {max_actions} actions")
    except RuleDiffFailure as failure:
        # A mismatch can prevent the actor from generating the rest of the trace.
        failure.recording = {"history": history, "chance_tape": list(php.chance_tape)}
        raise
    finally:
        php.close()


def replay_trace(root, seed, trace):
    php = PhpAdapter(root).start_replaying(seed, trace["chance_tape"])
    cpp = CppAdapter().start(trace["chance_tape"])
    history = trace["history"]
    try:
        for step in range(len(history) + 1):
            php_state = php.canonical_state()
            phase = php_state["phase"]
            actor = php_state["actor"]
            cursor = php.chance_cursor
            _compare("chance_cursor", cursor, cpp.chance_cursor, step, phase, actor, cursor)
            for player in range(2):
                try:
                    php_observation = php.observe(player)
                except Exception as error:
                    raise RuleDiffFailure(
                        f"php_observation:{player}",
                        "/exception",
                        str(error),
                        None,
                        step,
                        phase,
                        actor,
                        cursor,
                    ) from error
                try:
                    cpp_observation = cpp.observe(player)
                except Exception as error:
                    raise RuleDiffFailure(
                        f"cpp_observation:{player}",
                        "/exception",
                        None,
                        str(error),
                        step,
                        phase,
                        actor,
                        cursor,
                    ) from error
                _compare(
                    f"observation:{player}",
                    php_observation,
                    cpp_observation,
                    step,
                    phase,
                    actor,
                    cursor,
                )
            php_legal = sorted(php.legal_actions())
            cpp_legal = sorted(cpp.legal_actions())
            _compare("legal_actions", php_legal, cpp_legal, step, phase, actor, cursor)
            _compare("state", php_state, cpp.canonical_state(), step, phase, actor, cursor)
            if step == len(history):
                _compare("terminal", trace["terminal"], php_state["terminal"], step, phase, actor, cursor)
                _compare("chance_tape", len(trace["chance_tape"]), cursor, step, phase, actor, cursor)
                return {
                    "actions": len(history),
                    "chance_events": cursor,
                    "terminal": php_state["terminal"]["reason"],
                    "cpp_history": list(cpp.state.history()),
                }
            action = history[step]
            if action not in php_legal:
                raise RuleDiffFailure("recorded_action", "/", action, php_legal, step, phase, actor, cursor)
            try:
                events = php.apply_action(action)
                cpp.apply_action(action, events)
            except Exception as error:
                raise RuleDiffFailure("transition", "/exception", None, str(error), step, phase, actor, cursor) from error
    finally:
        php.close()


def write_failure_artifact(
    directory,
    *,
    seed,
    policy_seat,
    failure,
    chance_tape,
    chance_cursor,
    history,
    scope_registry_hash,
    checkpoint=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    command_parts = []
    if os.environ.get("PYTHONPATH"):
        command_parts.extend(["env", f"PYTHONPATH={os.environ['PYTHONPATH']}"])
    command_parts.extend(
        [sys.executable, "tools/ai/run_rule_diff.py", "--seed", str(seed), "--seat", str(policy_seat)]
    )
    if checkpoint is not None:
        command_parts.extend(["--checkpoint", str(checkpoint)])
    command = shlex.join(command_parts)
    payload = {
        "schema_version": 1,
        "seed": seed,
        "policy_seed": seed + 100000,
        "policy_seat": policy_seat,
        "step": failure.step,
        "phase": failure.phase,
        "actor": failure.actor,
        "component": failure.component,
        "json_pointer": failure.pointer,
        "php_value": failure.php_value,
        "cpp_value": failure.cpp_value,
        "chance_scope_registry_hash": scope_registry_hash,
        "chance_tape_prefix": chance_tape[:chance_cursor],
        "canonical_action_history": history[:failure.step],
        "replay_command": command,
    }
    path = directory / f"seed-{seed}-seat-{policy_seat}-step-{failure.step}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return path


def write_success_corpus(
    directory,
    *,
    seed,
    policy_seat,
    cpp_history,
    scope_registry_hash,
):
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "seed": seed,
        "policy_seed": seed + 100000,
        "policy_seat": policy_seat,
        "chance_scope_registry_sha256": scope_registry_hash,
        "cpp_history": cpp_history,
    }
    output = directory / f"seed-{seed}-seat-{policy_seat}.json"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=directory,
        suffix=".tmp",
        delete=False,
    ) as temporary:
        json.dump(payload, temporary, sort_keys=True, separators=(",", ":"))
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, output)
    return output


def run_case(root, seed, policy_seat, artifact_dir, corpus_dir=None, checkpoint=None):
    trace = None
    try:
        trace = record_trace(root, seed, policy_seat, checkpoint=checkpoint)
        result = replay_trace(root, seed, trace)
    except RuleDiffFailure as failure:
        if trace is None:
            trace = failure.recording
        path = write_failure_artifact(
            artifact_dir,
            seed=seed,
            policy_seat=policy_seat,
            failure=failure,
            chance_tape=trace["chance_tape"],
            chance_cursor=failure.chance_cursor,
            history=trace["history"],
            scope_registry_hash=CHANCE_SCOPE_REGISTRY_HASH,
            checkpoint=checkpoint,
        )
        raise RuntimeError(f"rule difference: {path}") from failure
    cpp_history = result.pop("cpp_history")
    if corpus_dir is not None:
        write_success_corpus(
            corpus_dir,
            seed=seed,
            policy_seat=policy_seat,
            cpp_history=cpp_history,
            scope_registry_hash=CHANCE_SCOPE_REGISTRY_HASH,
        )
    return {"seed": seed, "policy_seat": policy_seat, **result}


def _run_case(arguments):
    root, seed, policy_seat, artifact_dir, corpus_dir, checkpoint = arguments
    try:
        return run_case(
            Path(root),
            seed,
            policy_seat,
            Path(artifact_dir),
            None if corpus_dir is None else Path(corpus_dir),
            checkpoint,
        )
    except Exception as error:
        raise RuntimeError(f"seed={seed} seat={policy_seat}: {error}") from error


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--seed-end", type=int, default=10255)
    parser.add_argument("--seat", choices=("0", "1", "both"), default="both")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts/rule-diff")
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="sample this TorchScript actor in both seats")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("jobs must be positive")
    seeds = [args.seed] if args.seed is not None else list(range(args.seed_start, args.seed_end + 1))
    if not seeds or any(seed < 1 for seed in seeds):
        raise ValueError("seeds must be positive")
    seats = (0, 1) if args.seat == "both" else (int(args.seat),)
    cases = [
        (
            str(ROOT),
            seed,
            seat,
            str(args.artifact_dir),
            None if args.corpus_dir is None else str(args.corpus_dir),
            args.checkpoint,
        )
        for seed in seeds
        for seat in seats
    ]
    results = []
    if args.jobs == 1:
        for case in cases:
            results.append(_run_case(case))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(_run_case, case) for case in cases]
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(key=lambda result: (result["seed"], result["policy_seat"]))
    report = {"games": len(results), "results": results}
    if args.checkpoint is not None:
        report["checkpoint"] = str(args.checkpoint)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

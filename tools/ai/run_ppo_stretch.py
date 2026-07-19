import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from tools.ai.ppo.history import evaluated_history_policy


MILLION = 1_000_000
FINAL_TARGET = 50_000_000


class StretchError(RuntimeError):
    pass


@dataclass(frozen=True)
class CheckpointRecord:
    path: Path
    update: int
    decisions: int
    checkpoint_id: str
    manifest: dict


def _is_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def checkpoint_records(output):
    output = Path(output).resolve()
    records = []
    for path in sorted((output / "checkpoints").glob("update-*")):
        if not path.is_dir():
            continue
        records.append(_record_from_path(path))
    return records


def next_target(decisions):
    if not isinstance(decisions, int) or isinstance(decisions, bool) or decisions < 0:
        raise StretchError("decision count must be a non-negative integer")
    if decisions >= FINAL_TARGET:
        return FINAL_TARGET
    return min((decisions // MILLION + 1) * MILLION, FINAL_TARGET)


def runtime_python(python=None):
    return Path(os.path.abspath(os.fspath(python or sys.executable)))


def _record_from_path(path):
    path = Path(path).resolve()
    suffix = path.name.removeprefix("update-")
    if not suffix.isdigit() or path.name != f"update-{int(suffix):06d}":
        raise StretchError(f"invalid checkpoint directory: {path.name}")
    try:
        manifest = json.loads((path / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise StretchError(f"cannot read checkpoint manifest: {path}") from error
    update = int(suffix)
    decisions = manifest.get("current_policy_decisions")
    checkpoint_id = manifest.get("checkpoint_id")
    if manifest.get("update") != update:
        raise StretchError(f"checkpoint update mismatch: {path}")
    if not isinstance(decisions, int) or isinstance(decisions, bool) or decisions < 0:
        raise StretchError(f"checkpoint decisions are invalid: {path}")
    if not _is_digest(checkpoint_id):
        raise StretchError(f"checkpoint ID is invalid: {path}")
    return CheckpointRecord(path, update, decisions, checkpoint_id, manifest)


def history_contains(checkpoint, checkpoint_id):
    pool = checkpoint.manifest.get("history_pool", {})
    entries = list(pool.get("milestones", []))
    if pool.get("previous_champion") is not None:
        entries.append(pool["previous_champion"])
    return any(entry.get("checkpoint_id") == checkpoint_id for entry in entries)


def _write_state(output, state):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "stretch-state.json"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output,
        prefix=".stretch-state.json.",
        delete=False,
    ) as temporary:
        json.dump(state, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, target)


def load_or_initialize_state(
    output,
    training_root,
    build_dir,
    initial_checkpoint,
    initial_validation_report,
):
    output = Path(output).resolve()
    training_root = Path(training_root).resolve()
    build_dir = Path(build_dir).resolve()
    initial_checkpoint = Path(initial_checkpoint).resolve()
    initial_validation_report = Path(initial_validation_report).resolve()
    try:
        checkpoint_relative = initial_checkpoint.relative_to(output).as_posix()
        report_relative = initial_validation_report.relative_to(output).as_posix()
    except ValueError as error:
        raise StretchError("initial artifacts must be inside the output directory") from error
    initial = _record_from_path(initial_checkpoint)
    if not initial_validation_report.is_file():
        raise StretchError("initial Validation report is missing")
    configuration = {
        "training_root": str(training_root),
        "build_dir": str(build_dir),
        "output": str(output),
        "initial_checkpoint": checkpoint_relative,
        "initial_checkpoint_id": initial.checkpoint_id,
        "initial_validation_report": report_relative,
        "final_target": FINAL_TARGET,
    }
    state_path = output / "stretch-state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise StretchError("cannot read Stretch state") from error
        if state.get("version") != 1 or state.get("configuration") != configuration:
            raise StretchError("Stretch state configuration mismatch")
        return state
    state = {
        "version": 1,
        "configuration": configuration,
        "phase": "training",
        "segment_target": next_target(initial.decisions),
        "current_checkpoint": checkpoint_relative,
        "current_validation_report": report_relative,
        "milestones": [],
        "pruned_checkpoints": [],
    }
    _write_state(output, state)
    return state


def validate_parity(checkpoint, report):
    try:
        value = json.loads(Path(report).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise StretchError("cannot read parity report") from error
    valid = (
        value.get("checkpoint_id") == checkpoint.checkpoint_id
        and value.get("state_count") == 10_000
        and value.get("validation_roots") == [30000, 30255]
        and value.get("action_ordering_exact") is True
        and value.get("illegal_probability_mass") == 0.0
        and isinstance(value.get("max_probability_error"), (int, float))
        and value["max_probability_error"] <= 1e-6
        and isinstance(value.get("max_value_error"), (int, float))
        and value["max_value_error"] <= 1e-6
    )
    if not valid:
        raise StretchError("parity report does not match the milestone contract")


def validate_validation(output, checkpoint, report, policy_loader=None):
    arguments = {}
    if policy_loader is not None:
        arguments["policy_loader"] = policy_loader
    try:
        return evaluated_history_policy(
            checkpoint.path,
            report,
            output,
            **arguments,
        )
    except RuntimeError as error:
        raise StretchError(f"Validation report is invalid: {error}") from error


def run_checked(command, output, state, *, cwd=None, env=None):
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        state.update(
            {
                "phase": "failed",
                "failed_command": list(command),
                "returncode": error.returncode,
            }
        )
        _write_state(output, state)
        raise StretchError(
            f"Stretch command failed with exit code {error.returncode}"
        ) from error
    except OSError as error:
        state.update(
            {
                "phase": "failed",
                "failed_command": list(command),
                "returncode": None,
                "error": str(error),
            }
        )
        _write_state(output, state)
        raise StretchError(f"cannot start Stretch command: {error}") from error


def training_command(
    python,
    training_root,
    build_dir,
    output,
    target,
    milestone_checkpoint,
    validation_report,
    *,
    resume,
):
    training_root = Path(training_root).resolve()
    command = [
        str(Path(python)),
        str(training_root / "tools/ai/train_ppo.py"),
        "--target-decisions",
        str(target),
        "--build-dir",
        str(Path(build_dir).resolve()),
        "--output",
        str(Path(output).resolve()),
        "--resume",
        str(resume.path),
        "--torch-threads",
        "16",
    ]
    milestone = _record_from_path(milestone_checkpoint)
    if not history_contains(resume, milestone.checkpoint_id):
        command.extend(
            [
                "--add-evaluated-milestone",
                str(milestone.path),
                str(Path(validation_report).resolve()),
            ]
        )
    return command


def prune_segment(output, start_update, final, protected):
    output = Path(output).resolve()
    protected = {Path(path).resolve() for path in protected}
    removed = []
    for record in checkpoint_records(output):
        if (
            start_update < record.update < final.update
            and record.path.resolve() not in protected
        ):
            relative = record.path.relative_to(output).as_posix()
            shutil.rmtree(record.path)
            removed.append(relative)
    return removed


def _update_state(output, state, **changes):
    state.update(changes)
    for name in ("failed_command", "returncode", "error"):
        if state.get("phase") != "failed":
            state.pop(name, None)
    _write_state(output, state)
    progress = {
        name: state.get(name)
        for name in (
            "phase",
            "segment_target",
            "current_checkpoint",
            "candidate_checkpoint",
        )
        if name in state
    }
    print(json.dumps(progress, sort_keys=True), flush=True)


def _environment(training_root, build_dir):
    environment = os.environ.copy()
    paths = [
        str(training_root),
        str(build_dir / "open_spiel-build/python"),
        environment.get("PYTHONPATH", ""),
    ]
    environment["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def _evaluation_command(
    python,
    training_root,
    build_dir,
    checkpoint,
    report,
    mode,
):
    command = [
        str(python),
        str(training_root / "tools/ai/evaluate_ppo.py"),
        "--mode",
        mode,
        "--checkpoint",
        str(checkpoint.path),
        "--output",
        str(report),
        "--build-dir",
        str(build_dir),
    ]
    if mode == "parity":
        command.extend(["--state-count", "10000"])
    else:
        command.extend(
            [
                "--root-count",
                "256",
                "--opponent",
                "uniform",
                "--runner",
                str(build_dir / "duel_evaluation_runner"),
            ]
        )
    return command


def protected_paths(output, state, final):
    output = Path(output).resolve()
    relative_paths = [
        state["configuration"]["initial_checkpoint"],
        *state["milestones"],
    ]
    pool = final.manifest.get("history_pool", {})
    entries = list(pool.get("milestones", []))
    if pool.get("previous_champion") is not None:
        entries.append(pool["previous_champion"])
    relative_paths.extend(entry["relative_checkpoint"] for entry in entries)
    protected = {final.path.resolve()}
    for relative in relative_paths:
        path = (output / relative).resolve()
        if not path.is_relative_to(output):
            raise StretchError("protected checkpoint escapes the output directory")
        protected.add(path)
    return protected


def _latest_from(output, start):
    records = [
        record
        for record in checkpoint_records(output)
        if record.update >= start.update
    ]
    if not records or records[0].update != start.update:
        raise StretchError("current checkpoint is missing from the output directory")
    previous = records[0]
    for record in records[1:]:
        if record.update <= previous.update or record.decisions <= previous.decisions:
            raise StretchError("checkpoint counters are not strictly increasing")
        previous = record
    return records[-1]


def _run_locked(
    training_root,
    build_dir,
    output,
    initial_checkpoint,
    initial_validation_report,
    python,
):
    state = load_or_initialize_state(
        output,
        training_root,
        build_dir,
        initial_checkpoint,
        initial_validation_report,
    )
    environment = _environment(training_root, build_dir)
    while True:
        current = _record_from_path(output / state["current_checkpoint"])
        if current.decisions >= FINAL_TARGET:
            validate_parity(current, output / "milestone-50m-parity.json")
            validate_validation(
                output,
                current,
                output / state["current_validation_report"],
            )
            _update_state(
                output,
                state,
                phase="complete",
                segment_target=FINAL_TARGET,
            )
            return state
        target = next_target(current.decisions)
        _update_state(
            output,
            state,
            phase="training",
            segment_target=target,
        )
        resume = _latest_from(output, current)
        if resume.decisions < target:
            command = training_command(
                python,
                training_root,
                build_dir,
                output,
                target,
                current.path,
                output / state["current_validation_report"],
                resume=resume,
            )
            run_checked(
                command,
                output,
                state,
                cwd=training_root,
                env=environment,
            )
            resume = _latest_from(output, current)
        if resume.decisions < target:
            raise StretchError("training exited before the segment target")
        final = resume
        label = target // MILLION
        parity_report = output / f"milestone-{label}m-parity.json"
        _update_state(
            output,
            state,
            phase="parity",
            candidate_checkpoint=final.path.relative_to(output).as_posix(),
            parity_report=parity_report.relative_to(output).as_posix(),
        )
        if not parity_report.exists():
            run_checked(
                _evaluation_command(
                    python,
                    training_root,
                    build_dir,
                    final,
                    parity_report,
                    "parity",
                ),
                output,
                state,
                cwd=training_root,
                env=environment,
            )
        validate_parity(final, parity_report)
        validation_report = (
            output / f"milestone-{label}m-vs-uniform-validation.json"
        )
        _update_state(
            output,
            state,
            phase="validation",
            validation_report=validation_report.relative_to(output).as_posix(),
        )
        if not validation_report.exists():
            run_checked(
                _evaluation_command(
                    python,
                    training_root,
                    build_dir,
                    final,
                    validation_report,
                    "validation",
                ),
                output,
                state,
                cwd=training_root,
                env=environment,
            )
        validate_validation(output, final, validation_report)
        final_relative = final.path.relative_to(output).as_posix()
        milestones = list(state["milestones"])
        if final_relative not in milestones:
            milestones.append(final_relative)
        _update_state(
            output,
            state,
            phase="pruning",
            milestones=milestones,
        )
        removed = prune_segment(
            output,
            current.update,
            final,
            protected_paths(output, state, final),
        )
        _update_state(
            output,
            state,
            phase="training",
            current_checkpoint=final_relative,
            current_validation_report=validation_report.relative_to(output).as_posix(),
            segment_target=next_target(final.decisions),
            pruned_checkpoints=state["pruned_checkpoints"] + removed,
        )
        state.pop("candidate_checkpoint", None)
        state.pop("parity_report", None)
        state.pop("validation_report", None)
        _write_state(output, state)


def run_stretch(
    training_root,
    build_dir,
    output,
    initial_checkpoint,
    initial_validation_report,
    *,
    python=None,
):
    training_root = Path(training_root).resolve()
    build_dir = Path(build_dir).resolve()
    output = Path(output).resolve()
    initial_checkpoint = Path(initial_checkpoint).resolve()
    initial_validation_report = Path(initial_validation_report).resolve()
    python = runtime_python(python)
    required = (
        python,
        training_root / "tools/ai/train_ppo.py",
        training_root / "tools/ai/evaluate_ppo.py",
        build_dir / "open_spiel-build/python/pyspiel.so",
        build_dir / "duel_evaluation_runner",
    )
    if not all(path.is_file() for path in required):
        missing = [str(path) for path in required if not path.is_file()]
        raise StretchError(f"Stretch runtime is incomplete: {missing}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stretch.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise StretchError("another Stretch coordinator is running") from error
        try:
            return _run_locked(
                training_root,
                build_dir,
                output,
                initial_checkpoint,
                initial_validation_report,
                python,
            )
        except StretchError as error:
            state_path = output / "stretch-state.json"
            if state_path.exists():
                state = json.loads(state_path.read_text())
                if state.get("phase") != "failed":
                    state.update({"phase": "failed", "error": str(error)})
                    _write_state(output, state)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial-checkpoint", required=True, type=Path)
    parser.add_argument("--initial-validation-report", required=True, type=Path)
    arguments = parser.parse_args()
    run_stretch(
        arguments.training_root,
        arguments.build_dir,
        arguments.output,
        arguments.initial_checkpoint,
        arguments.initial_validation_report,
    )


if __name__ == "__main__":
    main()

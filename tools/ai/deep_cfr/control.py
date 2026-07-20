import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
import signal
import tempfile
import time
from pathlib import Path


CONTROL_VERSION = 1
CONTROL_STATUSES = {
    "running",
    "paused",
    "stop_after_cell",
    "idle",
}


class ControlError(RuntimeError):
    pass


def _state_path(root):
    return Path(root) / "control.json"


@contextmanager
def _locked(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "control.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield root
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _write_state(root, state):
    path = _state_path(root)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as temporary:
        json.dump(
            state,
            temporary,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def _read_state(root):
    try:
        state = json.loads(_state_path(root).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ControlError(f"cannot read control state: {error}") from error
    if (
        not isinstance(state, dict)
        or state.get("control_version") != CONTROL_VERSION
        or state.get("status") not in CONTROL_STATUSES
    ):
        raise ControlError("control state contract mismatch")
    return state


def _plan_id(root):
    try:
        plan = json.loads((Path(root) / "plan.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ControlError(f"cannot read run plan: {error}") from error
    run_id = plan.get("plan_id")
    if (
        not isinstance(run_id, str)
        or len(run_id) != 64
        or any(character not in "0123456789abcdef" for character in run_id)
    ):
        raise ControlError("run plan ID is invalid")
    return run_id


def _process_snapshot(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text[text.rfind(")") + 2 :].split()
        return {
            "state": fields[0],
            "start_time_ticks": int(fields[19]),
            "cpu_ticks": int(fields[11]) + int(fields[12]),
        }
    except (OSError, IndexError, ValueError) as error:
        raise ControlError(f"process {pid} is unavailable") from error


def _validate_process(root, state, allow_same_group):
    integer_fields = (
        "uid",
        "leader_pid",
        "leader_start_time_ticks",
        "pgid",
        "pause_count",
    )
    if (
        state.get("run_id") != _plan_id(root)
        or any(
            isinstance(state.get(name), bool)
            or not isinstance(state.get(name), int)
            or state[name] < 0
            for name in integer_fields
        )
        or state["uid"] != os.getuid()
        or state["leader_pid"] <= 1
        or state["leader_pid"] != state["pgid"]
    ):
        raise ControlError("control identity does not match the run")
    pid = state["leader_pid"]
    snapshot = _process_snapshot(pid)
    try:
        process_uid = os.stat(f"/proc/{pid}").st_uid
        pgid = os.getpgid(pid)
    except OSError as error:
        raise ControlError(f"process {pid} is unavailable") from error
    if (
        process_uid != state["uid"]
        or pgid != state["pgid"]
        or snapshot["start_time_ticks"]
        != state["leader_start_time_ticks"]
    ):
        raise ControlError("control process identity is stale")
    if not allow_same_group and os.getpgrp() == state["pgid"]:
        raise ControlError("control command belongs to the training group")
    paused = state.get("paused_wall_seconds")
    started = state.get("pause_started_monotonic")
    if (
        isinstance(paused, bool)
        or not isinstance(paused, (int, float))
        or not math.isfinite(paused)
        or paused < 0
        or (
            started is not None
            and (
                isinstance(started, bool)
                or not isinstance(started, (int, float))
                or not math.isfinite(started)
            )
        )
        or (state["status"] == "paused") != (started is not None)
        or not isinstance(state.get("stop_after_cell_requested"), bool)
    ):
        raise ControlError("control timing state is invalid")
    return snapshot


def _wait_for_process_state(pid, stopped):
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        state = _process_snapshot(pid)["state"]
        if (state in {"T", "t"}) == stopped:
            return
        time.sleep(0.01)
    raise ControlError("training process did not change signal state")


def ensure_training_process_group():
    pid = os.getpid()
    if os.getpgrp() != pid:
        try:
            os.setpgid(0, 0)
        except OSError as error:
            raise ControlError(
                "cannot create the training process group"
            ) from error
    if os.getpgrp() != pid:
        raise ControlError("training process is not its process-group leader")
    return pid


class TrainingControl:
    def __init__(self, root):
        self.root = Path(root)
        self.run_id = None

    def start(self, run_id):
        pid = ensure_training_process_group()
        if run_id != _plan_id(self.root):
            raise ControlError("control run ID does not match the plan")
        snapshot = _process_snapshot(pid)
        state = {
            "control_version": CONTROL_VERSION,
            "run_id": run_id,
            "uid": os.getuid(),
            "leader_pid": pid,
            "leader_start_time_ticks": snapshot["start_time_ticks"],
            "pgid": os.getpgrp(),
            "status": "running",
            "pause_started_monotonic": None,
            "paused_wall_seconds": 0.0,
            "pause_count": 0,
            "stop_after_cell_requested": False,
            "active_cell": None,
        }
        with _locked(self.root) as root:
            if _state_path(root).exists():
                previous = _read_state(root)
                if previous["status"] != "idle":
                    try:
                        _validate_process(root, previous, True)
                    except ControlError:
                        pass
                    else:
                        raise ControlError("training control is already active")
            _write_state(root, state)
        self.run_id = run_id
        return state

    def _current(self, root):
        state = _read_state(root)
        if (
            state.get("run_id") != self.run_id
            or state.get("leader_pid") != os.getpid()
        ):
            raise ControlError("training control identity changed")
        _validate_process(root, state, True)
        return state

    def set_active_cell(self, relative_path):
        with _locked(self.root) as root:
            state = self._current(root)
            state["active_cell"] = relative_path
            _write_state(root, state)

    def paused_seconds(self):
        with _locked(self.root) as root:
            state = self._current(root)
            paused = float(state["paused_wall_seconds"])
            if state["pause_started_monotonic"] is not None:
                paused += (
                    time.monotonic()
                    - state["pause_started_monotonic"]
                )
            return paused

    def stop_after_cell_requested(self):
        with _locked(self.root) as root:
            return bool(
                self._current(root)["stop_after_cell_requested"]
            )

    def finish(self):
        if self.run_id is None:
            return
        with _locked(self.root) as root:
            state = _read_state(root)
            if (
                state.get("run_id") == self.run_id
                and state.get("leader_pid") == os.getpid()
            ):
                state["status"] = "idle"
                state["pause_started_monotonic"] = None
                state["stop_after_cell_requested"] = False
                state["active_cell"] = None
                _write_state(root, state)
        self.run_id = None


def control_action(root, action):
    if action not in {
        "status",
        "pause",
        "resume",
        "stop-after-cell",
    }:
        raise ControlError(f"unknown control action: {action}")
    with _locked(root) as locked_root:
        try:
            state = _read_state(locked_root)
        except ControlError:
            if action == "status":
                status = (
                    "idle"
                    if not _state_path(locked_root).exists()
                    else "stale"
                )
                return {"status": status}
            raise ControlError("stale control state")
        if state["status"] == "idle":
            return state
        try:
            _validate_process(locked_root, state, False)
        except ControlError as error:
            if action == "status":
                stale = dict(state)
                stale["status"] = "stale"
                return stale
            raise ControlError(f"stale control state: {error}") from error
        if action == "status":
            return state
        if action == "pause":
            if state["status"] == "paused":
                return state
            state["status"] = "paused"
            state["pause_started_monotonic"] = time.monotonic()
            state["pause_count"] += 1
            _write_state(locked_root, state)
            try:
                os.killpg(state["pgid"], signal.SIGSTOP)
            except ProcessLookupError as error:
                raise ControlError("stale training process group") from error
            _wait_for_process_state(state["leader_pid"], True)
            return state
        if action == "resume":
            if state["status"] != "paused":
                return state
            state["paused_wall_seconds"] += (
                time.monotonic()
                - state["pause_started_monotonic"]
            )
            state["pause_started_monotonic"] = None
            state["status"] = (
                "stop_after_cell"
                if state["stop_after_cell_requested"]
                else "running"
            )
            _write_state(locked_root, state)
            try:
                os.killpg(state["pgid"], signal.SIGCONT)
            except ProcessLookupError as error:
                raise ControlError("stale training process group") from error
            _wait_for_process_state(state["leader_pid"], False)
            return state
        state["stop_after_cell_requested"] = True
        if state["status"] != "paused":
            state["status"] = "stop_after_cell"
        _write_state(locked_root, state)
        return state


def run_controlled_matrix(
    root,
    config,
    runtime,
    *,
    cell_runner=None,
    cell_loader=None,
):
    from tools.ai.deep_cfr.matrix import run_matrix

    return run_matrix(
        root,
        config,
        runtime,
        cell_runner=cell_runner,
        cell_loader=cell_loader,
        control=TrainingControl(root),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument(
        "action",
        choices=("status", "pause", "resume", "stop-after-cell"),
    )
    arguments = parser.parse_args()
    print(
        json.dumps(
            control_action(arguments.run_root, arguments.action),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

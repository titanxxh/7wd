"""Install the pinned V2 J4 u20 checkpoint for local play, read-only on the source.

J4 u20 is the Phase 3b-5-fix9 / 3b-5-eval9 promoted official champion
(``phase3-search/3b-5-fix9/runs/j404/u0020/state.pt``, V2-96-Aux-GatedResV T=4).
All three V2 J4 u20 opponents (G64, G32 and Bare) use this one file. It is
checked by SHA-256 and copied unchanged into the models directory.

Like ``install_v2_u81.py``, this script always exits 0 and records the outcome
in ``<checkpoint>.status.json``, so a problem only disables the V2 J4 u20
opponents. When the source is missing or differs but the installed copy still
has the pinned SHA-256, that copy stays in use.
"""
import argparse
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from install_s2_actor import InstallProblem, sha256, status_path, write_json_atomic

CHECKPOINT_SHA256 = "192dcf39fd532b5ccf0a74f63575b2f5cf317c7d20c6f6eb296962507f34352d"


def installed(output):
    try:
        return sha256(output) == CHECKPOINT_SHA256
    except OSError:
        return False


def install(source, output):
    if not source.is_file():
        raise InstallProblem(f"V2 J4 u20 checkpoint not found at {source}")
    source_sha = sha256(source)
    if source_sha != CHECKPOINT_SHA256:
        raise InstallProblem(f"V2 J4 u20 checkpoint SHA-256 is {source_sha}, expected {CHECKPOINT_SHA256}")
    if installed(output):
        return False
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if sha256(temporary) != CHECKPOINT_SHA256:
            raise InstallProblem(f"V2 J4 u20 checkpoint changed while it was copied from {source}")
        os.chmod(temporary, 0o444)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    status = {"checked_at": datetime.now(timezone.utc).isoformat()}
    try:
        copied = install(args.source, args.output)
        status |= {"ok": True, "checkpoint_sha256": CHECKPOINT_SHA256,
                   "source_verified_now": True, "installed_now": copied}
    except Exception as error:  # noqa: BLE001 - every failure is reported, none stops the table
        reason = str(error) if isinstance(error, InstallProblem) else f"{type(error).__name__}: {error}"
        if not isinstance(error, InstallProblem):
            traceback.print_exc()
        if installed(args.output):
            status |= {"ok": True, "checkpoint_sha256": CHECKPOINT_SHA256, "source_verified_now": False,
                       "note": f"{reason}; keeping the installed checkpoint with the pinned SHA-256"}
        else:
            status |= {"ok": False, "reason": reason}
    print(json.dumps({"policy": "v2-j4-u20", **status}, sort_keys=True), flush=True)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(status_path(args.output), status)
    except OSError as error:
        print(f"cannot record V2 J4 u20 status: {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()

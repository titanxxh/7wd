"""Install the formal S2 update 704 actor for local play, read-only on the source.

704 is where S2 passed its Development acceptance. It is served from the
training run's own TorchScript export (``artifacts/restart-s2/ppo-s2/actor-00704.ts``,
listed in ``artifacts/restart-s2/milestone.sha256``), not from a new export:
the file is checked by SHA-256 and copied unchanged into the models directory.

A problem with 704 must not stop the other opponents, so this script always
exits 0 and records the outcome in ``<actor>.status.json`` next to the actor.
The table reads that file and shows 704 as unavailable with the reason. When
the source is missing or differs but the installed copy still has the formal
SHA-256, that copy stays in use.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ACTOR_SHA256 = "3ca8d6fe1d4010a77531729afcba5183f9b0db73f8163f321f26742384ded07b"
UPDATE = 704


class InstallProblem(Exception):
    pass


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def status_path(output):
    return output.with_suffix(".status.json")


def write_json_atomic(path, value):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def installed(output):
    try:
        return sha256(output) == ACTOR_SHA256
    except OSError:
        return False


def install(source, output):
    if not source.is_file():
        raise InstallProblem(f"S2 update {UPDATE} actor not found at {source}")
    source_sha = sha256(source)
    if source_sha != ACTOR_SHA256:
        raise InstallProblem(f"S2 update {UPDATE} actor SHA-256 is {source_sha}, expected {ACTOR_SHA256}")
    if installed(output):
        return False
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if sha256(temporary) != ACTOR_SHA256:
            raise InstallProblem(f"S2 update {UPDATE} actor changed while it was copied from {source}")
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

    checked_at = datetime.now(timezone.utc).isoformat()
    try:
        copied = install(args.source, args.output)
        status = {"ok": True, "checked_at": checked_at, "actor_sha256": ACTOR_SHA256,
                  "source_verified_now": True, "installed_now": copied}
        print(json.dumps({"policy": f"s2-{UPDATE}", "update": UPDATE, **status}, sort_keys=True), flush=True)
    except Exception as error:  # noqa: BLE001 - every failure is reported, none stops the table
        reason = str(error) if isinstance(error, InstallProblem) else f"{type(error).__name__}: {error}"
        if not isinstance(error, InstallProblem):
            traceback.print_exc()
        if installed(args.output):
            status = {"ok": True, "checked_at": checked_at, "actor_sha256": ACTOR_SHA256,
                      "source_verified_now": False,
                      "note": f"{reason}; keeping the installed actor with the formal SHA-256"}
            print(f"S2 update {UPDATE}: {status['note']}", file=sys.stderr, flush=True)
        else:
            status = {"ok": False, "checked_at": checked_at, "reason": reason}
            print(f"S2 update {UPDATE} unavailable: {reason}", file=sys.stderr, flush=True)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(status_path(args.output), status)
    except OSError as error:
        print(f"cannot record S2 update {UPDATE} status: {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()

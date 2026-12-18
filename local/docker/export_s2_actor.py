"""Export the formal S2 update 602 actor for local play, read-only on the source.

The source checkpoint is opened read-only and verified by SHA-256 before use.
The TorchScript actor keeps the ladder's ``ladder_cpu_logits`` method and every
weight tensor is compared with the checkpoint after export. An existing export
is accepted only when it passes the same checks.

A problem with 602 must not stop the other opponents, so this script always
exits 0 and records the outcome in ``<actor>.status.json`` next to the actor.
The table reads that file and shows 602 as unavailable with the reason. When
the source is missing or changed but an actor verified against the formal
checkpoint is already present (its manifest names the formal SHA-256 and the
actor still has the SHA-256 recorded there), that actor stays in use.
"""
import argparse
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

SOURCE_SHA256 = "2b848e9e5a6e69c9630a1a00e96349dae742838f65ef86fefeb690861a812f6b"
UPDATE = 602
TRAIN_GAMES = 1541120


class ExportProblem(Exception):
    pass


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json_atomic(path, value):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def manifest_path(output):
    return output.with_suffix(".manifest.json")


def status_path(output):
    return output.with_suffix(".status.json")


def existing_verified_actor(output):
    """Return the manifest of an actor already verified against the formal checkpoint."""
    try:
        manifest = json.loads(manifest_path(output).read_text())
    except (OSError, ValueError):
        return None
    if (manifest.get("source_sha256") != SOURCE_SHA256
            or manifest.get("update") != UPDATE
            or manifest.get("train_games") != TRAIN_GAMES):
        return None
    try:
        if sha256(output) != manifest.get("actor_sha256"):
            return None
    except OSError:
        return None
    return manifest


def export(source, output):
    import torch
    from tools.ai.ladder.perspective import Learner
    from tools.ai.ladder.progress import save_actor

    torch.set_num_threads(1)
    if not source.is_file():
        raise ExportProblem(f"S2 update 602 checkpoint not found at {source}")
    source_sha = sha256(source)
    if source_sha != SOURCE_SHA256:
        raise ExportProblem(f"S2 checkpoint SHA-256 is {source_sha}, expected {SOURCE_SHA256}")
    state = torch.load(source, weights_only=True, map_location="cpu")
    row = state["row"]
    if row["update"] != UPDATE or row["train_games"] != TRAIN_GAMES:
        raise ExportProblem(f"S2 checkpoint row differs: update={row['update']} games={row['train_games']}")
    model = Learner().eval()
    model.load_state_dict(state["model"], strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    exported = False
    if not output.exists():
        save_actor(model, output)  # writes a temporary file, then renames it
        exported = True
    actor = torch.jit.load(str(output), map_location="cpu").eval()
    weights = actor.state_dict()
    if weights.keys() != state["model"].keys() or not all(
        torch.equal(value, weights[key]) for key, value in state["model"].items()
    ):
        raise ExportProblem(f"actor at {output} does not hold the S2 checkpoint weights; remove it to re-export")
    if not hasattr(actor, "ladder_cpu_logits"):
        raise ExportProblem(f"actor at {output} lacks ladder_cpu_logits; remove it to re-export")
    manifest = {
        "policy": "s2-602",
        "update": UPDATE,
        "train_games": TRAIN_GAMES,
        "source_sha256": source_sha,
        "actor_sha256": sha256(output),
        "torch": torch.__version__,
        "exported_now": exported,
    }
    write_json_atomic(manifest_path(output), manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checked_at = datetime.now(timezone.utc).isoformat()
    try:
        manifest = export(args.source, args.output)
        status = {"ok": True, "checked_at": checked_at, "actor_sha256": manifest["actor_sha256"],
                  "source_verified_now": True}
        print(json.dumps(manifest, sort_keys=True), flush=True)
    except Exception as error:  # noqa: BLE001 - every failure is reported, none stops the table
        reason = str(error) if isinstance(error, ExportProblem) else f"{type(error).__name__}: {error}"
        if not isinstance(error, ExportProblem):
            traceback.print_exc()
        kept = existing_verified_actor(args.output)
        if kept:
            status = {"ok": True, "checked_at": checked_at, "actor_sha256": kept["actor_sha256"],
                      "source_verified_now": False,
                      "note": f"{reason}; keeping the actor verified earlier against {SOURCE_SHA256}"}
            print(f"S2 update 602: {status['note']}", file=sys.stderr, flush=True)
        else:
            status = {"ok": False, "checked_at": checked_at, "reason": reason}
            print(f"S2 update 602 unavailable: {reason}", file=sys.stderr, flush=True)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(status_path(args.output), status)
    except OSError as error:
        print(f"cannot record S2 update 602 status: {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()

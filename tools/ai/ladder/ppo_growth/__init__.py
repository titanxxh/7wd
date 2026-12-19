"""Bounded follow-up to the S3b equal-time PPO checkpoint. No milestone writes."""

import os
from pathlib import Path

import torch

from ..perspective import Learner
from ..s3a import JOBS, check, check_weights, load_704, sha256
from ..s3b import ROOT as SOURCE
from ..s3b.measure import locked
from ..s3b.storage import check_files, check_steps, checkpoint, read

ROOT = Path("/out/ppo-1289")
BASE = 1289
END = 1417
OLD = SOURCE / "ppo"
NAME = "ppo-01289"
ACTOR = SOURCE / "review" / f"{NAME}.ts"
DIGEST = "0cce26f676ba06e79d863d8c6749fc3b5cfe8e95bd7db8aaeefb474f2d5b4d0b"
ARCHIVE = "c12aaf9cafb5dd107ca406338182b0e553f58d43b87ad2b4211bf85e3ad0774c"
FIRST = 2026124999840


def archive():
    manifest = SOURCE / "evidence.sha256"
    check(sha256(manifest) == ARCHIVE, "source evidence list changed")
    entries = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    hashes = {SOURCE / f: h for h, f in entries}
    check(len(hashes) == len(entries) and hashes[ACTOR] == DIGEST, "bad source manifest")
    return hashes


def origin():
    os.environ["DUEL_BOT_SERIAL"] = "1"
    check(os.sched_getaffinity(0) == set(range(20)) - {4, 14} and JOBS == 18,
          "expected the S3b CPU set")
    load_704()
    hashes = archive()
    for file in (SOURCE / "review/locked.json", OLD / "contract.json"):
        check(sha256(file) == hashes[file], "wrong PPO lineage")
    lock = locked()
    meta = lock["actors"][NAME]
    folder = checkpoint(OLD, BASE)
    row = read(folder / "step.json")
    check(lock["groups"]["equal_time"] == NAME and meta["sha256"] == DIGEST
          and meta["digest"] == hashes[folder / "step.json"]
          and all(meta[k] == row[k] for k in ("update", "arm", "elapsed_ns", "adam",
                                               "train_decisions", "train_games"))
          and (row["update"], row["arm"], row["adam"], row["train_games"],
               row["train_decisions"], row["next_seed"]) ==
          (BASE, "ppo", 274172, 3299840, 278025444, FIRST), "wrong 1289 endpoint")
    check_files(folder, row)
    return dict(row, digest=meta["digest"])


def frozen():
    row = origin()
    state = torch.load(checkpoint(OLD, BASE) / "state.pt", map_location="cpu", weights_only=True)
    check(all(row[k] == v for k, v in state["progress"].items()), "wrong saved progress")
    export = torch.jit.load(str(ACTOR), map_location="cpu").eval()
    check_weights(state["model"], export.state_dict())
    net = Learner()
    net.load_state_dict(state["model"])
    check_weights(net.state_dict(), state["model"])
    optimizer = torch.optim.Adam(net.parameters())
    optimizer.load_state_dict(state["optimizer"])
    check_steps(optimizer, row["adam"])
    return net.eval().requires_grad_(False).cuda()

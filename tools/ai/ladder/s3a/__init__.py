"""Frozen S3a evaluation. There is no optimizer or training entry point here."""

import hashlib
import json
from pathlib import Path

import torch

from .. import DEFAULT_RUN, S2_RUN
from ..evaluation import DOMAIN, FIRST_ROOT, ROOTS
from ..model import gb10_runtime
from ..opponents import REFERENCE_HASHES
from ..perspective import Learner
from ..progress import paired_gates, progress_rows, s1_milestone
from ..rollouts import _ladder


FROZEN = Path("/s2/resume-602-b3d8930/frozen-704")
ACTOR = "actor-00704.ts"
DIGEST = "3ca8d6fe1d4010a77531729afcba5183f9b0db73f8163f321f26742384ded07b"
ROOT = 2026421700000
WIDTHS = (192, 384, 512)
REFERENCE_ROOTS = 64
JOBS = 18
VERSION = "s3a-704-gumbel16"
STRATEGIST = "d4f42f90fc988a04"

# The read-only 704 acceptance board predates mixed hidden draft slots.
# Validate its historical opponents separately from any new matchup.
FROZEN_BOT_HASHES = {
    "Random": "554e49464f524d01",
    "Greedy": "a35b785804e78525",
    "OneStep": "770259415840d80e",
    "TunedGreedy": "ea6b0696d9072230",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def check_weights(expected, actual):
    check(expected.keys() == actual.keys(), "model keys changed")
    for k, x in expected.items():
        check(x.dtype == actual[k].dtype and torch.isfinite(x).all().item()
              and torch.equal(x, actual[k]), f"checkpoint differs at {k}")


def load_704(device="cuda"):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    device = torch.device(device)
    if device.type == "cuda":
        check(gb10_runtime(device), "expected the FP32 GB10 ladder runtime")
    check(_ladder.strategist_hash() == REFERENCE_HASHES["Strategist"] == STRATEGIST,
          "S3a requires the pinned Strategist v11")
    board = FROZEN / "scoreboard.jsonl"
    s1 = s1_milestone(DEFAULT_RUN, board, bot_hashes=FROZEN_BOT_HASHES)
    rows = [r for r in progress_rows(board, S2_RUN.name, "S2") if r["update"] == 704]
    check(all(paired_gates(rows, greedy_floor=s1.greedy_score).values())
          and all(r["opponent_bot_hash"] == FROZEN_BOT_HASHES.get(r["opponent"])
                  and r["domain"] == DOMAIN and r["first_root"] == FIRST_ROOT
                  and r["roots"] == ROOTS and r["candidate"] == str(S2_RUN / ACTOR)
                  and r["train_games"] == 1_802_240 for r in rows),
          "S2 milestone evidence changed")
    check(sha256(S2_RUN / ACTOR) == sha256(FROZEN / ACTOR) == DIGEST,
          "wrong 704 export")
    checkpoint = torch.load(FROZEN / "latest.pt", map_location="cpu", weights_only=True)
    row = checkpoint["row"]
    steps = checkpoint["optimizer"]["state"]
    check((row["update"], row["train_games"], row["train_decisions"])
          == (704, 1_802_240, 150_617_888) and len(steps) == 38
          and all(float(s["step"]) == 148_516 for s in steps.values()),
          "wrong 704 progress")
    exported = torch.jit.load(str(FROZEN / ACTOR), map_location="cpu").eval()
    weights = checkpoint["model"]
    check_weights(weights, torch.load(FROZEN / "history-00704.pt",
                                      map_location="cpu", weights_only=True))
    check_weights(weights, exported.state_dict())
    net = Learner()
    net.load_state_dict(weights)
    return net.requires_grad_(False).eval().to(device)

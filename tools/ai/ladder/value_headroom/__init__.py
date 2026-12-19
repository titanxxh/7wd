"""Bounded S3b diagnostics. No update path to a ladder actor or milestone."""

import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from ..layout.streams import mix
from ..ppo_growth import ACTOR, DIGEST, ROOT as PPO
from ..s3a import ACTOR as EARLY, DIGEST as EARLY_HASH, FROZEN, check, save, sha256

ROOT = Path("/out/value-headroom")
PILOT, SELF, ONE, STRONG, EXTRA = 2026423000100, 2026423100000, 2026423100512, 2026423100768, 2026423110000
COUNTS = {"pilot": 64, "self": 512, "one_step": 256, "strategist": 64, "extra": 16384}
FIRST = dict(zip(COUNTS, (PILOT, SELF, ONE, STRONG, EXTRA), strict=True))
MODEL_HASH = {
    "1289": DIGEST, "704": EARLY_HASH,
    "control": "b655cbc5255c82203d0e004a753c2a0119fe6281b5cd5d3efa3365a93487c8e5",
    "senate": "6215b9adacb3212b707b2b1c8ff25662f41eee57d3fe9f68ae16450be8a36e28",
}
MODELS = {"1289": ACTOR, "704": FROZEN / EARLY,
          **{a: PPO/a/"actor-01417.ts" for a in ("control", "senate")}}
REASONS = ("civilian", "political", "military", "science", "draw")
RESOLUTION = ("", "military", "science", "political", "civilian", "draw")
BOOT = 20261216


def read(file):
    return json.loads(file.read_text())


def write_npz(file, **arrays):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as dst:
        np.savez_compressed(dst, **arrays)
    tmp.replace(file)


def domains():
    """Half-open intervals only. Read the protocol definition, never held games."""
    text = Path("cpp/evaluation/protocol.h").read_text()
    body = text.split("EvaluationRootDomain(EvaluationSet set) {")[1].split("throw std::invalid_argument")[0]
    protocol = [(int(x), int(y)) for x,y in re.findall(r"return \{(\d+), (\d+)\};", body)]
    check(len(protocol) == 53 and all(lo < hi for lo, hi in protocol), "unexpected protocol")
    # Conservative supersets include the legacy layout, every S3 diagnostic
    # through PPO 1289, the shelved 16x experiment and the calibration rerun.
    previous = {
        "S1 pilots, S1/S2, PPO, S3b": (2026111600000, 2026221700000),
        "other pilots and layout": (2026221700000, 2026421700000),
        "S3a, S3b, political, student and growth": (2026421700000, 2026423000000),
        "growth preflight": (2026423000000, 2026423000004),
        "tuning": (2027121700000, 2**63),
    }
    held = [*protocol, *previous.values()]
    intervals = {}
    for name, lo in FIRST.items():
        hi = lo + COUNTS[name]
        check(all(hi <= a or b <= lo for a,b in held), f"seed overlap at {name}")
        intervals[name] = [lo, hi]
        held.append((lo, hi))
    return dict(new=intervals, protocol=protocol, prior=previous)


def stream(root, seat, decision, mode, k, channel):
    """A separate SplitMix64 key for every continuation, role and random source."""
    check(0 <= root < 2**42 and seat in (0, 1) and 0 <= decision < 1024
          and 0 <= mode < 8 and 0 <= k < 32 and 0 <= channel < 8, "invalid stream index")
    key = (root << 22) | (seat << 21) | (decision << 11) | (mode << 8) | (k << 3) | channel
    return mix(key)


def runtime():
    os.environ["DUEL_BOT_SERIAL"] = "1"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    from ..model import gb10_runtime
    check(gb10_runtime(torch.device("cuda")), "FP32 GB10 runtime required")


def exported(name, device="cuda"):
    file = MODELS[name]
    check(sha256(file) == MODEL_HASH[name], "model digest changed")
    actor = torch.jit.load(str(file), map_location=device).eval()
    for param in actor.parameters():
        param.requires_grad_(False)
    return actor


def require(stage):
    file = ROOT/f"step-{stage}.json"
    report = read(file)
    check(report["stage"] == stage and report["verified"] and report["models"] == MODEL_HASH,
          "unverified previous step")
    for name, digest in report["evidence"].items():
        check(sha256(ROOT/name) == digest, f"changed artifact {name}")
    return report


def complete(stage, files, **report):
    evidence = {str(f.relative_to(ROOT)): sha256(f) for f in files}
    save(ROOT/f"step-{stage}.json", dict(stage=stage, models=MODEL_HASH,
          verified=True, evidence=evidence, **report))

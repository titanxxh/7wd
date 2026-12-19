"""Prove the identity of the PPO endpoint and reproduce both search modes."""

from pathlib import Path

import pyspiel
import torch

from ..s3a import STRATEGIST, check, save, sha256
from ..s3a.audit import NetworkCheck, audit
from ..s3a.runner import Runner
from ..s3b.storage import read
from . import ACTOR, ARCHIVE, DIGEST, ROOT, frozen

VERSION = "s3b-ppo-1289-v1"
POLICIES = ("bare", "search", "political")
PILOT = 2026422900000


def runtime():
    folder = Path(__file__).parent
    files = [folder / "__init__.py", folder / "pilot.py"]
    files += [folder.parent / f for f in ("model.py", "perspective.py", "rollouts.py",
                                         "opponents.py", "s3a/runner.py", "s3a/audit.py",
                                         "political_reply/audit.py")]
    return dict(version=VERSION, actor=DIGEST, original=ARCHIVE, torch=str(torch.__version__),
                strategist=STRATEGIST, pyspiel=sha256(Path(pyspiel.__file__)),
                source={str(p.relative_to(folder.parent)): sha256(p) for p in files})


def verified():
    folder = ROOT / "pilot"
    data = read(folder / "result.json")
    check(data["runtime"] == runtime(), "online pilot changed")
    for mode in POLICIES:
        first = data["checks"][mode + "-0"]
        check(first["games"] == 64 and (first["bare_replayed"] == first["decisions"]
              if mode == "bare" else first["trajectory_sha256"] ==
              data["checks"][mode + "-1"]["trajectory_sha256"]), "pilot failed")
        for i in range(1 if mode == "bare" else 2):
            name = f"{mode}-{i}"
            check(first["trajectory_sha256"] == sha256(folder / name / "games.jsonl")
                  and read(folder / name / "audit.json") == data["checks"][name],
                  "pilot evidence changed")
    return sha256(folder / "result.json")


def run():
    runner = Runner(frozen())
    folder = ROOT / "pilot"
    folder.mkdir(parents=True, exist_ok=False)
    net = NetworkCheck(runner.device, ACTOR)
    deals = [(s, s % 2) for s in range(PILOT, PILOT + 64)]
    checks = {}
    for mode in POLICIES:
        pair = (mode, mode)
        for i in range(1 if mode == "bare" else 2):
            name = f"{mode}-{i}"
            path = folder / name
            runner.play(path, deals, 64, pair, audit=True, actor=DIGEST, version=VERSION)
            stats = audit(path, deals, pair, net, all_roots=True, actor=DIGEST, version=VERSION)
            check(stats.get("political_reply", 0) == stats.get("verified_political_reply", 0),
                  "unverified political proof")
            checks[name] = stats
            print(name, stats["decisions"], stats["max_export_errors"], flush=True)
    save(folder / "result.json", dict(runtime=runtime(), checks=checks))
    print("verified", verified(), flush=True)

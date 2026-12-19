"""Frozen FP32 pilot and speed gates. No training, checkpoint or seed selection."""

import json
from pathlib import Path

import pyspiel

from ..opponents import BOT_HASHES
from ..rollouts import _ladder
from ..s3a import DIGEST, JOBS, check, save, sha256
from ..s3a.audit import NetworkCheck, audit
from ..s3a.runner import Runner, games
from ..s3b.storage import load_since, meter
from . import ARMS, PILOT, RULES, VERSION, WIDTH


def identity():
    hashes = dict(zip(RULES.values(), _ladder.reply_opponent_hashes(), strict=True))
    check(all(hashes[name] == BOT_HASHES[name] for name in RULES.values()), "reference drift")
    return dict(version=VERSION, actor=DIGEST, bots=hashes, engine=sha256(Path(pyspiel.__file__)),
                width=WIDTH, jobs=JOBS)


def read(file):
    return json.loads(file.read_bytes())


def require(folder, flag):
    result = read(folder / "result.json")
    check(result["identity"] == identity() and result[flag] is True, f"missing {flag} evidence")
    return result


def complete(folder, **results):
    data = dict(identity=identity(), **results)
    save(folder / "result.json", data)
    return data


def pilot(offset, count):
    check(0 <= offset < offset+count <= 1728, "outside pilot")
    return [(seed, seed % 2) for seed in range(PILOT+offset, PILOT+offset+count)]


def verify(runner, root):
    folder = root / "verify"
    folder.mkdir(exist_ok=False)
    deals = pilot(0, 64)
    net = NetworkCheck(runner.device)
    reports = {}
    for policy in (*ARMS, "bare", "political_uncached"):
        repeats = 2 if policy in ARMS else 1
        for i in range(repeats):
            name = f"{policy}-{i}"
            path = folder / name
            mode = (policy, policy)
            version = ARMS.get(policy, VERSION)
            print("Verifying", name, flush=True)
            info = runner.play(path, deals, WIDTH, mode, audit=True, version=version)
            if i:
                check(info["trajectory_sha256"] == reports[policy+"-0"]["trajectory_sha256"],
                      "nondeterministic decision")
            if policy == "search" and (root / "checks/legacy").exists():
                check(info["trajectory_sha256"] == sha256(root / "checks/legacy/games.jsonl"),
                      "disabled mode changed the pre-patch decisions")
            report = audit(path, deals, mode, net, all_roots=True, version=version)
            reports[name] = report
            print(name, report["decisions"], report.get("verified_political_reply", 0),
                  report["max_export_errors"], flush=True)
            if policy == "bare":
                check(report["bare_replayed"] == report["decisions"], "bare replay incomplete")
    for on, off in zip(games(folder / "political-0"), games(folder / "political_uncached-0"),
                       strict=True):
        for g in (on, off):
            for row in g["rows"]:
                row.pop("replies", None)
        check(on == off, "cache changed a decision, target or simulation")
    return complete(folder, verified=True, reports=reports)


def speed_deals(i):
    check(i in (-1, 0, 1, 2), "wrong throughput batch")
    return pilot(64, 128) if i == -1 else pilot(192 + i * WIDTH, WIDTH)


def speed(runner, root):
    verified = require(root / "verify", "verified")
    folder = root / "speed"
    folder.mkdir(exist_ok=False)
    results = {}
    for policy, version in ARMS.items():
        mode = (policy, policy)
        service = Runner(runner.net, runner.jobs)
        output = folder / policy
        fast = service.play(output / "repeat", pilot(0, 64), WIDTH, mode, version=version)
        check(fast["trajectory_sha256"] == verified["reports"][policy+"-0"]["trajectory_sha256"],
              "fast path diverged")
        runs = []
        for i in (-1, 0, 1, 2):
            start = meter()
            info = service.play(output / str(i), speed_deals(i), WIDTH, mode, version=version)
            machine = load_since(start)
            item = {key: info[key] for key in ("trajectory_sha256", "elapsed_ns", "rows")}
            item["machine"] = machine
            save(output / str(i) / "meter.json", item)
            print(policy, i, info["games_per_second"], machine, flush=True)
            check(machine["foreign_cpu"] <= 4, "contended benchmark")
            runs.append(item)
        del service
        ns = sum(record["elapsed_ns"] for record in runs[1:])
        results[policy] = dict(rounds=runs, elapsed_ns=ns, games_per_second=1536e9 / ns)
        check(ns <= 307_200_000_000, "below the five game floor")
    return complete(folder, measured=True, reports=results)


def audit_speed(runner, root):
    folder = root / "speed"
    data = require(folder, "measured")
    net = NetworkCheck(runner.device)
    results = {}
    for policy, version in ARMS.items():
        total, reports = 0, []
        for i, row in zip((-1, 0, 1, 2), data["reports"][policy]["rounds"], strict=True):
            path = folder / policy / str(i)
            run = read(path / "run.json")
            check(run["width"] == WIDTH and run["jobs"] == JOBS and not run["audit"]
                  and row == read(path / "meter.json") and row["machine"]["foreign_cpu"] <= 4
                  and all(run[k] == row[k] for k in ("trajectory_sha256", "elapsed_ns", "rows")),
                  "unverified throughput")
            if i >= 0:
                total += row["elapsed_ns"]
            report = audit(path, speed_deals(i), (policy, policy), net, version=version)
            check(report.get("political_reply", 0) == report.get("verified_political_reply", 0),
                  "some proofs were not replayed")
            reports.append(report)
            print(policy, i, report["decisions"], report.get("political_reply", 0), flush=True)
        check(total == data["reports"][policy]["elapsed_ns"] <= 307_200_000_000, "timing gate")
        results[policy] = reports
    return complete(folder / "audit", passed=True, reports=results,
                    timing=sha256(folder / "result.json"))

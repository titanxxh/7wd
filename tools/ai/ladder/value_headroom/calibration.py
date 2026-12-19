"""Paired external diagnostics with one estimate and interval per populated stratum."""

import sys
import time

import numpy as np

from ..s3a import check, save, sha256
from . import BOOT, MODEL_HASH, REASONS, ROOT, complete, read, require
from .external import FOLDER, SOURCES, verify_collection
from .statistics import Bootstrap, REPEATS, calibration, estimates, interval, reliability

BACK = (15, 10, 5, 2)
CONTRASTS = (("1289","704"), ("control","1289"), ("senate","control"), ("senate","1289"))


def summary(data, selector, names, universe=None, full=True):
    idx = np.flatnonzero(selector)
    rows = dict(n=len(idx), games=len(np.unique(data["game"][idx])),
                groups=len(np.unique(data["cluster"][idx])), models={}, changes={})
    if not len(idx):
        return rows, {}
    boot = Bootstrap(data["cluster"][idx], universe)
    draws = {}
    for model in names:
        extra = {k:data[f"{model}_{k}"][idx] for k in ("nll","top1","top3") if f"{model}_{k}" in data}
        v, z = data[model+"_value"][idx], data["z"][idx]
        values = calibration(boot, v, z, extra, full)
        draws[model] = values
        rows["models"][model] = estimates(values)
    if len(names)>1:
        for a,b in CONTRASTS:
            rows["changes"][a+"-"+b] = estimates({k:draws[a][k]-draws[b][k] for k in draws[b]})
    return rows, draws


def health(data, offset, universe, end):
    """One value per losing game at each own-turn horizon, before making the move."""
    result = {}
    for k in BACK:
        ix = end & (data[offset] == k)
        result[str(k)], _ = summary(data, ix, MODEL_HASH, universe, full=False)
    return result


def analyze(source):
    start = time.monotonic()
    require(0)
    if source == "self":
        require(1)
    file = FOLDER/(source+".npz")
    frame = read(FOLDER/(source+".json"))
    with np.load(file) as ds:
        data = dict(ds)
    primary = data["primary"].astype(bool)
    groups = data["cluster"][primary]
    check(int(primary.sum()) == frame["summary"]["targets"] and
          len(np.unique(groups)) == frame["summary"]["groups"], "bad evaluation subset")
    select = lambda ix: summary(data, ix, MODEL_HASH, groups)[0]
    table = dict(source=source, metadata=frame["summary"], npz=sha256(file),
                 bootstrap=dict(replicates=REPEATS, seed=BOOT), overall=select(primary),
                 nonforced=select(primary & (data["options"]>1)))
    table["bins"] = {name: reliability(data[name+"_value"][primary], data["z"][primary])
                     for name in MODEL_HASH}
    by_seat, estimates_by_seat = {}, []
    for p in (0,1):
        report, draws = summary(data,primary & (data["seat"] == p),MODEL_HASH,groups)
        by_seat[str(p)] = report
        estimates_by_seat.append(draws)
    table["seat"] = by_seat
    left,right = estimates_by_seat
    table["seat_0_minus_1"] = {m:estimates({k:left[m][k] - right[m][k]
                                        for k in ("bias","value","outcome","mse")}) for m in MODEL_HASH}
    table["age"] = {str(a):select(primary & (data["age"] == a)) for a in range(4)}
    table["terminal"] = {}
    table["cells"] = []
    for j,reason in enumerate(REASONS):
        done = primary & (data["reason"] == j)
        lost = done & (data["z"] < 0)
        section = dict(all=select(done), loss=select(lost),
                       last_own=health(data,"last_own",groups,lost),
                       last_global=health(data,"last_global",groups,lost))
        in_ten, _ = summary(data, lost & (data["last_own"] <= 10), MODEL_HASH, groups, full=False)
        section["final_10"] = in_ten
        table["terminal"][reason] = section
        for a in range(4):
            for p in (0,1):
                filt = done & (data["age"] == a) & (data["seat"] == p)
                # Resample clusters represented in the stratum. These CIs are
                # descriptive. Cross-seat contrasts above share the full draws.
                cell, _ = summary(data, filt, MODEL_HASH)
                table["cells"].append(dict(age=a, seat=p, reason=reason, **cell))
    check(sum(cell["n"] for cell in table["cells"]) == primary.sum(), "strata do not cover decisions")
    if source in ("one_step", "strategist"):
        table["rival_turns"] = select(~primary)
        outcomes = np.array([data["z"][np.flatnonzero((data["game"]==j) & primary)[0]]
                             for j in range(len(frame["index"]))])
        ids = [x["cluster"] for x in frame["index"]]
        boot = Bootstrap(ids)
        w, d, loss, avg = boot.means(outcomes == 1, outcomes == 0, outcomes == -1, (1+outcomes)/2)
        table["games"] = dict(wins=int((outcomes==1).sum()),draws=int((outcomes==0).sum()),
                              lost=int((outcomes==-1).sum()),score=interval(avg),
                              fractions=estimates(dict(wins=w,draws=d,lost=loss)))
    table["seconds"] = time.monotonic()-start
    out = FOLDER/(source+"-metrics.json")
    save(out,table)
    print(source, table["metadata"], table["seconds"], flush=True)


def finalize():
    require(0)
    seal = verify_collection("external")
    strata = read(FOLDER/"strata.json")
    check(strata["sha256"] == sha256(FOLDER/"strata.csv") and
          set(strata["coverage"]) == set(SOURCES), "missing stratum audit")
    files = [seal, ROOT/"step-0.json", FOLDER/"bga-probe.npz",
             FOLDER/"strata.json", FOLDER/"strata.csv"]
    files.extend(ROOT/"games"/(g+".jsonl.gz") for g in SOURCES[1:])
    records = {}
    for group, total in zip(SOURCES,(277,512,128), strict=True):
        npz, idx, metrics = [FOLDER/(group+s) for s in (".npz",".json","-metrics.json")]
        table = read(metrics)
        h = table["metadata"]
        check(h["games"] == total and h == read(idx)["summary"] and table["npz"] == sha256(npz)
              and h["max_error"]<=.0005 and table["overall"]["n"]==h["targets"],
              "calibration files changed")
        records[group] = dict(summary=h, overall=table["overall"]["models"]["1289"],
                              seats=table["seat_0_minus_1"]["1289"])
        files.extend((npz,idx,metrics))
    complete(1, files, sources=records, resamples=REPEATS, seed=BOOT)
    print("sealed", ROOT/"step-1.json")


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        finalize()
    else:
        check(sys.argv[1] in (*SOURCES,"self"), "unknown calibration group")
        analyze(sys.argv[1])

"""Pre-specified, deal-clustered comparisons, only after both full replay audits."""

from collections import Counter, defaultdict

import numpy as np

from .audit import check
from .experiment import (check_pairs, digest, openings, read, verified_games, write)
from .runtime import OUTPUT
from .streams import QUOTA, REPEATS, TOPICS


REASONS = ("invalid", "military", "science", "political", "civilian", "draw")
N_BOOT = 10_000
BOOT_SEED = 20261216


def outcome(game):
    t = game["terminal"]
    return REASONS[t["reason"]] + "." + {0: "loss", 0.5: "draw", 1: "win"}[t["points"]]


def bootstrap(deltas):
    """One row per stratum, one column per root, with all repetitions kept together."""
    if deltas.shape != (8, QUOTA):
        raise ValueError("bootstrap expects eight complete strata")
    indices = np.random.default_rng(BOOT_SEED).integers(QUOTA, size=(N_BOOT, 8, QUOTA))
    return deltas[np.arange(8)[:, None], indices].mean(2)


def arm_stats(entries, side):
    games = [(record, pair[side]) for record, pairs in entries for pair in pairs]
    counts = Counter(outcome(game) for _, game in games)
    events = Counter()
    changes = Counter()
    by_subtype = defaultdict(Counter)
    for row, game in games:
        d = game["details"]
        for key in ("early", "taken", "goal"):
            events[key] += int(d[key])
        for key in ("coins", "rival_coins", "military", "conflict_delta"):
            changes[key] += d[key]
        for role, s in (("own", row["seat"]), ("rival", 1-row["seat"])):
            events[f"{role}_has_pick"] += d["picks"][s] > 0
            for name, peak in zip(("symbols", "halls"), d["peaks"][s]):
                for threshold in (4, 5):
                    events[f"{role}_{name}_{threshold}"] += peak >= threshold
        if "first" in d and d["taken"]:
            subtype = next(c["subtype"] for c in row["choices"] if c["action"] == game["first"])
            for op in ("target", "other", "skip", "conspire", "none"):
                events[f"first_{op}"] += d["first"] == op
            for key in ("held_first", "tied_to_ours", "theirs_to_tied", "theirs_to_ours"):
                events[key] += d[key]
            by_subtype[subtype][d["first"]] += 1
            by_subtype[subtype]["held_first"] += d["held_first"]
            by_subtype[subtype]["taken"] += 1
    wdl = {k: {w: counts[f"{k}.{w}"] for w in ("win", "draw", "loss")}
           for k in REASONS[1:]}
    totals = {k: sum(d[k] for d in wdl.values()) for k in ("win", "draw", "loss")}
    n = len(games)
    check(sum(totals.values()) == n, "terminal totals")
    return dict(games=n, score=(totals["win"] + totals["draw"]/2) / n, outcomes=wdl,
                totals=totals, events=events, immediate_mean={k: v/n for k, v in changes.items()},
                senator_execution=by_subtype)


def compare(entries, ci, screened):
    baseline, assigned = (arm_stats(entries, i) for i in range(2))
    transitions = defaultdict(Counter)
    changed = better = worse = 0
    for _, pairs in entries:
        for a, b in pairs:
            transitions[outcome(a)][outcome(b)] += 1
            changed += a["first"] != b["first"]
            better += b["terminal"]["points"] > a["terminal"]["points"]
            worse += b["terminal"]["points"] < a["terminal"]["points"]
    n = baseline["games"]
    check(n == assigned["events"]["taken"] and n - changed == baseline["events"]["taken"],
          "treatment compliance mismatch")
    return dict(roots=len(entries), screened=screened, coverage=len(entries)/screened,
                pairs=n, changed=changed, changed_rate=changed/n, better=better, worse=worse,
                same_result=n-better-worse, mean_mass=sum(r["mass"] for r, _ in entries)/len(entries),
                delta=assigned["score"]-baseline["score"], ci95=ci,
                baseline=baseline, assigned=assigned, transitions=transitions)


def topic_summary(topic):
    locked = openings(topic)
    coverage = {r["group"]: r for r in read("coverage.json")}
    entries = []
    blocks, checks = [], []
    audit = read(f"checks/{topic}.json")
    for r in locked:
        games = verified_games(topic, r)
        checks.append(check_pairs(r, games))
        pairs = list(zip(games[::2], games[1::2], strict=True))
        values = [b["terminal"]["points"] - a["terminal"]["points"] for a, b in pairs]
        blocks.append(dict(root=r["root"], group=r["group"], pair_deltas=values,
                           delta=sum(values)/REPEATS))
        entries.append((r, pairs))
    check(sum(checks) == audit["identical_pairs"], "equal-hand count mismatch")
    write(f"{topic}-paired-deltas.json", blocks)
    matrix = np.array([r["delta"] for r in blocks]).reshape(8, QUOTA)
    boot = bootstrap(matrix)
    groups = [r["group"] for r in locked[::QUOTA]]

    def select(indices):
        subset = [entry for i in indices for entry in entries[i*QUOTA:(i+1)*QUOTA]]
        selected = [groups[i] for i in indices]
        check([r["group"] for r, _ in subset] == [j for j in selected for _ in range(QUOTA)],
              "out-of-order stratum")
        ci = np.quantile(boot[:, indices].mean(1), [.025, .975]).tolist()
        result = compare(subset, ci, sum(coverage[j]["screened"] for j in selected))
        check(matrix[indices].mean() == result["delta"], "macro/micro summary disagreement")
        return result

    strata = {}
    for i, group in enumerate(groups):
        strata[str(group)] = {**coverage[group], **select([i])}
    breakdown = {}
    for field in ("opponent", "age", "seat"):
        labels = [r[field] for r in locked[::QUOTA]]
        breakdown[field] = {str(v): select([i for i, label in enumerate(labels) if label == v])
                            for v in sorted(set(labels))}
    total = select(list(range(8)))
    return dict(total=total, strata=strata, breakdown=breakdown, audit=audit)


def report():
    # Never expose even a provisional effect based on a completed subset.
    for topic in TOPICS:
        proof = read(f"checks/{topic}.json")
        check(proof["verified"] == 4096 and proof["pairs"] == 2048 and
              proof["trajectories"] == digest(OUTPUT/f"{topic}.json") and
              proof["receipts"] == digest(OUTPUT/f"checks/{topic}-replays.json"),
              "both questions require complete verified traces")
    results = {topic: topic_summary(topic) for topic in TOPICS}
    write("summary.json", dict(bootstrap=dict(draws=N_BOOT, seed=BOOT_SEED), **results))
    for topic, trial in results.items():
        for name, row in (("overall", trial["total"]), *trial["breakdown"]["opponent"].items()):
            print(topic, name, row["roots"], row["baseline"]["score"], row["assigned"]["score"],
                  row["delta"], row["ci95"], "changed", row["changed"])

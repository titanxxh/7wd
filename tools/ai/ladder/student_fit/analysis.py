"""Fixed endpoints and predeclared paired comparisons. The unit of resampling is a deal."""

import numpy as np

from ..s3a import check
from ..s3b import storage
from . import ARMS, MAX_MSE_COST, REPEATS, SPLITS, STEPS, check_file
from .defense import CONDITIONS, OPPONENTS
from .metrics import contributions
from .scores import CURVE, FIELDS, SCOPES, STATS, score_dir, tag

DRAWS = 10_000
SEED = 20261216
BASE = "704"
FULL, VALUE, AUX, POLICY = ARMS
COMPARISONS = {
    "primary": (FULL, VALUE, "ce"),
    "baseline": (BASE, VALUE, "ce"),
    "value_cost": (VALUE, FULL, "mse"),
    "auxiliary": (FULL, AUX, "ce"),
    "auxiliary_without_value": (VALUE, POLICY, "ce"),
    "value_without_auxiliary": (AUX, POLICY, "ce"),
}


def bootstrap(groups, scores, draws=DRAWS):
    """One common draw for every metric. Retain zero-count games in every stratum."""
    check(len(groups) == len(scores) and np.isfinite(scores).all(), "invalid game matrix")
    rng = np.random.default_rng(SEED)
    totals = np.zeros((draws, scores.shape[1]), dtype=np.float64)
    for group in np.unique(groups):
        block = scores[groups == group]
        n = len(block)
        samples = rng.integers(n, size=(draws, n))
        samples += np.arange(draws)[:, None] * n
        weights = np.bincount(samples.ravel(), minlength=n*draws).reshape(draws, n)
        totals += weights.astype(np.float64) @ block
        del weights, samples
    return totals


def pair_intervals(groups, comparisons, draws=DRAWS):
    columns = []
    results = {}
    for key, (n, delta) in comparisons.items():
        check(delta.shape == (len(groups), REPEATS) and (n >= 0).all()
              and not np.any(delta[n == 0]), "unpaired game rows")
        columns.extend([n, delta.mean(1)])
        results[key] = dict(games=int(np.count_nonzero(n)), rows=int(n.sum()))
    totals = bootstrap(groups, np.column_stack(columns), draws)
    for j, (key, (n, delta)) in enumerate(comparisons.items()):
        denom, numer = totals[:, j*2:j*2+2].T
        info = results[key]
        info["empty"] = int(np.count_nonzero(denom == 0))
        if info["games"] < 2 or info["empty"]:
            continue
        points = delta.sum(0) / n.sum()
        info.update(repeats=points.tolist(), mean=float(points.mean()),
                    ci95=np.quantile(numer/denom, [.025, .975]).tolist())
    return results


def decision(intervals):
    primary, gain, mse = [intervals["search/" + k] for k in ("primary", "baseline", "value_cost")]

    def positive(key):
        entry = intervals[key]
        return "ci95" in entry and entry["ci95"][0] > 0

    retained = {}
    for arm in ARMS:
        teacher, student = [f"all/F/{k}-704" for k in ("target", arm)]
        retained[arm] = (positive(teacher) and positive(student)
                         if all("ci95" in intervals[k] for k in (teacher, student)) else None)
    f, h = [intervals[f"all/{k}/{VALUE}-704"] for k in ("F", "H")]
    decline = ((f["ci95"][1] < 0 or h["ci95"][0] > 0)
               if "ci95" in f and "ci95" in h else None)
    checks = dict(primary=positive("search/primary"), gain=positive("search/baseline"),
                  cost="ci95" in mse and mse["ci95"][1] <= MAX_MSE_COST,
                  all_positive="repeats" in primary and min(primary["repeats"]) > 0)
    return dict(checks=checks, defense_retained=retained, defense_declined=decline,
                recommend_review=all(checks.values()) and decline is not True)


def load_games(split, review_id):
    first, batches, games = SPLITS[split]
    blocks = []
    for i in range(1, batches+1):
        dest = score_dir(split, i)
        info = storage.read(dest / "report.json")
        check(info["review"] == review_id and info["fields"] == list(FIELDS)
              and info["rules"] == list(CONDITIONS), "wrong score pack")
        check_file(dest / "games.npz", info["games"])
        with np.load(dest / "games.npz", allow_pickle=False) as pack:
            blocks.append(dict(pack))
    check(all(b.keys() == blocks[0].keys() for b in blocks), "incomplete endpoint curves")
    result = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    check(np.array_equal(result["seed"], np.arange(first, first+batches*games))
          and np.array_equal(result["shard"], np.repeat(np.arange(1, batches+1), games))
          and np.array_equal(result["rows"], sum(result[g] for g in SCOPES[:3])),
          "incomplete or misassigned games")
    return result


def root_summary(data, key, endpoint=True):
    sums = data[key].sum(0)
    result = {}
    for name in SCOPES:
        count = int(data[name].sum())
        stats = {k: sums[FIELDS.index(name + "_" + k)] / count for k in STATS} if count else {}
        result[name] = dict(count=count, **stats)
    if endpoint:
        count = result["search"]["count"]
        result["composition"] = contributions(
            data[BASE][:, FIELDS.index("search_ce")].sum()/count,
            sums[FIELDS.index("c01")]/count, sums[FIELDS.index("c10")]/count,
            result["search"]["ce"])
    return result


def political_summary(data, keep, labels):
    result = {}
    for sample, fields in (("defense", ("F", "H")), ("high", ("recruit", "discard"))):
        counts = data[sample][keep]
        rows = int(counts.sum())
        item = dict(games=int(np.count_nonzero(counts)), rows=rows)
        if sample == "defense":
            for fld in fields:
                item[fld] = {k: int(data[k][keep].sum()) for k in
                             (fld, "covered_" + fld, "any_" + fld)}
        if rows:
            item["means"] = {key: {k: float(data[key][keep, CONDITIONS.index(k)-len(CONDITIONS)].sum()/rows)
                                   for k in fields} for key in labels}
        result[sample] = item
    return result


def differences(data, subsets):
    def metric(who, k):
        column = CONDITIONS.index(k)-len(CONDITIONS) if k in CONDITIONS else FIELDS.index(k)
        if who in (BASE, "target"):
            return np.broadcast_to(data[who][:, column, None], (len(data["seed"]), REPEATS))
        return np.column_stack([data[tag(who, r)][:, column] for r in range(REPEATS)])

    comparisons = {}
    for scope in ("search", "novel"):
        for name, (a, b, k) in COMPARISONS.items():
            field = scope + "_" + k
            comparisons[f"{scope}/{name}"] = (data[scope], metric(a, field)-metric(b, field))
        for arm in ARMS:
            key = scope + "_ce"
            comparisons[f"{scope}/704-{arm}"] = (data[scope], metric(BASE, key)-metric(arm, key))
    for name, keep in subsets.items():
        for k in ("F", "H"):
            for a, b in [(who, BASE) for who in ("target", *ARMS)] + [(VALUE, FULL)]:
                comparisons[f"{name}/{k}/{a}-{b}"] = (
                    data["defense"]*keep, (metric(a, k)-metric(b, k))*keep[:, None])
    groups = data["shard"]*len(OPPONENTS) + data["opponent"]
    check(len(np.unique(groups)) == 4*len(OPPONENTS), "incomplete held strata")
    return pair_intervals(groups, comparisons)


def summarize(data, split):
    opp = data["opponent"]
    subsets = dict(all=np.ones(len(opp), dtype=bool), self=opp == OPPONENTS.index("self"),
                   rule=opp < OPPONENTS.index("self"), history=opp == OPPONENTS.index("history"))
    check((subsets["self"].astype(int)+subsets["rule"]+subsets["history"] == 1).all(),
          "overlap in opponent families")
    totals = {BASE: root_summary(data, BASE)}
    curves = {}
    final = [BASE, "prior", "target"]
    for arm in ARMS:
        for r in range(REPEATS):
            key = tag(arm, r)
            totals[key] = root_summary(data, key)
            final.append(key)
            if split == "held":
                curves[key] = {0: totals[BASE]}
                for t in CURVE:
                    curves[key][t] = root_summary(data, tag(arm, r, t), endpoint=t == STEPS)
    record = dict(games=len(opp), rows=int(data["rows"].sum()), totals=totals,
                  opponents={k: int((opp == i).sum()) for i, k in enumerate(OPPONENTS)},
                  politics={k: political_summary(data, mask, final) for k, mask in subsets.items()})
    if split == "held":
        record["curves"] = curves
        record["intervals"] = differences(data, subsets)
        record["decision"] = decision(record["intervals"])
    return record

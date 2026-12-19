"""Extract only old diagnostic prefixes on the host, outside the CUDA harness.

Run from the repository root. Original files are checksum-verified, read only
and never used to choose new Development questions or a search policy.
"""

from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path


BASE = Path("artifacts/restart-s3")
OLD = BASE / "diagnosis-politics"
OUT = Path(os.environ.get("DUEL_DGX_OUTPUT_DIR", BASE / "political-reply")) / "checks/diagnostic-prefixes.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def old_questions():
    for name in ("Greedy", "OneStep"):
        record = read(OLD / f"opportunities-{name}.json")
        source = BASE.parent / f"restart-s2/ppo-s2/evaluations/00704-{name}.jsonl.gz"
        if record["source"] != digest(source):
            raise ValueError("changed 704 reference")
        with gzip.open(source) as data:
            tapes = {(g["root_seed"], g["candidate_seat"]): g["transcript"]
                     for g in map(json.loads, data)}
        for q in record["cases"]:
            prefix = tapes[q["seed"], q["seat"]][:q["j"]]
            yield dict(seed=q["seed"], seat=q["seat"], index=q["j"], legal=q["legal"],
                       mode=name, danger=q["bad"], safe=[item[0] for item in q["lines"]],
                       prefix=prefix)


def selfplay():
    for path in sorted((OLD / "training-counter").glob("*.json")):
        sample = read(path)
        u = sample["u"]
        labels = read(OLD / f"training-lines/{u}.json")
        folder = BASE / f"s3b/search/{u:05d}"
        step = read(folder / "step.json")
        if not (labels["source"] == sample["source"] == step["files"]["games.jsonl"]
                == digest(folder / "games.jsonl")):
            raise ValueError("changed S3b sample")
        cases = {(q["seed"], q["pos"]): q for q in labels["cases"]}
        selected = defaultdict(list)
        for q in sample["rows"]:
            if q["kind"] == "search":
                selected[q["seed"]].append(q)
        with (folder / "games.jsonl").open("rb") as f:
            for seed, raw in enumerate(f, step["first_seed"]):
                if seed not in selected:
                    continue
                g = json.loads(raw)
                for q in selected.pop(seed):
                    index, seat = q["pos"], q["seat"]
                    label = cases[seed, index]
                    tape = g["transcript"]
                    if not (seed == g["root_seed"] and g["opponent"] == "self"
                            and tape[index] == [seat, q["action"]] and label["risk_chosen"]
                            and label["risk_lines"][str(q["action"])] == q["options"]):
                        raise ValueError("wrong self-play prefix")
                    row = g["rows"][sum(p >= 0 for p, _ in tape[:index])]
                    if row["action"] != q["action"]:
                        raise ValueError("misaligned learner decision")
                    yield dict(seed=seed, seat=seat, index=index, mode="self", update=u,
                               legal=row["legal"], action=q["action"], prefix=tape[:index],
                               safe=label["good_lines"], danger={q["action"]: q["options"]})
        if selected:
            raise ValueError("missing self-play prefix")


if __name__ == "__main__":
    old, sample = list(old_questions()), list(selfplay())
    if len(old) != 138 or len(sample) != 527:
        raise ValueError("incomplete legacy diagnostics")
    OUT.parent.mkdir(exist_ok=True, parents=True)
    content = json.dumps(dict(old=old, sample=sample), sort_keys=True) + "\n"
    if not OUT.exists():
        with OUT.open("x") as f:
            f.write(content)
    if OUT.read_text() != content:
        raise ValueError("changed diagnostic input")
    print(OUT, len(old), len(sample), digest(OUT))

"""Old questions are secondary diagnostics and have no gate or selection role."""

from collections import Counter
from statistics import mean

from ..s3a import check, save, sha256
from ..s3a.audit import NetworkCheck
from ..s3a.diagnosis import REPEATS, aggregate, probe, questions
from . import ARMS, WIDTH
from .probes import checked_decisions, paired
from .questions import restore_question
from .stages import complete, read, require


def fixed(runner, path):
    path.mkdir(exist_ok=False)
    boards, hashes = questions(runner.game)
    checks = {mode: Counter() for mode in ARMS}
    net = NetworkCheck(runner.device)

    def decide(states, words, mode):
        group = list(zip(states, words, strict=True))
        return checked_decisions(runner, group, mode, net, checks[mode])

    bare = probe(runner, boards, WIDTH, path, "bare")
    result = {}
    for mode in ARMS:
        print("Fixed probes", mode, flush=True)
        data = probe(runner, boards, WIDTH, path, mode, decide=decide)
        items = [dict(q, bare=b, search=s) for (_, q), b, s in zip(boards, bare, data, strict=True)]
        result[mode] = aggregate(items)
        save(path / (mode + "-scores.json"), items)
    net.flush()
    return dict(hashes=hashes, summary=result, checks=checks, export_rows=net.count,
                max_export_errors=net.max_error, trials=REPEATS)


def diagnose(runner, root):
    # This may also run after a failed primary endpoint. It cannot unlock matches.
    require(root / "source", "locked")
    check((root / "probe/result.json").is_file(), "finish primary comparison first")
    path = root / "diagnostics"
    path.mkdir(exist_ok=False)
    source = root / "checks/diagnostic-prefixes.json"
    archive = read(source)
    batches = {}
    for name, n, offset in (("old", 138, 2048), ("sample", 527, 4096)):
        cases = [restore_question(runner.game, q) for q in archive[name]]
        check(len(cases) == n, "incomplete old questions")
        if name == "sample":
            check(all(q["action"] in s.legal_actions() and q["action"] in q["danger"]
                      for s, q in cases), "expected state before risky action")
        # The old answers predate the new restrictions. Score them as
        # originally labeled, without counting disagreement as a gate.
        records, audit = paired(runner, cases, path / name, strict=False, offset=offset)
        fields = ("played_F", "played_H", "target_F", "target_H", "complete_F", "missed_F")
        summary = {m: {k: mean(v[m][k] for v in records) for k in fields} for m in ARMS}
        batches[name] = dict(prior_F=mean(v["prior_F"] for v in records), summary=summary,
                             audit=audit, questions=n)
        save(path / name / "result.json", batches[name])
    return complete(path, diagnosed=True, prefixes=sha256(source),
                    fixed=fixed(runner, path / "fixed"), **batches)

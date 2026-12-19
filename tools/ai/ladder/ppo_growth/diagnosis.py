"""Use the historical diagnostic questions only with already frozen policies."""

from collections import Counter

from ..political_reply import WIDTH
from ..political_reply.probes import checked_decisions
from ..s3a import check, save
from ..s3a.audit import POLITICAL_REPLY, NetworkCheck
from ..s3a.diagnosis import REPEATS, aggregate, probe, questions
from ..s3a.runner import Runner
from ..s3b.review import fixed
from ..s3b.storage import read
from . import ACTOR, DIGEST, ROOT, SOURCE, frozen
from .pilot import POLICIES, verified


def run():
    pilot = verified()
    runner = Runner(frozen())
    net = NetworkCheck(runner.device, ACTOR)
    folder = ROOT / "questions"
    folder.mkdir(exist_ok=False)
    cases, hashes = questions(runner.game)
    exact = fixed(ACTOR, cases, folder)
    old = read(SOURCE / "review/result.json")["actors"]["ppo-01289"]["questions"]
    check(exact == old, "archived 1289 diagnostics changed")
    # The question generator carries 704 probabilities. Always replace them
    # with this actor's exact masses before computing the online comparisons.
    for (_, item), row in zip(cases, read(folder / "questions.json"), strict=True):
        item["exact"] = row["student"]
    result = dict(actor=DIGEST, pilot=pilot, origins=hashes, repeats=REPEATS, exact=exact)
    bare = probe(runner, cases, WIDTH, folder, "bare")
    checks = {mode: Counter() for mode in POLICIES[1:]}

    def decide(states, words, mode):
        rows = checked_decisions(runner, list(zip(states, words, strict=True)),
                                 mode, net, checks[mode])
        # checked_decisions counts root kinds. A reply is a trial stop, never a root.
        checks[mode]["reply_stops"] += sum(
            t[3] == POLITICAL_REPLY for row in rows for t in row.get("trials", ()))
        return rows

    for mode in checks:
        data = probe(runner, cases, WIDTH, folder, mode, decide=decide)
        rows = [dict(q, bare=b, search=r) for (_, q), b, r in zip(cases, bare, data, strict=True)]
        save(folder / f"{mode}-questions.json", rows)
        result[mode] = aggregate(rows)
        check(checks[mode]["reply_stops"] == checks[mode]["verified_political_reply"],
              "missing reply proof in diagnostics")
        print(mode, [(k, v["search"]["complete"], v["search"]["played"])
                     for k, v in result[mode].items()], flush=True)
    net.flush()
    save(folder / "result.json", dict(**result, checks=checks, export_rows=net.count,
                                     max_export_errors=net.max_error))

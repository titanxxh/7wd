"""Isolated CLI. Call only the explicitly requested stage of the study."""

import argparse
import time

from . import experiment as study
from .runtime import OUTPUT, Pool, digest
from .streams import TOPICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "screen", "lock", "play", "verify", "report"))
    parser.add_argument("topic", nargs="?", choices=TOPICS)
    args = parser.parse_args()
    if (args.stage in ("play", "verify")) != (args.topic is not None):
        parser.error("only play and verify take a topic")
    if args.stage == "preflight":
        study.preflight()
        return
    if args.stage == "report":
        from .report import report
        report()
        return

    job = "-".join(x for x in (args.stage, args.topic) if x)
    start = time.monotonic()
    print(job, "start", time.time(), flush=True)
    with Pool() as pool:
        run = getattr(study, args.stage)
        if args.topic:
            run(pool, args.topic)
        else:
            run(pool)
    calls = pool.actor.calls
    timing = dict(seconds=time.monotonic()-start, batch_calls=sum(calls.values()),
                  network_decisions=sum(k*v for k, v in calls.items()),
                  max_batch=max(calls), method=digest(OUTPUT/"method.sha256"))
    study.write(f"checks/{job}-time.json", timing)
    print(job, study.canonical(timing), flush=True)


if __name__ == "__main__":
    main()

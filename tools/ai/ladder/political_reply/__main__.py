"""Run a single gated political-reply stage against frozen 704."""

import argparse
import os
from pathlib import Path

from ..s3a import check, load_704
from ..s3a.runner import Runner
from . import stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["verify", "speed", "audit-speed", "source",
                                          "probe", "diagnose", "evaluate"])
    stage = parser.parse_args().stage
    root = Path(os.environ["DUEL_LADDER_OUTPUT"])
    check(os.sched_getaffinity(0) == set(range(20)) - {4, 14}, "wrong S3 CPU set")
    os.environ["DUEL_BOT_SERIAL"] = "1"
    stages.identity()
    runner = Runner(load_704())
    if stage == "verify":
        stages.verify(runner, root)
    elif stage == "speed":
        stages.speed(runner, root)
    elif stage == "audit-speed":
        stages.audit_speed(runner, root)
    elif stage == "source":
        from .questions import source
        source(runner, root)
    elif stage == "probe":
        from .probes import compare
        compare(runner, root)
    elif stage == "diagnose":
        from .diagnostics import diagnose
        diagnose(runner, root)
    else:
        from .matches import evaluate
        evaluate(runner, root)


if __name__ == "__main__":
    main()

"""Run one approved S3a stage at a time."""

import argparse
import os
from pathlib import Path

from . import check, load_704
from .runner import Runner
from .stages import evaluate, throughput, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["verify", "throughput", "evaluate", "diagnose"])
    args = parser.parse_args()
    root = Path(os.environ["DUEL_LADDER_OUTPUT"])
    check(os.sched_getaffinity(0) == set(range(20)) - {4, 14}, "use the S3a CPU mask")
    os.environ["DUEL_BOT_SERIAL"] = "1"
    runner = Runner(load_704())
    if args.stage == "verify":
        verify(runner, root / "pilot")
    elif args.stage == "throughput":
        throughput(runner, root / "pilot")
    elif args.stage == "evaluate":
        evaluate(runner, root)
    else:
        from .diagnosis import diagnose
        diagnose(runner, root)


if __name__ == "__main__":
    main()

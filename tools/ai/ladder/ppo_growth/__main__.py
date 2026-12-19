"""Run one stage of the isolated PPO 1289 follow-up on the pinned GB10."""

import argparse
import fcntl

from . import ROOT


def execute(stage, arm, jobs):
    if stage == "pilot":
        from .pilot import run
        run()
    elif stage == "play":
        from .online import play
        play()
    elif stage == "online":
        from .online import review
        review()
    elif stage == "questions":
        from .diagnosis import run
        run()
    elif stage in ("prefix", "train"):
        from .train import run
        run(arm, prefix=stage == "prefix")
    elif stage == "audit":
        from .audit import run
        run(arm, jobs)
    elif stage == "evaluate":
        from .review import run
        run(arm, jobs)
    elif stage == "review":
        from .review import review
        review(arm, jobs)
    elif stage == "verify":
        from .verify import run
        run(arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    offline = ("prefix", "train", "audit", "evaluate", "review")
    parser.add_argument("stage", choices=("pilot", "play", "online", "questions", "verify", *offline))
    parser.add_argument("--arm", choices=("control", "senate", "online"))
    parser.add_argument("--jobs", type=int, choices=range(1, 19), default=12)
    args = parser.parse_args()
    if args.stage in offline and args.arm not in ("control", "senate"):
        parser.error("choose --arm control or --arm senate")
    if args.stage == "verify" and not args.arm:
        parser.error("specify the stage to verify with --arm")
    if args.stage not in (*offline, "verify") and args.arm:
        parser.error("the frozen evaluation always compares all three policies")
    ROOT.mkdir(parents=True, exist_ok=True)
    key = "train" if args.stage in offline else args.stage
    with (ROOT / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        execute(args.stage, args.arm, args.jobs)


if __name__ == "__main__":
    main()

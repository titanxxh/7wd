"""Run an isolated S3b stage on the ladder DGX runtime."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "pilot", "search", "ppo", "audit", "lock", "speed", "verify-speed", "evaluate", "review",
        "transfer"))
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 19), default=12)
    args = parser.parse_args()
    if args.stage == "audit":
        from . import ROOT
        from .audit import training
        training(args.pilot or ROOT, args.jobs, pilot=bool(args.pilot))
        return
    if args.stage in ("pilot", "search", "ppo"):
        if not args.pilot:
            parser.error("specify the independent --pilot directory")
        from .train import launch
        launch(args.stage, args.pilot)
        return
    if args.pilot:
        parser.error("cannot evaluate the pilot")
    from .measure import audit_speed, evaluate_all, freeze, speed
    if args.stage == "transfer":
        from .transfer import transfer
        print(json.dumps(transfer(args.jobs)["signals"]))
    elif args.stage == "evaluate":
        evaluate_all(args.jobs)
    elif args.stage == "review":
        from .review import review
        result = review(args.jobs)
        print(json.dumps({k: result[k] for k in ("passed", "time_verdict", "stopped")}))
    else:
        run = {"lock": freeze, "speed": speed, "verify-speed": audit_speed}
        print(json.dumps(run[args.stage]()))


if __name__ == "__main__":
    main()

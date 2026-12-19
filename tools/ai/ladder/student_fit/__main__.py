"""Use a dedicated /out directory. Each stage has its own evidence gate."""

import argparse

from . import exclusive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot-data", "pilot-audit", "pilot-fit",
                                          "collect", "audit", "fit", "review", "verify"))
    parser.add_argument("--jobs", type=int, default=8, help="CPU-only audit workers")
    args = parser.parse_args()
    pilot = args.stage.startswith("pilot-")
    with exclusive():
        if args.stage in ("pilot-data", "collect"):
            from .data import collect
            collect(pilot)
        elif args.stage in ("pilot-audit", "audit"):
            from .audit import audit
            audit(pilot, args.jobs)
        elif args.stage in ("pilot-fit", "fit"):
            from .learn import fit
            fit(pilot)
        elif args.stage == "review":
            from .review import review
            review(args.jobs)
        else:
            from .verify import verify
            verify()


if __name__ == "__main__":
    main()

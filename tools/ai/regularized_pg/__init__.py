from .contract import frozen_contract


def load_parent(repository_root):
    from .experiment import load_parent as implementation

    return implementation(repository_root)


def run_stage(stage, repository_root, build_root):
    if stage not in {"preflight", "calibration", "development"}:
        raise ValueError(f"unknown regularized PG stage: {stage}")
    from .stage import run_stage as implementation

    return implementation(stage, repository_root, build_root)


__all__ = ["frozen_contract", "load_parent", "run_stage"]

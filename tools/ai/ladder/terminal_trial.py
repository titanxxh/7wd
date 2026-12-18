"""Isolated, opt-in terminal supervision trials from the frozen S2 learner."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from . import train
from .terminal_heads import TerminalHeads, split_rows


START = 602
SOURCE_SHA256 = "2b848e9e5a6e69c9630a1a00e96349dae742838f65ef86fefeb690861a812f6b"
OUTCOME = ("policy.outcome.weight", "policy.outcome.bias")


def _weights(weights, model, split):
    # Validate before loading. load_state_dict can silently convert dtypes.
    target = model.state_dict()
    if tuple(weights) != tuple(target):
        raise ValueError("unexpected model parameter names or order")
    result = weights.copy()
    for name, expected in target.items():
        value = weights[name]
        if not isinstance(value, torch.Tensor) or value.dtype != expected.dtype:
            raise ValueError(f"invalid model tensor for {name}")
        if split and name in OUTCOME:
            value = split_rows(value, bias=name.endswith(".bias"))
            result[name] = value
        if value.shape != expected.shape:
            raise ValueError(f"invalid model tensor for {name}")
    return result


def _adam(saved, model, split):
    # Original checkpoints have one unnamed group in named_parameters() order.
    named = list(model.named_parameters())
    ids = list(range(len(named)))
    groups = saved["param_groups"]
    if (len(groups) != 1 or groups[0]["params"] != ids or set(saved["state"]) != set(ids)
            or groups[0]["amsgrad"]):
        raise ValueError("incompatible Adam parameter group")
    states = {}
    for index, (name, param) in enumerate(named):
        state = saved["state"][index]
        if (set(state) != {"step", "exp_avg", "exp_avg_sq"}
                or not all(isinstance(v, torch.Tensor) for v in state.values())
                or state["step"].ndim != 0 or state["step"].dtype != torch.float32):
            raise ValueError(f"invalid Adam fields for {name}")
        states[index] = {"step": state["step"]}
        for key, scale in (("exp_avg", 0.5), ("exp_avg_sq", 0.25)):
            value = state[key]
            if value.dtype != param.dtype:
                raise ValueError(f"invalid Adam {key} for {name}")
            if split and name in OUTCOME:
                value = split_rows(value, scale=scale)
            if value.shape != param.shape:
                raise ValueError(f"invalid Adam {key} for {name}")
            states[index][key] = value
    return {"state": states, "param_groups": groups}


@dataclass(frozen=True)
class TerminalTrial:
    heads: TerminalHeads
    source: Path = Path("/s2/paused-602")
    source_sha256: str = SOURCE_SHA256

    @property
    def directory(self):
        arm = ("nine" if self.heads.seat_outcomes else "five") + (
            "-scoring" if self.heads.scoring_margin else "-all"
        )
        directory = self.source.parent / "experiments" / "terminal-heads-602" / arm
        if directory.resolve() != directory.absolute():
            raise ValueError("redirected terminal trial directory")
        return directory

    def _metadata(self):
        return {
            "version": 1,
            **self.heads._asdict(),
            "labels": self.heads.labels,
            "source_update": START,
            "source_sha256": self.source_sha256,
        }

    def _validate(self, state, schedule, model, resume):
        if state["schedule"] != asdict(schedule):
            raise ValueError("terminal trial schedule mismatch")
        row, adam = state["row"], state["optimizer"]
        update = row["update"]
        if (not START <= update <= 618 or (not resume and update != START)
                or row["train_games"] != update * schedule.games_per_update
                or row["games"] != schedule.games_per_update
                or row["learning_rate"] != schedule.rate(row["train_games"] - row["games"])
                or any(i < 0 or i > START or i % schedule.snapshot_every for i in row.get("history", []))):
            raise ValueError("invalid terminal trial progress or history")
        expected = self._metadata() if resume else None
        if state.get("terminal_heads") != expected:
            raise ValueError("terminal trial metadata mismatch")
        if (adam.get("terminal_heads") != expected
                or (resume and adam.get("names") != tuple(dict(model.named_parameters())))
                or len(adam["param_groups"]) != 1
                or adam["param_groups"][0]["lr"] != row["learning_rate"]):
            raise ValueError("terminal trial Adam configuration mismatch")

    def checkpoint(self, schedule, model, optimizer, row):
        """Save only trial state. The history population stays fixed through 592."""
        params = [p for group in optimizer.param_groups for p in group["params"]]
        if (model.policy.terminal_heads != self.heads or not isinstance(optimizer, torch.optim.Adam)
                or list(map(id, params)) != list(map(id, model.parameters()))):
            raise ValueError("terminal trial model and Adam differ")
        state = {
            "schedule": asdict(schedule),
            "model": model.state_dict(),
            "optimizer": {**optimizer.state_dict(), "terminal_heads": self._metadata(),
                          "names": tuple(dict(model.named_parameters()))},
            "row": row,
            "terminal_heads": self._metadata(),
        }
        self._validate(state, schedule, model, resume=True)
        _adam(state["optimizer"], model, split=False)
        self.directory.mkdir(parents=True, exist_ok=True)
        train.atomic_save(state, self.directory / "latest.pt")

    def restore(self, schedule, device):
        """Open the frozen start without running ordinary log recovery on it."""
        source = self.source / "latest.pt"
        if sha256(source.read_bytes()).hexdigest() != self.source_sha256:
            raise ValueError("terminal trial source hash mismatch")
        latest = self.directory / "latest.pt"
        resume = latest.exists()
        if not resume and (self.directory / "updates.jsonl").exists():
            raise ValueError("missing checkpoint for an existing terminal trial log")
        state = torch.load(latest if resume else source, map_location="cpu", weights_only=True)
        model, optimizer = train.initialize(schedule, device, heads=self.heads)
        self._validate(state, schedule, model, resume)
        split = self.heads.seat_outcomes and not resume
        model.load_state_dict(_weights(state["model"], model, split))
        optimizer.load_state_dict(_adam(state["optimizer"], model, split))
        pool = train.load_history(self.source, schedule, START, state["model"])
        snapshots = {i: _weights(w, model, self.heads.seat_outcomes) for i, w in pool.items()}
        return model, optimizer, state["row"], snapshots

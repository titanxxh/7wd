import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from tools.ai.ppo.contract import STREAM_TAGS, derive_seed
from tools.ai.ppo.evaluation import (
    VALIDATION_START,
    VALIDATION_STOP,
    policy_id_from_checkpoint,
)
from tools.ai.ppo.rollout import (
    PolicyAssignment,
    RolloutTask,
    ScriptedPolicy,
    current_policy_seat,
)


class HistoryPoolError(RuntimeError):
    pass


def evaluated_history_policy(
    checkpoint,
    evaluation_report,
    root,
    role="milestone",
    policy_loader=ScriptedPolicy,
):
    root = Path(root).resolve()
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_relative_to(root):
        raise HistoryPoolError("evaluated checkpoint escapes training root")
    try:
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        report = json.loads(Path(evaluation_report).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise HistoryPoolError(f"cannot read evaluated checkpoint: {error}") from error
    candidate = report.get("candidate", {})
    summary = report.get("summary", {})
    if (
        report.get("report_version") != 1
        or report.get("evaluation_set") != "Validation"
        or report.get("validation_roots")
        != [VALIDATION_START, VALIDATION_STOP - 1]
        or summary.get("pair_count") != 256
        or summary.get("game_count") != 512
    ):
        raise HistoryPoolError("history policy requires the fixed Validation suite")
    checkpoint_id = manifest.get("checkpoint_id")
    policy_hash = manifest.get("files", {}).get("policy.ts")
    try:
        policy_id = policy_id_from_checkpoint(checkpoint_id)
    except RuntimeError as error:
        raise HistoryPoolError(str(error)) from error
    if candidate != {
        "checkpoint_id": checkpoint_id,
        "policy_id": policy_id,
        "policy_sha256": policy_hash,
        "current_policy_decisions": manifest.get("current_policy_decisions"),
    }:
        raise HistoryPoolError("evaluation report does not match checkpoint")
    runtime = manifest.get("runtime", {})
    if (
        report.get("source") != runtime.get("source")
        or report.get("schemas") != runtime.get("schemas")
        or report.get("gates") != runtime.get("gates")
        or report.get("runner", {}).get("chance_scope_registry_sha256")
        != runtime.get("schemas", {}).get("chance_scope_registry_sha256")
    ):
        raise HistoryPoolError("evaluation report runtime does not match checkpoint")
    result_hash = summary.get("canonical_result_sha256")
    if (
        not isinstance(result_hash, str)
        or len(result_hash) != 64
        or any(character not in "0123456789abcdef" for character in result_hash)
    ):
        raise HistoryPoolError("evaluation result hash is invalid")
    policy_path = checkpoint / "policy.ts"
    if not policy_path.is_file() or hashlib.sha256(policy_path.read_bytes()).hexdigest() != policy_hash:
        raise HistoryPoolError("evaluated policy content hash mismatch")
    policy = HistoryPolicy(
        policy_id=policy_id,
        checkpoint_id=checkpoint_id,
        policy_sha256=policy_hash,
        relative_checkpoint=checkpoint.relative_to(root).as_posix(),
        added_decisions=manifest["current_policy_decisions"],
        role=role,
        policy=policy_loader(policy_path),
    )
    _validate_policy(policy, role)
    return policy


@dataclass(frozen=True)
class HistoryPolicy:
    policy_id: int
    checkpoint_id: str
    policy_sha256: str
    relative_checkpoint: str
    added_decisions: int
    role: str
    policy: object = field(compare=False, repr=False)

    def manifest_entry(self):
        return {
            "policy_id": self.policy_id,
            "checkpoint_id": self.checkpoint_id,
            "policy_sha256": self.policy_sha256,
            "relative_checkpoint": self.relative_checkpoint,
            "added_decisions": self.added_decisions,
            "role": self.role,
        }


def _validate_policy(policy, role):
    if policy.role != role:
        raise HistoryPoolError(f"history policy role must be {role}")
    if not 0 <= policy.policy_id < 1 << 64 or policy.added_decisions < 0:
        raise HistoryPoolError("history policy IDs and counters must be non-negative")
    for name, digest in (
        ("checkpoint_id", policy.checkpoint_id),
        ("policy_sha256", policy.policy_sha256),
    ):
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise HistoryPoolError(f"history {name} must be a lowercase sha256")
    if Path(policy.relative_checkpoint).is_absolute():
        raise HistoryPoolError("history checkpoint path must be relative")


class HistoryPool:
    def __init__(self):
        self.previous_champion = None
        self.milestones = []

    @property
    def policies(self):
        champion = () if self.previous_champion is None else (self.previous_champion,)
        return champion + tuple(self.milestones)

    def _assert_unique(self, candidate):
        if any(policy.policy_id == candidate.policy_id for policy in self.policies):
            raise HistoryPoolError(f"duplicate history policy ID {candidate.policy_id}")

    def set_previous_champion(self, policy):
        _validate_policy(policy, "previous_champion")
        if self.previous_champion is not None:
            self.milestones = [
                milestone
                for milestone in self.milestones
                if milestone.policy_id != self.previous_champion.policy_id
            ]
        if any(
            milestone.policy_id == policy.policy_id for milestone in self.milestones
        ):
            raise HistoryPoolError(f"duplicate history policy ID {policy.policy_id}")
        self.previous_champion = policy

    def add_milestone(self, policy):
        _validate_policy(policy, "milestone")
        self._assert_unique(policy)
        self.milestones.append(policy)
        self.milestones = self.milestones[-7:]

    def select(self, update, game_index, master_seed=20260714):
        if not self.policies:
            raise HistoryPoolError("cannot select from an empty history pool")
        seed = derive_seed(
            master_seed,
            STREAM_TAGS["history_pool"],
            update,
            game_index,
        )
        unit = (seed >> 11) / float(1 << 53)
        index = min(int(unit * len(self.policies)), len(self.policies) - 1)
        return self.policies[index], 1.0 / len(self.policies)

    def manifest(self):
        return {
            "previous_champion": None
            if self.previous_champion is None
            else self.previous_champion.manifest_entry(),
            "milestones": [policy.manifest_entry() for policy in self.milestones],
        }

    @classmethod
    def from_manifest(cls, manifest, root, policy_loader=ScriptedPolicy):
        root = Path(root).resolve()
        pool = cls()

        def load(entry):
            relative = Path(entry["relative_checkpoint"])
            checkpoint = (root / relative).resolve()
            if not checkpoint.is_relative_to(root):
                raise HistoryPoolError("history checkpoint escapes training root")
            policy_path = checkpoint / "policy.ts"
            if not policy_path.is_file():
                raise HistoryPoolError(f"history policy is missing: {policy_path}")
            digest = hashlib.sha256(policy_path.read_bytes()).hexdigest()
            if digest != entry["policy_sha256"]:
                raise HistoryPoolError("history policy content hash mismatch")
            return HistoryPolicy(
                policy_id=entry["policy_id"],
                checkpoint_id=entry["checkpoint_id"],
                policy_sha256=entry["policy_sha256"],
                relative_checkpoint=entry["relative_checkpoint"],
                added_decisions=entry["added_decisions"],
                role=entry["role"],
                policy=policy_loader(policy_path),
            )

        if manifest.get("previous_champion") is not None:
            pool.set_previous_champion(load(manifest["previous_champion"]))
        for entry in manifest.get("milestones", []):
            pool.add_milestone(load(entry))
        if pool.manifest() != manifest:
            raise HistoryPoolError("history pool manifest is not canonical")
        return pool


def plan_rollouts(
    update,
    current_policy_id,
    current_policy,
    game_count,
    history_pool,
    master_seed=20260714,
):
    if game_count <= 0:
        raise HistoryPoolError("rollout game count must be positive")
    tasks = []
    games = []
    for game_index in range(game_count):
        game_id = (update << 32) | game_index
        if not history_pool.policies or game_index % 5 != 4:
            assignment = PolicyAssignment(current_policy_id, current_policy, True)
            task = RolloutTask(update, game_index, (assignment, assignment))
            game = {
                "game_id": game_id,
                "game_index": game_index,
                "matchup": "self_play",
                "seat_policy_ids": [current_policy_id, current_policy_id],
                "recorded_seats": [0, 1],
                "opponent_selection_probability": None,
            }
        else:
            opponent, probability = history_pool.select(
                update, game_index, master_seed
            )
            seat = current_policy_seat(game_index)
            assignments = [
                PolicyAssignment(opponent.policy_id, opponent.policy, False),
                PolicyAssignment(opponent.policy_id, opponent.policy, False),
            ]
            assignments[seat] = PolicyAssignment(
                current_policy_id, current_policy, True
            )
            task = RolloutTask(update, game_index, tuple(assignments))
            game = {
                "game_id": game_id,
                "game_index": game_index,
                "matchup": "history",
                "seat_policy_ids": [
                    assignment.policy_id for assignment in assignments
                ],
                "recorded_seats": [seat],
                "opponent_policy_id": opponent.policy_id,
                "opponent_selection_probability": probability,
            }
        tasks.append(task)
        games.append(game)
    return tuple(tasks), tuple(games)

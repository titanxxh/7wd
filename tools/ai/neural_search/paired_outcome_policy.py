from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .demonstrations import MappedDemonstrationCorpus
from .model import DenseResMlp, expert_policy_loss
from .preference_distillation import _load_bundle_model
from .runtime import configure_fp32_tf32
from .sampling import DemonstrationGame, DemonstrationSampler
from .selfplay import validate_self_play_game
from .split import semantic_sha256
from .warmstart import policy_parameters, semantic_state_sha256


CONTRACT_ID = "rapid-v28-paired-outcome-policy-v1"
TRAINING_REPORT_CONTRACT_ID = "rapid-v28-paired-outcome-training-report-v1"
CANDIDATE_LOCK_CONTRACT_ID = "rapid-v28-paired-outcome-candidate-lock-v1"
AUDIT_REPORT_CONTRACT_ID = "rapid-v28-paired-outcome-audit-report-v1"
SCHEMA_VERSION = 1
RUN_SEED = 20_260_805
UPDATES = 16
EXPERT_BATCH_SIZE = 128
PAIRED_BATCH_SIZE = 384
LEARNING_RATE = 1.0e-5
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 0.5
EXPERT_WEIGHT = 0.25
PAIRED_WEIGHT = 0.75
REFERENCE_KL_WEIGHT = 2.0
UPDATE_PAIR_BOUNDS = (0, 48)
CONTROL_PAIR_BOUNDS = (48, 64)
BGA_CONTROL_SAMPLES = 2_048
BGA_CONTROL_CHUNK_SIZE = 256
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = RUN_SEED

EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_PARENT_POLICY_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
EXPECTED_PARENT_MODEL_STATE_SHA256 = (
    "ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6"
)
EXPECTED_FROZEN_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
EXPECTED_V27_MANIFEST_SHA256 = (
    "b424b8356ac77d39072681c997146e0717bd69804d225f62a2a6224b3a557fe5"
)
EXPECTED_V27_MANIFEST_FILE_SHA256 = (
    "1e18925739ebee29ff13452c115f3bb4e1f989a13a761a966a7f707fa17ba585"
)
EXPECTED_DEMONSTRATION_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
EXPECTED_DEMONSTRATION_MANIFEST_FILE_SHA256 = (
    "7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53"
)
EXPECTED_BGA_SPLIT_SHA256 = (
    "dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd"
)
EXPECTED_BGA_SPLIT_FILE_SHA256 = (
    "1d26da4c5a2987296a4dd2e9d781c75b79f7d27a4c4e081173c2ed94d176dd31"
)


class PairedOutcomePolicyError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: object) -> str:
    array = np.asarray(value)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(array)).hexdigest()


def private_regular_file(path: Path) -> None:
    path = Path(path)
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise PairedOutcomePolicyError(
            f"paired-outcome input is missing, symlinked, or exposed: {path}"
        )


def write_private_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


def sealed_payload(value: Mapping[str, object], field: str) -> dict[str, object]:
    if field in value:
        raise PairedOutcomePolicyError("paired-outcome seal field already exists")
    result = dict(value)
    result[field] = semantic_sha256(result)
    return result


@dataclass(frozen=True)
class PairGame:
    pair_index: int
    seat_swap: int
    root_seed: int
    row_start: int
    decisions: int
    returns: tuple[int, int]


class PairedOutcomeCorpus:
    """A verified self-play corpus with raw chosen actions aligned to its shard."""

    def __init__(
        self,
        root: Path,
        *,
        expected_contract_id: str,
        expected_manifest_sha256: str | None,
        expected_manifest_file_sha256: str | None,
        expected_collection_token: int,
        expected_run_seed: int,
        expected_pairs: int,
        expected_schedule: Sequence[tuple[int, int, int]],
    ) -> None:
        self.root = Path(root).resolve()
        manifest_path = self.root / "manifest.json"
        private_regular_file(manifest_path)
        if (
            expected_manifest_file_sha256 is not None
            and sha256_file(manifest_path) != expected_manifest_file_sha256
        ):
            raise PairedOutcomePolicyError(
                "paired-outcome collection manifest file identity differs"
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        claimed = self.manifest.get("manifest_sha256")
        identity = {
            key: value
            for key, value in self.manifest.items()
            if key != "manifest_sha256"
        }
        if (
            claimed != semantic_sha256(identity)
            or expected_manifest_sha256 is not None
            and claimed != expected_manifest_sha256
            or self.manifest.get("contract_id") != expected_contract_id
            or self.manifest.get("schema_version") != SCHEMA_VERSION
            or self.manifest.get("collection_token") != expected_collection_token
            or self.manifest.get("run_seed") != expected_run_seed
            or self.manifest.get("source_bundle_sha256")
            != EXPECTED_PARENT_BUNDLE_SHA256
            or self.manifest.get("source_policy_sha256")
            != EXPECTED_PARENT_POLICY_SHA256
            or self.manifest.get("execution", {})
            .get("resource_gates", {})
            .get("passed")
            is not True
            or self.manifest.get("admission", {}).get("complete") is not True
            or self.manifest.get("admission", {}).get("pairs") != expected_pairs
            or self.manifest.get("admission", {}).get("games")
            != expected_pairs * 2
        ):
            raise PairedOutcomePolicyError(
                "paired-outcome collection identity differs"
            )
        shard = self.manifest.get("training_shard", {})
        rows = shard.get("rows")
        visits = shard.get("visit_entries")
        files = shard.get("files", {})
        required = {
            "information_state",
            "actor",
            "terminal_return",
            "visit_offsets",
            "visit_actions",
            "visit_counts",
        }
        if (
            not isinstance(rows, int)
            or isinstance(rows, bool)
            or rows < 1
            or not isinstance(visits, int)
            or isinstance(visits, bool)
            or visits < rows
            or set(files) != required
        ):
            raise PairedOutcomePolicyError(
                "paired-outcome training shard contract differs"
            )
        for descriptor in files.values():
            relative = Path(str(descriptor.get("file")))
            if relative.is_absolute() or relative.parent != Path("."):
                raise PairedOutcomePolicyError(
                    "paired-outcome training shard path is unsafe"
                )
            path = self.root / relative
            private_regular_file(path)
            if (
                path.stat().st_size != descriptor.get("bytes")
                or sha256_file(path) != descriptor.get("sha256")
            ):
                raise PairedOutcomePolicyError(
                    "paired-outcome training shard file differs"
                )
        self.information = np.memmap(
            self.root / files["information_state"]["file"],
            dtype="<i2",
            mode="r",
            shape=(rows, INFORMATION_STATE_SIZE),
        )
        self.actor = np.memmap(
            self.root / files["actor"]["file"],
            dtype="i1",
            mode="r",
            shape=(rows,),
        )
        terminal_return = np.memmap(
            self.root / files["terminal_return"]["file"],
            dtype="i1",
            mode="r",
            shape=(rows,),
        )
        self.visit_offsets = np.memmap(
            self.root / files["visit_offsets"]["file"],
            dtype="<i8",
            mode="r",
            shape=(rows + 1,),
        )
        self.visit_actions = np.memmap(
            self.root / files["visit_actions"]["file"],
            dtype="<i4",
            mode="r",
            shape=(visits,),
        )
        self.visit_counts = np.memmap(
            self.root / files["visit_counts"]["file"],
            dtype="<u2",
            mode="r",
            shape=(visits,),
        )
        schedule = tuple(expected_schedule)
        if len(schedule) != expected_pairs * 2:
            raise PairedOutcomePolicyError(
                "paired-outcome expected schedule length differs"
            )
        shard_games = {
            (int(game["pair_index"]), int(game["seat_swap"])): game
            for game in shard.get("games", [])
        }
        manifest_games = {
            (int(game["pair_index"]), int(game["seat_swap"])): game
            for game in self.manifest.get("games", [])
        }
        if (
            len(shard_games) != len(schedule)
            or len(manifest_games) != len(schedule)
        ):
            raise PairedOutcomePolicyError(
                "paired-outcome collection game index differs"
            )
        actual_schedule = tuple(
            (
                int(game["pair_index"]),
                int(game["seat_swap"]),
                int(game["root_seed"]),
            )
            for game in sorted(
                shard_games.values(), key=lambda item: int(item["row_start"])
            )
        )
        if actual_schedule != schedule:
            raise PairedOutcomePolicyError(
                "paired-outcome collection schedule differs"
            )
        self.chosen = np.empty(rows, dtype=np.int64)
        self.pair_index = np.empty(rows, dtype=np.int64)
        self.seat_swap = np.empty(rows, dtype=np.int8)
        self.advantage = np.zeros(rows, dtype=np.float32)
        self.strata: dict[tuple[int, int, int], np.ndarray] = {}
        game_returns: dict[tuple[int, int], tuple[int, int]] = {}
        pair_games: dict[tuple[int, int], PairGame] = {}
        cursor = 0
        for pair, seat, root_seed in schedule:
            descriptor = shard_games[(pair, seat)]
            source = manifest_games[(pair, seat)]
            start = int(descriptor["row_start"])
            decisions = int(descriptor["decisions"])
            if start != cursor or decisions < 1:
                raise PairedOutcomePolicyError(
                    "paired-outcome collection row spans differ"
                )
            relative = Path(str(source.get("file")))
            if (
                relative.is_absolute()
                or relative
                != Path("games") / f"pair-{pair:06d}-seat-{seat}.jsonl"
            ):
                raise PairedOutcomePolicyError(
                    "paired-outcome raw game path is unsafe"
                )
            private_regular_file(self.root / relative)
            validated = validate_self_play_game(
                self.root / relative,
                expected_policy_hash=EXPECTED_PARENT_BUNDLE_SHA256,
                expected_root_seed=root_seed,
                expected_seat_swap=seat,
            )
            if any(
                validated[key] != source.get(key)
                for key in (
                    "root_seed",
                    "seat_swap",
                    "decisions",
                    "branching_choices",
                    "terminal_reason",
                    "returns",
                    "transcript_hash",
                    "bytes",
                    "sha256",
                )
            ):
                raise PairedOutcomePolicyError(
                    "paired-outcome raw game descriptor differs"
                )
            raw_rows = [
                json.loads(line)
                for line in (self.root / relative).read_text(encoding="utf-8").splitlines()
            ]
            if len(raw_rows) != decisions + 2:
                raise PairedOutcomePolicyError(
                    "paired-outcome raw game row count differs"
                )
            terminal = raw_rows[-1]
            returns = tuple(int(value) for value in terminal.get("returns", ()))
            if len(returns) != 2 or any(value not in (-1, 1) for value in returns):
                raise PairedOutcomePolicyError(
                    "paired-outcome requires decisive complete terminal returns"
                )
            for offset, raw in enumerate(raw_rows[1:-1]):
                row = start + offset
                legal_start = int(self.visit_offsets[row])
                legal_stop = int(self.visit_offsets[row + 1])
                actions = np.asarray(
                    self.visit_actions[legal_start:legal_stop], dtype=np.int64
                )
                counts = np.asarray(
                    self.visit_counts[legal_start:legal_stop], dtype=np.int64
                )
                raw_actions = raw.get("legal_action_ids")
                raw_roots = raw.get("root_actions")
                raw_state = np.asarray(raw.get("information_state"), dtype=np.int16)
                actor = int(self.actor[row])
                if (
                    raw.get("kind") != "decision"
                    or raw.get("decision_index") != offset
                    or raw.get("actor") != actor
                    or raw_state.shape != (INFORMATION_STATE_SIZE,)
                    or not np.array_equal(raw_state, self.information[row])
                    or raw_actions != actions.tolist()
                    or [item.get("action") for item in raw_roots] != actions.tolist()
                    or [item.get("visits") for item in raw_roots] != counts.tolist()
                    or raw.get("chosen_action_id") not in raw_actions
                    or int(terminal_return[row]) != returns[actor]
                ):
                    raise PairedOutcomePolicyError(
                        "paired-outcome raw decision and shard alignment differs"
                    )
                self.chosen[row] = int(raw["chosen_action_id"])
                self.pair_index[row] = pair
                self.seat_swap[row] = seat
            game_returns[(pair, seat)] = returns
            pair_games[(pair, seat)] = PairGame(
                pair,
                seat,
                root_seed,
                start,
                decisions,
                returns,
            )
            cursor += decisions
        if cursor != rows:
            raise PairedOutcomePolicyError(
                "paired-outcome collection does not cover every shard row"
            )
        for pair in range(expected_pairs):
            for seat in (0, 1):
                game = pair_games[(pair, seat)]
                game_rows = np.arange(
                    game.row_start, game.row_start + game.decisions, dtype=np.int64
                )
                for actor in (0, 1):
                    selected = game_rows[self.actor[game_rows] == actor]
                    if not len(selected):
                        raise PairedOutcomePolicyError(
                            "paired-outcome game lacks an actor stratum"
                        )
                    value = 0.5 * (
                        game_returns[(pair, seat)][actor]
                        - game_returns[(pair, 1 - seat)][actor]
                    )
                    if value not in (-1.0, 0.0, 1.0):
                        raise PairedOutcomePolicyError(
                            "paired-outcome advantage is outside the contract"
                        )
                    self.advantage[selected] = value
                    self.strata[(pair, seat, actor)] = selected
        self.games = pair_games
        self.rows = rows
        self.pairs = expected_pairs
        self.identity = {
            "manifest_sha256": claimed,
            "manifest_file_sha256": sha256_file(manifest_path),
            "rows": rows,
            "pairs": expected_pairs,
            "chosen_action_sha256": sha256_array(self.chosen),
            "advantage_sha256": sha256_array(self.advantage),
            "information_state_sha256": files["information_state"]["sha256"],
            "actor_sha256": files["actor"]["sha256"],
            "terminal_return_sha256": files["terminal_return"]["sha256"],
        }
        self.identity["identity_sha256"] = semantic_sha256(self.identity)

    def discordant_pairs(self, bounds: tuple[int, int]) -> tuple[int, ...]:
        lower, upper = bounds
        if lower < 0 or upper > self.pairs or lower >= upper:
            raise PairedOutcomePolicyError(
                "paired-outcome pair bounds are invalid"
            )
        result = []
        for pair in range(lower, upper):
            values = {
                float(self.advantage[self.strata[(pair, seat, actor)][0]])
                for seat in (0, 1)
                for actor in (0, 1)
            }
            if values == {0.0}:
                continue
            if values != {-1.0, 1.0}:
                raise PairedOutcomePolicyError(
                    "paired-outcome pair has inconsistent advantages"
                )
            result.append(pair)
        return tuple(result)

    def batch(
        self, rows: Sequence[int], device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        indices = np.asarray(rows, dtype=np.int64)
        if (
            indices.ndim != 1
            or not len(indices)
            or np.any(indices < 0)
            or np.any(indices >= self.rows)
        ):
            raise PairedOutcomePolicyError(
                "paired-outcome batch rows are invalid"
            )
        information = torch.from_numpy(
            np.asarray(self.information[indices], dtype=np.float32)
        ).to(device)
        legal = np.zeros((len(indices), ACTION_COUNT), dtype=np.bool_)
        for batch_index, row in enumerate(indices.tolist()):
            start = int(self.visit_offsets[row])
            stop = int(self.visit_offsets[row + 1])
            legal[batch_index, self.visit_actions[start:stop]] = True
        chosen = np.asarray(self.chosen[indices], dtype=np.int64)
        if not np.all(legal[np.arange(len(indices)), chosen]):
            raise PairedOutcomePolicyError(
                "paired-outcome chosen action is not legal"
            )
        return (
            information,
            torch.from_numpy(legal).to(device),
            torch.from_numpy(chosen).to(device),
            torch.from_numpy(
                np.asarray(self.advantage[indices], dtype=np.float32)
            ).to(device),
        )


class PairedRowSampler:
    def __init__(
        self,
        corpus: PairedOutcomeCorpus,
        *,
        bounds: tuple[int, int],
        seed: int = RUN_SEED,
    ) -> None:
        self.corpus = corpus
        self.discordant = corpus.discordant_pairs(bounds)
        if not self.discordant:
            raise PairedOutcomePolicyError(
                "paired-outcome sampler has no discordant pairs"
            )
        self.rng = np.random.default_rng(seed)
        self.initial_state_sha256 = semantic_sha256(self.rng.bit_generator.state)
        self.rows_sampled = 0

    def sample(self, count: int) -> np.ndarray:
        if count < 1:
            raise PairedOutcomePolicyError(
                "paired-outcome sample count must be positive"
            )
        rows = np.empty(count, dtype=np.int64)
        for index in range(count):
            pair = self.discordant[
                int(self.rng.integers(len(self.discordant)))
            ]
            seat = int(self.rng.integers(2))
            actor = int(self.rng.integers(2))
            stratum = self.corpus.strata[(pair, seat, actor)]
            rows[index] = stratum[int(self.rng.integers(len(stratum)))]
        self.rows_sampled += count
        return rows

    def final_state_sha256(self) -> str:
        return semantic_sha256(self.rng.bit_generator.state)


def load_demonstration_inputs(
    *, corpus_root: Path, split_path: Path
) -> tuple[MappedDemonstrationCorpus, dict[str, object]]:
    manifest_path = Path(corpus_root).resolve() / "manifest.json"
    private_regular_file(manifest_path)
    split_path = Path(split_path).resolve()
    private_regular_file(split_path)
    if (
        sha256_file(manifest_path)
        != EXPECTED_DEMONSTRATION_MANIFEST_FILE_SHA256
        or sha256_file(split_path) != EXPECTED_BGA_SPLIT_FILE_SHA256
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome demonstration file identity differs"
        )
    corpus = MappedDemonstrationCorpus(corpus_root, verify_hashes=True)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split_identity = {
        key: value for key, value in split.items() if key != "manifest_sha256"
    }
    if (
        corpus.manifest.get("manifest_sha256") != EXPECTED_DEMONSTRATION_SHA256
        or split.get("manifest_sha256") != EXPECTED_BGA_SPLIT_SHA256
        or semantic_sha256(split_identity) != EXPECTED_BGA_SPLIT_SHA256
        or split.get("source_corpus_sha256") != EXPECTED_DEMONSTRATION_SHA256
        or not split.get("update")
        or not split.get("control")
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome demonstration semantic identity differs"
        )
    return corpus, split


def demonstration_sampler(
    corpus: MappedDemonstrationCorpus,
    split: Mapping[str, object],
    partition: str,
    *,
    stream: str,
) -> DemonstrationSampler:
    groups = set(split.get(partition, []))
    if not groups:
        raise PairedOutcomePolicyError(
            "paired-outcome demonstration partition is empty"
        )
    games = [
        DemonstrationGame(
            str(game["group_id"]),
            str(game["game_id"]),
            int(game["decisions"]),
        )
        for game in corpus.manifest["games"]
        if game["group_id"] in groups
    ]
    sampler = DemonstrationSampler(games, run_seed=RUN_SEED, stream=stream)
    if sampler.group_count != len(groups):
        raise PairedOutcomePolicyError(
            "paired-outcome demonstration group count differs"
        )
    return sampler


def bga_control_batches(
    *,
    corpus: MappedDemonstrationCorpus,
    split: Mapping[str, object],
    device: torch.device,
) -> tuple[tuple[Tensor, Tensor, Tensor], ...]:
    sampler = demonstration_sampler(
        corpus,
        split,
        "control",
        stream="rapid-v28-development:bga-control",
    )
    references = sampler.sample_batch(0, BGA_CONTROL_SAMPLES)
    batches = []
    for start in range(0, BGA_CONTROL_SAMPLES, BGA_CONTROL_CHUNK_SIZE):
        batch = corpus.batch(references[start : start + BGA_CONTROL_CHUNK_SIZE])
        batches.append(
            (
                torch.from_numpy(batch.information_state).to(device),
                torch.from_numpy(batch.legal_mask).to(device),
                torch.from_numpy(batch.expert_action).to(device),
            )
        )
    return tuple(batches)


@dataclass(frozen=True)
class PairedTrainingMetric:
    update: int
    total_loss: float
    expert_loss: float
    paired_loss: float
    reference_kl: float
    gradient_norm: float


def paired_policy_step(
    *,
    model: DenseResMlp,
    parent: DenseResMlp,
    optimizer: torch.optim.AdamW,
    expert_information: Tensor,
    expert_legal: Tensor,
    expert_action: Tensor,
    paired_information: Tensor,
    paired_legal: Tensor,
    chosen_action: Tensor,
    advantage: Tensor,
    update: int,
) -> PairedTrainingMetric:
    if (
        update < 1
        or update > UPDATES
        or expert_information.shape[0] != EXPERT_BATCH_SIZE
        or paired_information.shape[0] != PAIRED_BATCH_SIZE
        or chosen_action.shape != advantage.shape
        or chosen_action.shape != (PAIRED_BATCH_SIZE,)
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome training batch composition differs"
        )
    model.train()
    parent.eval()
    optimizer.zero_grad(set_to_none=True)
    expert_logits, expert_value = model(expert_information, expert_legal)
    logits, value = model(paired_information, paired_legal)
    with torch.no_grad():
        parent_logits, parent_value = parent(paired_information, paired_legal)
    if not all(
        bool(torch.all(item == 0).item())
        for item in (expert_value, value, parent_value)
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome value head is not frozen at zero"
        )
    signed_advantage = torch.isin(
        advantage, torch.tensor((-1.0, 1.0), device=advantage.device)
    )
    if not bool(torch.all(signed_advantage).item()):
        raise PairedOutcomePolicyError(
            "paired-outcome training advantage is not signed"
        )
    total, expert_loss, paired_loss, reference_kl = paired_policy_objective(
        expert_logits=expert_logits,
        expert_legal=expert_legal,
        expert_action=expert_action,
        paired_logits=logits,
        parent_logits=parent_logits,
        chosen_action=chosen_action,
        advantage=advantage,
    )
    total.backward()
    if any(parameter.grad is not None for parameter in model.value.parameters()):
        raise PairedOutcomePolicyError(
            "paired-outcome gradient reached the value head"
        )
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        policy_parameters(model), GRADIENT_CLIP
    )
    values = (
        total,
        expert_loss,
        paired_loss,
        reference_kl,
        gradient_norm,
    )
    if not all(bool(torch.isfinite(item).item()) for item in values):
        raise PairedOutcomePolicyError(
            "paired-outcome training metric is non-finite"
        )
    optimizer.step()
    return PairedTrainingMetric(
        update,
        float(total.detach().cpu()),
        float(expert_loss.detach().cpu()),
        float(paired_loss.detach().cpu()),
        float(reference_kl.detach().cpu()),
        float(gradient_norm.detach().cpu()),
    )


def paired_policy_objective(
    *,
    expert_logits: Tensor,
    expert_legal: Tensor,
    expert_action: Tensor,
    paired_logits: Tensor,
    parent_logits: Tensor,
    chosen_action: Tensor,
    advantage: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if (
        paired_logits.shape != parent_logits.shape
        or paired_logits.ndim != 2
        or chosen_action.shape != advantage.shape
        or chosen_action.shape != (paired_logits.shape[0],)
        or chosen_action.dtype != torch.long
        or not bool(
            torch.all(
                torch.isin(
                    advantage,
                    torch.tensor((-1.0, 1.0), device=advantage.device),
                )
            ).item()
        )
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome objective tensors differ"
        )
    expert_loss = expert_policy_loss(
        expert_logits, expert_legal, expert_action
    )
    log_probability = F.log_softmax(paired_logits, dim=1)
    chosen_log_probability = log_probability.gather(
        1, chosen_action[:, None]
    ).squeeze(1)
    paired_loss = -(advantage * chosen_log_probability).mean()
    parent_log_probability = F.log_softmax(parent_logits, dim=1)
    reference_kl = (
        parent_log_probability.exp()
        * (parent_log_probability - log_probability)
    ).sum(dim=1).mean()
    total = (
        EXPERT_WEIGHT * expert_loss
        + PAIRED_WEIGHT * paired_loss
        + REFERENCE_KL_WEIGHT * reference_kl
    )
    return total, expert_loss, paired_loss, reference_kl


def prepare_models(
    parent_bundle: Path, device: torch.device
) -> tuple[DenseResMlp, DenseResMlp, torch.optim.AdamW]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise PairedOutcomePolicyError(
            "formal paired-outcome training requires CUDA"
        )
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    configure_fp32_tf32()
    parent = _load_bundle_model(
        parent_bundle,
        expected_model_state_sha256=EXPECTED_PARENT_MODEL_STATE_SHA256,
    ).to(device).eval()
    for parameter in parent.parameters():
        parameter.requires_grad_(False)
    model = copy.deepcopy(parent).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    for parameter in model.value.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        policy_parameters(model),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    return parent, model, optimizer


def evaluate_bga(
    model: DenseResMlp,
    parent: DenseResMlp,
    batches: Sequence[tuple[Tensor, Tensor, Tensor]],
) -> dict[str, object]:
    model.eval()
    parent.eval()
    loss = 0.0
    correct = 0
    changed = 0
    count = 0
    kl_sum = 0.0
    prediction_digest = hashlib.sha256()
    with torch.inference_mode():
        for information, legal, action in batches:
            logits, value = model(information, legal)
            parent_logits, parent_value = parent(information, legal)
            if not bool(torch.all(value == 0).item()) or not bool(
                torch.all(parent_value == 0).item()
            ):
                raise PairedOutcomePolicyError(
                    "paired-outcome BGA evaluation value is not zero"
                )
            log_probability = F.log_softmax(logits, dim=1)
            parent_log_probability = F.log_softmax(parent_logits, dim=1)
            parent_probability = parent_log_probability.exp()
            loss += float(F.cross_entropy(logits, action, reduction="sum").cpu())
            correct += int((logits.argmax(1) == action).sum().item())
            changed += int(
                (logits.argmax(1) != parent_logits.argmax(1)).sum().item()
            )
            kl_sum += float(
                (
                    parent_probability
                    * (parent_log_probability - log_probability)
                )
                .sum()
                .cpu()
            )
            count += int(action.shape[0])
            prediction_digest.update(
                logits.detach().cpu().contiguous().numpy().tobytes()
            )
    if count != BGA_CONTROL_SAMPLES:
        raise PairedOutcomePolicyError(
            "paired-outcome BGA control sample count differs"
        )
    return {
        "nll": loss / count,
        "accuracy": correct / count,
        "kl": kl_sum / count,
        "argmax_changed": changed / count,
        "samples": count,
        "prediction_sha256": prediction_digest.hexdigest(),
    }


def evaluate_paired(
    model: DenseResMlp,
    parent: DenseResMlp,
    corpus: PairedOutcomeCorpus,
    *,
    bounds: tuple[int, int],
    device: torch.device,
    include_pair_values: bool = False,
) -> dict[str, object]:
    lower, upper = bounds
    if lower < 0 or upper > corpus.pairs or lower >= upper:
        raise PairedOutcomePolicyError(
            "paired-outcome evaluation pair bounds differ"
        )
    model.eval()
    parent.eval()
    pair_values = []
    actor_values: dict[int, list[float]] = {0: [], 1: []}
    all_values = []
    changed = 0
    count = 0
    kl_sum = 0.0
    prediction_digest = hashlib.sha256()
    with torch.inference_mode():
        for pair in range(lower, upper):
            strata_values = []
            for seat in (0, 1):
                for actor in (0, 1):
                    rows = corpus.strata[(pair, seat, actor)]
                    gains = []
                    for start in range(0, len(rows), 256):
                        batch = rows[start : start + 256]
                        information, legal, chosen, advantage = corpus.batch(
                            batch, device
                        )
                        logits, value = model(information, legal)
                        parent_logits, parent_value = parent(information, legal)
                        if not bool(torch.all(value == 0).item()) or not bool(
                            torch.all(parent_value == 0).item()
                        ):
                            raise PairedOutcomePolicyError(
                                "paired-outcome evaluation value is not zero"
                            )
                        log_probability = F.log_softmax(logits, dim=1)
                        parent_log_probability = F.log_softmax(
                            parent_logits, dim=1
                        )
                        delta = log_probability.gather(
                            1, chosen[:, None]
                        ).squeeze(1) - parent_log_probability.gather(
                            1, chosen[:, None]
                        ).squeeze(1)
                        gain = advantage * delta
                        gains.extend(float(value) for value in gain.cpu())
                        parent_probability = parent_log_probability.exp()
                        kl_sum += float(
                            (
                                parent_probability
                                * (parent_log_probability - log_probability)
                            )
                            .sum()
                            .cpu()
                        )
                        changed += int(
                            (
                                logits.argmax(1)
                                != parent_logits.argmax(1)
                            )
                            .sum()
                            .item()
                        )
                        count += len(batch)
                        prediction_digest.update(
                            gain.detach().cpu().contiguous().numpy().tobytes()
                        )
                    stratum_mean = math.fsum(gains) / len(gains)
                    strata_values.append(stratum_mean)
                    actor_values[actor].append(stratum_mean)
                    all_values.extend(gains)
            pair_values.append(math.fsum(strata_values) / 4.0)
    discordant = corpus.discordant_pairs(bounds)
    result: dict[str, object] = {
        "macro_gain": math.fsum(pair_values) / len(pair_values),
        "micro_gain": math.fsum(all_values) / len(all_values),
        "actor_0_gain": math.fsum(actor_values[0]) / len(actor_values[0]),
        "actor_1_gain": math.fsum(actor_values[1]) / len(actor_values[1]),
        "positive_pairs": sum(value > 0 for value in pair_values),
        "discordant_pairs": len(discordant),
        "positive_discordant_pairs": sum(
            pair_values[pair - lower] > 0 for pair in discordant
        ),
        "pair_count": len(pair_values),
        "pair_min": min(pair_values),
        "pair_max": max(pair_values),
        "kl": kl_sum / count,
        "argmax_changed": changed / count,
        "rows": count,
        "prediction_sha256": prediction_digest.hexdigest(),
    }
    if include_pair_values:
        result["pair_values"] = pair_values
    return result


def regression_gates(
    *,
    paired: Mapping[str, object],
    parent_bga: Mapping[str, object],
    candidate_bga: Mapping[str, object],
    value_frozen: bool,
) -> dict[str, bool]:
    gates = {
        "value_frozen": bool(value_frozen),
        "macro_gain": float(paired["macro_gain"]) >= 0.001,
        "micro_gain": float(paired["micro_gain"]) >= 0.001,
        "actor_0_gain": float(paired["actor_0_gain"]) > 0,
        "actor_1_gain": float(paired["actor_1_gain"]) > 0,
        "positive_pairs": int(paired["positive_pairs"]) >= 9,
        "bga_nll": float(candidate_bga["nll"]) <= float(parent_bga["nll"]),
        "bga_accuracy": float(candidate_bga["accuracy"])
        >= float(parent_bga["accuracy"]),
        "selfplay_kl": float(paired["kl"]) <= 0.005,
        "argmax_changed_min": float(paired["argmax_changed"]) >= 0.02,
        "argmax_changed_max": float(paired["argmax_changed"]) <= 0.06,
    }
    gates["passed"] = all(gates.values())
    return gates


def pair_bootstrap_interval(
    pair_values: Sequence[float],
    *,
    repetitions: int = BOOTSTRAP_REPETITIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, object]:
    values = np.asarray(pair_values, dtype=np.float64)
    if (
        values.ndim != 1
        or len(values) != 64
        or repetitions != BOOTSTRAP_REPETITIONS
        or not np.all(np.isfinite(values))
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome bootstrap input differs"
        )
    rng = np.random.default_rng(seed)
    initial_state_sha256 = semantic_sha256(rng.bit_generator.state)
    samples = rng.integers(0, len(values), size=(repetitions, len(values)))
    means = values[samples].mean(axis=1)
    interval = np.quantile(means, (0.025, 0.975), method="linear")
    return {
        "unit": "root_pair",
        "pairs": len(values),
        "repetitions": repetitions,
        "seed": seed,
        "numpy_bit_generator": type(rng.bit_generator).__name__,
        "initial_state_sha256": initial_state_sha256,
        "quantile": "Hyndman-Fan-type-7",
        "lower": float(interval[0]),
        "upper": float(interval[1]),
        "means_sha256": sha256_array(means),
    }


def audit_gates(
    *,
    paired: Mapping[str, object],
    bootstrap: Mapping[str, object],
    parent_bga: Mapping[str, object],
    candidate_bga: Mapping[str, object],
    identity: bool,
) -> dict[str, bool]:
    discordant = int(paired["discordant_pairs"])
    positive_discordant = int(paired["positive_discordant_pairs"])
    gates = {
        "identity": bool(identity),
        "discordant_pairs": discordant >= 32,
        "positive_discordant_fraction": (
            discordant > 0 and positive_discordant / discordant >= 0.70
        ),
        "macro_gain": float(paired["macro_gain"]) >= 0.0005,
        "bootstrap_lower": float(bootstrap["lower"]) > 0,
        "micro_gain": float(paired["micro_gain"]) > 0,
        "actor_0_gain": float(paired["actor_0_gain"]) > 0,
        "actor_1_gain": float(paired["actor_1_gain"]) > 0,
        "selfplay_kl": float(paired["kl"]) <= 0.005,
        "argmax_changed_min": float(paired["argmax_changed"]) >= 0.01,
        "argmax_changed_max": float(paired["argmax_changed"]) <= 0.06,
        "bga_nll_delta": float(candidate_bga["nll"])
        - float(parent_bga["nll"])
        <= 0.002,
        "bga_accuracy_loss": float(parent_bga["accuracy"])
        - float(candidate_bga["accuracy"])
        <= 0.0025,
        "bga_kl": float(candidate_bga["kl"]) <= 0.02,
    }
    gates["passed"] = all(gates.values())
    return gates


def reproducible_training_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def frozen_value(model: DenseResMlp) -> bool:
    return (
        semantic_state_sha256(model.value.state_dict())
        == EXPECTED_FROZEN_VALUE_STATE_SHA256
        and not any(parameter.requires_grad for parameter in model.value.parameters())
        and not any(parameter.grad is not None for parameter in model.value.parameters())
    )

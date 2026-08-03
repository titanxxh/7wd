from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

from .split import MASK64, RUN_SEED, SplitError, splitmix64


SAMPLER_CONTRACT_ID = "neural-search-counter-sampler-v1"
SELF_PLAY_WINDOW_WEIGHT_UNITS = (4, 3, 2, 1)


def _domain_seed(domain: str, run_seed: int) -> int:
    digest = hashlib.sha256(f"{SAMPLER_CONTRACT_ID}:{domain}".encode()).digest()
    return run_seed ^ int.from_bytes(digest[:8], "big")


def _uniform_index(size: int, *, domain: str, counter: int, run_seed: int) -> int:
    if size < 1 or counter < 0:
        raise SplitError("counter sampler size and counter are invalid")
    state = (_domain_seed(domain, run_seed) + counter) & MASK64
    limit = (1 << 64) - ((1 << 64) % size)
    while True:
        value = splitmix64(state)
        if value < limit:
            return value % size
        state = (state + 0x9E3779B97F4A7C15) & MASK64


@dataclass(frozen=True)
class DemonstrationGame:
    group_id: str
    game_id: str
    decisions: int

    def __post_init__(self) -> None:
        if not self.group_id or not self.game_id or self.decisions < 1:
            raise SplitError("demonstration sampler game is invalid")


@dataclass(frozen=True)
class DemonstrationReference:
    group_id: str
    game_id: str
    decision_offset: int


@dataclass(frozen=True)
class SelfPlayReference:
    generation: int
    row: int


class DemonstrationSampler:
    def __init__(
        self,
        games: Iterable[DemonstrationGame],
        *,
        run_seed: int = RUN_SEED,
        stream: str = "expert-policy-anchor",
    ) -> None:
        grouped: dict[str, list[DemonstrationGame]] = {}
        seen_games: set[str] = set()
        for game in games:
            if game.game_id in seen_games:
                raise SplitError("demonstration sampler games must be unique")
            seen_games.add(game.game_id)
            grouped.setdefault(game.group_id, []).append(game)
        if not grouped:
            raise SplitError("demonstration sampler cannot be empty")
        self._groups = tuple(sorted(grouped))
        self._games = {
            group_id: tuple(sorted(group_games, key=lambda game: game.game_id))
            for group_id, group_games in grouped.items()
        }
        self._run_seed = run_seed
        self._stream = stream

    @property
    def group_count(self) -> int:
        return len(self._groups)

    def sample(self, counter: int) -> DemonstrationReference:
        group_index = _uniform_index(
            len(self._groups),
            domain=f"{self._stream}:group",
            counter=counter,
            run_seed=self._run_seed,
        )
        group_id = self._groups[group_index]
        games = self._games[group_id]
        game_index = _uniform_index(
            len(games),
            domain=f"{self._stream}:game:{group_id}",
            counter=counter,
            run_seed=self._run_seed,
        )
        game = games[game_index]
        decision_offset = _uniform_index(
            game.decisions,
            domain=f"{self._stream}:decision:{game.game_id}",
            counter=counter,
            run_seed=self._run_seed,
        )
        return DemonstrationReference(group_id, game.game_id, decision_offset)

    def sample_batch(self, start_counter: int, count: int) -> tuple[DemonstrationReference, ...]:
        if start_counter < 0 or count < 1:
            raise SplitError("demonstration batch range is invalid")
        return tuple(self.sample(counter) for counter in range(start_counter, start_counter + count))


def learner_batch_composition(batch_size: int) -> tuple[int, int]:
    if batch_size < 4 or batch_size % 4:
        raise SplitError("learner batch size must be a positive multiple of four")
    return batch_size // 4, batch_size * 3 // 4


def active_generation_weights(
    complete_generations: Sequence[int],
) -> tuple[tuple[int, float], ...]:
    if not complete_generations:
        raise SplitError("self-play sampling requires a complete generation")
    if any(
        not isinstance(generation, int) or generation < 1
        for generation in complete_generations
    ):
        raise SplitError("generation identifiers must be positive integers")
    if tuple(sorted(set(complete_generations))) != tuple(complete_generations):
        raise SplitError("complete generations must be sorted and unique")
    newest = tuple(reversed(complete_generations[-4:]))
    weights = SELF_PLAY_WINDOW_WEIGHT_UNITS[: len(newest)]
    denominator = sum(weights)
    return tuple(
        (generation, weight / denominator)
        for generation, weight in zip(newest, weights)
    )


class SelfPlayWindowSampler:
    def __init__(
        self,
        generation_games: dict[int, Sequence[tuple[int, int]]],
        *,
        run_seed: int = RUN_SEED,
        stream: str = "self-play-search",
    ) -> None:
        if not generation_games:
            raise SplitError("self-play window sampler cannot be empty")
        generations = tuple(sorted(generation_games))
        self._weights = active_generation_weights(generations)
        self._games = {}
        for generation, games in generation_games.items():
            normalized = tuple(sorted(games))
            if not normalized or any(start < 0 or decisions < 1 for start, decisions in normalized):
                raise SplitError("self-play generation game index is invalid")
            self._games[generation] = normalized
        self._run_seed = run_seed
        self._stream = stream

    @property
    def generation_weights(self) -> tuple[tuple[int, float], ...]:
        return self._weights

    def sample(self, counter: int) -> SelfPlayReference:
        if counter < 0:
            raise SplitError("self-play sampler counter is invalid")
        word = splitmix64(
            (_domain_seed(f"{self._stream}:generation", self._run_seed) + counter)
            & MASK64
        )
        unit = word / float(1 << 64)
        cumulative = 0.0
        generation = self._weights[-1][0]
        for candidate, weight in self._weights:
            cumulative += weight
            if unit < cumulative:
                generation = candidate
                break
        games = self._games[generation]
        game_index = _uniform_index(
            len(games),
            domain=f"{self._stream}:game:{generation}",
            counter=counter,
            run_seed=self._run_seed,
        )
        start, decisions = games[game_index]
        offset = _uniform_index(
            decisions,
            domain=f"{self._stream}:decision:{generation}:{start}",
            counter=counter,
            run_seed=self._run_seed,
        )
        return SelfPlayReference(generation, start + offset)

    def sample_batch(self, start_counter: int, count: int) -> tuple[SelfPlayReference, ...]:
        if start_counter < 0 or count < 1:
            raise SplitError("self-play batch range is invalid")
        return tuple(self.sample(counter) for counter in range(start_counter, start_counter + count))

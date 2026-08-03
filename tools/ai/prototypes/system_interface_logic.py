"""Pure state machine for the AI training/search interface prototype.

Design question: can one deep, game-scoped seam keep model generations,
cross-actor batching, training target provenance, and CPU release parity coherent?

This is deliberately throwaway logic. It does not run OpenSpiel or train a model.
It makes the architectural consequences observable before the C++ interface is
implemented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


DEMO_POLICY_ANCHORS = 182_774


@dataclass(frozen=True)
class Design:
    key: str
    name: str
    interface: str
    description: str
    strengths: tuple[str, ...]
    risks: tuple[str, ...]
    pins_game_generation: bool
    visible_state_boundary: bool
    single_training_gpu_owner: bool
    stable_response_order: bool
    guarded_target_provenance: bool
    same_search_in_release: bool
    frozen_release_budget: bool


DESIGNS = {
    "1": Design(
        key="1",
        name="Actor-owned thin seams",
        interface="Encode / Infer / SampleBelief / Search / Record",
        description=(
            "Each CPU actor assembles the encoder, model and search directly. "
            "It is the shortest path to a first experiment."
        ),
        strengths=(
            "Least new C++ scaffolding",
            "Individual components are easy to replace in one experiment",
        ),
        risks=(
            "A live model publish changes active games at their next decision",
            "One model owner per actor prevents useful cross-actor GPU batching",
            "The release runner can silently become a different policy",
        ),
        pins_game_generation=False,
        visible_state_boundary=False,
        single_training_gpu_owner=False,
        stable_response_order=True,
        guarded_target_provenance=False,
        same_search_in_release=False,
        frozen_release_budget=False,
    ),
    "2": Design(
        key="2",
        name="Typed component graph",
        interface="VisibleState -> Encoder -> Belief -> Guide -> Search -> Targets",
        description=(
            "A manifest connects typed components. It supports dense or structured "
            "models and optional heads without changing each implementation."
        ),
        strengths=(
            "Strong experimentation surface for representations and belief models",
            "Can pin generations and batch through one GPU owner",
        ),
        risks=(
            "Many legal-looking component combinations are semantically invalid",
            "Actors, learner and runner all understand the pipeline graph",
            "Every new head expands validation and release-parity obligations",
        ),
        pins_game_generation=True,
        visible_state_boundary=True,
        single_training_gpu_owner=True,
        stable_response_order=True,
        guarded_target_provenance=True,
        same_search_in_release=True,
        frozen_release_budget=True,
    ),
    "3": Design(
        key="3",
        name="Game-scoped deep policy (recommended)",
        interface="Open(FrozenPolicyBundle, seed, route) / Decide(state)",
        description=(
            "One game pins one policy bundle. Belief, neural guide, search, batching "
            "and evidence stay behind the module boundary."
        ),
        strengths=(
            "Training actors and the CPU release runner use the same search module",
            "Generation, schema, search and belief hashes form one policy identity",
            "Demo policy, search policy and terminal value sources cannot be confused",
        ),
        risks=(
            "Requires a real GPU-guide adapter instead of calling Python inline",
            "CPU/GPU guide parity must be verified for every frozen artifact",
            "Representation experiments must remain internal to the module",
        ),
        pins_game_generation=True,
        visible_state_boundary=True,
        single_training_gpu_owner=True,
        stable_response_order=True,
        guarded_target_provenance=True,
        same_search_in_release=True,
        frozen_release_budget=True,
    ),
}


@dataclass
class Game:
    game_id: int
    pinned_generation: int | None
    decisions: int = 0
    observed_generations: list[int] = field(default_factory=list)

    @property
    def generations(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.observed_generations)))

    @property
    def generation_label(self) -> str:
        if self.pinned_generation is not None:
            return f"v{self.pinned_generation} pinned"
        if not self.generations:
            return "live (no decision yet)"
        return "live " + "/".join(f"v{version}" for version in self.generations)


@dataclass(frozen=True)
class InferenceRequest:
    request_id: int
    game_id: int
    generation: int


@dataclass(frozen=True)
class ContractCheck:
    name: str
    passed: bool
    detail: str


class Prototype:
    """Mutable prototype state with no terminal or filesystem I/O."""

    def __init__(self, design_key: str = "3") -> None:
        self.design_key = design_key
        self.mode = "training"
        self.published_generation = 1
        self.active_games: list[Game] = []
        self.pending_requests: list[InferenceRequest] = []
        self.next_game_id = 1
        self.next_request_id = 1
        self.finished_games = 0
        self.search_policy_targets = 0
        self.terminal_value_targets = 0
        self.belief_targets = 0
        self.batch_count = 0
        self.last_batch_sizes: tuple[int, ...] = ()
        self.events: list[str] = [
            f"Prototype ready; design {design_key} is selected."
        ]

    @property
    def design(self) -> Design:
        return DESIGNS[self.design_key]

    def choose_design(self, design_key: str) -> str:
        if design_key not in DESIGNS:
            raise ValueError("design must be 1, 2, or 3")
        self.__init__(design_key)
        message = f"Selected design {design_key}: {self.design.name}; state reset."
        self._record(message)
        return message

    def set_mode(self, mode: str) -> str:
        if mode not in {"training", "release"}:
            raise ValueError("mode must be training or release")
        if self.active_games or self.pending_requests:
            raise ValueError("finish active games before switching mode")
        self.mode = mode
        message = f"Mode changed to {mode}."
        self._record(message)
        return message

    def start_games(self, count: int = 4) -> str:
        if count < 1 or count > 16:
            raise ValueError("game count must be between 1 and 16")
        for _ in range(count):
            pinned = (
                self.published_generation
                if self.design.pins_game_generation
                else None
            )
            self.active_games.append(Game(self.next_game_id, pinned))
            self.next_game_id += 1
        pinning = (
            f"pinned v{self.published_generation}"
            if self.design.pins_game_generation
            else "following the live model"
        )
        message = f"Started {count} game(s), {pinning}."
        self._record(message)
        return message

    def queue_search_wave(self) -> str:
        if not self.active_games:
            raise ValueError("start at least one game first")
        if self.pending_requests:
            raise ValueError("flush the pending wave before queueing another")
        for game in self.active_games:
            generation = game.pinned_generation or self.published_generation
            self.pending_requests.append(
                InferenceRequest(self.next_request_id, game.game_id, generation)
            )
            self.next_request_id += 1
        message = (
            f"Queued {len(self.pending_requests)} neural guide request(s) for "
            f"model generation(s) {self._pending_generation_label()}."
        )
        self._record(message)
        return message

    def publish_model(self) -> str:
        old_generation = self.published_generation
        self.published_generation += 1
        if self.active_games and self.design.pins_game_generation:
            effect = "active games remain pinned; only new games see the model"
        elif self.active_games:
            effect = "active games will silently use it on their next decision"
        else:
            effect = "the next game will use it"
        message = (
            f"Published v{self.published_generation} over v{old_generation}; {effect}."
        )
        self._record(message)
        return message

    def flush_inference(self) -> str:
        if not self.pending_requests:
            raise ValueError("queue a search wave first")
        requests = sorted(self.pending_requests, key=lambda request: request.request_id)
        game_by_id = {game.game_id: game for game in self.active_games}
        for request in requests:
            game = game_by_id[request.game_id]
            game.decisions += 1
            game.observed_generations.append(request.generation)

        if self.mode == "release":
            batch_sizes = tuple(1 for _ in requests)
            route = "embedded CPU guide"
        elif self.design.single_training_gpu_owner:
            batch_sizes = tuple(
                len(group)
                for group in self._group_requests_by_generation(requests)
            )
            route = "one shared GPU owner"
        else:
            batch_sizes = tuple(1 for _ in requests)
            route = f"{len(requests)} actor-local model owner(s)"

        self.batch_count += len(batch_sizes)
        self.last_batch_sizes = batch_sizes
        self.pending_requests.clear()
        message = (
            f"Flushed via {route}: {len(requests)} request(s) in "
            f"{len(batch_sizes)} batch(es), sizes={list(batch_sizes)}."
        )
        self._record(message)
        return message

    def finish_games(self) -> str:
        if self.pending_requests:
            raise ValueError("flush pending inference before finishing games")
        if not self.active_games:
            raise ValueError("there are no active games")
        if any(game.decisions == 0 for game in self.active_games):
            raise ValueError("every active game needs at least one flushed decision")

        game_count = len(self.active_games)
        decision_count = sum(game.decisions for game in self.active_games)
        mixed_games = sum(len(game.generations) > 1 for game in self.active_games)
        self.finished_games += game_count
        self.active_games.clear()

        mixed = (
            f"; WARNING: {mixed_games} game(s) mixed model generations"
            if mixed_games
            else "; every game used one model generation"
        )
        if self.mode == "training":
            self.search_policy_targets += decision_count
            self.terminal_value_targets += decision_count
            message = (
                f"Finished {game_count} complete self-play game(s): emitted "
                f"{decision_count} visit-policy and {decision_count} terminal-value "
                f"targets, 0 belief targets{mixed}."
            )
        else:
            message = (
                f"Finished {game_count} release game(s) with {decision_count} "
                f"decision(s): emitted no training targets{mixed}."
            )
        self._record(message)
        return message

    def reset(self) -> str:
        design_key = self.design_key
        self.__init__(design_key)
        message = f"Reset design {design_key}."
        self._record(message)
        return message

    def checks(self) -> tuple[ContractCheck, ...]:
        design = self.design
        active_consistent = all(
            game.pinned_generation is not None
            and all(
                version == game.pinned_generation
                for version in game.observed_generations
            )
            for game in self.active_games
        )
        pin_passed = design.pins_game_generation and active_consistent
        return (
            ContractCheck(
                "Visible information boundary",
                design.visible_state_boundary,
                "search receives an actor-visible state"
                if design.visible_state_boundary
                else "full referee state crosses multiple public seams",
            ),
            ContractCheck(
                "One model generation per game",
                pin_passed,
                "bundle is immutable until the game ends"
                if pin_passed
                else "a publish can change the next decision in an active game",
            ),
            ContractCheck(
                "Single training GPU owner",
                design.single_training_gpu_owner,
                "requests can be batched across 8/12/16 CPU actors"
                if design.single_training_gpu_owner
                else "each actor owns a model and produces batch size 1",
            ),
            ContractCheck(
                "Stable inference response order",
                design.stable_response_order,
                "responses are applied by stable request ID",
            ),
            ContractCheck(
                "Target provenance",
                design.guarded_target_provenance,
                "demo=policy only; visits=policy; complete terminal=value; belief=none"
                if design.guarded_target_provenance
                else "recording APIs can attach replay results or search values",
            ),
            ContractCheck(
                "Same neural search in CPU release",
                design.same_search_in_release,
                "only the guide adapter changes from GPU batch to embedded CPU"
                if design.same_search_in_release
                else "release can bypass search and call the model directly",
            ),
            ContractCheck(
                "Frozen release work budget",
                design.frozen_release_budget,
                "P95 >500 ms or RSS >=4 GiB rejects the candidate"
                if design.frozen_release_budget
                else "callers can tune work or degrade on a wall-clock timeout",
            ),
        )

    def _group_requests_by_generation(
        self, requests: Iterable[InferenceRequest]
    ) -> tuple[tuple[InferenceRequest, ...], ...]:
        groups: dict[int, list[InferenceRequest]] = {}
        for request in requests:
            groups.setdefault(request.generation, []).append(request)
        return tuple(
            tuple(groups[generation]) for generation in sorted(groups)
        )

    def _pending_generation_label(self) -> str:
        generations = sorted({request.generation for request in self.pending_requests})
        return "/".join(f"v{generation}" for generation in generations)

    def _record(self, message: str) -> None:
        self.events.append(message)
        del self.events[:-8]

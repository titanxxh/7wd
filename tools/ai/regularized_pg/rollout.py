from __future__ import annotations

import copy
import multiprocessing
import resource
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.ai.ppo.model import ACTION_COUNT, INFORMATION_STATE_SIZE, masked_distribution
from tools.ai.ppo.rollout import (
    PolicyAssignment,
    Decision,
    GameTrajectory,
    PolicyOutput,
    RolloutError,
    RolloutTask,
    collect_game,
)


REGULARIZED_POLICY_SAMPLING_ID = 0x5245475047000001
_WORKER_GAME = None
_WORKER_POLICY = None
_WORKER_MASTER_SEED = None


@dataclass(frozen=True)
class RegularizedRolloutBatch:
    trajectories: tuple
    games: tuple
    workers: int
    elapsed_seconds: float
    peak_worker_rss_kb: int
    serialized_bytes: int
    uncompressed_state_bytes: int


class DenseLogitPolicy:
    def __init__(self, model):
        self.model = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
        self.model.requires_grad_(False)

    def evaluate(self, information_state, legal_actions):
        if information_state.shape != (INFORMATION_STATE_SIZE,):
            raise RolloutError("policy information state has the wrong shape")
        if not legal_actions or any(
            action < 0 or action >= ACTION_COUNT for action in legal_actions
        ):
            raise RolloutError("policy legal action is outside the global registry")
        legal_mask = torch.zeros((1, ACTION_COUNT), dtype=torch.bool)
        legal_mask[0, list(legal_actions)] = True
        with torch.inference_mode():
            logits, values = self.model(
                information_state.to(torch.float32).unsqueeze(0), legal_mask
            )
            probabilities = (
                masked_distribution(logits, legal_mask)
                .probabilities[0, list(legal_actions)]
                .to(torch.float64)
            )
            probabilities /= probabilities.sum()
        return PolicyOutput(
            tuple(float(probability) for probability in probabilities),
            float(values.item()),
        )


class ScriptedDenseLogitPolicy:
    def __init__(self, policy_path):
        self.model = torch.jit.load(str(policy_path), map_location="cpu").eval()

    def evaluate(self, information_state, legal_actions):
        if information_state.shape != (INFORMATION_STATE_SIZE,):
            raise RolloutError("policy information state has the wrong shape")
        if not legal_actions or any(
            action < 0 or action >= ACTION_COUNT for action in legal_actions
        ):
            raise RolloutError("policy legal action is outside the global registry")
        legal_mask = torch.zeros((1, ACTION_COUNT), dtype=torch.bool)
        legal_mask[0, list(legal_actions)] = True
        with torch.inference_mode():
            logits, values = self.model(
                information_state.to(torch.float32).unsqueeze(0), legal_mask
            )
            if logits.shape != legal_mask.shape or values.shape != (1,):
                raise RolloutError("scripted dense policy output shape differs")
            probabilities = (
                masked_distribution(logits, legal_mask)
                .probabilities[0, list(legal_actions)]
                .to(torch.float64)
            )
            probabilities /= probabilities.sum()
        return PolicyOutput(
            tuple(float(probability) for probability in probabilities),
            float(values.item()),
        )


def plan_regularized_rollouts(*, update, policy_id, policy, game_count):
    tasks = []
    games = []
    for game_index in range(game_count):
        assignment = PolicyAssignment(
            policy_id=policy_id,
            policy=policy,
            record=True,
            sampling_id=REGULARIZED_POLICY_SAMPLING_ID,
        )
        tasks.append(
            RolloutTask(
                update=update,
                game_index=game_index,
                seats=(assignment, assignment),
            )
        )
        games.append(
            {
                "game_id": (update << 32) | game_index,
                "game_index": game_index,
                "matchup": "current_self_play",
                "seat_policy_ids": [policy_id, policy_id],
                "recorded_seats": [0, 1],
                "sampling_id": REGULARIZED_POLICY_SAMPLING_ID,
            }
        )
    return tuple(tasks), tuple(games)


def _initialize_rollout_worker(policy_path, master_seed):
    global _WORKER_GAME, _WORKER_POLICY, _WORKER_MASTER_SEED

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import pyspiel

    _WORKER_GAME = pyspiel.load_game("seven_wonders_duel")
    _WORKER_POLICY = ScriptedDenseLogitPolicy(policy_path)
    _WORKER_MASTER_SEED = master_seed


def _collect_rollout_worker(task_fields):
    update, game_index, policy_id = task_fields
    if _WORKER_GAME is None or _WORKER_POLICY is None or _WORKER_MASTER_SEED is None:
        raise RolloutError("regularized rollout worker is not initialized")
    assignment = PolicyAssignment(
        policy_id=policy_id,
        policy=_WORKER_POLICY,
        record=True,
        sampling_id=REGULARIZED_POLICY_SAMPLING_ID,
    )
    trajectory = collect_game(
        _WORKER_GAME,
        RolloutTask(
            update=update,
            game_index=game_index,
            seats=(assignment, assignment),
        ),
        master_seed=_WORKER_MASTER_SEED,
    )
    state_bytes = b"".join(
        decision.information_state.numpy().tobytes()
        for decision in trajectory.decisions
    )
    decision_fields = tuple(
        (
            decision.legal_actions,
            decision.action,
            decision.old_log_probability,
            decision.old_value,
            decision.acting_player,
            decision.phase,
            decision.age,
            decision.policy_id,
            decision.game_id,
            decision.decision_index,
            decision.target_return,
            decision.old_legal_log_probabilities,
        )
        for decision in trajectory.decisions
    )
    payload = (
        trajectory.task_id,
        trajectory.game_id,
        trajectory.returns,
        trajectory.terminal_reason,
        trajectory.transcript,
        trajectory.chance_count,
        trajectory.player_decision_count,
        zlib.compress(state_bytes, level=1),
        decision_fields,
    )
    return (
        payload,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        len(payload[7]),
        len(state_bytes),
    )


def _deserialize_trajectory(payload):
    (
        task_id,
        game_id,
        returns,
        terminal_reason,
        transcript,
        chance_count,
        player_decision_count,
        compressed_states,
        decision_fields,
    ) = payload
    states = zlib.decompress(compressed_states)
    state_bytes = (
        INFORMATION_STATE_SIZE * torch.tensor([], dtype=torch.int16).element_size()
    )
    if len(states) != state_bytes * len(decision_fields):
        raise RolloutError("regularized rollout serialized state length differs")
    decisions = []
    for index, fields in enumerate(decision_fields):
        begin = index * state_bytes
        information_state = torch.frombuffer(
            bytearray(states[begin : begin + state_bytes]), dtype=torch.int16
        ).clone()
        decisions.append(Decision(information_state, *fields))
    return GameTrajectory(
        task_id=task_id,
        game_id=game_id,
        decisions=tuple(decisions),
        returns=returns,
        terminal_reason=terminal_reason,
        transcript=transcript,
        chance_count=chance_count,
        player_decision_count=player_decision_count,
    )


def collect_regularized_rollouts(
    *,
    policy_path,
    update,
    policy_id,
    master_seed,
    game_count,
    workers,
):
    policy_path = Path(policy_path)
    if not policy_path.is_file() or policy_path.is_symlink():
        raise RolloutError("regularized rollout policy must be a regular file")
    if (
        not isinstance(update, int)
        or update < 0
        or not isinstance(policy_id, int)
        or not 0 <= policy_id < 1 << 64
        or not isinstance(master_seed, int)
        or not 0 <= master_seed < 1 << 64
        or not isinstance(game_count, int)
        or game_count <= 0
        or not isinstance(workers, int)
        or not 1 <= workers <= 8
    ):
        raise RolloutError("regularized rollout request violates the frozen contract")
    _, games = plan_regularized_rollouts(
        update=update,
        policy_id=policy_id,
        policy=None,
        game_count=game_count,
    )
    task_fields = tuple(
        (update, game_index, policy_id) for game_index in range(game_count)
    )
    started = time.monotonic()
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_rollout_worker,
            initargs=(str(policy_path.resolve()), master_seed),
        ) as executor:
            results = tuple(executor.map(_collect_rollout_worker, task_fields))
    except Exception as error:
        raise RolloutError(f"regularized rollout collection failed: {error}") from error
    elapsed = time.monotonic() - started
    trajectories = tuple(
        sorted(
            (_deserialize_trajectory(item[0]) for item in results),
            key=lambda value: value.task_id,
        )
    )
    expected_ids = tuple((update, game_index) for game_index in range(game_count))
    if tuple(trajectory.task_id for trajectory in trajectories) != expected_ids:
        raise RolloutError("regularized rollout task inventory differs")
    return RegularizedRolloutBatch(
        trajectories=trajectories,
        games=games,
        workers=workers,
        elapsed_seconds=elapsed,
        peak_worker_rss_kb=max(item[1] for item in results),
        serialized_bytes=sum(item[2] for item in results),
        uncompressed_state_bytes=sum(item[3] for item in results),
    )

import copy
import json
import math
from dataclasses import dataclass, replace

import torch

from tools.ai.ppo.contract import STREAM_TAGS, derive_seed
from tools.ai.ppo.model import ACTION_COUNT, INFORMATION_STATE_SIZE, masked_distribution


MASTER_SEED = 20260714
TERMINAL_REASONS = (None, "military", "science", "political", "civilian", "draw")


class RolloutError(RuntimeError):
    pass


@dataclass(frozen=True)
class PolicyOutput:
    probabilities: tuple
    value: float


class UniformPolicy:
    def evaluate(self, information_state, legal_actions):
        probability = 1.0 / len(legal_actions)
        return PolicyOutput((probability,) * len(legal_actions), 0.0)


class TorchPolicy:
    def __init__(self, actor_critic, temperature=1.0):
        if (
            not isinstance(temperature, float)
            or not math.isfinite(temperature)
            or temperature <= 0.0
        ):
            raise RolloutError("policy temperature must be a positive finite float")
        self.actor_critic = copy.deepcopy(actor_critic).cpu().eval()
        self.actor_critic.requires_grad_(False)
        self.temperature = temperature

    def evaluate(self, information_state, legal_actions):
        if information_state.shape != (INFORMATION_STATE_SIZE,):
            raise RolloutError("policy information state has the wrong shape")
        if not legal_actions or any(
            action < 0 or action >= ACTION_COUNT for action in legal_actions
        ):
            raise RolloutError("policy legal action is outside the global registry")
        with torch.inference_mode():
            logits, values = self.actor_critic(
                information_state.to(torch.float32).unsqueeze(0)
            )
            logits = logits / self.temperature
            mask = torch.zeros((1, ACTION_COUNT), dtype=torch.bool)
            mask[0, list(legal_actions)] = True
            probabilities = masked_distribution(logits, mask).probabilities[
                0, list(legal_actions)
            ].to(torch.float64)
            probabilities /= probabilities.sum()
        return PolicyOutput(
            tuple(float(probability) for probability in probabilities),
            float(values.item()),
        )


class ScriptedPolicy:
    def __init__(self, policy_path):
        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()

    def evaluate(self, information_state, legal_actions):
        if information_state.shape != (INFORMATION_STATE_SIZE,):
            raise RolloutError("policy information state has the wrong shape")
        if not legal_actions or any(
            action < 0 or action >= ACTION_COUNT for action in legal_actions
        ):
            raise RolloutError("policy legal action is outside the global registry")
        mask = torch.zeros((1, ACTION_COUNT), dtype=torch.bool)
        mask[0, list(legal_actions)] = True
        with torch.inference_mode():
            probabilities, values = self.policy(
                information_state.to(torch.float32).unsqueeze(0), mask
            )
            if probabilities[~mask].sum().item() != 0.0:
                raise RolloutError("scripted policy has illegal probability mass")
            legal_probabilities = probabilities[0, list(legal_actions)].to(
                torch.float64
            )
            legal_probabilities /= legal_probabilities.sum()
        return PolicyOutput(
            tuple(float(probability) for probability in legal_probabilities),
            float(values.item()),
        )


@dataclass(frozen=True)
class PolicyAssignment:
    policy_id: int
    policy: object
    record: bool
    sampling_id: int | None = None


@dataclass(frozen=True)
class RolloutTask:
    update: int
    game_index: int
    seats: tuple

    def __post_init__(self):
        if self.update < 0 or self.game_index < 0 or len(self.seats) != 2:
            raise RolloutError("rollout task requires non-negative IDs and two seats")

    @property
    def task_id(self):
        return self.update, self.game_index


@dataclass(frozen=True)
class Decision:
    information_state: torch.Tensor
    legal_actions: tuple
    action: int
    old_log_probability: float
    old_value: float
    acting_player: int
    phase: int
    age: int
    policy_id: int
    game_id: int
    decision_index: int
    target_return: float
    old_legal_log_probabilities: tuple = ()


@dataclass(frozen=True)
class GameTrajectory:
    task_id: tuple
    game_id: int
    decisions: tuple
    returns: tuple
    terminal_reason: str
    transcript: tuple
    chance_count: int
    player_decision_count: int


def current_policy_seat(game_index):
    return game_index % 2


def sample_categorical(actions, probabilities, unit):
    if len(actions) != len(probabilities) or not actions:
        raise RolloutError("categorical actions and probabilities must be non-empty and aligned")
    if not 0.0 <= unit < 1.0:
        raise RolloutError("categorical variate must be in [0, 1)")
    ordered = sorted(zip(actions, probabilities))
    if any(not math.isfinite(probability) or probability < 0.0 for _, probability in ordered):
        raise RolloutError("categorical probabilities must be finite and non-negative")
    total = math.fsum(probability for _, probability in ordered)
    if not math.isfinite(total) or total <= 0.0:
        raise RolloutError("categorical probability sum must be positive and finite")
    cumulative = 0.0
    for action, probability in ordered:
        cumulative += probability / total
        if cumulative > unit:
            return action
    return ordered[-1][0]


def _unit_interval(seed):
    return (seed >> 11) / float(1 << 53)


def _information_tensor(state, player):
    values = torch.tensor(state.information_state_tensor(player), dtype=torch.float32)
    rounded = torch.round(values)
    if not torch.all(torch.isfinite(values)) or not torch.equal(values, rounded):
        raise RolloutError("information state tensor must contain finite integers")
    if torch.min(rounded).item() < -32768 or torch.max(rounded).item() > 32767:
        raise RolloutError("information state tensor exceeds int16 storage contract")
    return rounded.to(torch.int16)


def _decision_metadata(state, player):
    observation = json.loads(state.observation_string(player))
    return int(observation["current"][0]), int(observation["tracks"][0])


def _validate_policy_output(output, legal_actions):
    if len(output.probabilities) != len(legal_actions):
        raise RolloutError("policy probability count must match legal actions")
    if not math.isfinite(output.value) or not -1.0 <= output.value <= 1.0:
        raise RolloutError("policy value must be finite and in [-1, 1]")
    total = math.fsum(output.probabilities)
    if not math.isfinite(total) or abs(total - 1.0) > 1e-6:
        raise RolloutError("policy legal probability sum error exceeds 1e-6")


def collect_game(game, task, master_seed=MASTER_SEED):
    state = game.new_initial_state()
    transcript = []
    decisions = []
    chance_index = 0
    decision_index = 0
    game_id = (task.update << 32) | task.game_index

    while not state.is_terminal():
        if len(transcript) >= game.max_history_length():
            raise RolloutError("game exceeded MaxHistoryLength")
        if state.is_chance_node():
            outcomes = state.chance_outcomes()
            seed = derive_seed(
                master_seed,
                STREAM_TAGS["chance"],
                task.update,
                task.game_index,
                chance_index,
            )
            action = sample_categorical(
                [action for action, _ in outcomes],
                [probability for _, probability in outcomes],
                _unit_interval(seed),
            )
            transcript.append(("chance", action))
            chance_index += 1
            state.apply_action(action)
            continue

        player = state.current_player()
        if player not in (0, 1):
            raise RolloutError(f"unexpected current player {player}")
        legal_actions = tuple(sorted(state.legal_actions()))
        if not legal_actions:
            raise RolloutError("player decision has no legal actions")
        information_state = _information_tensor(state, player)
        assignment = task.seats[player]
        output = assignment.policy.evaluate(information_state, legal_actions)
        _validate_policy_output(output, legal_actions)
        seed = derive_seed(
            master_seed,
            STREAM_TAGS["policy"],
            task.update,
            task.game_index,
            player,
            decision_index,
            assignment.policy_id
            if assignment.sampling_id is None
            else assignment.sampling_id,
        )
        action = sample_categorical(
            legal_actions, output.probabilities, _unit_interval(seed)
        )
        probability = output.probabilities[legal_actions.index(action)]
        if probability <= 0.0:
            raise RolloutError("sampled action has zero probability")
        if assignment.record:
            old_legal_log_probabilities = tuple(
                math.log(value) for value in output.probabilities
            )
            selected_offset = legal_actions.index(action)
            phase, age = _decision_metadata(state, player)
            decisions.append(
                Decision(
                    information_state=information_state,
                    legal_actions=legal_actions,
                    action=action,
                    old_log_probability=old_legal_log_probabilities[
                        selected_offset
                    ],
                    old_value=output.value,
                    acting_player=player,
                    phase=phase,
                    age=age,
                    policy_id=assignment.policy_id,
                    game_id=game_id,
                    decision_index=decision_index,
                    target_return=0.0,
                    old_legal_log_probabilities=old_legal_log_probabilities,
                )
            )
        transcript.append((f"player{player}", action))
        decision_index += 1
        if decision_index > game.max_game_length():
            raise RolloutError("game exceeded MaxGameLength")
        state.apply_action(action)

    returns = tuple(float(value) for value in state.returns())
    terminal = json.loads(state.observation_string(0))["terminal"]
    reason_index = int(terminal[0])
    if reason_index <= 0 or reason_index >= len(TERMINAL_REASONS):
        raise RolloutError(f"unknown terminal reason {reason_index}")
    completed = tuple(
        replace(decision, target_return=returns[decision.acting_player])
        for decision in decisions
    )
    return GameTrajectory(
        task_id=(task.update, task.game_index),
        game_id=game_id,
        decisions=completed,
        returns=returns,
        terminal_reason=TERMINAL_REASONS[reason_index],
        transcript=tuple(transcript),
        chance_count=chance_index,
        player_decision_count=decision_index,
    )


def iter_validation_cases(
    game, case_count, root_seed_start=30000, root_seed_end=30255
):
    if case_count <= 0 or root_seed_start < 30000 or root_seed_end > 30255:
        raise RolloutError("validation cases must use reserved positive root seeds")
    emitted = 0
    policy = UniformPolicy()
    assignment = PolicyAssignment(0, policy, True)
    for root_seed in range(root_seed_start, root_seed_end + 1):
        trajectory = collect_game(
            game,
            RolloutTask(0, 0, (assignment, assignment)),
            master_seed=root_seed,
        )
        for decision in trajectory.decisions:
            yield (
                root_seed,
                decision.decision_index,
                decision.information_state,
                decision.legal_actions,
            )
            emitted += 1
            if emitted == case_count:
                return
    raise RolloutError(
        f"reserved Validation roots produced {emitted} of {case_count} cases"
    )

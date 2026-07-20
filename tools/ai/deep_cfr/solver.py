from dataclasses import dataclass
import hashlib
import math
import statistics
import struct

import numpy as np
import pyspiel
import torch
from torch import nn

from tools.ai.ppo.contract import derive_seed
from tools.ai.ppo.model import masked_distribution, preprocess_information_state


STREAM_TAGS = {
    "chance": 0x4443465243480001,
    "opponent": 0x444346524F505001,
    "reservoir": 0x4443465252455301,
    "batch": 0x4443465242415401,
    "network": 0x444346524E455401,
}
SOLVER_SEEDS = (11, 23, 37, 53, 71)
KUHN_SEEDS = SOLVER_SEEDS


class DeepCfrError(RuntimeError):
    pass


def masked_softmax(logits, legal_mask):
    return masked_distribution(logits, legal_mask).probabilities


def masked_mse(outputs, targets, legal_mask, iterations):
    if (
        outputs.ndim != 2
        or targets.shape != outputs.shape
        or legal_mask.shape != outputs.shape
        or legal_mask.dtype != torch.bool
        or iterations.shape != (outputs.shape[0],)
        or not torch.all(torch.any(legal_mask, dim=1))
        or not torch.all(iterations > 0)
    ):
        raise DeepCfrError("masked MSE inputs violate the training contract")
    weighted_errors = torch.square(outputs - targets) * iterations.unsqueeze(1)
    return weighted_errors[legal_mask].mean()


def masked_strategy_mse(logits, targets, legal_mask, iterations):
    return masked_mse(
        masked_softmax(logits, legal_mask),
        targets,
        legal_mask,
        iterations,
    )


class Reservoir:
    def __init__(self, capacity, random, sample_random=None):
        if capacity <= 0:
            raise DeepCfrError("reservoir capacity must be positive")
        self.capacity = capacity
        self.random = random
        self.sample_random = sample_random or random
        self._items = []
        self.seen = 0

    def __len__(self):
        return len(self._items)

    @property
    def items(self):
        return tuple(self._items)

    def append(self, item):
        self.seen += 1
        if len(self._items) < self.capacity:
            self._items.append(item)
            return
        index = int(self.random.integers(0, self.seen))
        if index < self.capacity:
            self._items[index] = item

    def sample(self, count):
        if count <= 0 or count > len(self._items):
            raise DeepCfrError("reservoir sample count is invalid")
        indices = self.sample_random.choice(
            len(self._items), size=count, replace=False
        )
        return tuple(self._items[int(index)] for index in indices)


@dataclass(frozen=True)
class DeepCfrConfig:
    iterations: int = 100
    traversals: int = 20
    learning_rate: float = 1e-4
    advantage_hidden: tuple = (128, 128)
    strategy_hidden: tuple = (256, 256)
    advantage_train_steps: int = 1
    strategy_train_steps: int = 1
    advantage_batch_size: int = 32
    strategy_batch_size: int = 32
    advantage_capacity: int = 10000
    strategy_capacity: int = 10000
    torch_threads: int = 24

    def __post_init__(self):
        positive = (
            self.iterations,
            self.traversals,
            self.advantage_train_steps,
            self.strategy_train_steps,
            self.advantage_capacity,
            self.strategy_capacity,
            self.torch_threads,
        )
        if any(value <= 0 for value in positive):
            raise DeepCfrError("Deep CFR configuration values must be positive")
        if (
            not 0 < self.learning_rate
            or self.torch_threads > 24
            or (
                self.advantage_batch_size is not None
                and (
                    self.advantage_batch_size <= 0
                    or self.advantage_batch_size > self.advantage_capacity
                )
            )
            or (
                self.strategy_batch_size is not None
                and (
                    self.strategy_batch_size <= 0
                    or self.strategy_batch_size > self.strategy_capacity
                )
            )
            or not self.advantage_hidden
            or not self.strategy_hidden
            or any(value <= 0 for value in self.advantage_hidden)
            or any(value <= 0 for value in self.strategy_hidden)
        ):
            raise DeepCfrError("Deep CFR configuration violates the contract")


KUHN_SMOKE_CONFIG = DeepCfrConfig(
    iterations=75,
    traversals=150,
    learning_rate=1e-4,
    advantage_train_steps=150,
    strategy_train_steps=1500,
    advantage_batch_size=None,
    strategy_batch_size=None,
    advantage_capacity=60000,
    strategy_capacity=60000,
    torch_threads=1,
)


@dataclass(frozen=True)
class ExactMetrics:
    exploitability: float
    nash_conv: float


@dataclass(frozen=True)
class KuhnSmokeResult:
    metrics: tuple
    median_exploitability: float


@dataclass(frozen=True)
class _Sample:
    information_state: np.ndarray
    iteration: float
    target: np.ndarray
    legal_mask: np.ndarray


def enumerate_information_sets(game):
    input_size = len(game.new_initial_state().information_state_tensor(0))
    information_sets = {}
    pending = [game.new_initial_state()]
    while pending:
        state = pending.pop()
        if state.is_terminal():
            continue
        if state.is_chance_node():
            pending.extend(
                state.child(action) for action, _ in state.chance_outcomes()
            )
            continue
        player = state.current_player()
        key = state.information_state_string(player)
        legal_actions = tuple(state.legal_actions(player))
        information = np.asarray(
            state.information_state_tensor(player), dtype=np.float32
        )
        if (
            information.shape != (input_size,)
            or not np.all(np.isfinite(information))
            or not legal_actions
            or tuple(sorted(set(legal_actions))) != legal_actions
        ):
            raise DeepCfrError("information set violates the game contract")
        previous = information_sets.setdefault(
            key, (player, legal_actions, information)
        )
        if (
            previous[0] != player
            or previous[1] != legal_actions
            or not np.array_equal(previous[2], information)
        ):
            raise DeepCfrError("information set is not closed")
        pending.extend(state.child(action) for action in legal_actions)
    return information_sets


def validate_policy_mapping(game, mapping, information_sets=None):
    if information_sets is None:
        information_sets = enumerate_information_sets(game)
    if mapping.keys() != information_sets.keys():
        raise DeepCfrError("policy mapping is incomplete")
    maximum_error = 0.0
    for key, (_, legal_actions, _) in information_sets.items():
        actions = mapping[key]
        if tuple(action for action, _ in actions) != legal_actions:
            raise DeepCfrError("policy actions do not match the information set")
        probabilities = np.asarray(
            [probability for _, probability in actions], dtype=np.float64
        )
        error = abs(float(probabilities.sum()) - 1.0)
        maximum_error = max(maximum_error, error)
        if (
            not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0.0)
            or error > 1e-6
        ):
            raise DeepCfrError("policy probabilities are invalid")
    return {
        "information_sets": len(information_sets),
        "max_probability_error": maximum_error,
        "illegal_probability_mass": 0.0,
    }


class _Network(nn.Module):
    def __init__(self, input_size, hidden, output_size, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            layers = []
            previous = input_size
            for width in hidden:
                layers.extend((nn.Linear(previous, width), nn.ReLU()))
                previous = width
            layers.extend((nn.LayerNorm(previous), nn.Linear(previous, output_size)))
            self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.layers(preprocess_information_state(inputs))


class DeepCfrSolver:
    def __init__(self, game, config, seed):
        if game.num_players() != 2:
            raise DeepCfrError("Deep CFR requires two players")
        if game.get_type().dynamics != pyspiel.GameType.Dynamics.SEQUENTIAL:
            raise DeepCfrError("Deep CFR requires a sequential game")
        self.game = game
        self.config = config
        self.seed = seed
        torch.set_num_threads(config.torch_threads)
        torch.use_deterministic_algorithms(True)
        self.root = game.new_initial_state()
        self.input_size = len(self.root.information_state_tensor(0))
        self.action_count = game.num_distinct_actions()
        self.chance_random = self._random("chance")
        self.opponent_random = self._random("opponent")
        self.advantage_reservoirs = [
            Reservoir(
                config.advantage_capacity,
                self._random("reservoir", player),
                self._random("batch", player),
            )
            for player in range(2)
        ]
        self.strategy_reservoir = Reservoir(
            config.strategy_capacity,
            self._random("reservoir", 2),
            self._random("batch", 2),
        )
        self.advantage_networks = [
            self._network(config.advantage_hidden, player, 0)
            for player in range(2)
        ]
        self.strategy_network = self._network(config.strategy_hidden, 2, 0)
        self.strategy_optimizer = torch.optim.Adam(
            self.strategy_network.parameters(), lr=config.learning_rate
        )
        self.advantage_losses = [[], []]
        self.strategy_loss = None
        self.visited_nodes = 0
        self.completed_traversals = 0
        self._sample_digest = hashlib.sha256()
        self.solved = False

    def _random(self, stream, *fields):
        return np.random.default_rng(
            derive_seed(self.seed, STREAM_TAGS[stream], *fields)
        )

    def _network(self, hidden, player, iteration):
        seed = derive_seed(
            self.seed, STREAM_TAGS["network"], player, iteration
        )
        return _Network(self.input_size, hidden, self.action_count, seed)

    def _information_state(self, state, player):
        information = np.asarray(
            state.information_state_tensor(player), dtype=np.float32
        )
        if information.shape != (self.input_size,) or not np.all(
            np.isfinite(information)
        ):
            raise DeepCfrError("information state violates the model contract")
        return information

    def _legal_mask(self, legal_actions):
        if (
            not legal_actions
            or tuple(sorted(set(legal_actions))) != tuple(legal_actions)
            or legal_actions[0] < 0
            or legal_actions[-1] >= self.action_count
        ):
            raise DeepCfrError("legal actions violate the action contract")
        mask = np.zeros(self.action_count, dtype=np.bool_)
        mask[list(legal_actions)] = True
        return mask

    def _regret_strategy(self, state, player):
        legal_actions = tuple(state.legal_actions(player))
        information = self._information_state(state, player)
        with torch.inference_mode():
            raw = (
                self.advantage_networks[player](
                    torch.from_numpy(information).unsqueeze(0)
                )[0]
                .detach()
                .numpy()
            )
        positive = np.maximum(raw[list(legal_actions)], 0.0)
        strategy = np.zeros(self.action_count, dtype=np.float32)
        if float(positive.sum()) > 0:
            strategy[list(legal_actions)] = positive / positive.sum()
        else:
            strategy[legal_actions[int(np.argmax(raw[list(legal_actions)]))]] = 1.0
        return information, self._legal_mask(legal_actions), strategy

    def _record_sample(self, kind, player, sample):
        self._sample_digest.update(kind.encode() + b"\0")
        self._sample_digest.update(struct.pack(">Id", player, sample.iteration))
        for value, dtype in (
            (sample.information_state, ">f4"),
            (sample.target, ">f4"),
            (sample.legal_mask, "u1"),
        ):
            array = np.asarray(value, dtype=dtype)
            self._sample_digest.update(struct.pack(">I", array.size))
            self._sample_digest.update(array.tobytes())

    def _traverse(self, state, target_player, iteration):
        self.visited_nodes += 1
        if state.is_terminal():
            return state.returns()[target_player]
        if state.is_chance_node():
            outcomes, probabilities = zip(*state.chance_outcomes())
            action = int(self.chance_random.choice(outcomes, p=probabilities))
            return self._traverse(
                state.child(action), target_player, iteration
            )
        player = state.current_player()
        information, legal_mask, strategy = self._regret_strategy(state, player)
        legal_actions = tuple(state.legal_actions())
        if player == target_player:
            values = np.zeros(self.action_count, dtype=np.float32)
            for action in legal_actions:
                values[action] = self._traverse(
                    state.child(action), target_player, iteration
                )
            expected = float(np.dot(strategy, values))
            target = np.zeros(self.action_count, dtype=np.float32)
            target[list(legal_actions)] = values[list(legal_actions)] - expected
            sample = _Sample(
                information, float(iteration), target, legal_mask
            )
            self._record_sample("advantage", player, sample)
            self.advantage_reservoirs[player].append(sample)
            return expected
        sample = _Sample(
            information, float(iteration), strategy, legal_mask
        )
        self._record_sample("strategy", player, sample)
        self.strategy_reservoir.append(sample)
        probabilities = strategy[list(legal_actions)].astype(np.float64)
        probabilities /= probabilities.sum()
        action = int(
            self.opponent_random.choice(legal_actions, p=probabilities)
        )
        return self._traverse(state.child(action), target_player, iteration)

    def _train(
        self, network, optimizer, reservoir, steps, batch_size, strategy=False
    ):
        if batch_size is not None and len(reservoir) < batch_size:
            raise DeepCfrError("reservoir does not contain a complete batch")
        network.train()
        loss = None
        full_batch = (
            self._aggregate_samples(reservoir.items)
            if batch_size is None
            else None
        )
        for _ in range(steps):
            if full_batch is None:
                samples = reservoir.sample(batch_size)
                normalizer = None
            else:
                samples, normalizer = full_batch
            information = torch.from_numpy(
                np.stack([sample.information_state for sample in samples])
            )
            targets = torch.from_numpy(
                np.stack([sample.target for sample in samples])
            )
            legal_masks = torch.from_numpy(
                np.stack([sample.legal_mask for sample in samples])
            )
            iterations = torch.tensor(
                [sample.iteration for sample in samples], dtype=torch.float32
            )
            optimizer.zero_grad()
            outputs = network(information)
            if normalizer is None:
                loss = (
                    masked_strategy_mse(
                        outputs, targets, legal_masks, iterations
                    )
                    if strategy
                    else masked_mse(
                        outputs, targets, legal_masks, iterations
                    )
                )
            else:
                if strategy:
                    outputs = masked_softmax(outputs, legal_masks)
                loss = (
                    torch.square(outputs - targets)
                    * iterations.unsqueeze(1)
                )[legal_masks].sum() / normalizer
            loss.backward()
            optimizer.step()
        network.eval()
        return float(loss.detach())

    def _aggregate_samples(self, samples):
        groups = {}
        normalizer = 0
        for sample in samples:
            key = (
                sample.information_state.tobytes(),
                sample.legal_mask.tobytes(),
            )
            normalizer += int(sample.legal_mask.sum())
            group = groups.get(key)
            if group is None:
                groups[key] = [
                    sample.information_state,
                    sample.legal_mask,
                    sample.iteration * sample.target,
                    sample.iteration,
                ]
            else:
                group[2] += sample.iteration * sample.target
                group[3] += sample.iteration
        aggregated = tuple(
            _Sample(information, weight, target_sum / weight, legal_mask)
            for information, legal_mask, target_sum, weight in groups.values()
        )
        if not aggregated or normalizer <= 0:
            raise DeepCfrError("reservoir does not contain training samples")
        return aggregated, normalizer

    def solve(self):
        for iteration in range(1, self.config.iterations + 1):
            for player in range(2):
                for traversal in range(self.config.traversals):
                    self._sample_digest.update(
                        b"task\0"
                        + struct.pack(">III", iteration, player, traversal)
                    )
                    self._traverse(self.root, player, iteration)
                    self.completed_traversals += 1
                if not self.advantage_reservoirs[player]:
                    self.advantage_losses[player].append(None)
                    continue
                network = self._network(
                    self.config.advantage_hidden, player, iteration
                )
                optimizer = torch.optim.Adam(
                    network.parameters(), lr=self.config.learning_rate
                )
                self.advantage_losses[player].append(
                    self._train(
                        network,
                        optimizer,
                        self.advantage_reservoirs[player],
                        self.config.advantage_train_steps,
                        self.config.advantage_batch_size,
                    )
                )
                self.advantage_networks[player] = network
        self.strategy_loss = self._train(
            self.strategy_network,
            self.strategy_optimizer,
            self.strategy_reservoir,
            self.config.strategy_train_steps,
            self.config.strategy_batch_size,
            strategy=True,
        )
        self.solved = True
        return self

    def training_metrics(self):
        if not self.solved:
            raise DeepCfrError("solver has not completed")
        losses = [
            loss
            for player_losses in self.advantage_losses
            for loss in player_losses
            if loss is not None
        ] + [self.strategy_loss]
        if not all(math.isfinite(loss) for loss in losses):
            raise DeepCfrError("training produced a non-finite loss")
        return {
            "version": 1,
            "completed_traversals": self.completed_traversals,
            "visited_nodes": self.visited_nodes,
            "sample_sequence_sha256": self._sample_digest.hexdigest(),
            "advantage": [
                {
                    "seen": reservoir.seen,
                    "retained": len(reservoir),
                    "losses": list(self.advantage_losses[player]),
                }
                for player, reservoir in enumerate(
                    self.advantage_reservoirs
                )
            ],
            "strategy": {
                "seen": self.strategy_reservoir.seen,
                "retained": len(self.strategy_reservoir),
                "loss": self.strategy_loss,
            },
        }

    def policy_mapping(self, batch_size=128):
        if not self.solved:
            raise DeepCfrError("solver has not completed")
        if batch_size <= 0:
            raise DeepCfrError("policy batch size must be positive")
        information_sets = enumerate_information_sets(self.game)
        entries = sorted(information_sets.items())
        mapping = {}
        for offset in range(0, len(entries), batch_size):
            batch = entries[offset : offset + batch_size]
            information = torch.from_numpy(
                np.stack([value[2] for _, value in batch])
            )
            legal_masks = torch.from_numpy(
                np.stack(
                    [
                        self._legal_mask(value[1])
                        for _, value in batch
                    ]
                )
            )
            with torch.inference_mode():
                probabilities = masked_softmax(
                    self.strategy_network(information), legal_masks
                )
            if not torch.all(probabilities[~legal_masks] == 0.0):
                raise DeepCfrError("policy assigns probability to an illegal action")
            for row, (key, (_, legal_actions, _)) in enumerate(batch):
                values = probabilities[row, list(legal_actions)]
                if (
                    not torch.all(torch.isfinite(values))
                    or not torch.all(values >= 0.0)
                    or abs(float(values.sum()) - 1.0) > 1e-6
                ):
                    raise DeepCfrError("policy probabilities are invalid")
                mapping[key] = [
                    (action, float(probabilities[row, action]))
                    for action in legal_actions
                ]
        validate_policy_mapping(self.game, mapping, information_sets)
        return mapping

    def exact_metrics(self, mapping=None):
        if mapping is None:
            mapping = self.policy_mapping()
        return ExactMetrics(
            pyspiel.exploitability(self.game, mapping),
            pyspiel.nash_conv(self.game, mapping),
        )


def run_kuhn_smoke():
    game = pyspiel.load_game("kuhn_poker")
    metrics = tuple(
        (
            seed,
            DeepCfrSolver(
                game, KUHN_SMOKE_CONFIG, seed=seed
            ).solve().exact_metrics(),
        )
        for seed in KUHN_SEEDS
    )
    return KuhnSmokeResult(
        metrics,
        statistics.median(
            result.exploitability for _, result in metrics
        ),
    )

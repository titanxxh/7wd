"""On-policy games against the current network, past versions and rule bots."""

import importlib.util
import multiprocessing as mp
import os
import random
import time
from collections import defaultdict, deque
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyspiel
import torch

from .model import ACTIONS, OBSERVATION, capture_stream, compact_cpu_policy, gb10_runtime
from .opponents import TunedGreedy, rule_groups
from .selfplay import Decision, Episode, Lane


FEATURE_BLOCK_ROWS = 8192
DEFAULT_GRAPH_LIMIT = 64


@dataclass
class Match:
    episode: Episode
    opponent: str
    learner: int | None  # Both seats supply on-policy decisions in a mirror game.
    snapshot: int | None = None


class Observer:
    def __init__(self, game):
        observer = game.make_observer(pyspiel.IIGObservationType(perfect_recall=False), {})
        self.buffer = pyspiel._Observation(game, observer)
        self.view = np.frombuffer(self.buffer, np.float32)
        if self.view.shape != (OBSERVATION,) or game.num_distinct_actions() != ACTIONS:
            raise ValueError("unexpected observation or registry size")

    def write(self, state, seat, target):
        self.buffer.set_from(state, seat)
        target[:] = self.view


def feature_buffer(template, rows):
    capacity = rows + (-rows % FEATURE_BLOCK_ROWS)
    return template.new_empty((capacity, template.size(1)))[:rows]


def reorder_features(blocks, order):
    rows = len(order)
    if rows != sum(block.size(0) for block in blocks):
        raise ValueError("unused rollout features")
    if not order.is_cuda or rows < FEATURE_BLOCK_ROWS:
        return torch.cat(blocks).index_select(0, order)

    # Each copy is about 1 GB. Slightly longer games would otherwise leave
    # behind pairs of cached CUDA blocks too small for the next update.
    # Only storage capacity is rounded. PPO sees exactly the sampled rows.
    data = torch.cat(blocks, out=feature_buffer(blocks[0], rows))
    return torch.index_select(data, 0, order, out=feature_buffer(data, rows))


class Features:
    """Retain fixed perspective inputs on the GPU until this update is packed."""

    def __init__(self):
        self.rows = defaultdict(list)
        self.blocks = []
        self.size = 0

    def record(self, lanes, encoded):
        self.blocks.append(encoded)
        for index, lane in enumerate(lanes):
            self.rows[lane.seed].append(self.size + index)
        self.size += len(lanes)

    def pack(self, matches, model):
        # Games finish at different times. Restore game/decision order for GAE.
        device = next(model.parameters()).device
        order, uncached = [], []
        for match in matches:
            ep = match.episode
            if ep.seed in self.rows:
                indices = self.rows[ep.seed]
                if len(indices) != len(ep.decisions):
                    raise ValueError("missing cached decision")
                order.extend(indices)
            else:
                start = self.size + len(uncached)
                order.extend(range(start, start + len(ep.decisions)))
                uncached.extend(ep.decisions)
        blocks = self.blocks.copy()
        for i in range(0, len(uncached), FEATURE_BLOCK_ROWS):
            obs = np.stack([s.observation for s in uncached[i:i + FEATURE_BLOCK_ROWS]])
            blocks.append(model.inputs(torch.from_numpy(obs).to(device)))
        return reorder_features(blocks, torch.tensor(order, device=device, dtype=torch.int64))


def padded_actions(legal):
    ids = np.full((len(legal), max(map(len, legal))), -1, dtype=np.int64)
    for i, actions in enumerate(legal):
        ids[i, :len(actions)] = actions
    return ids


def _load_ladder():
    # A second module initializer in pyspiel shares its exact State and Bot
    # bindings and registration tables, without linking OpenSpiel twice.
    spec = importlib.util.spec_from_file_location("_duel_ladder", pyspiel.__file__)
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except ImportError as error:
        raise ImportError("rebuild pyspiel with the ladder module from this checkout") from error
    return module


_ladder = _load_ladder()


def _forward(model, obs, order):
    encoded = model.inputs(obs, order)
    hidden = model.policy.trunk(encoded)
    logits = model.policy.policy(hidden)
    values = model.policy.value(hidden).float().squeeze(-1).tanh()
    return encoded, logits, values


class _RolloutGraphs:
    """Capture the common full-precision actor shapes without padding games."""

    def __init__(self):
        self.seen = defaultdict(int)
        self.graphs = {}
        self.limit = DEFAULT_GRAPH_LIMIT

    def forward(self, model, obs, ids, order, *, retain_features=True):
        key = (model, len(obs))
        self.seen[key] += 1
        if key not in self.graphs and self.seen[key] == 8 and len(self.graphs) < self.limit:
            # Captured parameters are updated in-place at the next boundary.
            # The gather and softmax keep their original, variable widths.
            graph = torch.cuda.CUDAGraph()
            stream = capture_stream(obs.device)
            stream.wait_stream(torch.cuda.current_stream(obs.device))
            # CUDA shares its RNG bookkeeping across captures. Create that
            # storage outside inference mode so PPO may update it later.
            with torch.cuda.stream(stream), torch.inference_mode(False), torch.no_grad():
                graph.capture_begin()
                try:
                    outputs = _forward(model, obs, order)
                finally:
                    graph.capture_end()
            torch.cuda.current_stream(obs.device).wait_stream(stream)
            self.graphs[key] = (graph, obs, order, outputs)
        if key in self.graphs:
            graph, fixed, fixed_order, (encoded, raw, values) = self.graphs[key]
            if obs is not fixed:
                fixed.copy_(obs)
                fixed_order.copy_(order)
            graph.replay()
            # PPO saves these beyond the next replay. Search only consumes
            # the scores and must not retain an alias to captured storage.
            if retain_features:
                encoded = encoded.clone()
        else:
            encoded, raw, values = _forward(model, obs, order)
        logits = raw.gather(1, ids.clamp_min(0)).float()
        return (encoded if retain_features else None,
                logits.masked_fill(ids < 0, model.policy.masked_logit), values)


def _choose(model, batch, save, device, compact, cache, overlap, graphs):
    rows = batch.observe(save)
    if rows is None:
        return
    lanes, obs, actions, slots = rows
    order = torch.from_numpy(slots).to(device, non_blocking=overlap)
    ids = torch.from_numpy(actions).to(device, non_blocking=overlap)
    inputs = torch.from_numpy(obs).to(device, non_blocking=overlap)
    if graphs is not None:
        encoded, logits, values = graphs.forward(model, inputs, ids, order)
    else:
        encoded = model.inputs(inputs, order)
        logits, values = model.policy.legal_heads(model.policy.trunk(encoded), ids, compact)
    if cache is not None:
        cache.record(lanes, encoded)
    logp = logits.log_softmax(1)
    if overlap:
        host_logp = torch.empty_like(logp, device="cpu", pin_memory=True)
        host_values = torch.empty_like(values, device="cpu", pin_memory=True)
        host_logp.copy_(logp, non_blocking=True)
        host_values.copy_(values, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        # While the GPU finishes this group, advance another independent
        # group. No game may sample until its own probability row is ready.
        yield
        ready.synchronize()
        logp, values = host_logp, host_values
    probabilities = logp.cpu().numpy()
    batch.apply(np.exp(probabilities), probabilities, values.cpu().numpy(),
                Decision if save else None)


def _start(game, seeds, opponent, history=None, snapshot=None):
    bots = None
    if isinstance(opponent, TunedGreedy):
        bots = [pyspiel.load_bot("duel_tuned_greedy", game, p, {"token": opponent.token})
                for p in (0, 1)]
        opponent = "tuned_greedy"
    elif opponent in ("greedy", "one_step", "strategist"):
        bots = [pyspiel.load_bot("duel_" + opponent, game, p) for p in (0, 1)]
    elif opponent == "history":
        if history is None or snapshot is None:
            raise ValueError("a historical opponent must be frozen and identified")
    elif opponent != "self":
        raise ValueError("unknown opponent")

    lanes = [Lane(game, seed) for seed in seeds]
    return _ladder.Batch(lanes, opponent == "self", bots), lanes, opponent


def _matches(model, seeds, opponent, history, snapshot, cache, overlap=False, graphs=None):
    game = pyspiel.load_game("seven_wonders_duel")
    batch, lanes, opponent = _start(game, seeds, opponent, history, snapshot)
    device = next(model.parameters()).device
    compact = device.type == "cpu" and len(lanes) <= 8 and compact_cpu_policy()
    while batch.advance():
        yield from _choose(model, batch, True, device, compact, cache, overlap, graphs)
        if opponent == "history":
            yield from _choose(history, batch, False, device, compact, None, overlap, graphs)
    return [
        Match(l.episode(), opponent, None if opponent == "self" else l.seed % 2, snapshot)
        for l in lanes
    ]


def _drain(groups):
    pending = deque(groups)
    result = []
    while pending:
        group = pending.popleft()
        try:
            next(group)
        except StopIteration as done:
            result.extend(done.value)
        else:
            pending.append(group)
    return result


@torch.inference_mode()
def play_matches(model, seeds, opponent="self", history=None, snapshot=None, cache=None):
    """All seeds are independent. Even and odd seeds alternate the learning seat."""
    return _drain([_matches(model, seeds, opponent, history, snapshot, cache)])


class NeuralSampler:
    """Interleave whole, unmodified batches on the current CUDA stream."""

    def __init__(self, model, slots=3, graphs=True):
        device = next(model.parameters()).device
        self.overlap = device.type == "cuda" and slots > 1
        self.graphs = _RolloutGraphs() if graphs and gb10_runtime(device) else None
        self.history = [deepcopy(model).requires_grad_(False).eval()
                        for _ in range(slots if self.overlap else 1)]

    @torch.inference_mode()
    def collect(self, model, first_seed, games, batch, snapshots, cache):
        nrules = games // 4
        rng = random.Random(f"snapshot/{first_seed}")
        plan = [(seeds, None) for seeds in batches(first_seed + nrules, games // 2, batch)]
        plan += [(seeds, rng.choice(sorted(snapshots)))
                 for seeds in batches(first_seed + games - nrules, nrules, min(batch, 128))]
        work = iter(plan)

        def slot(history):
            matches = []
            for seeds, index in work:
                if index is not None:
                    history.load_state_dict(snapshots[index])
                name = "self" if index is None else "history"
                matches.extend((yield from _matches(
                    model, seeds, name, history, index, cache, self.overlap, self.graphs
                )))
            return matches

        return _drain(slot(history) for history in self.history)


def _init_worker(shared):
    global _actor
    os.environ["DUEL_BOT_SERIAL"] = "1"
    torch.set_num_threads(1)
    _actor = shared.eval()


def _rule_batch(opponent, seeds):
    return play_matches(_actor, seeds, opponent)


def _predict_groups(actor, groups):
    # The pinned CPU GEMM produces the same rows for independent multi-row
    # groups. Keep all GEMV calls separate, including late single survivors.
    if len(groups) == 1:
        _, obs, ids, order = groups[0]
    else:
        obs = np.concatenate([x for _, x, _, _ in groups])
        order = np.concatenate([p for _, _, _, p in groups])
        width = max(a.shape[1] for _, _, a, _ in groups)
        ids = np.full((len(obs), width), -1, dtype=np.int64)
        start = 0
        for _, _, actions, _ in groups:
            ids[start:start + len(actions), :actions.shape[1]] = actions
            start += len(actions)
    hidden = actor.policy.trunk(actor.inputs(torch.from_numpy(obs), torch.from_numpy(order)))
    logits, values = actor.policy.legal_heads(hidden, torch.from_numpy(ids), compact=True)
    start = 0
    for batch, _, actions, _ in groups:
        end = start + len(actions)
        # Retain the original softmax width, random streams and row order.
        logp = logits[start:end, :actions.shape[1]].log_softmax(1).numpy()
        batch.apply(np.exp(logp), logp, values[start:end].numpy(), Decision)
        start = end


@torch.inference_mode()
def _rule_games(work, threads):
    """Rotate through a fixed queue, independent of CPU completion order."""
    game = pyspiel.load_game("seven_wonders_duel")
    matches = []
    with ThreadPoolExecutor(max_workers=threads) as searches:
        pending = deque()

        def submit(group):
            pending.append((group, searches.submit(group[0].advance)))

        for opponent, seeds in work:
            submit(_start(game, seeds, opponent))
        while pending:
            ready = []
            again = []
            for _ in range(min(len(pending), 8)):
                group, future = pending.popleft()
                batch, lanes, opponent = group
                if not future.result():
                    matches.extend(Match(l.episode(), opponent, l.seed % 2) for l in lanes)
                    continue
                rows = batch.observe(True)
                if rows is None:
                    submit(group)
                    continue
                _, obs, ids, order = rows
                if len(obs) == 1:
                    _predict_groups(_actor, [(batch, obs, ids, order)])
                    submit(group)
                else:
                    ready.append((batch, obs, ids, order))
                    again.append(group)
            if ready:
                _predict_groups(_actor, ready)
                for group in again:
                    submit(group)
    # Send one shared FP32 buffer instead of pickling thousands of NumPy
    # arrays. Allocate per result: a later collect must not mutate old games.
    count = sum(len(m.episode.decisions) for m in matches)
    storage = torch.empty((count, OBSERVATION), dtype=torch.float32).share_memory_()
    for step, row in zip(_steps(matches), storage.numpy(), strict=True):
        row[:] = step.observation
        step.observation = None
    return matches, storage


def _steps(matches):
    for match in matches:
        yield from match.episode.decisions


def _receive_rules(result):
    matches, storage = result
    for step, row in zip(_steps(matches), storage.numpy(), strict=True):
        step.observation = row
    return matches


def batches(start, count, size):
    for first in range(start, start + count, size):
        yield range(first, min(first + size, start + count))


class Pool:
    """Run independent CPU games while the GPU samples both neural matchups."""

    def __init__(self, model, jobs):
        self.actor = deepcopy(model).cpu().requires_grad_(False).share_memory()
        self.neural = NeuralSampler(model)
        # Two independent dispatchers keep CPU search busy without loading
        # the same actor once per core. Other BLAS builds keep their own
        # original batch shapes until their reduction order is verified.
        self.jobs = jobs
        device = next(model.parameters()).device
        self.grouped = jobs >= 8 and gb10_runtime(device) and compact_cpu_policy()
        self.workers = ProcessPoolExecutor(
            max_workers=2 if self.grouped else jobs, mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(self.actor,),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.workers.shutdown(wait=True, cancel_futures=True)

    def collect(self, model, first_seed, games, one_step, snapshots, batch=384, cache=None,
                tuned=None, on_neural_ready=None):
        if first_seed % 2:
            raise ValueError("start with an even seed")
        groups = rule_groups(games, one_step, tuned)
        start = time.monotonic()
        # Previous futures must all have completed before publishing new weights.
        self.actor.load_state_dict(model.state_dict())
        # Keep the original per-opponent seed ranges and neural batch shapes.
        # Start the costly rule searches first and distribute them evenly.
        work = []
        offset = 0
        for name, count in groups:
            size = 1 if name == "one_step" else 8
            for seeds in batches(first_seed + offset, count, size):
                work.append((name, seeds))
            offset += count
        work.sort(key=lambda item: item[0] == "greedy")
        if self.grouped:
            tasks = [self.workers.submit(_rule_games, work[i::2], (self.jobs + 1 - i) // 2)
                     for i in range(2)]
        else:
            tasks = [self.workers.submit(_rule_batch, *args) for args in work]

        matches = self.neural.collect(model, first_seed, games, batch, snapshots, cache)
        neural_seconds = time.monotonic() - start
        if self.grouped and on_neural_ready and not all(task.done() for task in tasks):
            on_neural_ready(matches, model)
        for task in tasks:
            result = task.result()
            matches.extend(_receive_rules(result) if self.grouped else result)
        matches.sort(key=lambda m: m.episode.seed)
        if [m.episode.seed for m in matches] != list(range(first_seed, first_seed + games)):
            raise RuntimeError("missing, duplicate or out-of-domain match")
        return matches, {"neural_seconds": neural_seconds, "rollout_seconds": time.monotonic() - start}

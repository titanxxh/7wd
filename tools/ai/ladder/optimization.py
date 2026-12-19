"""Seat-local GAE and updates from one fixed behavior policy."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import lru_cache
from importlib.util import find_spec

import numpy as np
import torch

from .model import advantages, capture_stream, gb10_runtime, objective
from .rollouts import Features, _ladder, feature_buffer
from .selfplay import REASONS, verify
from .terminal_heads import margin_metrics, terminal_labels


def summarize(matches):
    groups = defaultdict(list)
    for match in matches:
        groups[match.opponent].append(match)
    stats = {}
    for name, group in groups.items():
        seats = Counter()
        rewards = []
        endings = Counter()
        for match in group:
            episode = match.episode
            endings[REASONS[episode.reason]] += 1
            if match.learner is not None:
                rewards.append(episode.returns[match.learner])
            seats.update(step.seat for step in episode.decisions)
        stats[name] = {
            "games": len(group),
            "decisions": [seats[0], seats[1]],
            "terminals": dict(endings),
            "score": (np.mean(rewards).item() + 1) / 2 if rewards else None,
        }
    return stats


def verify_sample(matches, all_games=False):
    # Reconstruct at least one full trajectory per opponent and learning seat.
    checked = set()
    for match in matches:
        key = (match.opponent, match.learner)
        if all_games or key not in checked:
            verify(match.episode, match.learner)
            checked.add(key)
    return len(matches) if all_games else len(checked)


def _pack(matches, model, cache=None):
    device = next(model.parameters()).device
    heads = model.policy.terminal_heads
    decisions = []
    estimates, reasons, margins, rewards, valid = [], [], [], [], []
    for match in matches:
        episode = match.episode
        if (match.learner is None) != (match.opponent == "self"):
            raise ValueError("only self-play can use both seats")
        outcomes, scores, scored = terminal_labels(episode, heads, match.learner)
        decisions.extend(episode.decisions)
        estimates.extend(advantages(episode.decisions, episode.returns))
        reasons.extend(outcomes[d.seat] for d in episode.decisions)
        margins.extend(scores[d.seat] for d in episode.decisions)
        if heads.scoring_margin:
            valid.extend([scored] * len(episode.decisions))
        rewards.extend(episode.returns[d.seat] for d in episode.decisions)

    encoded = (cache if cache is not None else Features()).pack(matches, model)
    ids, columns, legal_count = _ladder.pack_actions(decisions)
    batch = (
        encoded,
        torch.from_numpy(ids).to(device),
        torch.from_numpy(columns).to(device),
        torch.tensor([s.logp for s in decisions], dtype=torch.float32, device=device),
        torch.tensor([s.value for s in decisions], dtype=torch.float32, device=device),
        torch.tensor(estimates, dtype=torch.float32, device=device),
        torch.tensor(reasons, dtype=torch.int64, device=device),
        torch.tensor(margins, dtype=torch.int64, device=device),
    )
    if heads.scoring_margin:
        batch += (torch.tensor(valid, dtype=torch.bool, device=device),)
    targets = torch.tensor(rewards, dtype=torch.float32, device=device)
    return batch, targets, legal_count


class TrainingFeatures(Features):
    """Pack completed neural games while the two rule workers finish."""

    def __init__(self):
        super().__init__()
        self.prepared = None

    def prepare(self, matches, model):
        # GAE stops at the end of each episode. Only the final statistics
        # and legal padding need all rows, in the original seed order.
        suffix = sorted(matches, key=lambda m: m.episode.seed)
        self.prepared = suffix, model.policy.terminal_heads, _pack(suffix, model, self)
        self.rows.clear()
        self.blocks.clear()
        self.size = 0

    def combine(self, matches, model):
        suffix, heads, (right, rewards, count) = self.prepared
        if model.policy.terminal_heads != heads:
            raise ValueError("prepacked terminal targets differ from the learner")
        split = len(matches) - len(suffix)
        if split <= 0 or any(m is not n for m, n in zip(matches[split:], suffix, strict=True)):
            raise ValueError("prepacked games differ from the neural suffix")

        self.prepared = None
        left, targets, legal = _pack(matches[:split], model)
        rows = len(targets) + len(rewards)
        encoded = torch.cat((left[0], right[0]), out=feature_buffer(left[0], rows))
        width = max(left[1].size(1), right[1].size(1))
        ids = left[1].new_full((rows, width), -1)
        ids[:len(targets), :left[1].size(1)] = left[1]
        ids[len(targets):, :right[1].size(1)] = right[1]
        rest = [torch.cat(pair) for pair in zip(left[2:], right[2:], strict=True)]
        return (encoded, ids, *rest), torch.cat((targets, rewards)), legal + count


def tensors(matches, model, cache=None):
    if isinstance(cache, TrainingFeatures) and cache.prepared is not None:
        batch, targets, legal_count = cache.combine(matches, model)
    else:
        batch, targets, legal_count = _pack(matches, model, cache)
    return batch, {
        "old_value_mse": (batch[4] - targets).square().mean().item(),
        "old_value_mean": batch[4].mean().item(),
        "mean_return": targets.mean().item(),
        "mean_legal": legal_count / len(targets),
    }


def _full_heads(policy, ids, minibatch):
    device = ids.device
    if (gb10_runtime(device) and minibatch == 4096 and ids.ndim == 2
            and ids.size(0) >= minibatch and ids.dtype == torch.int64 and 0 < ids.size(1) <= 512
            and policy.policy.weight.shape == (4512, 512)
            and policy.policy.weight.dtype == policy.policy.bias.dtype == torch.float32
            and policy.policy.weight.is_contiguous() and policy.policy.bias.is_contiguous()
            and policy.policy.weight.device == policy.policy.bias.device == device
            and find_spec("triton") is not None):
        from . import gb10
        if gb10.ordered_rows(ids) and gb10.compatible(device):
            return lambda hidden, legal: gb10.legal_heads(policy, hidden, legal)
    return policy.legal_heads


def _backward(policy, batch, rows, heads):
    obs, ids, *targets = [t.index_select(0, rows) for t in batch]
    hidden = policy.trunk(obs)
    logits, values = heads(hidden, ids)
    loss = objective(logits, values, policy.outcome(hidden).float(),
                     policy.margin(hidden).float(), *targets)
    loss["total"].backward()
    return loss


@lru_cache(maxsize=None)
def _backward_pool(device):
    # One learner per device. Each update completes before the next capture
    # and never replays its old graph. Own the pool across captures so those
    # temporary allocations can be recycled even after the graph is gone.
    with torch.cuda.device(device):
        return torch.cuda.MemPool()


class _BackwardGraph:
    """One update only. The batch and parameters keep their storage until the last epoch."""

    def __init__(self, policy, batch, rows, heads):
        self.rows = rows.clone()
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin(pool=_backward_pool(rows.device).id)
        try:
            self.loss = _backward(policy, batch, self.rows, heads)
        finally:
            self.graph.capture_end()
        # Capturing with grad=None makes backward overwrite its private buffers.
        # A partial minibatch uses its own gradients and must not replace these.
        self.gradients = [(p, p.grad) for p in policy.parameters() if p.grad is not None]

    def run(self, rows):
        self.rows.copy_(rows)
        for parameter, grad in self.gradients:
            parameter.grad = grad
        self.graph.replay()
        return self.loss


def optimize(model, optimizer, matches, seed, epochs=4, minibatch=4096, cache=None):
    batch, diagnostics = tensors(matches, model, cache)
    count = batch[0].size(0)
    device = batch[0].device
    rng = torch.Generator(device=device).manual_seed(seed)
    # Sanity check before the first optimizer step, stratified across seeds.
    with torch.no_grad():
        probe = torch.arange(0, count, max(1, count // 2048), device=device)
        obs, ids, actions, old_logp, old_values = [
            t.index_select(0, probe) for t in batch[:5]
        ]
        logits, values = model.policy.legal_heads(model.policy.trunk(obs), ids)
        logp = logits.log_softmax(1).gather(1, actions[:, None]).squeeze(1)
        discrepancy = torch.maximum((logp - old_logp).abs().max(), (values - old_values).abs().max())
        if not discrepancy.item() <= 5e-4:
            raise ValueError(f"behavior policy changed before optimization: {discrepancy}")
        diagnostics["behavior_error"] = discrepancy.item()
    means = defaultdict(float)
    maximum = torch.zeros((), device=device)
    model.train()
    full_heads = _full_heads(model.policy, batch[1], minibatch)
    # Only the verified DGX path has a fixed kernel schedule. Warm up on
    # the capture stream using real steps. Random draws, clipping (including
    # its non-finite check), Adam and the partial final batch stay eager.
    stream = None
    if full_heads != model.policy.legal_heads and count >= 6 * minibatch:
        stream = capture_stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
    graph = None
    warmed = 0
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        for _ in range(epochs):
            indices = torch.randperm(count, device=device, generator=rng)
            for rows in indices.split(minibatch):
                optimizer.zero_grad(set_to_none=True)
                if len(rows) != minibatch:
                    loss = _backward(model.policy, batch, rows, model.policy.legal_heads)
                elif stream is None or warmed < 4:
                    loss = _backward(model.policy, batch, rows, full_heads)
                    warmed += 1
                else:
                    if graph is None:
                        graph = _BackwardGraph(model.policy, batch, rows, full_heads)
                    loss = graph.run(rows)
                grad = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=0.5, error_if_nonfinite=True
                )
                optimizer.step()
                weight = len(rows) / (epochs * count)
                maximum = torch.maximum(maximum, loss["ratio_error"].detach())
                for key, value in loss.items():
                    if key != "ratio_error":
                        means[key] += value.detach() * weight
                means["gradient_norm"] += grad.detach() * weight
    if stream is not None:
        torch.cuda.current_stream(device).wait_stream(stream)
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    means = {k: v.item() for k, v in means.items()}
    if not np.isfinite(list(means.values())).all() or not all(
        p.isfinite().all() for p in model.parameters()
    ):
        raise ValueError("non-finite optimizer result")
    if model.policy.terminal_heads.scoring_margin:
        # Use exactly the mask seen by the loss. A simultaneous science draw
        # shares the terminal reason with a scored draw.
        valid = int(batch[-1].sum().item())
        means.update(margin_metrics(means["margin"], valid, count))
    return {
        **diagnostics, "decisions": count, "max_ratio_error": maximum.item(), **means,
    }

"""Seat-local GAE and updates from one fixed behavior policy."""

from collections import Counter, defaultdict

import numpy as np
import torch

from .model import advantages, objective
from .rollouts import Features, padded_actions
from .selfplay import REASONS, verify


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


def tensors(matches, model, cache=None):
    device = next(model.parameters()).device
    decisions = []
    estimates, reasons, margins, rewards = [], [], [], []
    for match in matches:
        episode = match.episode
        if not episode.decisions or (match.learner is not None and any(
            d.seat != match.learner for d in episode.decisions
        )):
            raise ValueError("opponent decision in training data or no learning seat")
        decisions.extend(episode.decisions)
        estimates.extend(advantages(episode.decisions, episode.returns))
        reasons.extend([episode.reason - 1] * len(episode.decisions))
        margins.extend(episode.difference * (1 - 2 * d.seat) for d in episode.decisions)
        rewards.extend(episode.returns[d.seat] for d in episode.decisions)

    encoded = (cache if cache is not None else Features()).pack(matches, model)
    ids = padded_actions([s.legal for s in decisions])
    columns = [s.legal.index(s.action) for s in decisions]
    batch = (
        encoded,
        torch.from_numpy(ids).to(device),
        torch.tensor(columns, device=device),
        torch.tensor([s.logp for s in decisions], device=device),
        torch.tensor([s.value for s in decisions], device=device),
        torch.tensor(estimates, dtype=torch.float32, device=device),
        torch.tensor(reasons, device=device),
        torch.tensor(margins, device=device),
    )
    targets = torch.tensor(rewards, dtype=torch.float32, device=device)
    return batch, {
        "old_value_mse": (batch[4] - targets).square().mean().item(),
        "old_value_mean": batch[4].mean().item(),
        "mean_return": targets.mean().item(),
        "mean_legal": sum(len(s.legal) for s in decisions) / len(decisions),
    }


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
    for _ in range(epochs):
        indices = torch.randperm(count, device=device, generator=rng)
        for rows in indices.split(minibatch):
            obs, ids, *targets = [t.index_select(0, rows) for t in batch]
            hidden = model.policy.trunk(obs)
            logits, values = model.policy.legal_heads(hidden, ids)
            loss = objective(logits, values, model.policy.outcome(hidden).float(),
                             model.policy.margin(hidden).float(), *targets)
            optimizer.zero_grad(set_to_none=True)
            loss["total"].backward()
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
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    means = {k: v.item() for k, v in means.items()}
    if not np.isfinite(list(means.values())).all() or not all(
        p.isfinite().all() for p in model.parameters()
    ):
        raise ValueError("non-finite optimizer result")
    return {
        **diagnostics, "decisions": count, "max_ratio_error": maximum.item(), **means,
    }

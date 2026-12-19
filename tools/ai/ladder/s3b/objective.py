"""Learn from a fixed search distribution and the real game outcome."""

from collections import defaultdict
from typing import NamedTuple

import torch
from torch.nn import functional as F

from ..model import MASKED_LOGIT
from ..s3a import check


class Batch(NamedTuple):
    features: torch.Tensor
    ids: torch.Tensor
    prior: torch.Tensor
    target: torch.Tensor
    visits: torch.Tensor
    labels: torch.Tensor  # seed, player, z, reason, signed margin, immediate win


@torch.no_grad()
def encode(model, arrays):
    device = next(model.parameters()).device
    obs, *rest = (torch.from_numpy(x).to(device) for x in arrays)
    x = torch.cat([model.inputs(t) for t in obs.split(8192)])
    return Batch(x, *rest)


def combine(parts):
    width = max(part.ids.size(1) for part in parts)
    columns = []
    for name, tensors in zip(Batch._fields, zip(*parts, strict=True), strict=True):
        if name not in ("features", "labels"):
            tensors = [F.pad(x, (0, width - x.size(1)), value=-1 if name == "ids" else 0)
                       for x in tensors]
        columns.append(torch.cat(tensors))
    return Batch(*columns)


def terms(logits, values, outcome, margin, ids, target, labels):
    # log_softmax over a single legal action gives exactly zero policy gradient.
    logp = logits.masked_fill(ids < 0, MASKED_LOGIT).log_softmax(1)
    return {
        "policy": -(target.detach() * logp).sum(1).mean(),
        "value": 0.5 * F.mse_loss(values, labels[:, 2].float()),
        "outcome": 0.1 * F.cross_entropy(outcome, labels[:, 3] - 1),
        "margin": 0.1 * F.cross_entropy(margin, labels[:, 4].clamp(-22, 22) + 22),
    }


def losses(policy, batch, rows):
    x, ids, target, labels = [t.index_select(0, rows) for t in
                              (batch.features, batch.ids, batch.target, batch.labels)]
    hidden = policy.trunk(x)
    logits, values = policy.legal_heads(hidden, ids)
    return terms(logits, values, policy.outcome(hidden), policy.margin(hidden),
                 ids, target, labels)


@torch.no_grad()
def predictions(policy, batch):
    rows = [policy.legal_heads(policy.trunk(x), ids) for x, ids in
            zip(batch.features.split(4096), batch.ids.split(4096), strict=True)]
    return tuple(torch.cat(col) for col in zip(*rows, strict=True))


@torch.no_grad()
def validate(policy, batch):
    _, ids, prior, target, visits, labels = batch
    valid = ids >= 0
    forced = valid.sum(1) == 1
    won = labels[:, 5].bool()
    ok = (valid[:, 0].all() & (~(won & forced)).all()
          & (visits.sum(1) == 16 * (~(forced | won)).int()).all()
          & (target >= 0).all() & ((target.sum(1) - 1).abs() < 1e-5).all()
          & ((target == 0) | valid).all() & (labels[:, 2].abs() <= 1).all()
          & (batch.features[:, 2] * 2 == labels[:, 1] + 1).all())
    check(ok.item(), "invalid teacher target, visits, seat or reward")
    logits, values = predictions(policy, batch)
    error = (logits - prior).masked_fill(~valid, 0).abs().max().item()
    check(error <= 5e-4, f"teacher changed before update: {error}")
    return error, values


@torch.no_grad()
def diagnostics(policy, batch, old_values):
    _, ids, prior, target, visits, labels = batch
    logits, values = predictions(policy, batch)
    old = prior.masked_fill(ids < 0, MASKED_LOGIT).log_softmax(1)
    new = logits.log_softmax(1)
    p, q = old.exp(), new.exp()
    won = labels[:, 5].bool()
    forced = (ids >= 0).sum(1) == 1
    ordinary = ~(won | forced)
    data = {}
    for name, group in (("search", ordinary), ("win", won), ("forced", forced)):
        count = int(group.sum())
        data[name] = {"count": count}
        if not count:
            continue
        def mean(x):
            return ((x * group).sum() / count).item()
        z = labels[:, 2].float()
        data[name].update({
            "kl": mean((p * (old - new)).sum(1)),
            "entropy_before": mean(-(p * old).sum(1)),
            "entropy_after": mean(-(q * new).sum(1)),
            "target_entropy": mean(-torch.special.xlogy(target, target).sum(1)),
            "ce_before": mean(-(target * old).sum(1)),
            "ce_after": mean(-(target * new).sum(1)),
            "mse_before": mean((z - old_values).square()),
            "mse_after": mean((z - values).square()),
        })
        if name == "search":
            data[name]["top_changed"] = mean(target.argmax(1) != old.argmax(1))
            for key, mask in (("unvisited", visits == 0), ("rare", p < .01)):
                data[name][key] = [mean((d * mask).sum(1)) for d in (p, target, q)]
    return data


def grad_norm(loss, parameters):
    grad = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return torch.stack([x.detach().norm() for x in grad if x is not None]).norm().item()


def optimize(model, optimizer, batch, seed, minibatch=4096):
    """One teacher per update. No gradients through targets, no simulated examples."""
    policy = model.policy
    error, old_values = validate(policy, batch)
    count = batch.ids.size(0)
    device = batch.ids.device
    before = [x.detach().clone() for x in model.parameters()]
    rng = torch.Generator(device=device).manual_seed(seed)
    means = defaultdict(float)
    model.train()
    norms = {}
    for epoch in range(2):
        order = torch.randperm(count, device=device, generator=rng)
        for rows in order.split(minibatch):
            optimizer.zero_grad(set_to_none=True)
            loss = losses(policy, batch, rows)
            if not norms:
                norms = {k: grad_norm(v, model.parameters()) for k, v in loss.items()}
            total = sum(loss.values())
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            for k, v in dict(loss, total=total, gradient_norm=norm).items():
                means[k] += v.detach() * (len(rows) / (2 * count))
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        change = sum((x - y).square().sum() for x, y in zip(model.parameters(), before, strict=True))
        relative = (change / sum(x.square().sum() for x in before)).sqrt().item()
    return {**{k: t.item() for k, t in means.items()}, "decisions": count,
            "weighted_gradient": norms, "behavior_error": error, "relative_change": relative,
            "by_root": diagnostics(policy, batch, old_values)}

"""Same targets, heads, optimizer and batches, with two independent gradient switches."""

import math

import torch

from ..s3a import check
from ..s3b.objective import terms
from . import ARMS

SIZE = 4096


def steps(count):
    return 2 * math.ceil(count / SIZE)


def route(policy, hidden, ids, arm):
    check(arm in ARMS, "unknown student arm")
    logits, value = policy.legal_heads(hidden, ids)
    if arm in ("value_off_trunk", "policy_only_trunk"):
        value = policy.value(hidden.detach()).float().squeeze(-1).tanh()
    aux = hidden.detach() if arm in ("aux_off_trunk", "policy_only_trunk") else hidden
    return logits, value, policy.outcome(aux), policy.margin(aux)


def losses(policy, batch, rows, arm):
    x, ids, q, labels = [a.index_select(0, rows) for a in
                         (batch.features, batch.ids, batch.target, batch.labels)]
    return terms(*route(policy, policy.trunk(x), ids, arm), ids, q, labels)


def trunk_gradients(policy, loss):
    params = tuple(policy.trunk.parameters())
    result = {}
    for name, term in loss.items():
        gradients = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        check(all(g is None for g in gradients) or all(g is not None for g in gradients),
              "partially disconnected trunk")
        if gradients[0] is not None:
            result[name] = torch.cat([g.flatten() for g in gradients])
        else:
            result[name] = torch.zeros_like(result["policy"])
    return result


def geometry(grads, policy):
    actual = torch.cat([p.grad.flatten() for p in policy.trunk.parameters()])
    diff = (actual - sum(grads.values())).abs().max().item()
    check(diff < 5e-6, "trunk gradient not equal to sum of active losses")
    ref = grads["policy"]
    ref_norm = ref.norm().item()
    result = {}
    for name, g in grads.items():
        norm = g.norm().item()
        cosine = (float(torch.dot(g, ref)) / (norm * ref_norm) if norm and ref_norm else None)
        result[name] = dict(norm=norm, cosine=cosine)
    return dict(terms=result, trunk_norm=actual.norm().item(), max_difference=diff)


def update(model, optimizer, batch, arm, seed):
    count = len(batch.labels)
    check(count and not any(a.requires_grad for a in batch), "bad teacher data")
    rng = torch.Generator(device=batch.ids.device).manual_seed(seed)
    model.train()
    history, orders, probe = [], [], None
    for epoch in range(2):
        order = torch.randperm(count, device=batch.ids.device, generator=rng)
        orders.append(order)
        for rows in order.split(SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = losses(model.policy, batch, rows, arm)
            if probe is None:
                grads = trunk_gradients(model.policy, loss)
            total = sum(loss.values())
            total.backward()
            if probe is None:
                probe = geometry(grads, model.policy)
                del grads
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            scale = (.5 / (norm + 1e-6)).clamp(max=1.)
            record = {k: t.detach() for k, t in dict(loss, total=total, norm=norm, scale=scale).items()}
            history.append((epoch, len(rows), record))
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    check(len(history) == steps(count), "dropped minibatch tail")
    values = torch.stack([torch.stack(list(row.values())) for _, _, row in history])
    check(torch.isfinite(values).all().item(), "nonfinite optimization metric")
    stats = [dict(epoch=e, size=n, **dict(zip(row, data, strict=True)))
             for (e, n, row), data in zip(history, values.tolist(), strict=True)]
    probe.update(total_norm=stats[0]["norm"], scale=stats[0]["scale"])
    return dict(first=probe, minibatches=stats), torch.stack(orders).int().cpu().numpy()

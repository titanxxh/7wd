"""Bare-network diagnostics. Keep the definition of a rare action fixed at the teacher."""

import torch
from torch.nn import functional as F

from ..s3a import check
from ..s3b.objective import predictions
from .objective import SIZE


def root_masks(batch):
    forced = (batch.ids >= 0).sum(1) == 1
    won = batch.labels[:, 5].bool()
    return dict(search=~(won | forced), win=won, forced=forced)


def log_probs(logits, ids):
    return logits.double().masked_fill(ids < 0, -torch.inf).log_softmax(1)


def cross_entropy(logp, ids, q):
    return -(q * logp.masked_fill(ids < 0, 0.)).sum(1)


@torch.no_grad()
def score(policy, batch):
    logits, v = predictions(policy, batch)
    logp = log_probs(logits, batch.ids)
    q = batch.target.double()
    p = logp.exp()
    rare = log_probs(batch.prior, batch.ids).exp() < .01
    never = batch.visits == 0
    entropy = -torch.special.xlogy(q, q).sum(1)
    ce = cross_entropy(logp, batch.ids, q)
    rows = dict(ce=ce, target_entropy=entropy, kl=ce-entropy,
                mse=(v.double()-batch.labels[:, 2]).square(),
                entropy=cross_entropy(logp, batch.ids, p),
                rare=(p*rare).sum(1), unvisited=(p*never).sum(1),
                q_rare=(q*rare).sum(1), q_unvisited=(q*never).sum(1))
    return rows, p


def by_root(rows, masks):
    out = {}
    values = torch.stack(list(rows.values()), 1)
    check(torch.isfinite(values).all().item(), "nonfinite metric")
    for name, mask in masks.items():
        count = int(mask.sum())
        summary = values[mask].mean(0).tolist() if count else []
        out[name] = dict(count=count, **dict(zip(rows, summary, strict=True))) if count else {"count": 0}
    return out


@torch.no_grad()
def same_batch(policy, batch):
    rows, _ = score(policy, batch)
    aux = []
    for x, labels in zip(batch.features.split(SIZE), batch.labels.split(SIZE), strict=True):
        h = policy.trunk(x)
        aux.append(torch.stack((
            F.cross_entropy(policy.outcome(h).double(), labels[:, 3]-1, reduction="none"),
            F.cross_entropy(policy.margin(h).double(), labels[:, 4].clamp(-22, 22)+22,
                            reduction="none"))))
    rows["outcome_ce"], rows["margin_ce"] = torch.cat(aux, 1)
    return by_root(rows, root_masks(batch))


@torch.no_grad()
def mixed_ce(trunk, head, batch):
    def one(x, ids, q):
        logits = head(trunk(x)).gather(1, ids.clamp_min(0))
        return cross_entropy(log_probs(logits, ids), ids, q)
    return torch.cat([one(*tensors) for tensors in zip(
        batch.features.split(SIZE), batch.ids.split(SIZE), batch.target.split(SIZE), strict=True)])


def contributions(c00, c01, c10, c11):
    trunk = ((c10-c00)+(c11-c01)) / 2
    head = ((c01-c00)+(c11-c10)) / 2
    check(abs(trunk+head-(c11-c00)) < 1e-12, "strategy decomposition failed")
    return dict(c00=c00, c01=c01, c10=c10, c11=c11, trunk=trunk, head=head)


def decompose(old, new, batch, before, after):
    mask = root_masks(batch)["search"]
    return contributions(before["search"]["ce"],
                         mixed_ce(old.trunk, new.policy, batch)[mask].mean().item(),
                         mixed_ce(new.trunk, old.policy, batch)[mask].mean().item(),
                         after["search"]["ce"])

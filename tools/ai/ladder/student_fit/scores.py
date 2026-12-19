"""One row of sufficient statistics per game, with both learning seats kept together."""

from copy import deepcopy

import numpy as np
import torch

from ..model import ACTIONS, MASKED_LOGIT
from ..s3a import check, check_weights, save, sha256
from ..s3b import storage
from . import ROOT, STEPS, batch_path, check_file, file_hash, staging
from .data import groups_from_file, metadata
from .defense import CONDITIONS, membership
from .learn import arms, folder, teacher_batch
from .metrics import log_probs, mixed_ce, root_masks, score

CURVE = (1, 4, 8, STEPS)
STATS = ("ce", "target_entropy", "kl", "mse", "entropy", "rare", "unvisited", "q_rare",
         "q_unvisited")
SCOPES = ("search", "win", "forced", "novel")
FIELDS = tuple(f"{g}_{k}" for g in SCOPES for k in STATS) + ("c01", "c10") + CONDITIONS


def tag(arm, repeat, step=STEPS):
    return f"{arm}-{repeat}-{step}"


def read_student(student, arm, repeat, step):
    file = folder(False, arm, repeat, step) / "state.pt"
    stored = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    student.load_state_dict(stored["model"])
    return student


def sum_rows(x, starts):
    return np.add.reduceat(x, starts, axis=0)


def probabilities(p, marked, starts):
    # P(F) counts each distinct opening only once, even if multiple completions work.
    out = []
    for name in CONDITIONS:
        i, j = marked[name]
        weights = p[torch.as_tensor(i, device=p.device), torch.as_tensor(j, device=p.device)]
        mass = np.bincount(i, weights=weights.cpu().numpy(), minlength=len(p))
        out.append(sum_rows(mass, starts))
    return np.stack(out, 1)


def game_scores(rows, p, mixed, masks, marked, starts):
    values = torch.stack([rows[k] for k in STATS], 1)
    parts = [sum_rows((values*masks[g][:, None]).cpu().numpy(), starts) for g in SCOPES]
    parts.append(sum_rows((torch.stack(mixed, 1)*masks["search"][:, None]).cpu().numpy(), starts))
    parts.append(probabilities(p, marked, starts))
    result = np.column_stack(parts)
    check(result.shape == (len(starts), len(FIELDS)) and np.isfinite(result).all(), "bad scores")
    return result


def export_check(model, examples, path):
    # examples contains transformed features and the corresponding raw observation.
    x, ids, obs = examples
    with torch.no_grad():
        saved = torch.jit.script(deepcopy(model).eval().cpu())
        saved.save(str(path))
        check_weights({k: t.cpu() for k, t in model.state_dict().items()}, saved.state_dict())
        mask = torch.zeros((len(x), ACTIONS+1), dtype=torch.bool, device=x.device)
        mask.scatter_(1, torch.where(ids < 0, ACTIONS, ids), True)
        mask = mask[:, :ACTIONS].contiguous()
        check(torch.equal(model.inputs(obs), x), "different public input at export")
        compact, value = model.policy.legal_heads(model.policy.trunk(x), ids)
        logp = log_probs(compact, ids)
        errors = {}
        for device in ("naked", "cpu", "cuda"):
            service = model if device == "naked" else torch.jit.load(
                str(path), map_location=device).eval()
            where = next(service.parameters()).device
            raw, v = service(obs.to(where), mask.to(where))
            raw = raw.to(x.device)
            check(torch.equal(raw != MASKED_LOGIT, mask), "export mask changed")
            local = log_probs(raw.gather(1, ids.clamp_min(0)), ids)
            dl = (local[ids >= 0] - logp[ids >= 0]).abs().max().item()
            dv = (v.to(x.device)-value).abs().max().item()
            check(dl <= 5e-4 and dv <= 5e-4, "export score changed")
            errors[device] = [dl, dv]
    return dict(errors=errors, rows=len(x), actor=sha256(path))


def export_examples(teacher, data):
    # A deterministic sample from each block of the first held shard plus all root types.
    split, index = "held", 1
    item = data["batches"][split][0]
    batch = teacher_batch(teacher, split, index, item)
    masks = root_masks(batch)
    selected = []
    for mask in masks.values():
        for p in (0, 1):
            idx = (mask & (batch.labels[:, 1] == p)).nonzero().flatten()
            selected.extend(idx[:32].tolist())
    raw = batch_path(split, index) / "arrays.npy"
    row = metadata(split, index, item["batch"])
    parts = []
    offset = 0
    for obs, *_ in groups_from_file(raw, row["example_sha256"]):
        ids = sorted(set([0, len(obs)-1] + [i-offset for i in selected if 0 <= i-offset < len(obs)]))
        parts.append((np.asarray(ids)+offset, obs[ids]))
        offset += len(obs)
    indices = np.concatenate([p[0] for p in parts])
    obs = torch.from_numpy(np.concatenate([p[1] for p in parts])).to(batch.ids.device)
    return batch.features[indices], batch.ids[indices], obs


def exports(teacher, data, review_id):
    dest = ROOT / "review/exports"
    if dest.exists():
        record = storage.read(dest / "report.json")
        check(record["review"] == review_id, "export version changed")
        for key, item in record["models"].items():
            check_file(dest / f"{key}.ts", item["actor"])
        return record
    examples = export_examples(teacher, data)
    student = deepcopy(teacher)
    models = {}
    with staging(dest) as tmp:
        models["704"] = export_check(teacher, examples, tmp / "704.ts")
        for a, r in arms(False):
            key = tag(a, r)
            models[key] = export_check(read_student(student, a, r, STEPS), examples,
                                       tmp / f"{key}.ts")
        record = dict(review=review_id, models=models)
        save(tmp / "report.json", record)
    return record


def score_dir(split, index):
    return ROOT / "review" / "scores" / split / f"{index:02d}"


@torch.no_grad()
def score_shard(teacher, split, index, item, report, review_id):
    dest = score_dir(split, index)
    if dest.exists():
        record = storage.read(dest / "report.json")
        check(record["review"] == review_id and record["prefixes"] == report["prefixes"],
              "stale game scores")
        check_file(dest / "games.npz", record["games"])
        return record
    batch = teacher_batch(teacher, split, index, item)
    seeds, opponents, starts, lengths = np.array(report["spans"]).T
    check(np.array_equal(batch.labels[:, 0].cpu().numpy(), np.repeat(seeds, lengths))
          and np.array_equal(starts, np.cumsum(lengths)-lengths), "game range changed")
    flags, marked = membership(split, index, batch, report)
    novel = ROOT / "audit" / split / f"{index:02d}/novel.npy"
    check_file(novel, item["novel"])
    masks = root_masks(batch)
    masks["novel"] = masks["search"] & torch.from_numpy(
        np.load(novel, allow_pickle=False)).to(batch.ids.device)
    counts = dict(seed=seeds, opponent=opponents, shard=np.full(len(seeds), index), rows=lengths)
    for key, values in {**flags, **{k: v.cpu().numpy() for k, v in masks.items()}}.items():
        counts[key] = sum_rows(values.astype(np.int64), starts)
    base = teacher.policy
    rows, p = score(base, batch)
    values = {"704": game_scores(rows, p, [rows["ce"]]*2, masks, marked, starts)}
    values["target"] = probabilities(batch.target.double(), marked, starts)
    values["prior"] = probabilities(log_probs(batch.prior, batch.ids).exp(), marked, starts)
    student = deepcopy(teacher)
    for step in CURVE if split == "held" else (STEPS,):
        for arm, repeat in arms(False):
            after = read_student(student, arm, repeat, step).policy
            rows, p = score(after, batch)
            mixed = ([mixed_ce(base.trunk, after.policy, batch),
                      mixed_ce(after.trunk, base.policy, batch)]
                     if step == STEPS else [rows["ce"]]*2)
            values[tag(arm, repeat, step)] = game_scores(rows, p, mixed, masks, marked, starts)
    with staging(dest) as tmp:
        np.savez(tmp / "games.npz", **counts, **values)
        record = dict(review=review_id, batch=item["batch"], prefixes=report["prefixes"],
                      fields=FIELDS, rules=CONDITIONS, games=file_hash(tmp / "games.npz"))
        save(tmp / "report.json", record)
    return record

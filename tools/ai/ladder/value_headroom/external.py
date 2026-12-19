"""External calibration inputs. This module has no iterator over BGA training games."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pyspiel
import torch

from ..model import ACTIONS, INFORMATION, OBSERVATION
from ..ppo_growth import frozen
from ..s3a import check, save, sha256
from . import MODEL_HASH, REASONS, ROOT, exported, read, require, runtime, write_npz
from .boundary import legal_check
from .games import deals, read_games, replay
from .viewer import history, snapshot

CORPUS = Path("/corpus")
MANIFEST_SHA = "a63c17773a5c571ccc48b4511504bae327da0e50d3769946b3e4e4fcd86a6561"
DATASET_SHA = "27fdadd479b3f699654e85f92f4703cd0a2b5ca10485030511c4781598dd8b8b"
SOURCES = ("bc_holdout", "one_step", "strategist")
FOLDER = ROOT/"calibration"


def holdout_paths(corpus, manifest):
    # Construct every filename from the selected whitelist, verify ALL paths
    # and group memberships before opening the first JSONL.
    selection = manifest["split"]["bc_holdout"]
    ids, groups = set(selection["game_ids"]), set(selection["group_ids"])
    check(len(ids) == len(selection["game_ids"]) == 277 and
          len(groups) == len(selection["group_ids"]) == 91, "changed holdout")
    games = [x for x in manifest["dataset"]["games"] if x["game_id"] in ids]
    check(len(games) == 277 and {x["game_id"] for x in games} == ids and
          {x["group_id"] for x in games} == groups and sum(x["samples"] for x in games) == 34024,
          "holdout group or sample mismatch")
    result = []
    for row in games:
        name = row["game_id"]
        check(row["split"] == "bc_holdout" and len(name) == 64 and
              all(c in "0123456789abcdef" for c in name) and
              row["dataset_file"] == "games/"+name+".jsonl", "bad holdout path")
        path = corpus/"games"/(name+".jsonl")
        check(path == path.resolve(), "symlinked input")
        result.append((row, path))
    return result


def holdout():
    path = CORPUS/"manifest.json"
    check(path == path.resolve() and sha256(path) == MANIFEST_SHA, "changed BGA manifest")
    manifest = read(path)
    check(manifest["dataset"]["dataset_sha256"] == DATASET_SHA, "wrong corpus")
    whitelist = read(ROOT/"checks/before.json")["holdout"]
    items = holdout_paths(CORPUS, manifest)
    check(set(whitelist) == {row["game_id"] for row, _ in items}, "unexpected BGA game")
    for meta, path in items:
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        check(digest == meta["dataset_sha256"] == whitelist[meta["game_id"]] and
              len(payload) == meta["dataset_bytes"], "changed BGA holdout record")
        rows = []
        first, last = None, -1
        for line in payload.splitlines():
            # The canonical format is a flat integer array. Keep the slow,
            # independent JSON decoder as a check on every first record.
            header, sep, tail = line.partition(b'"information_state":[')
            check(sep and b']' in tail, "changed tensor wire format")
            tensor, _, rest = tail.partition(b']')
            info = np.fromstring(tensor, dtype=np.int32, sep=",")
            item = json.loads(header + sep + b']' + rest)
            if not rows:
                check(info.tolist() == json.loads(line)["information_state"], "tensor parsing")
            player, z = item["actor"], item["target_return"]
            check(meta["game_id"] == item["game_id"] and meta["terminal"] == item["terminal"]
                  and info[6] == item["age"] and item["decision_index"] > last, "BGA order")
            last = item["decision_index"]
            if first is None:
                first = z * (1 - 2 * player)
            check(first == z * (1 - 2 * player), "BGA reward orientation")
            rows.append((info, player, z, item["legal_action_ids"], item["expert_action_id"], last))
        check(len(rows) == meta["samples"], "BGA length")
        reason = "science" if meta["terminal"] == "scientific" else meta["terminal"]
        yield meta["game_id"], meta["group_id"], -1, reason, rows


def trajectories(source):
    game = pyspiel.load_game("seven_wonders_duel")
    setup = None
    for row in read_games(source):
        rows = []
        for index, turn, state, action in replay(game, row):
            p = state.current_player()
            if not index:
                opening = row["history"][:turn]
                if not row["seat"]:
                    setup = opening
                else:
                    check(setup == opening, "paired setup changed")
            rows.append((np.array(state.information_state_tensor(p), dtype=np.int32), p,
                         row["z"][p], state.legal_actions(), action, turn))
        yield f'{row["seed"]}-{row["seat"]}', row["seed"], row["seat"], row["reason"], rows


def verify_collection(group):
    file = ROOT/"games"/(group+"-manifest.json")
    for name, digest in read(file)["files"].items():
        check(sha256(ROOT/name) == digest, "changed diagnostic tape")
    return file


@torch.inference_mode()
def predict(prefixes, legal, decisions, human, models, raw):
    """Score the same immutable input rows with each model; actor 1289 is primary."""
    predictions = {name: [] for name in MODEL_HASH}
    error = 0.
    for start in range(0, len(prefixes), 512):
        ids = slice(start, start+512)
        x = torch.as_tensor(prefixes[ids], dtype=torch.float32, device="cuda")
        mask = np.zeros((len(x), ACTIONS), dtype=np.bool_)
        for i, options in enumerate(legal[ids]):
            mask[i, options] = True
        m = torch.from_numpy(mask).cuda()
        expert = torch.as_tensor(decisions[ids], device="cuda", dtype=torch.long).view(-1, 1)
        _, v = raw(x, m)
        for key, actor in models.items():
            logits, estimate = actor(x, m)
            if key == "1289":
                error = max(error, float((estimate - v).abs().max()))
            cols = [estimate]
            if human:
                choice = logits.gather(1, expert)
                # Deterministic tie-break by canonical action id.
                rank = 1 + ((logits > choice) | ((logits == choice) &
                            (torch.arange(ACTIONS, device=x.device) < expert))).sum(1)
                nll = -logits.log_softmax(1).gather(1, expert).flatten()
                cols.extend([nll, (rank == 1).float(), (rank <= 3).float()])
            predictions[key].append(torch.stack(cols, dim=1).cpu().numpy())
    check(error <= 5e-4, "prefix/export discrepancy")
    arrays = {}
    for key, batches in predictions.items():
        values = np.concatenate(batches)
        check(np.isfinite(values).all() and np.abs(values[:, 0]).max() <= 1, "invalid prediction")
        for name, col in zip(("value","nll","top1","top3"), values.T):
            arrays[key+"_"+name] = col
    return arrays, error


def score(source):
    from tools.ai.generate import expand_actions, load_schema, load_material
    require(0)
    runtime()
    human = source == "bc_holdout"
    if not human:
        verify_collection("external" if source in SOURCES else "self")
    started = time.monotonic()
    schema = read(ROOT/"checks/features.json")
    registry = expand_actions(load_schema(),load_material())
    index, groups, data, prefixes, legal, summaries, tapes = [], {}, [], [], [], [], []
    counts, ordinary = Counter(), 0
    for game, group, seat, reason, rows in (holdout() if human else trajectories(source)):
        check(reason in REASONS and len(rows), "invalid outcome")
        counts[reason] += 1
        cluster = groups.setdefault(group, len(groups))
        totals = Counter(r[1] for r in rows)
        index.append(dict(id=game, cluster=group, seat=seat, reason=reason, length=len(rows)))
        for i,(info,p,z,allowed,action,turn) in enumerate(rows):
            check(info.shape == (INFORMATION,) and info[2] == p + 1 and info[4] == p + 5 and
                  info[1] == 11 and p in (0, 1) and z in (-1, 0, 1) and
                  action in allowed and 0 <= min(allowed) and max(allowed) < ACTIONS and
                  len(set(allowed)) == len(allowed), "unusable decision")
            x = info[:OBSERVATION]
            primary = human or source == "self" or p == seat
            data.append((len(index)-1, cluster, p, seat, int(primary), REASONS.index(reason),
                         x[6], z, i, turn, len(rows)-i, totals[p], len(allowed), action))
            totals[p] -= 1
            prefixes.append(x.astype(np.int16))
            legal.append(allowed)
            if human:
                details = {}
                a, b = snapshot(x, details), history(info)
                check(list(a) == schema["snapshot"] and list(b) == schema["history"],
                      "summary order")
                if x[3] == 7:
                    legal_check(registry, allowed, details, a)
                    ordinary += 1
                summaries.append(tuple(a.values()))
                tapes.append(tuple(b.values()))
        if len(index) % 64 == 0:
            print(source, len(index), len(data), flush=True)
    if human:
        check(len(groups)==91 and len(index)==277 and len(data)==34024 and
              counts == dict(civilian=164, political=52, military=39, science=22), "bad BGA coverage")
    else:
        check(2*len(groups) == len(index) == len(deals(source)), "missing swap")
    columns = "game cluster seat leg primary reason age z index turn last_global last_own options action"
    out = dict(zip(columns.split(), np.asarray(data, dtype=np.int32).T, strict=True))
    prefix = np.asarray(prefixes)
    check_refs = {key:exported(key) for key in MODEL_HASH}
    arrays, error = predict(prefix, legal, out["action"], human, check_refs, frozen())
    if human:
        write_npz(FOLDER/"bga-probe.npz", prefix=prefix, snapshot=np.asarray(summaries, np.float32),
                  history=np.asarray(tapes, np.float32))
    write_npz(FOLDER/(source+".npz"), **out, **arrays)
    report = dict(source=source, games=len(index), groups=len(groups), decisions=len(data),
                  targets=int(out["primary"].sum()), results=counts, max_error=error,
                  legal_audit=ordinary, seconds=time.monotonic()-started)
    save(FOLDER/(source+".json"),dict(summary=report, index=index))
    print(report,flush=True)


if __name__ == "__main__":
    import sys
    check(sys.argv[1] in (*SOURCES, "self"), "unrecognized calibration target")
    if sys.argv[1] == "self":
        require(1)
    score(sys.argv[1])

"""Make bounded, paired diagnostic tapes with immutable actors."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import multiprocessing as mp
import time

import pyspiel
import torch

from ..perspective import Learner
from ..ppo_growth import frozen
from ..s3a import check, save, sha256
from . import ROOT, exported, read, require, runtime
from .games import batch_games, collect, deals, read_chunk, write
from .preflight import contract


@lru_cache(maxsize=1)
def worker():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = Learner().eval().requires_grad_(False)
    net.load_state_dict(exported("1289", "cpu").state_dict())
    return net, pyspiel.load_game("seven_wonders_duel")


def opponents(game, group):
    check(group in ("one_step", "strategist"), "non-diagnostic opponent")
    return [pyspiel.load_bot("duel_" + group, game, p) for p in (0, 1)]


def path(group, pairs):
    return ROOT/"games"/group/f"{pairs[0][0]}.jsonl.gz"


def block(group, pairs):
    net, game = worker()
    dst = path(group, pairs)
    seal = dst.with_suffix(".sha256")
    if not seal.exists():
        write(dst, batch_games(game, net, pairs, opponents(game, group), device="cpu"))
        seal.write_text(sha256(dst)+"\n")
    check(sha256(dst) == seal.read_text().strip(), "invalid part on resume")
    check(len(list(read_chunk(dst, pairs))) == len(pairs), "truncated part")
    return str(dst.relative_to(ROOT)), sha256(dst)


def paired(jobs):
    sizes = {"strategist": 2, "one_step": 8}
    chunks = {}
    for group,n in sizes.items():
        pairs = deals(group)
        chunks[group] = [pairs[j:j+n] for j in range(0, len(pairs), n)]
    completed = {}
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        tasks = [pool.submit(block, g, pairs) for j in range(max(map(len, chunks.values())))
                 for g in sizes for pairs in chunks[g][j:j+1]]
        for i, result in enumerate(as_completed(tasks), 1):
            key, digest = result.result()
            completed[key] = digest
            if i % 8 == 0 or i == len(tasks):
                print("paired", i, "/", len(tasks), flush=True)
    for g, units in chunks.items():
        dst = ROOT/"games"/(g+".jsonl.gz")
        write(dst, (row for pairs in units for row in read_chunk(path(g, pairs), pairs)))
        completed[str(dst.relative_to(ROOT))] = sha256(dst)
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("external","self","extra"))
    parser.add_argument("--jobs", type=int, default=12)
    opts = parser.parse_args()
    started = time.monotonic()
    stage = ("external","self","extra").index(opts.group)
    for i in range(stage + 1):
        require(i)
    runtime()
    saved = read(ROOT/"checks/contract.json")
    check(all(v == saved[k] for k,v in contract().items() if k not in ("scope","bots")),
          "environment drift")
    dst = ROOT/"games"/(opts.group+"-manifest.json")
    check(not dst.exists(), "collection already locked")
    if stage == 0:
        result = paired(opts.jobs)
    else:
        target = ROOT/"games"/(opts.group+".jsonl.gz")
        result = {str(target.relative_to(ROOT)): collect(frozen(), opts.group, target)}
    seconds = time.monotonic() - started
    save(dst, dict(times_seconds=seconds, jobs=opts.jobs if not stage else 1, files=result))
    print(opts.group, seconds, "seconds", str(dst))


if __name__ == "__main__":
    main()

"""Open the post-fit diagnostics only after all twelve endpoints have been sealed."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time

from ..s3a import JOBS, check, load_704, save, sha256
from ..s3b import storage
from . import REPEATS, ROOT, VERSION, require, shards, sources, workdir
from .analysis import load_games, summarize
from .audit import lock_path, locked
from .defense import enumerate_prefixes
from .learn import code, verify_chain
from .scores import exports, score_shard


def release(data):
    dest = workdir(False)
    endpoints = require(dest / "result.json", "passed")
    check(endpoints["code"] == code() and endpoints["contract"] == data["contract"]
          and not endpoints["pilot"] and len(endpoints["endpoints"]) == 4*REPEATS,
          "need all student endpoints")
    first = storage.bind(dest, dict(code=code(), data=sha256(lock_path(False)), version=VERSION))
    check(endpoints["first"] == first and endpoints["endpoints"] ==
          verify_chain(False, data["batches"]["train"], first), "endpoint verification failed")
    return sha256(dest / "result.json")


def contract(endpoint):
    folder = Path(__file__).parents[1]
    paths = ("political_reply/questions.py", "layout/rules.py", "s3a/diagnosis.py")
    return dict(version=VERSION, source=sources("analysis", "review", "scores", "defense"),
                rules={k: sha256(folder / k) for k in paths}, endpoints=endpoint)


def review(jobs):
    dest = ROOT / "review"
    check(0 < jobs <= JOBS and not (dest / "result.json").exists(), "bad jobs or sealed review")
    start = time.monotonic()
    data = locked(False)
    teacher = load_704()
    ident = storage.bind(dest, contract(release(data)))
    print("endpoints verified", ident, flush=True)
    tasks = list(shards(False))
    reports = {}
    with ProcessPoolExecutor(min(jobs, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        futures = {key: pool.submit(enumerate_prefixes, *key, data["batches"][key[0]][key[1]-1],
                                    ident) for key in tasks}
        for key, task in futures.items():
            reports[key] = task.result()
            print("public prefixes", *key, reports[key]["counts"], flush=True)
    exported = exports(teacher, data, ident)
    print("exports", len(exported["models"]), flush=True)
    scores = {}
    for split, index in tasks:
        item = data["batches"][split][index-1]
        result = score_shard(teacher, split, index, item, reports[split, index], ident)
        scores[f"{split}/{index}"] = result["games"]
        print("game scores", split, index, result["games"], flush=True)
    result = {split: summarize(load_games(split, ident), split) for split in ("train", "held")}
    check(data == locked(False) and ident == storage.bind(dest, contract(release(data))),
          "corpus, code or student changed during review")
    save(dest / "result.json", dict(result, version=VERSION, review=ident, scores=scores,
                                    exports=exported, seconds=time.monotonic()-start))
    print(result["held"]["decision"], flush=True)

"""Fixed-teacher S3b student study. No online updates or Development evaluation."""

from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import time

from ..s3a import JOBS, check, sha256
from ..s3b import BASE, GAMES, plan
from ..s3b.storage import read, publish

ROOT = Path("/out")
VERSION = "s3b-student-fit-1"
PILOT, TRAIN, HELD = 2026422300000, 2026422400000, 2026422500000
SPLITS = {"pilot": (PILOT, 2, 64), "train": (TRAIN, 16, GAMES), "held": (HELD, 4, GAMES)}
HISTORY = tuple(range(0, BASE + 1, 16))
REPEATS = 3
STEPS = SPLITS["train"][1]
ARMS = ("full", "value_off_trunk", "aux_off_trunk", "policy_only_trunk")
MAX_MSE_COST = .005


def roster(split, index, tuned):
    first, count, size = SPLITS[split]
    check(1 <= index <= count, "outside deal range")
    return plan(first + (index-1)*size, HISTORY, tuned, size, 2 if split == "pilot" else 10)


def shards(pilot):
    for split in (("pilot",) if pilot else ("train", "held")):
        for index in range(1, SPLITS[split][1] + 1):
            yield split, index


def batch_path(split, index):
    return ROOT / "data" / split / f"{index:02d}"


def workdir(pilot):
    return ROOT / ("pilot" if pilot else "students")


def shuffle_seed(index, repeat):
    check(1 <= index <= STEPS and 0 <= repeat < REPEATS, "bad shuffle key")
    return 20261216 + BASE + index + 100_000*repeat


def file_hash(file):
    # Archived tensors and CUDA share the GB10's physical memory.
    with file.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        if file.stat().st_size > 2**20:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return value


def check_file(file, digest):
    check(file_hash(file) == digest, f"changed artifact {file}")


def sources(*names):
    here = Path(__file__).parent
    return {name: sha256(here / (name + ".py")) for name in ("__init__", *names)}


@contextmanager
def staging(dest):
    """Publish whole units. Preserve interrupted units outside the resume path."""
    check(not dest.exists(), f"refusing to overwrite {dest}")
    tmp = dest.parent / f".pending-{dest.name}-{time.time_ns()}"
    tmp.mkdir(parents=True)
    yield tmp
    publish(tmp, dest)


def require(file, flag):
    result = read(file)
    check(result.get(flag) is True and result.get("version") == VERSION, f"bad gate {file}")
    return result


@contextmanager
def exclusive():
    check(os.sched_getaffinity(0) == set(range(20)) - {4, 14} and JOBS == 18,
          "expected the approved 18-core CPU set")
    os.environ["DUEL_BOT_SERIAL"] = "1"
    with (ROOT / "student-fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

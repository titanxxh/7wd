"""One frozen GB10 actor serves independent CPU rule workers over local pipes."""

import hashlib
import importlib.util
import multiprocessing as mp
import os
import traceback
from collections import Counter
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np

OUTPUT = Path("/s2/experiments/layout-602")
CHECKPOINT = Path("/s2/paused-602/latest.pt")
EXPECTED = "2b848e9e5a6e69c9630a1a00e96349dae742838f65ef86fefeb690861a812f6b"
WORKERS = 18
BATCH = 128


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native():
    spec = importlib.util.spec_from_file_location(
        "_layout_protocol", OUTPUT / "_layout_protocol.so")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Actor:
    def __init__(self):
        import torch
        from ..model import gb10_runtime
        from ..perspective import Learner

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.use_deterministic_algorithms(True)
        if not gb10_runtime(torch.device("cuda")) or digest(CHECKPOINT) != EXPECTED:
            raise RuntimeError("the frozen checkpoint and GB10 IEEE FP32 runtime are required")
        payload = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
        if (payload["row"]["update"], payload["row"]["train_games"]) != (602, 1541120):
            raise ValueError("unexpected checkpoint step")
        self.weights = payload["model"]
        self.model = Learner()
        self.model.load_state_dict(self.weights, strict=True)
        self.model.eval().requires_grad_(False).cuda()
        self.calls = Counter()
        self.check()

    def check(self):
        import torch
        if digest(CHECKPOINT) != EXPECTED:
            raise RuntimeError("frozen source changed")
        for key, tensor in self.model.state_dict().items():
            if not torch.equal(tensor.cpu(), self.weights[key]):
                raise RuntimeError(f"actor changed: {key}")

    def predict(self, requests, *, check_forward=False):
        """Always use the same FP32 matrix shapes, regardless of scheduling."""
        import torch
        results = []
        with torch.inference_mode():
            for offset in range(0, len(requests), BATCH):
                batch = requests[offset:offset + BATCH]
                self.calls[len(batch)] += 1
                # Repeat a valid row for padding. No padded decision is sampled.
                obs = np.empty((BATCH, 1236), np.float32)
                obs[:len(batch)] = np.stack([x for x, _ in batch])
                obs[len(batch):] = obs[0]
                x = torch.from_numpy(obs).cuda()
                policy = self.model.policy
                logits = policy.policy(policy.trunk(self.model.inputs(x)))
                if logits.dtype != torch.float32:
                    raise ValueError("actor lost FP32")
                width = max(len(legal) for _, legal in batch)
                ids = np.zeros((len(batch), width), np.int64)
                for i, (_, legal) in enumerate(batch):
                    ids[i, :len(legal)] = legal
                columns = torch.from_numpy(ids).cuda()
                out = logits[:len(batch)].gather(1, columns)
                if check_forward:
                    mask = torch.zeros_like(logits, dtype=torch.bool)
                    mask[:len(batch)].scatter_(1, columns, True)
                    expected, _ = self.model(x, mask)
                    torch.testing.assert_close(out, expected[:len(batch)].gather(1, columns),
                                               rtol=0, atol=0)
                compact = out.cpu().numpy()
                if not np.isfinite(compact).all():
                    raise ValueError("nonfinite policy logits")
                results.extend(compact[i, :len(legal)].tolist()
                               for i, (_, legal) in enumerate(batch))
        return results


def drive(jobs, infer):
    """Advance each coroutine to its next network decision, then batch them."""
    pending = [(i, job, None) for i, job in enumerate(jobs)]
    results = [None] * len(pending)
    while pending:
        requests, active = [], []
        for i, job, previous in pending:
            try:
                requests.append(job.send(previous))
                active.append((i, job))
            except StopIteration as done:
                results[i] = done.value
        if not active:
            break
        pending = [(i, job, logits) for (i, job), logits in
                   zip(active, infer(requests), strict=True)]
    return results


def _worker(pipe):
    # The outer pool supplies parallelism, so each OneStep search is serial.
    os.environ["DUEL_BOT_SERIAL"] = "1"
    from .games import Engine
    try:
        engine = Engine(native())

        def infer(requests):
            pipe.send(("infer", requests))
            return pipe.recv()

        while True:
            command = pipe.recv()
            if command is None:
                break
            mode, data = command
            generators = engine.tasks(mode, data)
            pipe.send(("done", drive(generators, infer)))
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class Pool:
    def __init__(self):
        if len(os.sched_getaffinity(0)) != WORKERS:
            raise RuntimeError("set the 18-core DUEL_DGX_CPUSET")
        self.actor = Actor()
        self.handles = {}
        context = mp.get_context("spawn")
        for _ in range(WORKERS):
            parent, child = context.Pipe()
            worker = context.Process(target=_worker, args=(child,), daemon=True)
            worker.start()
            child.close()
            self.handles[parent] = worker

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        for pipe, worker in self.handles.items():
            if kind is None:
                pipe.send(None)
            else:
                worker.terminate()
        for pipe, worker in self.handles.items():
            pipe.close()
            worker.join()
        if kind is None:
            if any(worker.exitcode != 0 for worker in self.handles.values()):
                raise RuntimeError("a rule worker exited unsuccessfully")
            self.actor.check()

    def run(self, mode, batches):
        """Report completed batches with their original index, never completion rank."""
        jobs = iter(enumerate(batches))
        busy = {}

        def dispatch(pipe):
            next_job = next(jobs, None)
            if next_job is not None:
                busy[pipe], data = next_job
                pipe.send((mode, data))

        for handle in self.handles:
            dispatch(handle)
        while busy:
            messages, rows = [], []
            for handle in wait(list(busy)):
                kind, data = handle.recv()
                if kind == "error":
                    raise RuntimeError(f"{mode}, task {busy[handle]}\n{data}")
                if kind == "infer":
                    messages.append((handle, len(rows), len(data)))
                    rows.extend(data)
                elif kind == "done":
                    index = busy.pop(handle)
                    dispatch(handle)
                    yield index, data
                else:
                    raise ValueError("unknown worker response")
            if rows:
                logits = self.actor.predict(rows)
                for handle, start, count in messages:
                    handle.send(logits[start:start+count])

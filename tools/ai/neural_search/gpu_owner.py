from __future__ import annotations

import os
import queue
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .runtime import configure_fp32_tf32


WIRE_MAGIC = 0x4455494E
WIRE_VERSION = 1
REQUEST_HEADER = struct.Struct("<IIQQiQII")
RESPONSE_HEADER = struct.Struct("<IIIIfI")


class GpuOwnerError(RuntimeError):
    pass


def _receive_exact(connection: socket.socket, size: int) -> bytes:
    chunks = bytearray(size)
    view = memoryview(chunks)
    cursor = 0
    while cursor < size:
        received = connection.recv_into(view[cursor:])
        if not received:
            raise EOFError
        cursor += received
    return bytes(chunks)


@dataclass(frozen=True)
class InferenceRequest:
    request_id: tuple[int, int, int, int]
    connection: socket.socket
    information_state: np.ndarray
    legal_mask: np.ndarray
    queued_at: float


@dataclass(frozen=True)
class ClientClosed:
    connection: socket.socket


class GpuInferenceOwner:
    def __init__(
        self,
        *,
        socket_path: Path,
        model_path: Path,
        expected_clients: int,
        use_bfloat16: bool = False,
        maximum_batch_size: int = 16,
        batch_delay_ms: float = 2.0,
    ) -> None:
        if expected_clients < 1 or maximum_batch_size < 1 or batch_delay_ms < 0:
            raise GpuOwnerError("GPU owner batching configuration is invalid")
        if not torch.cuda.is_available():
            raise GpuOwnerError("GPU owner requires CUDA")
        self.socket_path = Path(socket_path)
        if self.socket_path.exists() or self.socket_path.is_symlink():
            raise GpuOwnerError("GPU owner socket path already exists")
        self.model_path = Path(model_path)
        if not self.model_path.is_file() or self.model_path.is_symlink():
            raise GpuOwnerError("GPU owner model is missing or symlinked")
        self.expected_clients = expected_clients
        self.use_bfloat16 = use_bfloat16
        self.maximum_batch_size = maximum_batch_size
        self.batch_delay_seconds = batch_delay_ms / 1000.0
        configure_fp32_tf32()
        self.model = torch.jit.load(str(self.model_path), map_location="cuda").eval()
        self.requests: queue.Queue[InferenceRequest | ClientClosed] = queue.Queue()
        self.batch_sizes: list[int] = []
        self.queue_wait_ms: list[float] = []
        self.request_count = 0
        self.stop_requested = threading.Event()

    def stop(self) -> None:
        self.stop_requested.set()

    def _read_client(self, connection: socket.socket) -> None:
        try:
            while True:
                header = _receive_exact(connection, REQUEST_HEADER.size)
                (
                    magic,
                    version,
                    game_seed,
                    decision_index,
                    search_worker,
                    simulation_index,
                    information_count,
                    mask_count,
                ) = REQUEST_HEADER.unpack(header)
                if (
                    magic != WIRE_MAGIC
                    or version != WIRE_VERSION
                    or information_count != INFORMATION_STATE_SIZE
                    or mask_count != ACTION_COUNT
                ):
                    raise GpuOwnerError("GPU owner request header is invalid")
                information = np.frombuffer(
                    _receive_exact(connection, information_count * 4), dtype="<f4"
                ).copy()
                legal_mask = np.frombuffer(
                    _receive_exact(connection, mask_count), dtype=np.uint8
                ).astype(np.bool_)
                if not legal_mask.any():
                    raise GpuOwnerError("GPU owner request has no legal action")
                self.requests.put(
                    InferenceRequest(
                        (
                            game_seed,
                            decision_index,
                            search_worker,
                            simulation_index,
                        ),
                        connection,
                        information,
                        legal_mask,
                        time.monotonic(),
                    )
                )
        except EOFError:
            pass
        except BaseException as error:
            self._send_failure(connection, str(error))
        finally:
            self.requests.put(ClientClosed(connection))

    @staticmethod
    def _send_failure(connection: socket.socket, message: str) -> None:
        payload = message.encode()[: 1024 * 1024]
        try:
            connection.sendall(
                RESPONSE_HEADER.pack(WIRE_MAGIC, WIRE_VERSION, 1, 0, 0.0, len(payload))
                + payload
            )
        except OSError:
            pass

    def _evaluate(self, batch: list[InferenceRequest]) -> None:
        batch.sort(key=lambda request: request.request_id)
        started = time.monotonic()
        self.queue_wait_ms.extend(
            (started - request.queued_at) * 1000.0 for request in batch
        )
        information = torch.from_numpy(
            np.stack([request.information_state for request in batch])
        ).to("cuda")
        legal_mask = torch.from_numpy(
            np.stack([request.legal_mask for request in batch])
        ).to("cuda")
        try:
            with torch.no_grad(), torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=self.use_bfloat16,
            ):
                logits, values = self.model(information, legal_mask)
            logits = logits.float().cpu().contiguous().numpy()
            values = values.float().cpu().contiguous().numpy()
            if (
                logits.shape != (len(batch), ACTION_COUNT)
                or values.shape != (len(batch),)
                or not np.isfinite(logits).all()
                or not np.isfinite(values).all()
            ):
                raise GpuOwnerError("GPU owner model output is invalid")
            for index, request in enumerate(batch):
                request.connection.sendall(
                    RESPONSE_HEADER.pack(
                        WIRE_MAGIC,
                        WIRE_VERSION,
                        0,
                        ACTION_COUNT,
                        float(values[index]),
                        0,
                    )
                    + logits[index].astype("<f4", copy=False).tobytes()
                )
        except BaseException as error:
            for request in batch:
                self._send_failure(request.connection, str(error))
            raise
        self.batch_sizes.append(len(batch))
        self.request_count += len(batch)

    def serve(self) -> dict[str, object]:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        listener.listen(self.expected_clients)
        listener.settimeout(0.2)
        connections = []
        readers = []
        accept_error = []
        accepted_clients = 0

        def accept_clients() -> None:
            nonlocal accepted_clients
            try:
                while (
                    accepted_clients < self.expected_clients
                    and not self.stop_requested.is_set()
                ):
                    try:
                        connection, _ = listener.accept()
                    except socket.timeout:
                        continue
                    connections.append(connection)
                    accepted_clients += 1
                    reader = threading.Thread(
                        target=self._read_client, args=(connection,), daemon=True
                    )
                    readers.append(reader)
                    reader.start()
            except BaseException as error:
                accept_error.append(error)
                self.stop_requested.set()
                self.requests.put(ClientClosed(listener))

        acceptor = threading.Thread(target=accept_clients, daemon=True)
        try:
            acceptor.start()
            closed = 0
            deferred: list[ClientClosed] = []
            while closed < self.expected_clients:
                if self.stop_requested.is_set() and self.requests.empty():
                    break
                try:
                    item = self.requests.get(timeout=0.2)
                except queue.Empty:
                    continue
                if isinstance(item, ClientClosed):
                    closed += 1
                    continue
                batch = [item]
                deadline = time.monotonic() + self.batch_delay_seconds
                while len(batch) < self.maximum_batch_size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        candidate = self.requests.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if isinstance(candidate, ClientClosed):
                        deferred.append(candidate)
                    else:
                        batch.append(candidate)
                self._evaluate(batch)
                closed += len(deferred)
                deferred.clear()
            acceptor.join(timeout=1)
            if acceptor.is_alive() or accept_error:
                raise GpuOwnerError(
                    f"GPU owner accept loop failed: {accept_error!r}"
                )
            for reader in readers:
                reader.join(timeout=1)
            return {
                "requests": self.request_count,
                "batches": len(self.batch_sizes),
                "batch_sizes": self.batch_sizes,
                "maximum_batch_size": max(self.batch_sizes, default=0),
                "mean_batch_size": (
                    sum(self.batch_sizes) / len(self.batch_sizes)
                    if self.batch_sizes
                    else 0.0
                ),
                "queue_wait_p50_ms": (
                    float(np.percentile(self.queue_wait_ms, 50))
                    if self.queue_wait_ms
                    else 0.0
                ),
                "queue_wait_p95_ms": (
                    float(np.percentile(self.queue_wait_ms, 95))
                    if self.queue_wait_ms
                    else 0.0
                ),
                "use_bfloat16": self.use_bfloat16,
                "expected_clients": self.expected_clients,
                "accepted_clients": accepted_clients,
                "stopped": self.stop_requested.is_set(),
            }
        finally:
            listener.close()
            for connection in connections:
                connection.close()
            if self.socket_path.exists() and self.socket_path.is_socket():
                self.socket_path.unlink()

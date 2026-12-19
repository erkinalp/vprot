"""Continuous length-bucketed request batcher for `vprot serve`."""
from __future__ import annotations

import asyncio
import stat
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

DEFAULT_L_BUCKETS: tuple[int, ...] = (64, 128, 192, 256, 320, 384, 512, 640, 768, 1024, 1536, 2048)
_MAX_PDB_FILE_BYTES = 64 * 1024 * 1024


def assign_length_bucket(length: int, buckets: tuple[int, ...] = DEFAULT_L_BUCKETS) -> int:
    """Snap a sequence/residue length L to the smallest CUDA-Graph bucket >= L."""
    n = max(1, int(length))
    for b in buckets:
        if n <= b:
            return b
    return ((n + 255) // 256) * 256


def estimate_pdb_length(pdb_text: str | None = None, pdb_path: str | Path | None = None) -> int:
    """Fast CA-atom count to bucket incoming PDB requests by length L (regular-file & size guarded)."""
    text = pdb_text
    if not text and pdb_path:
        try:
            p = Path(pdb_path)
            st = p.stat()
            if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_PDB_FILE_BYTES:
                return 256
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return 256
    if not text:
        return 256
    ca_count = 0
    for line in text.splitlines():
        if line.startswith("ATOM") and len(line) >= 16 and line[12:16].strip() == "CA":
            alt = line[16] if len(line) > 16 else " "
            if alt in (" ", "A", "1"):
                ca_count += 1
    return max(1, ca_count) if ca_count > 0 else 256


def estimate_sequences_length(sequences: list[dict[str, Any]] | None) -> int:
    """Total token/residue length across a list of chain sequence specs."""
    if not sequences:
        return 256
    total = 0
    for entry in sequences:
        if not isinstance(entry, dict):
            continue
        seq = entry.get("sequence") or ""
        if isinstance(seq, str) and seq:
            total += len(seq)
        else:
            total += 32
    return max(1, total)


@dataclass
class _PendingItem:
    payload: dict[str, Any]
    length: int
    future: asyncio.Future[dict[str, Any]]


@dataclass
class _BucketQueue:
    key: tuple[str, str, int]  # (model_name, op, L_bucket)
    items: list[_PendingItem] = field(default_factory=list)
    flush_task: asyncio.Task[None] | None = None


BatchExecutor = Callable[[str, str, int, list[dict[str, Any]]], Awaitable[list[dict[str, Any]]]]


class LengthBucketedBatcher:
    """Coalesces concurrent incoming requests by `(model, op, L_bucket)` within a micro-window.

    - Single-item buckets dispatch after `batch_wait_ms` (or immediately if `batch_wait_ms == 0`).
    - When `len(items) >= max_batch_size`, dispatches immediately without waiting out the window.
    - Prunes cancelled callers prior to dispatch and bounds telemetry bucket cardinality.
    """

    def __init__(
        self,
        executor: BatchExecutor,
        *,
        batch_wait_ms: float = 15.0,
        max_batch_size: int = 16,
        buckets: tuple[int, ...] = DEFAULT_L_BUCKETS,
    ) -> None:
        self._executor = executor
        self.batch_wait_ms = max(0.0, float(batch_wait_ms))
        self.max_batch_size = max(1, int(max_batch_size))
        self.buckets = tuple(sorted(buckets))
        self._max_named_bucket = self.buckets[-1] if self.buckets else 2048

        self._closed: bool = False
        self._queues: dict[tuple[str, str, int], _BucketQueue] = {}
        self._dispatch_tasks: set[asyncio.Task[None]] = set()
        self._total_requests: int = 0
        self._dispatched_requests: int = 0
        self._batches_dispatched: int = 0
        self._coalesced_requests: int = 0
        self._bucket_counts: Counter[str] = Counter()

    def _bucket_label(self, model_name: str, l_bucket: int) -> str:
        if l_bucket > self._max_named_bucket:
            return f"{model_name}:L>{self._max_named_bucket}"
        return f"{model_name}:L{l_bucket}"

    async def submit(
        self,
        model_name: str,
        op: str,
        payload: dict[str, Any],
        *,
        length: int,
        coalesce: bool = True,
    ) -> dict[str, Any]:
        """Enqueue a request in its `(model, op, L_bucket)` queue and await its response."""
        if self._closed:
            raise RuntimeError("Batcher is shut down")

        l_bucket = assign_length_bucket(length, self.buckets)
        self._total_requests += 1
        self._bucket_counts[self._bucket_label(model_name, l_bucket)] += 1

        if not coalesce or self.max_batch_size <= 1 or self.batch_wait_ms <= 0.0:
            self._batches_dispatched += 1
            self._dispatched_requests += 1
            results = await self._executor(model_name, op, l_bucket, [payload])
            return results[0]

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        key = (model_name, op, l_bucket)
        q = self._queues.get(key)
        if q is None:
            q = _BucketQueue(key=key)
            self._queues[key] = q
        q.items.append(_PendingItem(payload=payload, length=length, future=fut))

        if len(q.items) >= self.max_batch_size:
            if q.flush_task is not None and not q.flush_task.done():
                q.flush_task.cancel()
            self._flush_now(key)
        elif q.flush_task is None or q.flush_task.done():
            q.flush_task = asyncio.create_task(self._delayed_flush(key))

        return await fut

    async def _delayed_flush(self, key: tuple[str, str, int]) -> None:
        try:
            await asyncio.sleep(self.batch_wait_ms / 1000.0)
        except asyncio.CancelledError:
            return
        self._flush_now(key)

    def _flush_now(self, key: tuple[str, str, int]) -> None:
        q = self._queues.pop(key, None)
        if q is None or not q.items:
            return
        # Prune callers that already timed out or disconnected before GPU dispatch
        live_items = [it for it in q.items if not it.future.done()]
        if not live_items:
            return
        task = asyncio.create_task(self._run_batch(key, live_items))
        self._dispatch_tasks.add(task)
        task.add_done_callback(self._dispatch_tasks.discard)

    async def _run_batch(self, key: tuple[str, str, int], items: list[_PendingItem]) -> None:
        model_name, op, l_bucket = key
        self._batches_dispatched += 1
        self._dispatched_requests += len(items)
        if len(items) > 1:
            self._coalesced_requests += len(items)
        payloads = [it.payload for it in items]
        try:
            results = await self._executor(model_name, op, l_bucket, payloads)
            if len(results) != len(items):
                raise RuntimeError(
                    f"Batch executor returned {len(results)} results for {len(items)} items ({model_name}/{op})"
                )
            for it, res in zip(items, results):
                if not it.future.done():
                    it.future.set_result(res)
        except BaseException as exc:
            for it in items:
                if not it.future.done():
                    it.future.set_exception(exc if isinstance(exc, Exception) else RuntimeError(str(exc)))
            if isinstance(exc, asyncio.CancelledError):
                raise

    def stats(self) -> dict[str, Any]:
        avg_bs = (self._dispatched_requests / self._batches_dispatched) if self._batches_dispatched > 0 else 0.0
        return {
            "total_requests": self._total_requests,
            "batches_dispatched": self._batches_dispatched,
            "coalesced_requests": self._coalesced_requests,
            "avg_batch_size": round(avg_bs, 3),
            "batch_wait_ms": self.batch_wait_ms,
            "max_batch_size": self.max_batch_size,
            "buckets": list(self.buckets),
            "bucket_counts": dict(self._bucket_counts),
        }

    async def shutdown(self, timeout_s: float = 10.0) -> None:
        self._closed = True
        for q in list(self._queues.values()):
            if q.flush_task is not None and not q.flush_task.done():
                q.flush_task.cancel()
            for it in q.items:
                if not it.future.done():
                    it.future.set_exception(RuntimeError("Batcher shut down"))
        self._queues.clear()
        if self._dispatch_tasks:
            tasks = list(self._dispatch_tasks)
            done, pending = await asyncio.wait(tasks, timeout=timeout_s)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

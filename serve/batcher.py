"""Group questions that arrive close together into one GPU call.

One graphics card answers a batch of 16 questions in about the time it answers one, so the
throughput of the service comes from here. One worker thread owns the model:

- it takes the first waiting question, then waits up to `max_wait` seconds for more, up to
  `max_batch`;
- a question whose deadline has passed is dropped before the GPU sees it (its caller has
  already been told "too slow", so answering it would only delay the others);
- at most `max_queue` questions may wait. One more is turned away at once (`Full`), which is
  what lets the service say "busy" instead of getting slower without limit.
"""
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass


class Full(Exception):
    """The waiting line is at its limit."""


class Expired(Exception):
    """The question waited past its deadline and was not run."""


@dataclass
class Answer:
    output: str
    batch_size: int
    waited_s: float
    ran_s: float


class Batcher:
    def __init__(self, run_batch, max_batch=16, max_wait=0.03, max_queue=64):
        self.run_batch, self.max_batch, self.max_wait, self.max_queue = run_batch, max_batch, max_wait, max_queue
        self._items = deque()                       # (prompt, deadline, future, time queued)
        self._wake = threading.Condition()
        self._stop = False
        self._thread = None
        self._count = {"answered": 0, "batches": 0, "turned_away": 0, "expired": 0, "failed": 0}

    def submit(self, prompt, deadline=None):
        future = Future()
        with self._wake:
            if len(self._items) >= self.max_queue:
                self._count["turned_away"] += 1
                raise Full()
            self._items.append((prompt, deadline, future, time.monotonic()))
            self._wake.notify()
        return future

    def stats(self):
        with self._wake:
            return {"waiting": len(self._items), **self._count}

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="batcher", daemon=True)
        self._thread.start()

    def stop(self):
        with self._wake:
            self._stop = True
            self._wake.notify()
        if self._thread:
            self._thread.join(timeout=5)

    def _take(self):
        """Block until there is a batch to run; None when stopping."""
        with self._wake:
            while not self._items and not self._stop:
                self._wake.wait()
            if self._stop:
                return None
            close_at = time.monotonic() + self.max_wait
            while len(self._items) < self.max_batch and not self._stop:
                left = close_at - time.monotonic()
                if left <= 0:
                    break
                self._wake.wait(left)
            batch, now = [], time.monotonic()
            while self._items and len(batch) < self.max_batch:
                item = self._items.popleft()
                if item[1] is not None and item[1] < now:
                    self._count["expired"] += 1
                    item[2].set_exception(Expired())
                else:
                    batch.append(item)
            return batch

    def _loop(self):
        while True:
            batch = self._take()
            if batch is None:
                return
            if not batch:
                continue
            started = time.monotonic()
            try:
                outputs = self.run_batch([item[0] for item in batch])
                if len(outputs) != len(batch):
                    raise RuntimeError(f"model returned {len(outputs)} answers for {len(batch)} questions")
            except Exception as e:                  # the worker must outlive one bad batch
                with self._wake:
                    self._count["failed"] += len(batch)
                for item in batch:
                    item[2].set_exception(e)
                continue
            ran = time.monotonic() - started
            with self._wake:
                self._count["answered"] += len(batch)
                self._count["batches"] += 1
            for (_, _, future, queued), output in zip(batch, outputs):
                future.set_result(Answer(output, len(batch), started - queued, ran))

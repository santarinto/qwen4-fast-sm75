"""Bounded producer queue and bounded subscriber queue primitives.

These are intentionally small, testable classes so queue limits, high-water
marks and loss accounting can be exercised directly as well as through the
service.
"""
from __future__ import annotations

import queue
import threading
from collections import deque
from typing import Any


class BoundedProducerQueue:
    """Queue used between the deterministic simulator and the journal writer.

    Optional detail events are dropped when full (incrementing loss counters);
    control events (state/token/gap) wait for bounded space and must never be
    dropped silently.
    """

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=capacity)
        self._lock = threading.Lock()
        self.peak_depth = 0
        self.dropped_optional = 0
        self.dropped_control = 0

    def _record_depth(self) -> None:
        depth = self._queue.qsize()
        if depth > self.peak_depth:
            self.peak_depth = depth

    def put_optional(self, item: Any) -> bool:
        try:
            self._queue.put_nowait(item)
            self._record_depth()
            return True
        except queue.Full:
            with self._lock:
                self.dropped_optional += 1
            return False

    def put_control(self, item: Any, timeout: float | None = None) -> bool:
        try:
            if timeout is None:
                self._queue.put(item)
            else:
                self._queue.put(item, timeout=max(0.0, timeout))
            self._record_depth()
            return True
        except queue.Full:
            with self._lock:
                self.dropped_control += 1
            return False

    def get(self, timeout: float | None = None) -> Any:
        return self._queue.get(timeout=timeout)

    def empty(self) -> bool:
        return self._queue.empty()


class BoundedSubscriber:
    """Slow-subscriber buffer model matching the SSE queue contract.

    Records peak pending records, overflow disconnects and dropped pending
    records separately from run journal/producer loss.
    """

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._items: deque[Any] = deque()
        self._lock = threading.Lock()
        self.peak_depth = 0
        self.overflow_disconnects = 0
        self.records_dropped = 0
        self.stall_disconnects = 0
        self.closed = False

    def offer(self, item: Any) -> bool:
        with self._lock:
            if self.closed:
                return False
            if len(self._items) >= self.capacity:
                self.overflow_disconnects += 1
                self.records_dropped += max(1, len(self._items))
                self.closed = True
                return False
            self._items.append(item)
            if len(self._items) > self.peak_depth:
                self.peak_depth = len(self._items)
            return True

    def pop(self) -> Any | None:
        with self._lock:
            if not self._items:
                return None
            return self._items.popleft()

    def pending(self) -> int:
        with self._lock:
            return len(self._items)

    def mark_stall_disconnect(self) -> None:
        with self._lock:
            self.stall_disconnects += 1
            self.closed = True

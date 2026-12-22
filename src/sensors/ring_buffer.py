"""Thread-safe ring buffer with monotonic timestamp range queries."""

from collections import deque
from threading import Lock
from typing import Deque, Generic, List, Optional, TypeVar

T = TypeVar("T")


class RingBuffer(Generic[T]):
    """Fixed-capacity thread-safe ring buffer for timestamped sensor samples."""

    def __init__(self, maxlen: int) -> None:
        if maxlen <= 0:
            raise ValueError("maxlen must be positive")
        self._buf: Deque[T] = deque(maxlen=maxlen)
        self._lock = Lock()

    def append(self, item: T) -> None:
        with self._lock:
            self._buf.append(item)

    def get_latest(self, n: int = 1) -> List[T]:
        with self._lock:
            if n <= 0:
                return []
            return list(self._buf)[-n:]

    def get_all(self) -> List[T]:
        with self._lock:
            return list(self._buf)

    def get_range(self, t_start: float, t_end: float) -> List[T]:
        """Return items with t_start <= item.timestamp <= t_end."""
        with self._lock:
            return [x for x in self._buf if t_start <= x.timestamp <= t_end]

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

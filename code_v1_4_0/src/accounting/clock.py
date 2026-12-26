"""Monotonic nanosecond clock interface + deterministic FakeClock for T04 deadline verification."""
from __future__ import annotations

import time
from typing import Callable, Optional


class ClockInterface:
    def now_ns(self) -> int:
        raise NotImplementedError

    def now_ms(self) -> float:
        return self.now_ns() / 1_000_000.0


class MonotonicClock(ClockInterface):
    def now_ns(self) -> int:
        return time.perf_counter_ns()


class FakeClock(ClockInterface):
    """Deterministic programmable clock in nanoseconds for exact boundary tests (T04)."""

    def __init__(self, start_ns: int = 0, auto_step_ns: int = 0):
        self._now_ns = int(start_ns)
        self._auto_step_ns = int(auto_step_ns)
        self._hooks: list[Callable[[str, int], int]] = []

    def now_ns(self) -> int:
        val = self._now_ns
        if self._auto_step_ns > 0:
            self._now_ns += self._auto_step_ns
        return val

    def advance_ns(self, delta_ns: int) -> int:
        if delta_ns < 0:
            raise ValueError("Monotonic clock cannot move backwards.")
        self._now_ns += int(delta_ns)
        return self._now_ns

    def advance_ms(self, delta_ms: float) -> int:
        return self.advance_ns(int(round(float(delta_ms) * 1_000_000.0)))

    def set_ns(self, target_ns: int) -> int:
        target = int(target_ns)
        if target < self._now_ns:
            raise ValueError(f"Monotonic clock cannot go backwards: {target} < {self._now_ns}")
        self._now_ns = target
        return self._now_ns

"""Base latency guard interface supporting dynamic module sets and decision-level queries (v1.4.0)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Tuple


class BaseLatencyGuard(ABC):
    def __init__(self, modules: Tuple[str, ...] = ("GA", "PSO", "RL", "HANDOFF"), alpha_target: float = 0.05):
        self.modules = tuple(modules)
        self.alpha_target = float(alpha_target)
        self.alpha_t = float(alpha_target)
        self.b_sched = 0.05  # EWMA scheduler overhead ms
        self.total_bound_queries = 0
        self.total_decisions = 0
        self.decisions_with_iqr_fallback = 0
        self.k_gt_n_queries = 0
        self.consecutive_idle_intervals = 0
        self.max_consecutive_idle_intervals = 0
        self.total_idle_intervals = 0
        self.probe_dispatch_count = 0

    @abstractmethod
    def bound_ms(self, module: str) -> float:
        pass

    def query_bounds_for_decision(self, modules: Tuple[str, ...]) -> Tuple[Dict[str, float], Dict[str, str], bool]:
        self.total_decisions += 1
        bounds = {m: float(self.bound_ms(m)) for m in modules}
        regimes = {m: "standard" for m in modules}
        return bounds, regimes, False

    def should_allow_bounded_probe(self) -> bool:
        return False

    def record_probe_dispatch(self) -> None:
        self.probe_dispatch_count += 1
        self.consecutive_idle_intervals = 0

    @abstractmethod
    def observe_step(self, module: str, duration_ms: float) -> None:
        pass

    def observe_interval(self, used_ms: float, budget_loop_ms: float, completed_steps: int = 1) -> bool:
        if completed_steps == 0:
            self.total_idle_intervals += 1
            self.consecutive_idle_intervals += 1
            if self.consecutive_idle_intervals > self.max_consecutive_idle_intervals:
                self.max_consecutive_idle_intervals = self.consecutive_idle_intervals
        else:
            self.consecutive_idle_intervals = 0
        return bool(float(used_ms) > float(budget_loop_ms))

    def update_overhead(self, overhead_ms: float) -> None:
        self.b_sched = 0.8 * self.b_sched + 0.2 * max(float(overhead_ms), 0.0)

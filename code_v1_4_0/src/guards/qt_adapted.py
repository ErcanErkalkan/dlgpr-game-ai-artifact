from collections import deque
import numpy as np
from .base_guard import BaseLatencyGuard


class QTAdaptedGuard(BaseLatencyGuard):
    """Online Quantile-Tracker adapted to multi-module loop deadlines (v1.4.0).

    Explicitly documents its two updates:
    1) Per-step scale-normalized pinball-loss update in millisecond space (inspired by
       Angelopoulos et al., 2023 Conformal PID / Quantile Tracking).
    2) Interval-level deadline feedback across active modules (heuristic extension for
       multi-step loop budgets, explicitly distinguished from single-step QT in the paper).
    """
    def __init__(
        self,
        alpha_target: float = 0.05,
        eta_step: float = 0.15,
        eta_interval: float = 0.20,
        window_size: int = 100,
        delta_init_ms: float = 8.0,
        delta_min_cap_ms: float = 0.2,
        delta_max_cap_ms: float = 500.0,
        modules=("GA", "PSO", "RL", "HANDOFF"),
    ):
        super().__init__(modules=modules, alpha_target=alpha_target)
        self.eta_step = float(eta_step)
        self.eta_interval = float(eta_interval)
        self.window_size = int(window_size)
        self.delta_init_ms = float(delta_init_ms)
        self.delta_min_cap_ms = float(delta_min_cap_ms)
        self.delta_max_cap_ms = float(delta_max_cap_ms)
        self.q = {m: float(delta_init_ms) for m in self.modules}
        self.initialized = {m: False for m in self.modules}
        self.windows = {m: deque(maxlen=self.window_size) for m in self.modules}
        self.scale_ewma = {m: max(float(delta_init_ms), 1.0) for m in self.modules}
        self.active_modules_in_interval = set()
        self.last_rho_signed = 0.0
        self.last_rho_abs = 0.0
        self.cum_rho_signed = 0.0
        self.cum_rho_abs = 0.0

    def _ensure(self, module: str) -> None:
        if module not in self.q:
            self.q[module] = float(self.delta_init_ms)
            self.initialized[module] = False
            self.windows[module] = deque(maxlen=self.window_size)
            self.scale_ewma[module] = max(float(self.delta_init_ms), 1.0)

    def bound_ms(self, module: str) -> float:
        self._ensure(module)
        self.total_bound_queries += 1
        return float(self.q[module] + self.b_sched)

    def observe_step(self, module: str, duration_ms: float) -> None:
        self._ensure(module)
        d = max(float(duration_ms), 0.0)
        self.windows[module].append(d)
        self.active_modules_in_interval.add(module)
        if not self.initialized[module]:
            self.q[module] = float(np.clip(1.25 * max(d, 0.5), self.delta_min_cap_ms, self.delta_max_cap_ms))
            self.scale_ewma[module] = max(d, 0.5)
            self.initialized[module] = True
            return
        if len(self.windows[module]) >= 8:
            arr = np.asarray(self.windows[module], dtype=np.float64)
            q75, q25 = np.percentile(arr, [75.0, 25.0])
            scale = max(float(q75 - q25), 0.15 * float(np.mean(arr)), 0.25)
        else:
            self.scale_ewma[module] = 0.8 * self.scale_ewma[module] + 0.2 * max(d, 0.5)
            scale = max(0.35 * self.scale_ewma[module], 0.25)
        miss = 1.0 if d > self.q[module] else 0.0
        self.q[module] = float(
            np.clip(
                self.q[module] + self.eta_step * scale * (miss - self.alpha_target),
                self.delta_min_cap_ms,
                self.delta_max_cap_ms,
            )
        )

    def observe_interval(self, used_ms: float, budget_loop_ms: float, completed_steps: int = 1) -> bool:
        over = super().observe_interval(used_ms, budget_loop_ms, completed_steps=completed_steps)
        err = 1.0 if over else 0.0
        targets = self.active_modules_in_interval if self.active_modules_in_interval else {m for m in self.q if self.initialized[m]}
        for m in targets:
            scale = max(0.25 * self.q[m], 0.5)
            z = self.q[m] + self.eta_interval * scale * (err - self.alpha_target)
            q_new = float(np.clip(z, self.delta_min_cap_ms, self.delta_max_cap_ms))
            rho = q_new - z
            self.last_rho_signed = float(rho)
            self.last_rho_abs = float(abs(rho))
            self.cum_rho_signed += float(rho)
            self.cum_rho_abs += float(abs(rho))
            self.q[m] = q_new
        self.active_modules_in_interval.clear()
        return over

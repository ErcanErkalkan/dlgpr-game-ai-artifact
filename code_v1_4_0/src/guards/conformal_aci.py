"""Per-module sliding-window conformal quantile + clipped ACI guard with clean abstention & diagnostics (v1.4.0).

Fixes R3-08 & R3-09:
- Supports dedicated HANDOFF module window alongside GA/PSO/RL (never borrows GA bound for handoff).
- Never forces an infeasible operator to run; logs abstention, consecutive idle intervals,
  n=0 / cold-start / k<=n / k>n IQR fallback / cap hits separately.
- Optional bounded probe policy (off by default, explicitly parameterized and logged when enabled).
- Exact Proposition 4 algebraic identity tracking: z_t, rho_signed, rho_abs, cum_rho_signed, cum_rho_abs.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, Tuple
import numpy as np
from .base_guard import BaseLatencyGuard


class ConformalACIGuard(BaseLatencyGuard):
    """Per-module sliding-window conformal quantile + Adaptive Conformal Inference (ACI) guard (v1.4.0)."""

    def __init__(
        self,
        alpha_target: float = 0.05,
        window_size: int = 100,
        n_min: int = 10,
        eta_aci: float = 0.02,
        kappa_init: float = 1.25,
        delta_init_ms: float = 8.0,
        delta_max_cap_ms: float = 500.0,
        enable_aci: bool = True,
        modules: Tuple[str, ...] = ("GA", "PSO", "RL", "HANDOFF"),
        enable_bounded_probe: bool = False,
        probe_after_idle_intervals: int = 10,
    ):
        super().__init__(modules=modules, alpha_target=alpha_target)
        self.window_size = int(window_size)
        self.n_min = int(n_min)
        self.eta_aci = float(eta_aci)
        self.kappa_init = float(kappa_init)
        self.delta_init_ms = float(delta_init_ms)
        self.delta_max_cap_ms = float(delta_max_cap_ms)
        self.enable_aci = bool(enable_aci)
        self.enable_bounded_probe = bool(enable_bounded_probe)
        self.probe_after_idle_intervals = max(1, int(probe_after_idle_intervals))

        self.alpha_min = 0.001
        self.alpha_max = min(0.25, 3.0 * self.alpha_target)
        self.alpha_t = float(alpha_target)
        self.alpha_1 = float(alpha_target)
        self.windows = {m: deque(maxlen=self.window_size) for m in self.modules}

        # Exact Proposition 4 diagnostics
        self.last_z_t = float(alpha_target)
        self.last_rho_signed = 0.0
        self.last_rho_abs = 0.0
        self.cum_rho_signed = 0.0
        self.cum_rho_abs = 0.0
        self.clip_low_count = 0
        self.clip_high_count = 0

        # Regime & fallback diagnostics (separating raw bound calls from admission decisions)
        self.total_bound_queries = 0
        self.total_decisions = 0
        self.n0_queries = 0
        self.cold_start_queries = 0
        self.k_le_n_queries = 0
        self.k_gt_n_queries = 0
        self.cap_hit_queries = 0
        self.decisions_with_iqr_fallback = 0
        self.last_bound_regime = "n0"
        self.last_bound_used_iqr_fallback = False

        # Abstention / idle / probe tracking
        self.consecutive_idle_intervals = 0
        self.max_consecutive_idle_intervals = 0
        self.total_idle_intervals = 0
        self.probe_dispatch_count = 0

    def ensure_module(self, module: str) -> None:
        if module not in self.windows:
            self.windows[module] = deque(maxlen=self.window_size)

    def bound_ms_with_meta(self, module: str) -> Tuple[float, str, bool]:
        """Return (bound_ms, regime_tag, used_iqr_fallback)."""
        self.ensure_module(module)
        self.total_bound_queries += 1
        self.last_bound_used_iqr_fallback = False
        w = self.windows[module]
        n = len(w)
        if n == 0:
            self.n0_queries += 1
            self.last_bound_regime = "n0"
            return self.delta_init_ms + self.b_sched, "n0", False

        arr = np.sort(np.asarray(w, dtype=np.float64))
        if n < self.n_min:
            self.cold_start_queries += 1
            self.last_bound_regime = "cold_start"
            q_cold = float(np.percentile(arr, 100.0 * max(0.05, min(0.999, 1.0 - self.alpha_t))))
            pad = 1.0 + (self.kappa_init - 1.0) * ((self.n_min - n) / float(self.n_min)) * max(
                0.0, 1.0 - self.alpha_t / max(self.alpha_max, 1e-6)
            )
            raw_b = pad * q_cold
            if raw_b >= self.delta_max_cap_ms:
                self.cap_hit_queries += 1
            return min(self.delta_max_cap_ms, raw_b) + self.b_sched, "cold_start", False

        k_t = max(1, int(math.ceil((n + 1) * (1.0 - self.alpha_t))))
        if k_t <= n:
            self.k_le_n_queries += 1
            self.last_bound_regime = "k_le_n"
            q_m = float(arr[k_t - 1])
            return q_m + self.b_sched, "k_le_n", False

        # k_t > n: theoretical split-conformal quantile is +infinity; operational finite IQR upper fence
        self.k_gt_n_queries += 1
        self.last_bound_regime = "k_gt_n_iqr_fallback"
        self.last_bound_used_iqr_fallback = True
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        iqr = max(float(q75 - q25), 0.1)
        q_m = float(arr[-1] + 1.5 * iqr)
        if q_m >= self.delta_max_cap_ms:
            self.cap_hit_queries += 1
            q_m = self.delta_max_cap_ms
        return q_m + self.b_sched, "k_gt_n_iqr_fallback", True

    def bound_ms(self, module: str) -> float:
        val, _, _ = self.bound_ms_with_meta(module)
        return val

    def query_bounds_for_decision(self, modules: Tuple[str, ...]) -> Tuple[Dict[str, float], Dict[str, str], bool]:
        """Query all candidate modules once per admission decision (counts decision-level fallback once)."""
        self.total_decisions += 1
        bounds: Dict[str, float] = {}
        regimes: Dict[str, str] = {}
        any_fb = False
        for m in modules:
            b, reg, fb = self.bound_ms_with_meta(m)
            bounds[m] = b
            regimes[m] = reg
            if fb:
                any_fb = True
        if any_fb:
            self.decisions_with_iqr_fallback += 1
        return bounds, regimes, any_fb

    def should_allow_bounded_probe(self) -> bool:
        """Optional, explicitly enabled bounded re-entry probe after prolonged zero-work abstention."""
        if not self.enable_bounded_probe:
            return False
        return (
            self.consecutive_idle_intervals >= self.probe_after_idle_intervals
            and self.alpha_t >= self.alpha_max - 1e-12
        )

    def record_probe_dispatch(self) -> None:
        self.probe_dispatch_count += 1
        self.consecutive_idle_intervals = 0

    def observe_step(self, module: str, duration_ms: float) -> None:
        self.ensure_module(module)
        self.windows[module].append(max(float(duration_ms), 0.0))

    def observe_interval(self, used_ms: float, budget_loop_ms: float, completed_steps: int = 1) -> bool:
        # Strict boundary: used_ms > budget_loop_ms is overrun; exact equality is on-time!
        err = 1.0 if float(used_ms) > float(budget_loop_ms) else 0.0
        if completed_steps == 0:
            self.total_idle_intervals += 1
            self.consecutive_idle_intervals += 1
            if self.consecutive_idle_intervals > self.max_consecutive_idle_intervals:
                self.max_consecutive_idle_intervals = self.consecutive_idle_intervals
        else:
            self.consecutive_idle_intervals = 0

        if self.enable_aci:
            z_t = self.alpha_t + self.eta_aci * (self.alpha_target - err)
            a_next = float(np.clip(z_t, self.alpha_min, self.alpha_max))
            rho_t = a_next - z_t
            self.last_z_t = float(z_t)
            self.last_rho_signed = float(rho_t)
            self.last_rho_abs = float(abs(rho_t))
            self.cum_rho_signed += float(rho_t)
            self.cum_rho_abs += float(abs(rho_t))
            if z_t < self.alpha_min:
                self.clip_low_count += 1
            elif z_t > self.alpha_max:
                self.clip_high_count += 1
            self.alpha_t = a_next
        else:
            self.last_z_t = self.alpha_t
            self.last_rho_signed = 0.0
            self.last_rho_abs = 0.0
        return bool(err > 0.5)

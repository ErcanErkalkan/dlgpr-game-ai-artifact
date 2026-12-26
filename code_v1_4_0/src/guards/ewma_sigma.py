import math
from statistics import NormalDist
from .base_guard import BaseLatencyGuard


class EWMASigmaGuard(BaseLatencyGuard):
    """Parametric Gaussian EWMA upper-tail bound mu_m + z_{1-alpha} * sigma_m (v1.4.0)."""
    def __init__(
        self,
        alpha_target: float = 0.05,
        ewma_beta: float = 0.10,
        init_ms: float = 10.0,
        modules=("GA", "PSO", "RL", "HANDOFF"),
    ):
        super().__init__(modules=modules, alpha_target=alpha_target)
        self.ewma_beta = float(ewma_beta)
        self.init_ms = float(init_ms)
        self.z = float(NormalDist().inv_cdf(1.0 - max(min(alpha_target, 0.49), 1e-4)))
        self.mu = {m: None for m in self.modules}
        self.var = {m: 0.0 for m in self.modules}

    def _ensure(self, module: str) -> None:
        if module not in self.mu:
            self.mu[module] = None
            self.var[module] = 0.0

    def bound_ms(self, module: str) -> float:
        self._ensure(module)
        self.total_bound_queries += 1
        if self.mu[module] is None:
            return self.init_ms + self.b_sched
        return float(self.mu[module] + self.z * math.sqrt(max(self.var[module], 1e-6)) + self.b_sched)

    def observe_step(self, module: str, duration_ms: float) -> None:
        self._ensure(module)
        d = max(float(duration_ms), 0.0)
        if self.mu[module] is None:
            self.mu[module] = d
            self.var[module] = (0.25 * max(d, 0.1)) ** 2
        else:
            diff = d - self.mu[module]
            self.mu[module] += self.ewma_beta * diff
            self.var[module] = (1.0 - self.ewma_beta) * (self.var[module] + self.ewma_beta * diff * diff)

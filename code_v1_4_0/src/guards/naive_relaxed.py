from .base_guard import BaseLatencyGuard


class NaiveRelaxedGuard(BaseLatencyGuard):
    """Optimistic static delta_min guard (high utilization, high overrun risk)."""
    def __init__(self, delta_min_ms: float = 1.0, modules=("GA", "PSO", "RL", "HANDOFF")):
        super().__init__(modules=modules, alpha_target=1.0)
        self.delta_min_ms = float(delta_min_ms)

    def bound_ms(self, module: str) -> float:
        self.total_bound_queries += 1
        return self.delta_min_ms

    def observe_step(self, module: str, duration_ms: float) -> None:
        pass

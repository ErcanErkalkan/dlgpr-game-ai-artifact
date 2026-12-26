from .base_guard import BaseLatencyGuard


class StaticStrictGuard(BaseLatencyGuard):
    """Conservative static delta_max guard (0% overrun when delta_max >= true max, high idle slack)."""
    def __init__(self, delta_max_ms: float = 40.0, modules=("GA", "PSO", "RL", "HANDOFF")):
        super().__init__(modules=modules, alpha_target=0.0)
        self.delta_max_ms = float(delta_max_ms)

    def bound_ms(self, module: str) -> float:
        self.total_bound_queries += 1
        return self.delta_max_ms

    def observe_step(self, module: str, duration_ms: float) -> None:
        pass

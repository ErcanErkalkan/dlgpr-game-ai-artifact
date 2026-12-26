from collections import deque
import math
import numpy as np
from typing import Dict, List

class BaseScheduler:
    def __init__(self, modules=("GA", "PSO", "RL")):
        self.modules = tuple(modules)
        self.total_pulls = {m: 0 for m in self.modules}

    def select(self, feasible: List[str], psi: Dict[str, float]) :
        raise NotImplementedError

    def update(self, module: str, credit: float) -> None:
        self.total_pulls[module] += 1


class DiscountedUCBScheduler(BaseScheduler):
    """Proposed non-stationary D-UCB + bounded phase-diagnostic modulation."""
    def __init__(self, gamma_d: float = 0.90, c_ucb: float = 0.50, lambda_ctx: float = 0.15, modules=("GA", "PSO", "RL")):
        super().__init__(modules)
        self.gamma_d = float(gamma_d)
        self.c_ucb = float(c_ucb)
        self.lambda_ctx = float(lambda_ctx)
        self.N = {m: 0.0 for m in self.modules}
        self.W = {m: 0.0 for m in self.modules}

    def select(self, feasible: List[str], psi: Dict[str, float]):
        for m in feasible:
            if self.total_pulls[m] == 0:
                return m, 1.0
        n_tot = max(sum(self.N.values()), 1.0)
        best_m, best_s = feasible[0], -1e9
        for m in feasible:
            n_m = max(self.N[m], 1e-8)
            q_hat = self.W[m] / n_m
            u_m = self.c_ucb * math.sqrt(math.log(n_tot + 1.0) / n_m)
            score = q_hat + u_m + self.lambda_ctx * float(psi.get(m, 0.0))
            if score > best_s:
                best_s = score
                best_m = m
        return best_m, float(best_s)

    def update(self, module: str, credit: float) -> None:
        super().update(module, credit)
        for m in self.modules:
            self.N[m] = self.gamma_d * self.N[m] + (1.0 if m == module else 0.0)
            self.W[m] = self.gamma_d * self.W[m] + (float(credit) if m == module else 0.0)


class SlidingWindowUCBScheduler(BaseScheduler):
    """AOS Baseline: SW-UCB over sliding window W_sw."""
    def __init__(self, window_len: int = 30, c_ucb: float = 0.50, modules=("GA", "PSO", "RL")):
        super().__init__(modules)
        self.window_len = int(window_len)
        self.c_ucb = float(c_ucb)
        self.history = deque(maxlen=self.window_len)

    def select(self, feasible: List[str], psi: Dict[str, float]):
        for m in feasible:
            if self.total_pulls[m] == 0:
                return m, 1.0
        n_tot = max(len(self.history), 1)
        best_m, best_s = feasible[0], -1e9
        for m in feasible:
            vals = [r for (arm, r) in self.history if arm == m]
            if not vals:
                return m, 1e6
            q_hat = float(np.mean(vals))
            u_m = self.c_ucb * math.sqrt(math.log(n_tot + 1.0) / len(vals))
            score = q_hat + u_m
            if score > best_s:
                best_s = score
                best_m = m
        return best_m, float(best_s)

    def update(self, module: str, credit: float) -> None:
        super().update(module, credit)
        self.history.append((module, float(credit)))


class FRRMABScheduler(BaseScheduler):
    """AOS Baseline: Fitness-Rate-Rank Multi-Armed Bandit (Li et al.)."""
    def __init__(self, window_len: int = 30, decay_d: float = 0.85, c_ucb: float = 0.50, modules=("GA", "PSO", "RL")):
        super().__init__(modules)
        self.window_len = int(window_len)
        self.decay_d = float(decay_d)
        self.c_ucb = float(c_ucb)
        self.history = deque(maxlen=self.window_len)

    def select(self, feasible: List[str], psi: Dict[str, float]):
        for m in feasible:
            if self.total_pulls[m] == 0:
                return m, 1.0
        rewards_sum = {m: 0.0 for m in self.modules}
        counts = {m: 0 for m in self.modules}
        for arm, r in self.history:
            rewards_sum[arm] += r
            counts[arm] += 1
        ranked = sorted(self.modules, key=lambda m: rewards_sum[m], reverse=True)
        decayed = {m: (self.decay_d ** idx) * rewards_sum[m] for idx, m in enumerate(ranked)}
        denom = sum(decayed.values()) + 1e-8
        n_tot = max(len(self.history), 1)
        best_m, best_s = feasible[0], -1e9
        for m in feasible:
            if counts[m] == 0:
                return m, 1e6
            frr = decayed[m] / denom
            score = frr + self.c_ucb * math.sqrt(2.0 * math.log(n_tot + 1.0) / counts[m])
            if score > best_s:
                best_s = score
                best_m = m
        return best_m, float(best_s)

    def update(self, module: str, credit: float) -> None:
        super().update(module, credit)
        self.history.append((module, float(credit)))


class ThompsonBetaScheduler(BaseScheduler):
    """AOS Baseline: Discounted Beta-Bernoulli Thompson Sampling."""
    def __init__(self, gamma_d: float = 0.90, prior_strength: float = 1.0, rng: np.random.Generator = None, modules=("GA", "PSO", "RL")):
        super().__init__(modules)
        self.gamma_d = float(gamma_d)
        self.prior_strength = float(prior_strength)
        self.rng = rng if rng is not None else np.random.default_rng(7)
        self.alpha = {m: self.prior_strength for m in self.modules}
        self.beta = {m: self.prior_strength for m in self.modules}

    def select(self, feasible: List[str], psi: Dict[str, float]):
        for m in feasible:
            if self.total_pulls[m] == 0:
                return m, 1.0
        best_m, best_s = feasible[0], -1e9
        for m in feasible:
            s = float(self.rng.beta(max(self.alpha[m], 0.1), max(self.beta[m], 0.1)))
            if s > best_s:
                best_s = s
                best_m = m
        return best_m, best_s

    def update(self, module: str, credit: float) -> None:
        super().update(module, credit)
        c = float(np.clip(credit, 0.0, 1.0))
        p0 = self.prior_strength
        for m in self.modules:
            self.alpha[m] = p0 + self.gamma_d * (self.alpha[m] - p0) + (c if m == module else 0.0)
            self.beta[m] = p0 + self.gamma_d * (self.beta[m] - p0) + ((1.0 - c) if m == module else 0.0)


class RoundRobinScheduler(BaseScheduler):
    """Static-RR baseline (replaces aliased fixed-split / round-robin)."""
    def __init__(self, modules=("GA", "PSO", "RL")):
        super().__init__(modules)
        self.cursor = 0

    def select(self, feasible: List[str], psi: Dict[str, float]):
        for _ in range(len(self.modules)):
            m = self.modules[self.cursor % len(self.modules)]
            self.cursor += 1
            if m in feasible:
                return m, 0.0
        return feasible[0], 0.0


class GreedyImprovementScheduler(BaseScheduler):
    """Myopic greedy improvement selector."""
    def __init__(self, modules=("GA", "PSO", "RL")):
        super().__init__(modules)
        self.last_credit = {m: 0.0 for m in self.modules}

    def select(self, feasible: List[str], psi: Dict[str, float]):
        for m in feasible:
            if self.total_pulls[m] == 0:
                return m, 1.0
        best_m = max(feasible, key=lambda m: self.last_credit[m])
        return best_m, float(self.last_credit[best_m])

    def update(self, module: str, credit: float) -> None:
        super().update(module, credit)
        self.last_credit[module] = float(credit)

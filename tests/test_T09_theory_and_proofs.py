"""T09: Mathematical reconciliation tests for P1, IQR scaling, P2 (M-step sufficient bound), P3, and P4."""
import math
import pathlib
import sys
import numpy as np

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.schedulers.bandits import DiscountedUCBScheduler
from src.guards.conformal_aci import ConformalACIGuard


def _iqr_credit(recent_returns, delta):
    if len(recent_returns) < 6:
        s_ref = 1.0
    else:
        q75, q25 = np.percentile(recent_returns, [75.0, 25.0])
        s_ref = max(float(q75 - q25), 1e-4)
    return float(np.clip(max(0.0, float(delta)) / s_ref, 0.0, 1.0))


def test_t09_iqr_scaling_floor_shift_zero_negative_and_warmup():
    # Warm-up (|R| < 6): s_ref = 1.0
    assert _iqr_credit([1.0, 2.0, 3.0, 4.0, 5.0], 0.25) == 0.25

    # Exact positive scale + shift invariance ONLY when both original & scaled IQR > 1e-4
    base = np.array([-10.0, -5.0, 0.0, 5.0, 10.0, 15.0])
    c_base = _iqr_credit(base, 2.0)
    c_scaled_shifted = _iqr_credit(base * 50.0 - 1000.0, 2.0 * 50.0)
    assert abs(c_base - c_scaled_shifted) < 1e-12

    # Below floor (IQR=5e-5, delta=1e-5 -> x4 breaks exact invariance: 0.1 -> 0.2)
    tiny = np.array([0.0, 0.0, 0.0, 5e-5, 5e-5, 5e-5])  # Q75-Q25 = 5e-5
    c1 = _iqr_credit(tiny, 1e-5)
    c4 = _iqr_credit(tiny * 4.0, 4e-5)
    assert abs(c1 - 0.1) < 1e-12 and abs(c4 - 0.2) < 1e-12

    # Zero IQR & negative delta
    assert _iqr_credit([3.0] * 10, 0.0) == 0.0
    assert _iqr_credit([3.0] * 10, -5.0) == 0.0
    assert _iqr_credit([3.0] * 10, 1.0) == 1.0  # clipped at 1.0


def _p2_sufficient_bound_L(M: int, g: float, c: float, lam: float, eps: float = 1e-8):
    """Exact Section 09 sufficient condition derivation for D-UCB starvation bound L+M."""
    assert 0.0 < g < 1.0 and c > 0.0 and lam >= 0.0 and 0.0 < eps <= 1.0 and M >= 2
    S = 1.0 / (1.0 - g)
    # In any M consecutive pulls of M-1 competitors, pigeonhole guarantees a repeat with prior count >= g^(M-1)
    C = 1.0 + lam + c * math.sqrt(math.log(1.0 + S) / (g ** (M - 1)))
    floor_lower_bonus = c * math.sqrt(math.log(2.0) / eps)
    sufficient_holds = floor_lower_bonus > C
    if not sufficient_holds:
        return None, C, floor_lower_bonus
    L = 0
    while True:
        target_lb = c * math.sqrt(math.log(2.0) / max(S * (g ** L), eps))
        if target_lb > C:
            return L, C, floor_lower_bonus
        L += 1


def test_t09_proposition2_sufficient_condition_M_step_bound_and_floor():
    # Exact floor bounds at c=0.5, eps=1e-8: Ntot=1 -> 4162.773, Ntot=10 -> 7742.569
    b_low = 0.5 * math.sqrt(math.log(2.0) / 1e-8)
    b_high = 0.5 * math.sqrt(math.log(11.0) / 1e-8)
    assert abs(b_low - 4162.773) < 0.01
    assert abs(b_high - 7742.569) < 0.01

    # Verify M-step bound across multiple parameter settings
    for M, g, c, lam in [
        (3, 0.90, 0.50, 0.15),
        (3, 0.90, 0.50, 2.00),
        (4, 0.85, 0.40, 0.50),
        (5, 0.95, 0.75, 1.00),
    ]:
        L, C, flb = _p2_sufficient_bound_L(M, g, c, lam, eps=1e-8)
        assert L is not None
        mods = tuple(f"M{i}" for i in range(M))
        sched = DiscountedUCBScheduler(gamma_d=g, c_ucb=c, lambda_ctx=lam, modules=mods)
        # Complete warm-up
        for _ in range(M):
            sel, _ = sched.select(list(mods), {m: 0.0 if m == "M0" else 1.0 for m in mods})
            sched.update(sel, 0.0 if sel == "M0" else 1.0)
        # Adversarially maximize competitors (credit=1, psi=1) and minimize M0 (credit=0, psi=0)
        misses = 0
        for _ in range(L + M + 5):
            sel, _ = sched.select(list(mods), {m: 0.0 if m == "M0" else 1.0 for m in mods})
            if sel == "M0":
                break
            sched.update(sel, 1.0)
            misses += 1
        # Theorem guarantees L + M consecutive misses is IMPOSSIBLE => misses < L + M!
        assert misses < L + M, f"Observed {misses} >= L+M={L+M} for (M={M}, g={g}, c={c}, lam={lam})"

    # Sufficient condition violated when lambda exceeds floor cap -> permanent starvation IS possible in code!
    L_none, C_big, flb = _p2_sufficient_bound_L(3, 0.90, 0.50, 15000.0, eps=1e-8)
    assert L_none is None and C_big > flb

    # gamma_d == 1.0 is explicitly outside theorem scope (no forgetting -> permanent starvation possible)
    sched_g1 = DiscountedUCBScheduler(gamma_d=1.0, c_ucb=0.1, lambda_ctx=10.0, modules=("A", "B"))
    for _ in range(2):
        s, _ = sched_g1.select(["A", "B"], {"A": 0.0, "B": 1.0})
        sched_g1.update(s, 0.0 if s == "A" else 1.0)
    a_pulled = False
    for _ in range(200):
        s, _ = sched_g1.select(["A", "B"], {"A": 0.0, "B": 1.0})
        if s == "A":
            a_pulled = True
            break
        sched_g1.update(s, 1.0)
    assert not a_pulled


def test_t09_proposition3_marginal_vs_conditional_counterexample_and_p4_identity():
    # P3: Uniform(0,1) counterexample n=19, alpha=0.05, B_rem=0.9
    rng = np.random.default_rng(20261224)
    draws = rng.uniform(0.0, 1.0, size=(100000, 20))
    q_hat = np.max(draws[:, :19], axis=1)
    d20 = draws[:, 19]
    assert abs(float(np.mean(d20 > q_hat)) - 0.05) < 0.003
    admitted = q_hat <= 0.9
    assert abs(float(np.mean(d20[admitted] > 0.9)) - 0.10) < 0.005
    assert abs(float(np.mean(d20[admitted] > q_hat[admitted])) - 0.145) < 0.005

    # P4: Exact algebraic identity eta*T*(mean(e) - alpha) == a_1 - a_{T+1} + sum(rho_t)
    for err_seq in [
        [1] * 60,                      # constant overrun (hits alpha_min clip, sum(rho) > 0)
        [0] * 120,                     # zero overrun (hits alpha_max clip, sum(rho) < 0)
        [0, 1, 0, 0, 1, 1, 0, 0] * 10, # mixed
    ]:
        g = ConformalACIGuard(alpha_target=0.05, eta_aci=0.02, enable_aci=True)
        for e in err_seq:
            g.observe_interval(60.0 if e else 40.0, 50.0, completed_steps=1)
        T = len(err_seq)
        lhs = g.eta_aci * T * (float(np.mean(err_seq)) - g.alpha_target)
        rhs = g.alpha_1 - g.alpha_t + g.cum_rho_signed
        assert abs(lhs - rhs) < 1e-12
        assert g.cum_rho_abs >= abs(g.cum_rho_signed) - 1e-12

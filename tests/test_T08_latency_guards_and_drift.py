"""T08: Latency guard traces (constant, increasing, decreasing, sudden, single outlier, zero-update) & R3 E7 drift."""
import pathlib
import sys
import numpy as np

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.guards.conformal_aci import ConformalACIGuard
from src.guards.qt_adapted import QTAdaptedGuard
from src.schedulers.rb_dlgpr import RBDLGPRConfig, compute_drift_params


def test_t08_single_outlier_abstains_safely_and_bounded_probe_recovers_when_enabled():
    # Default: NEVER force infeasible work!
    g_safe = ConformalACIGuard(alpha_target=0.05, modules=("X",), enable_bounded_probe=False)
    g_safe.observe_step("X", 75.0)
    for _ in range(50):
        b = g_safe.bound_ms("X")
        assert b > 50.0  # remains honestly above 50ms when only observation is 75ms
        assert not g_safe.should_allow_bounded_probe()
        g_safe.observe_interval(0.0, 50.0, completed_steps=0)
    assert g_safe.total_idle_intervals == 50
    assert g_safe.max_consecutive_idle_intervals == 50

    # With explicitly enabled bounded probe: authorizes controlled re-entry after alpha saturates & idle threshold met
    g_probe = ConformalACIGuard(alpha_target=0.05, modules=("X",), enable_bounded_probe=True, probe_after_idle_intervals=10)
    g_probe.observe_step("X", 75.0)
    probed = False
    for _ in range(150):
        if g_probe.bound_ms("X") > 50.0:
            if g_probe.should_allow_bounded_probe():
                g_probe.record_probe_dispatch()
                g_probe.observe_step("X", 10.0)  # true latency is 10ms -> recovery!
                probed = True
                g_probe.observe_interval(10.0, 50.0, completed_steps=1)
            else:
                g_probe.observe_interval(0.0, 50.0, completed_steps=0)
        else:
            break
    assert probed and g_probe.probe_dispatch_count >= 1


def test_t08_guard_regimes_and_decision_level_fallback_counting():
    g = ConformalACIGuard(alpha_target=0.01, window_size=50, n_min=10, modules=("GA", "PSO", "RL", "HANDOFF"))
    # n=0
    b0, reg0, fb0 = g.bound_ms_with_meta("GA")
    assert reg0 == "n0" and not fb0
    # 1 <= n < n_min
    for v in range(1, 6):
        g.observe_step("GA", float(v))
    _, reg_c, fb_c = g.bound_ms_with_meta("GA")
    assert reg_c == "cold_start" and not fb_c
    # n=20, alpha=0.01 => k=ceil(21*0.99)=21 > 20 => IQR fallback
    for v in range(6, 21):
        g.observe_step("GA", float(v))
    _, reg_fb, fb_flag = g.bound_ms_with_meta("GA")
    assert reg_fb == "k_gt_n_iqr_fallback" and fb_flag
    # Decision-level counting counts 1 decision even if 3 modules queried
    for m in ("PSO", "RL"):
        for v in range(1, 21):
            g.observe_step(m, float(v))
    d_before = g.decisions_with_iqr_fallback
    q_before = g.k_gt_n_queries
    g.query_bounds_for_decision(("GA", "PSO", "RL"))
    assert g.decisions_with_iqr_fallback == d_before + 1
    assert g.k_gt_n_queries == q_before + 3


def test_t08_traces_constant_increasing_decreasing_sudden_and_r3_drift_profile():
    for name, trace in [
        ("constant", [10.0] * 40),
        ("increasing", list(np.linspace(5.0, 25.0, 40))),
        ("decreasing", list(np.linspace(25.0, 5.0, 40))),
        ("sudden", [8.0] * 20 + [22.0] * 20),
    ]:
        g_aci = ConformalACIGuard(alpha_target=0.05, modules=("GA",))
        g_qt = QTAdaptedGuard(alpha_target=0.05, modules=("GA",))
        for d in trace:
            g_aci.observe_step("GA", d)
            g_qt.observe_step("GA", d)
            g_aci.observe_interval(d, 20.0, completed_steps=1)
            g_qt.observe_interval(d, 20.0, completed_steps=1)
        assert g_aci.bound_ms("GA") > 0.0 and g_qt.bound_ms("GA") > 0.0

    # Verify clean R3 primary E7 drift profile (Section 10):
    # t=1..49 -> 0%; sudden t>=50 -> 35% zero jitter; gradual t=50..79 -> 35*(t-49)/30, t>=80 -> 35% zero jitter
    cfg_sud = RBDLGPRConfig(account_mode="wallclock", drift_profile="r3_primary", drift_mode="sudden", drift_start_interval=50)
    cfg_grd = RBDLGPRConfig(account_mode="wallclock", drift_profile="r3_primary", drift_mode="gradual", drift_start_interval=50)

    for tau in range(1, 50):
        assert compute_drift_params(cfg_sud, tau) == (0.0, 0.0, False)
        assert compute_drift_params(cfg_grd, tau) == (0.0, 0.0, False)
    assert compute_drift_params(cfg_sud, 50) == (0.35, 0.0, True)
    assert compute_drift_params(cfg_sud, 100) == (0.35, 0.0, True)

    f50, j50, a50 = compute_drift_params(cfg_grd, 50)
    assert abs(f50 - 0.35 * (1.0 / 30.0)) < 1e-12 and j50 == 0.0 and a50
    f65, j65, a65 = compute_drift_params(cfg_grd, 65)
    assert abs(f65 - 0.35 * (16.0 / 30.0)) < 1e-12 and j65 == 0.0 and a65
    f79, j79, a79 = compute_drift_params(cfg_grd, 79)
    assert abs(f79 - 0.35 * (30.0 / 30.0)) < 1e-12 and j79 == 0.0 and a79
    f100, j100, a100 = compute_drift_params(cfg_grd, 100)
    assert abs(f100 - 0.35) < 1e-12 and j100 == 0.0 and a100

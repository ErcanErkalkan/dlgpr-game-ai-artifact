"""T12: Single-publish deadline-indexed policy readiness contract across all Account B runners (Section 04)."""
import pathlib
import sys
import numpy as np
import pytest

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.accounting.clock import FakeClock
from src.envs.tactical_envs import TacticalGridTreasureV2
from src.policies.identity import PolicySnapshot
from src.schedulers.rb_dlgpr import RBDLGPRConfig, RBDLGPRRunner
from src.baselines.wallclock_e5 import PPOWallClockRunner, ERLWallClockRunner, CEMRLWallClockRunner


class SteppingEnv(TacticalGridTreasureV2):
    def __init__(self, clock: FakeClock, ms_schedule):
        super().__init__(max_steps=6)
        self._clock = clock
        self._ms_schedule = iter(ms_schedule)

    def reset(self, seed: int = 0):
        obs, info = super().reset(seed=seed)
        try:
            dt = next(self._ms_schedule)
        except StopIteration:
            dt = 0.0
        if dt > 0.0:
            self._clock.advance_ms(dt)
        return obs, info


def test_t12_historical_with_publish_ns_defect_eliminated():
    """R3 counterexample check: clock=49,999,000 ns, deadline=50,000,000 ns.
    R4 MUST call with_publish_ns AT MOST ONCE (strictly before the deadline gate).
    If that preparation advances the clock +2,000 ns -> 50,001,000 ns, candidate MUST BE REJECTED!"""
    clock = FakeClock(start_ns=0)
    cfg = RBDLGPRConfig(env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock", budget_loop_ms=50.0, n_intervals=1, run_offline_test=False)
    runner = RBDLGPRRunner(cfg, lambda: TacticalGridTreasureV2(max_steps=6), clock=clock)
    init_snap = runner.initial_snapshot
    cand_snap = PolicySnapshot.create(
        theta=init_snap.theta_copy() + 0.1, architecture=init_snap.architecture,
        obs_dim=init_snap.obs_dim, act_dim=init_snap.act_dim, normalizer=init_snap.normalizer,
        action_map_id=init_snap.action_map_id, policy_mode="deterministic",
        env_id=init_snap.env_id, interval_idx=1, regime_id=0, eval_bank_id="t12_cand",
    )
    deadline_ns = 50_000_000
    clock.set_ns(49_999_000)

    orig = PolicySnapshot.with_publish_ns
    calls = [0]

    def hooked(self, publish_ns, interval_idx=None, regime_id=None):
        calls[0] += 1
        clock.advance_ns(2_000)  # Preparation itself pushes time to 50,001,000 > 50,000,000!
        return orig(self, publish_ns, interval_idx=interval_idx, regime_id=regime_id)

    PolicySnapshot.with_publish_ns = hooked
    try:
        out = runner._update_wallclock_served_if_ontime(
            cand_snap=cand_snap, cand_score=1.0, best_score_holder=[-1e18],
            tau=1, regime_id=0, deadline_ns=deadline_ns, snap_ms_acc=[0.0], eval_mode="deterministic",
        )
    finally:
        PolicySnapshot.with_publish_ns = orig

    assert calls[0] == 1, f"Single-publish contract violated: expected 1 with_publish_ns call, got {calls[0]}"
    assert out.committed is False
    assert out.was_late is True
    assert out.status == "rejected_prep_exceeded_deadline"
    assert out.prep_done_ns == 50_001_000
    assert out.publish_post_ns == 50_001_000  # Honest timestamp, never backdated or clamped!
    assert runner.served_snapshot.policy_id == init_snap.policy_id
    assert runner.served_publish_post_ns <= deadline_ns


def test_t12_implementation_independent_boundary_delay_all_wallclock_runners():
    """Implementation-independent check: inject 2,000 ns delay right at (a) pre_commit_hook and (b) post_swap_hook
    (critical region crossing deadline) across ALL 4 wall-clock runners. Even without hooking with_publish_ns,
    late candidates MUST NEVER receive credit for the interval!"""
    for hook_mode in ("pre_commit", "post_swap"):
        for runner_cls in (RBDLGPRRunner, PPOWallClockRunner, ERLWallClockRunner, CEMRLWallClockRunner):
            clock = FakeClock(start_ns=0)
            # Step finishes at 49.999 ms (1,000 ns before 50.000 ms deadline)
            env_fn = lambda c=clock: SteppingEnv(c, [49.999])
            cfg = RBDLGPRConfig(
                env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
                n_intervals=1, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
                guard_delta_init_ms=40.0, run_offline_test=False,
            )

            def delay_2us(c=clock):
                c.advance_ns(2_000)  # Pushes past 50,000,000 ns -> 50,001,000 ns!

            kw = {"pre_commit_hook": delay_2us} if hook_mode == "pre_commit" else {"post_swap_hook": delay_2us}
            runner = runner_cls(cfg, env_fn, clock=clock, **kw)
            init_id = runner.initial_snapshot.policy_id
            res = runner.run()
            rec = res["interval_records"][0]

            assert rec["served_id"] == init_id, f"{runner_cls.__name__} ({hook_mode}) served late candidate!"
            assert rec["publish_ns"] <= rec["deadline_ns"]
            assert rec["late_candidates_rejected"] >= 1
            assert rec["overrun_flag"] == 1
            # Honest post-boundary timestamp recorded in publish_post_ns (no backdating!)
            assert rec["publish_post_ns"] > rec["deadline_ns"]


def test_t12_required_telemetry_fields_and_consecutive_overruns():
    """Verify every required Section 04 field is logged and consecutive overruns never expose late policies."""
    clock = FakeClock(start_ns=1_000_000_000)
    # Shared schedule across operator & eval envs:
    # Interval 1 (GA): 60ms overrun; Interval 2 (PSO): 55ms overrun;
    # Interval 3 (RL): 20ms step + 5ms deterministic SELECT = 25ms on-time (committed!), then next step 40ms overrun (rejected)!
    shared_sched = iter([60.0, 55.0, 20.0, 5.0, 40.0])
    env_fn = lambda: SteppingEnv(clock, shared_sched)
    cfg = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
        n_intervals=3, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
        guard_mode="naive_relaxed", static_delta_min_ms=1.0, run_offline_test=False,
    )
    runner = RBDLGPRRunner(cfg, env_fn, clock=clock)
    init_id = runner.initial_snapshot.policy_id
    out = runner.run()
    recs = out["interval_records"]

    required_keys = [
        "run_id", "local_run_id", "start_ns", "deadline_ns", "prep_done_ns", "publish_pre_ns",
        "publish_post_ns", "publish_ns", "publish_uncertainty_ns", "clock_resolution_ns",
        "selected_id", "prev_served_id", "served_id", "policy_changed", "publish_status",
        "late_candidates_rejected", "used_ms", "overrun_flag", "overrun_ms", "completed",
        "discarded", "deferred", "useful_steps", "idle_reason", "utilization_clipped",
        "utilization_raw", "scheduler_ms", "guard_ms", "handoff_ms", "normalization_ms",
        "snapshot_ms", "test_ms", "steps_total",
    ]
    for rec in recs:
        for k in required_keys:
            assert k in rec, f"Missing Section 04 telemetry field: {k}"
        assert rec["publish_ns"] <= rec["deadline_ns"]

    # Intervals 1 & 2 overran -> served MUST remain init_id!
    assert recs[0]["served_id"] == init_id and recs[0]["overrun_flag"] == 1
    assert recs[1]["served_id"] == init_id and recs[1]["overrun_flag"] == 1
    # Interval 3 completed step 1 at 20ms (on-time) before step 2 overran -> step 1 preserved!
    assert recs[2]["completed"] >= 1
    assert recs[2]["served_id"] != init_id
    assert recs[2]["policy_changed"] == 1

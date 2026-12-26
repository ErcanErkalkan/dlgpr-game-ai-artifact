"""T04: Deterministic FakeClock deadline contract tests across all edge cases."""
import pathlib
import sys
import numpy as np

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.accounting.clock import FakeClock
from src.envs.tactical_envs import TacticalGridTreasureV2
from src.schedulers.rb_dlgpr import RBDLGPRConfig, RBDLGPRRunner
from src.baselines.wallclock_e5 import PPOWallClockRunner, ERLWallClockRunner, CEMRLWallClockRunner


class SteppingEnv(TacticalGridTreasureV2):
    """Wraps TacticalGridTreasureV2 and advances a FakeClock deterministically on reset()."""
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


def test_t04_ppo_61ms_overrun_does_not_expose_late_theta():
    """Reproduces R2 PPO 61ms/50ms counterexample: in R3 overrun_flag=1 AND served_theta == initial_theta (L2==0)!"""
    clock = FakeClock(start_ns=1_000_000_000)
    env_fn = lambda: SteppingEnv(clock, [61.0])
    cfg = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
        n_intervals=1, budget_loop_ms=50.0, k_test=2, run_offline_test=False,
    )
    ppo = PPOWallClockRunner(cfg, env_fn, clock=clock)
    theta0 = ppo.initial_snapshot.theta.copy()
    out = ppo.run()
    rec = out["interval_records"][0]

    assert rec["overrun_flag"] == 1
    assert rec["overrun_ms"] == 11.0
    assert rec["discarded"] == 1
    assert rec["completed"] == 0
    assert rec["publish_ns"] <= rec["deadline_ns"]
    # Late update was NEVER exposed!
    assert float(np.linalg.norm(out["served_snapshots"][0][2].theta - theta0)) == 0.0
    # Cost was NOT erased!
    assert out["total_rollouts"] == 1


def test_t04_exact_boundaries_B_minus_1_B_and_B_plus_1():
    for used_ms, exp_overrun, exp_completed in [(49.0, 0, 1), (50.0, 0, 1), (51.0, 1, 0)]:
        clock = FakeClock(start_ns=10_000_000_000)
        # Single step takes used_ms; after that guard bound >= used_ms so loop exits cleanly
        env_fn = lambda: SteppingEnv(clock, [used_ms])
        cfg = RBDLGPRConfig(
            env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
            n_intervals=1, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
            guard_delta_init_ms=40.0, run_offline_test=False,
        )
        runner = RBDLGPRRunner(cfg, env_fn, clock=clock)
        out = runner.run()
        rec = out["interval_records"][0]
        assert rec["overrun_flag"] == exp_overrun, f"used={used_ms}: got overrun={rec['overrun_flag']}"
        assert rec["completed"] == exp_completed
        assert rec["publish_ns"] <= rec["deadline_ns"]


def test_t04_ontime_step1_preserved_when_step2_is_late():
    clock = FakeClock(start_ns=5_000_000_000)
    # Step 1 takes 20ms (on-time, commits GA snapshot), Step 2 takes 40ms (total 60ms > 50ms -> late!)
    env_fn = lambda: SteppingEnv(clock, [20.0, 40.0])
    cfg = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
        n_intervals=1, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
        guard_delta_init_ms=10.0, run_offline_test=False,
    )
    runner = RBDLGPRRunner(cfg, env_fn, clock=clock)
    init_id = runner.initial_snapshot.policy_id
    out = runner.run()
    rec = out["interval_records"][0]

    assert rec["overrun_flag"] == 1
    assert rec["completed"] == 1
    assert rec["discarded"] == 1
    assert rec["publish_ns"] <= rec["deadline_ns"]
    # Step 1's valid on-time commit MUST NOT be lost!
    assert rec["served_id"] != init_id
    assert rec["served_id"] == rec["committed_id"]


def test_t04_late_only_in_normalization_and_late_only_in_handoff():
    # Case A: Late ONLY during normalizer.update_batch
    clock = FakeClock(start_ns=20_000_000_000)
    env_fn = lambda: SteppingEnv(clock, [45.0])
    cfg = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
        n_intervals=1, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
        guard_delta_init_ms=40.0, run_offline_test=False,
    )
    runner = RBDLGPRRunner(cfg, env_fn, clock=clock)
    orig_upd = runner.normalizer.update_batch

    def slow_norm(batch):
        clock.advance_ms(10.0)  # 45 + 10 = 55 > 50 ms!
        return orig_upd(batch)

    runner.normalizer.update_batch = slow_norm
    out = runner.run()
    rec = out["interval_records"][0]
    assert rec["overrun_flag"] == 1
    assert rec["normalization_ms"] == 10.0
    assert rec["publish_ns"] <= rec["deadline_ns"]
    # Served snapshot kept its pre-normalization normalizer snapshot!
    assert out["served_snapshots"][0][2].normalizer.version == 0

    # Case B: Late ONLY during handoff
    clock2 = FakeClock(start_ns=30_000_000_000)
    # 3 intervals: warm up GA/PSO/RL quickly (1ms each), then slow handoff on tau=3 (h_sync=3)
    env_fn2 = lambda: SteppingEnv(clock2, [1.0] * 100)
    cfg2 = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
        n_intervals=3, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
        h_sync=3, guard_delta_init_ms=10.0, run_offline_test=False,
    )
    runner2 = RBDLGPRRunner(cfg2, env_fn2, clock=clock2)
    orig_ho = runner2.handoff.execute

    def slow_ho(*args, **kwargs):
        rep = orig_ho(*args, **kwargs)
        clock2.advance_ms(60.0)
        return rep

    runner2.handoff.execute = slow_ho
    out2 = runner2.run()
    rec3 = out2["interval_records"][2]
    assert rec3["handoff_attempted"] == 1
    assert rec3["overrun_flag"] == 1
    assert rec3["publish_ns"] <= rec3["deadline_ns"]


def test_t04_empty_interval_spillover_and_all_wallclock_arms():
    # Empty interval (guard_delta_init_ms > budget)
    clock = FakeClock(start_ns=40_000_000_000)
    env_fn = lambda: SteppingEnv(clock, [1.0])
    cfg_empty = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
        n_intervals=2, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
        guard_mode="static_strict", static_delta_max_ms=100.0, run_offline_test=False,
    )
    r_emp = RBDLGPRRunner(cfg_empty, env_fn, clock=clock)
    out_emp = r_emp.run()
    for rec in out_emp["interval_records"]:
        assert rec["completed"] == 0 and rec["overrun_flag"] == 0
        assert rec["served_id"] == r_emp.initial_snapshot.policy_id
        assert rec["publish_ns"] <= rec["deadline_ns"]

    # Multi-interval spillover (120ms on 50ms budget => 70ms debt)
    clock_sp = FakeClock(start_ns=50_000_000_000)
    env_sp = lambda: SteppingEnv(clock_sp, [120.0])
    cfg_sp = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
        n_intervals=1, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
        guard_delta_init_ms=10.0, run_offline_test=False,
    )
    out_sp = RBDLGPRRunner(cfg_sp, env_sp, clock=clock_sp).run()
    assert out_sp["interval_records"][0]["overrun_ms"] == 70.0
    assert out_sp["interval_records"][0]["cumulative_overrun_debt_ms"] == 70.0

    # All wall-clock runner classes obey publish_ns <= deadline_ns on every row
    for cls in (PPOWallClockRunner, ERLWallClockRunner, CEMRLWallClockRunner):
        c = FakeClock(start_ns=60_000_000_000)
        cfg_a = RBDLGPRConfig(
            env_id="Tactical-Grid-Treasure-v2", account_mode="wallclock",
            n_intervals=3, budget_loop_ms=50.0, k_ga=1, k_pso=1, k_rl=1, k_eval=1,
            guard_delta_init_ms=15.0, run_offline_test=False,
        )
        res_a = cls(cfg_a, lambda: SteppingEnv(c, [12.0] * 30), clock=c).run()
        for rec in res_a["interval_records"]:
            assert rec["publish_ns"] <= rec["deadline_ns"]

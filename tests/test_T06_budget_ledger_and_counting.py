"""T06: Strict BudgetLedger cap enforcement, atomic reservation, exception safety, and CountingEnvWrapper audit."""
import pathlib
import sys
import pytest

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.accounting.budget_ledger import BudgetLedger, BudgetExceededError, LedgerInvariantError
from src.envs.factory import make_env
from src.schedulers.rb_dlgpr import RBDLGPRConfig, RBDLGPRRunner
from src.baselines.sota_baselines import (
    SingleParadigmRunner, PPOMatchedRunner, ERLBaselineRunner, CEMRLBaselineRunner, OpenAIESRunner
)
from src.baselines.wallclock_e5 import ERLRe2DiscreteRunner


def test_t06_cap_boundaries_17_18_and_19_rejected():
    # cap-1 = 17 -> OK
    l1 = BudgetLedger(mode="rollout", budget_rollouts_per_interval=18)
    l1.start_interval(1)
    l1.charge_atomic(17, 100)
    assert l1.remaining_rollouts() == 1 and l1.verify_invariant()

    # cap = 18 -> OK
    l2 = BudgetLedger(mode="rollout", budget_rollouts_per_interval=18)
    l2.start_interval(1)
    l2.charge_atomic(18, 100)
    assert l2.remaining_rollouts() == 0 and l2.verify_invariant()

    # cap+1 = 19 (R2 counterexample!) -> MUST RAISE BudgetExceededError!
    l3 = BudgetLedger(mode="rollout", budget_rollouts_per_interval=18)
    l3.start_interval(1)
    with pytest.raises(BudgetExceededError):
        l3.charge_atomic(19, 100)
    assert l3.total_rollouts == 0 and l3.interval_rollouts == 0 and l3.verify_invariant()


def test_t06_invalid_charges_reservations_exceptions_and_rejected_handoff():
    ledger = BudgetLedger(mode="rollout", budget_rollouts_per_interval=18)
    # Charging outside active interval fails
    with pytest.raises(LedgerInvariantError):
        ledger.charge_atomic(1)

    ledger.start_interval(1)
    # Negative, float, bool rejected
    for bad in (-1, 1.5, True, "2"):
        with pytest.raises((ValueError, TypeError)):
            ledger.charge_atomic(bad)

    # Reservation race / over-reserve
    tok1 = ledger.reserve(10, category="atomic")
    assert ledger.remaining_rollouts() == 8
    assert not ledger.verify_invariant()  # active unreleased token
    with pytest.raises(BudgetExceededError):
        ledger.reserve(9, category="atomic")  # 10 + 9 = 19 > 18

    # Double commit fails
    ledger.commit(tok1, actual_rollouts=8, transitions=50, category="atomic")
    with pytest.raises(LedgerInvariantError):
        ledger.commit(tok1, actual_rollouts=1)

    # Exception mid-step preserves actually spent rollouts
    tok2 = ledger.reserve(6, category="handoff_rej")
    try:
        raise RuntimeError("Simulated mid-handoff crash after 2 rollouts")
    except RuntimeError:
        ledger.release(tok2, actual_spent_rollouts=2, transitions=14)
    assert ledger.handoff_rej_rollouts_sum == 2
    assert ledger.total_rollouts == 10
    assert ledger.total_transitions == 64
    ledger.end_interval()
    assert ledger.verify_invariant(env_reset_count=10, env_step_count=64)
    assert not ledger.verify_invariant(env_reset_count=11, env_step_count=64)


def test_t06_end_to_end_counting_env_reconciliation_all_account_a_runners():
    env_fn = lambda: make_env("Acrobot-v1")
    cfg = RBDLGPRConfig(env_id="Acrobot-v1", seed=2002, n_intervals=3, budget_rollouts=18, k_test=2, run_offline_test=True)

    runners = [
        RBDLGPRRunner(cfg, env_fn),
        SingleParadigmRunner("GA-Only", cfg, env_fn),
        SingleParadigmRunner("PSO-Only", cfg, env_fn),
        SingleParadigmRunner("RL-A2C-Only", cfg, env_fn),
        PPOMatchedRunner(cfg, env_fn),
        ERLBaselineRunner(cfg, env_fn),
        CEMRLBaselineRunner(cfg, env_fn),
        OpenAIESRunner(cfg, env_fn),
        ERLRe2DiscreteRunner(cfg, env_fn, fill_remaining_with_rl=True),
    ]
    for r in runners:
        res = r.run()
        assert res["invariant_ok"] is True
        assert res["total_rollouts"] == res["env_resets_counted"]
        assert res["total_transitions"] == res["env_steps_counted"]
        assert res["total_rollouts"] <= 3 * 18
        # Separate TestLedger NEVER enters training rollouts!
        assert r.ledger.test_ledger.total_rollouts > 0
        assert res["total_rollouts"] == r.ledger.total_rollouts

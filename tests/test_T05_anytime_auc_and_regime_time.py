"""T05: Exact Anytime AUC recovery (no 11/100 forward-fill) & v1.4.0 regime alignment."""
import pathlib
import sys
import numpy as np

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.envs.tactical_envs import TacticalPursuitEvasionV2, pursuit_regime_for_interval
from src.policies.identity import PolicySnapshot
from src.policies.normalizer import RunningObsNormalizer
from src.accounting.budget_ledger import TestLedger
from src.accounting.offline_eval import evaluate_served_trajectory_offline


class StepJumpEnv:
    """Synthetic deterministic env whose return depends on policy parameter theta[0] and opponent_regime."""
    def __init__(self):
        self.obs_dim = 2
        self.act_dim = 2
        self.action_map_id = "jump_act2"
        self.encoder_version = "v1.4.0"
        self.win_threshold = 0.5
        self.max_steps = 1
        self.opponent_regime = 0

    def set_interval(self, tau: int):
        self.opponent_regime = pursuit_regime_for_interval(tau, stationary_opponent=False)

    def reset(self, seed: int = 0):
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action: int):
        # Return encodes action + 10 * regime
        r = float(action) + 10.0 * float(self.opponent_regime)
        return np.zeros(2, dtype=np.float32), r, True, False, {"win": r > 0.5}


class StubPolicy:
    def __init__(self):
        self.obs_dim = 2
        self.act_dim = 2
        self._a = 0

    def set_flat_params(self, theta):
        self._a = int(round(float(theta[0])))

    def act(self, obs, rng, deterministic=True):
        return self._a


def test_t05_analytic_auc_recovery_with_jumps_at_t2_and_t9():
    norm = RunningObsNormalizer(2).snapshot()
    s0 = PolicySnapshot.create(np.array([0.0]), "stub", 2, 2, norm, "jump_act2", "deterministic", "Jump", 1, 0)
    s1 = PolicySnapshot.create(np.array([1.0]), "stub", 2, 2, norm, "jump_act2", "deterministic", "Jump", 2, 0)

    # 20 intervals: t=1 -> a=0; t=2..8 -> a=1; t=9..20 -> a=0
    # Notice R2's eval_every=10 (t=1, 10, 20) would COMPLETELY MISS the jump at t=2..8!
    served = []
    expected_returns = []
    for tau in range(1, 21):
        reg = pursuit_regime_for_interval(tau, stationary_opponent=False)
        snap = s1 if (2 <= tau <= 8) else s0
        a_val = 1.0 if (2 <= tau <= 8) else 0.0
        served.append((tau, reg, snap))
        expected_returns.append(a_val + 10.0 * reg)

    analytic_auc = float(np.mean(expected_returns))
    tl_cached = TestLedger()
    out_cached = evaluate_served_trajectory_offline(
        env_builder=StepJumpEnv, policy_template=StubPolicy(), served_snapshots=served,
        test_seeds=[1, 2, 3], win_threshold=0.5, env_id="Jump", architecture="stub",
        test_ledger=tl_cached, use_exact_id_cache=True,
    )
    tl_raw = TestLedger()
    out_raw = evaluate_served_trajectory_offline(
        env_builder=StepJumpEnv, policy_template=StubPolicy(), served_snapshots=served,
        test_seeds=[1, 2, 3], win_threshold=0.5, env_id="Jump", architecture="stub",
        test_ledger=tl_raw, use_exact_id_cache=False,
    )

    assert out_cached["n_evaluated_intervals"] == 20
    assert abs(out_cached["anytime_auc"] - analytic_auc) < 1e-12
    assert abs(out_raw["anytime_auc"] - analytic_auc) < 1e-12
    assert [r["eval_return"] for r in out_cached["per_interval"]] == expected_returns
    assert [r["eval_return"] for r in out_raw["per_interval"]] == expected_returns
    # Cached evaluation MUST still re-evaluate when regime changes (t=11 even though snap=s0!)
    assert out_cached["unique_policy_regime_evals"] == 3  # (s0,0), (s1,0), (s0,1)


def test_t05_regime_alignment_exact_10_interval_blocks():
    env_sw = TacticalPursuitEvasionV2(stationary_opponent=False)
    env_st = TacticalPursuitEvasionV2(stationary_opponent=True)
    # 1..10 -> 0 (10 full intervals), 11..20 -> 1 (10 full intervals), 21..30 -> 0, 31..40 -> 1, 91..100 -> 1
    expected = {1: 0, 9: 0, 10: 0, 11: 1, 19: 1, 20: 1, 21: 0, 40: 1, 100: 1}
    for tau, exp_reg in expected.items():
        env_sw.set_interval(tau)
        env_st.set_interval(tau)
        assert env_sw.opponent_regime == exp_reg, f"tau={tau}: expected {exp_reg}, got {env_sw.opponent_regime}"
        assert env_st.opponent_regime == 0
        # Verify observation index 8 matches opponent_regime
        obs, _ = env_sw.reset(seed=10)
        assert float(obs[8]) == float(exp_reg)

    # Confirm exact 10 intervals per block across 1..100
    regimes = [pursuit_regime_for_interval(t) for t in range(1, 101)]
    assert sum(1 for r in regimes[:10] if r == 0) == 10
    assert sum(1 for r in regimes[10:20] if r == 1) == 10
    assert sum(1 for r in regimes if r == 0) == 50
    assert sum(1 for r in regimes if r == 1) == 50

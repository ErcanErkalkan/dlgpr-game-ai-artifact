"""T02: Policy identity binding & two-phase atomic bidirectional handoff tests."""
import pathlib
import sys
from types import SimpleNamespace as NS
import numpy as np
import pytest

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.policies.identity import EvalRecord, PolicySnapshot, assert_identity_binding
from src.policies.normalizer import RunningObsNormalizer
from src.operators.ga_step import GALayer
from src.operators.pso_step import PSOLayer
from src.operators.handoff import EliteGatedHandoff


class DummyPolicy:
    def __init__(self, dim=1):
        self.obs_dim = 2
        self.act_dim = 2
        self.param_dim = dim
        self.theta = np.zeros(dim, dtype=np.float64)

    def clip_params(self, x):
        return np.clip(np.asarray(x, dtype=np.float64), -100.0, 100.0)


class DummyRL:
    def __init__(self, val: float):
        self.theta = np.array([val], dtype=np.float64)
        self.current_eval_record = None
        self.last_measured_snapshot = None
        self.last_measured_record = None
        self.momentum_resets = 0

    def reset_actor_momentum(self):
        self.momentum_resets += 1

    def set_theta_from_handoff(self, new_theta, verified_record=None, verified_snap=None):
        self.theta = np.array(new_theta, dtype=np.float64, copy=True)
        self.reset_actor_momentum()
        if verified_record is not None and verified_snap is not None:
            assert_identity_binding(verified_snap, verified_record)
            self.current_eval_record = verified_record
            self.last_measured_snapshot = verified_snap
            self.last_measured_record = verified_record
        else:
            self.current_eval_record = None


class SyntheticEvaluator:
    def __init__(self, returns_fn=None, fail_on_call: int = -1):
        self.architecture = "synthetic"
        self.env_id = "SyntheticEnv"
        self.returns_fn = returns_fn or (lambda th, seeds: np.array([float(th[0])] * len(seeds), dtype=np.float64))
        self.fail_on_call = fail_on_call
        self.calls = 0

    def _get_env(self):
        return NS(action_map_id="syn_act", encoder_version="v1.4.0", opponent_regime=0)

    def current_regime_id(self, interval_idx=1):
        return 0

    def evaluate_snapshot(self, policy, snapshot: PolicySnapshot, seeds, deterministic=True, collect_obs=False, interval_idx=1, eval_bank_id="val"):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("Injected mid-handoff failure")
        rets = self.returns_fn(snapshot.theta, seeds)
        mean_r = float(np.mean(rets))
        se_r = float(np.std(rets, ddof=1) / np.sqrt(len(rets))) if len(rets) > 1 else None
        b_desc = np.array([float(snapshot.theta[0])], dtype=np.float32)
        rec = EvalRecord(
            measured_policy_id=snapshot.policy_id,
            seed_tuple=tuple(seeds),
            episode_returns=tuple(float(v) for v in rets),
            mean_return=mean_r,
            se_return=se_r,
            win_rate=1.0,
            behavioral_desc=tuple(float(v) for v in b_desc),
            eval_bank_id=eval_bank_id,
            regime_id=0,
            normalizer_hash=snapshot.normalizer.sha256,
            policy_mode="deterministic",
            rollouts_used=len(seeds),
            transitions_used=len(seeds),
            action_map_id="syn_act",
        )
        return NS(
            mean_return=mean_r, se_return=se_r, behavioral_desc=b_desc,
            rollouts_used=len(seeds), transitions_used=len(seeds),
            episode_returns=rets, record=rec,
        )


def _setup_r2_counterexample():
    pol = DummyPolicy(1)
    norm = RunningObsNormalizer(2)
    ev = SyntheticEvaluator()

    ga = GALayer(param_dim=1, pop_size=2)
    s10 = PolicySnapshot.create(np.array([10.0]), "synthetic", 2, 2, norm.snapshot(), "syn_act", "deterministic", "SyntheticEnv", 1, 0)
    s0 = PolicySnapshot.create(np.array([0.0]), "synthetic", 2, 2, norm.snapshot(), "syn_act", "deterministic", "SyntheticEnv", 1, 0)
    ga.set_slot(0, s10, ev.evaluate_snapshot(pol, s10, [1, 2]).record)
    ga.set_slot(1, s0, ev.evaluate_snapshot(pol, s0, [1, 2]).record)
    ga.initialized = True

    pso = PSOLayer(param_dim=1, swarm_size=2)
    s8 = PolicySnapshot.create(np.array([8.0]), "synthetic", 2, 2, norm.snapshot(), "syn_act", "deterministic", "SyntheticEnv", 1, 0)
    s1 = PolicySnapshot.create(np.array([1.0]), "synthetic", 2, 2, norm.snapshot(), "syn_act", "deterministic", "SyntheticEnv", 1, 0)
    pso.set_pbest(0, s8, ev.evaluate_snapshot(pol, s8, [1, 2]).record, reset_pos_and_vel=True)
    pso.set_pbest(1, s1, ev.evaluate_snapshot(pol, s1, [1, 2]).record, reset_pos_and_vel=True)
    pso.initialized = True

    rl = DummyRL(5.0)
    ev.calls = 0
    return pol, norm, ev, ga, pso, rl


def test_t02_r2_counterexample_fixed_atomic_bidirectional():
    pol, norm, ev, ga, pso, rl = _setup_r2_counterexample()
    ho = EliteGatedHandoff(mode="bidirectional", gated=True)
    rep = ho.execute(pol, ev, [1, 2], norm, ga, pso, rl, interval_idx=1)

    assert rep.forward_accepted and rep.reverse_ga_accepted and rep.reverse_pso_accepted
    # Forward: RL receives 10.0
    assert rl.theta[0] == 10.0
    assert rl.current_eval_record is not None and rl.current_eval_record.mean_return == 10.0
    # Reverse: GA worst & PSO stagnant MUST carry old RL = 5.0 with score 5.0 (NEVER 10.0 with score 5.0!)
    assert ga.pop[1][0] == 5.0 and ga.fitness[1] == 5.0
    assert pso.pbest_pos[1][0] == 5.0 and pso.pbest_fit[1] == 5.0
    assert ga.verify_identities() and pso.verify_identities()
    assert ga.eval_records[1].measured_policy_id == ga.snapshots[1].policy_id
    assert pso.pbest_records[1].measured_policy_id == pso.pbest_snapshots[1].policy_id


def test_t02_blended_policy_marked_unevaluated():
    pol, norm, _, ga, pso, rl = _setup_r2_counterexample()
    # Construct delta in (0.5*SE, 2*SE] so forward triggers blend!
    def ret_fn(th, seeds):
        if th[0] == 10.0:
            return np.array([10.0, 12.0])  # mean 11
        if th[0] == 5.0:
            return np.array([10.0, 10.0])  # mean 10 -> diff=[0, 2], mean=1, se=1.0 -> delta=1.0 in (0.5, 2.0]
        return np.array([0.0, 0.0])

    ev = SyntheticEvaluator(returns_fn=ret_fn)
    ho = EliteGatedHandoff(mode="forward_only", tau_gate=0.5, allow_blend=True)
    rep = ho.execute(pol, ev, [1, 2], norm, ga, pso, rl)
    assert rep.forward_accepted and rep.forward_blended
    assert rl.theta[0] == 7.5
    # Blended policy is NEW -> MUST be unevaluated (no copied score!)
    assert rl.current_eval_record is None


def test_t02_modes_reject_tie_budget_k1_normalizer_rollback():
    # Forward-only & reverse-only
    pol, norm, ev, ga, pso, rl = _setup_r2_counterexample()
    rep_f = EliteGatedHandoff(mode="forward_only").execute(pol, ev, [1, 2], norm, ga, pso, rl)
    assert rep_f.forward_accepted and not rep_f.reverse_ga_accepted and ga.pop[1][0] == 0.0

    pol, norm, ev, ga, pso, rl = _setup_r2_counterexample()
    rep_r = EliteGatedHandoff(mode="reverse_only").execute(pol, ev, [1, 2], norm, ga, pso, rl)
    assert not rep_r.forward_accepted and rep_r.reverse_ga_accepted and rl.theta[0] == 5.0 and ga.pop[1][0] == 5.0

    # Tie (delta == 0 -> rejected!)
    pol, norm, ev, ga, pso, rl = _setup_r2_counterexample()
    rl.theta = np.array([10.0])
    rep_tie = EliteGatedHandoff(mode="forward_only").execute(pol, ev, [1, 2], norm, ga, pso, rl)
    assert not rep_tie.forward_accepted

    # Insufficient budget
    pol, norm, ev, ga, pso, rl = _setup_r2_counterexample()
    rep_low = EliteGatedHandoff(mode="bidirectional").execute(pol, ev, [1, 2], norm, ga, pso, rl, max_rollouts_allowed=1)
    assert not rep_low.accepted_any and rep_low.rollouts_charged == 0

    # K=1 deferred vs point rule
    pol, norm, ev, ga, pso, rl = _setup_r2_counterexample()
    rep_k1_def = EliteGatedHandoff(mode="bidirectional", defer_on_k1=True).execute(pol, ev, [1], norm, ga, pso, rl)
    assert not rep_k1_def.accepted_any

    pol, norm, ev, ga, pso, rl = _setup_r2_counterexample()
    ho_k1 = EliteGatedHandoff(mode="bidirectional", allow_k1_point_rule=True, defer_on_k1=False)
    rep_k1_pt = ho_k1.execute(pol, ev, [1], norm, ga, pso, rl)
    assert rep_k1_pt.accepted_any and rep_k1_pt.k1_point_rule_used >= 1 and ga.pop[1][0] == 5.0

    # Different normalizer -> different policy_id
    n1 = RunningObsNormalizer(2)
    n2 = RunningObsNormalizer(2)
    n2.update_batch(np.array([[10.0, 20.0], [30.0, 40.0]]))
    sn1 = PolicySnapshot.create(np.array([5.0]), "s", 2, 2, n1.snapshot(), "a", "deterministic", "e", 1, 0)
    sn2 = PolicySnapshot.create(np.array([5.0]), "s", 2, 2, n2.snapshot(), "a", "deterministic", "e", 1, 0)
    assert sn1.policy_id != sn2.policy_id

    # Mid-handoff failure -> ZERO state mutation (atomic rollback!)
    pol, norm, _, ga, pso, rl = _setup_r2_counterexample()
    ev_fail = SyntheticEvaluator(fail_on_call=3)
    with pytest.raises(RuntimeError):
        EliteGatedHandoff(mode="bidirectional").execute(pol, ev_fail, [1, 2], norm, ga, pso, rl)
    assert rl.theta[0] == 5.0 and ga.pop[1][0] == 0.0 and pso.pbest_pos[1][0] == 1.0


def test_t02_reverse_gate_uses_target_paired_se_not_evo_rl_se():
    # Evo vs RL has ZERO variance (SE=0), while RL vs GA_worst has HUGE variance so delta <= tau*SE_rev!
    pol, norm, _, ga, pso, rl = _setup_r2_counterexample()

    def ret_fn(th, seeds):
        if th[0] == 10.0:
            return np.array([10.0, 10.0])  # evo
        if th[0] == 5.0:
            return np.array([5.0, 5.0])    # rl -> SE(evo-rl) = 0
        if th[0] == 0.0:
            return np.array([-5.0, 14.0])  # ga_worst -> mean=4.5; rl-ga_worst=[10,-9], mean=0.5, se=9.5 -> 0.5 < 0.5*9.5 -> MUST REJECT!
        return np.array([1.0, 1.0])

    ev = SyntheticEvaluator(returns_fn=ret_fn)
    rep = EliteGatedHandoff(mode="bidirectional", tau_gate=0.5).execute(pol, ev, [1, 2], norm, ga, pso, rl)
    assert rep.forward_accepted is True
    assert rep.reverse_ga_accepted is False, "Reverse GA must use paired SE(RL - GA_worst), NOT SE(Evo - RL)=0!"
    assert ga.pop[1][0] == 0.0

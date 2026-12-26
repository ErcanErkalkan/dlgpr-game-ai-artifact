"""T03: A2C/PPO pre-update identity, snapshot round-trip, and strict test-isolation tests."""
import pathlib
import sys
import numpy as np

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.envs.factory import make_env
from src.envs.tactical_envs import TacticalGridTreasureV2
from src.policies.mlp import CompactMLPActor
from src.policies.normalizer import RunningObsNormalizer
from src.operators.rl_a2c_step import RLA2CLayer
from src.schedulers.rb_dlgpr import RBDLGPRConfig, RBDLGPRRunner


def test_t03_a2c_best_theta_matches_generating_theta_exactly():
    env_fn = lambda: TacticalGridTreasureV2(max_steps=8)
    actor = CompactMLPActor(12, 5, hidden_dim=24, rng=np.random.default_rng(1000))
    layer = RLA2CLayer(actor, env_fn, env_id="Tactical-Grid-Treasure-v2")
    before = layer.theta.copy()
    norm = RunningObsNormalizer(12)
    out = layer.atomic_step(actor, [43, 56], norm, interval_idx=1)

    # R2 had L2=0.05917; R3 MUST have L2 == 0.0!
    l2_diff = float(np.linalg.norm(layer.best_theta_tracked - before))
    assert l2_diff == 0.0, f"A2C best_theta diverged from generating theta: L2={l2_diff}"
    assert layer.best_snapshot_tracked is not None
    assert layer.best_record_tracked.measured_policy_id == layer.best_snapshot_tracked.policy_id
    assert out.post_policy_id == layer.best_snapshot_tracked.policy_id


def test_t03_snapshot_roundtrip_bit_identical_after_normalizer_drift():
    actor = CompactMLPActor(8, 4, hidden_dim=16, rng=np.random.default_rng(42))
    norm = RunningObsNormalizer(8)
    norm.update_batch(np.random.default_rng(1).normal(2.0, 3.0, size=(50, 8)))
    raw_obs = np.random.default_rng(9).normal(0.0, 1.0, size=(8,)).astype(np.float32)

    from src.policies.identity import PolicySnapshot
    snap = PolicySnapshot.create(
        theta=actor.get_flat_params(),
        architecture="mlp_h16",
        obs_dim=8,
        act_dim=4,
        normalizer=norm.snapshot(),
        action_map_id="test_act4",
        policy_mode="deterministic",
        env_id="test",
        interval_idx=1,
        regime_id=0,
    )
    logits_before = actor.logits(snap.normalizer.normalize(raw_obs))
    act_before = int(np.argmax(logits_before))

    # Heavily mutate live normalizer and live actor weights
    norm.update_batch(np.full((100, 8), 500.0))
    actor.set_flat_params(np.zeros(actor.param_dim))

    # Reload from snapshot: logits & action MUST be bit-identical!
    actor.set_flat_params(snap.theta)
    logits_after = actor.logits(snap.normalizer.normalize(raw_obs))
    act_after = int(np.argmax(logits_after))
    np.testing.assert_array_equal(logits_before, logits_after)
    assert act_before == act_after


def test_t03_strict_test_isolation_off_vs_on_and_different_test_banks():
    env_fn = lambda: make_env("Tactical-Grid-Treasure-v2")
    cfg_off = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", seed=2001, n_intervals=5, budget_rollouts=18,
        k_test=4, run_offline_test=False,
    )
    cfg_on1 = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", seed=2001, n_intervals=5, budget_rollouts=18,
        k_test=4, run_offline_test=True,
    )
    cfg_on2 = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", seed=2001, n_intervals=5, budget_rollouts=18,
        k_test=4, run_offline_test=True,
    )

    r_off = RBDLGPRRunner(cfg_off, env_fn)
    res_off = r_off.run()

    r_on1 = RBDLGPRRunner(cfg_on1, env_fn, test_seeds=[1100000001, 1100000002, 1100000003, 1100000004])
    res_on1 = r_on1.run()

    r_on2 = RBDLGPRRunner(cfg_on2, env_fn, test_seeds=[1100009001, 1100009002, 1100009003, 1100009004])
    res_on2 = r_on2.run()

    # Training traces MUST be bit-identical regardless of test calls!
    np.testing.assert_array_equal(r_off.served_snapshot.theta, r_on1.served_snapshot.theta)
    np.testing.assert_array_equal(r_on1.served_snapshot.theta, r_on2.served_snapshot.theta)
    np.testing.assert_array_equal(r_off.normalizer.mean, r_on1.normalizer.mean)
    np.testing.assert_array_equal(r_on1.normalizer.mean, r_on2.normalizer.mean)
    assert res_off["total_rollouts"] == res_on1["total_rollouts"] == res_on2["total_rollouts"]
    assert res_off["total_transitions"] == res_on1["total_transitions"] == res_on2["total_transitions"]
    assert [s[2].policy_id for s in res_off["served_snapshots"]] == [s[2].policy_id for s in res_on1["served_snapshots"]]
    assert [s[2].policy_id for s in res_on1["served_snapshots"]] == [s[2].policy_id for s in res_on2["served_snapshots"]]

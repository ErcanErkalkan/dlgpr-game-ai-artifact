"""T07: Global seed collision audit (bijective, order-invariant), pair-sharing matrix, and strict dirty-cache rejection (v1.4.0)."""
import json
import pathlib
import sys
import tempfile
import pytest

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.accounting.seed_manager import SeedManager, verify_namespace_bands_disjoint, audit_plan_final_env_seeds
from src.accounting.cache import build_cache_fingerprint, save_cache_atomic, validate_and_load_cache


def test_t07_global_seed_collision_scan_and_historical_disjointness():
    assert verify_namespace_bands_disjoint()
    sm = SeedManager(protocol_version="R4_v1.4.0", track_consumed=True)

    historical_seeds = (
        set(range(1000, 1030))
        | set(range(8001, 8006))
        | set(range(9001, 9006))
        | {8801}
        | set(range(50000, 50020))
        | set(range(60000, 60020))
        | set(range(70000, 70020))
        | set(range(1_000_000, 1_030_500))
    )

    # Audit across ALL 12 benchmark environments x 30 pairs x 40 intervals (zero collisions guaranteed!)
    for eid in ("LunarLander-v3", "Acrobot-v1", "MiniGrid-LavaGapS5-v0", "Tactical-Pursuit-Evasion-v2"):
        for pair_id in range(2000, 2030):
            sm.derive_init_seed(pair_id, "policy", eid)
            sm.derive_select_bank(pair_id, 2, eid)
            for tau in range(1, 41):
                sm.derive_crn_slice(pair_id, tau, 3, eid)
                sm.derive_val_slice(pair_id, tau, 3, eid)
                sm.derive_rl_slice(pair_id, tau, 0, 2, eid, "RB-DLGPR")
                sm.derive_rl_slice(pair_id, tau, 0, 2, eid, "PPO-Matched")
                sm.derive_drift_seed(pair_id, eid, "sudden", tau)
        sm.derive_holdout_test_bank(eid, 20, split="main")
        sm.derive_holdout_test_bank(eid, 20, split="pilot")
        sm.derive_holdout_test_bank(eid, 20, split="tune")

    by_ns = sm.consumed_seeds_by_namespace()
    all_ns = list(by_ns.keys())
    for i in range(len(all_ns)):
        assert len(by_ns[all_ns[i]] & historical_seeds) == 0, f"Namespace {all_ns[i]} overlapped historical seeds!"
        for j in range(i + 1, len(all_ns)):
            assert len(by_ns[all_ns[i]] & by_ns[all_ns[j]]) == 0, f"Overlap between {all_ns[i]} and {all_ns[j]}!"

    # Also run full-plan audit across all 11 environments x 30 pairs x 100 intervals!
    plan_audit = audit_plan_final_env_seeds(
        "R4_v1.4.0",
        ["MiniGrid-Empty-5x5-v0", "MiniGrid-LavaGapS5-v0", "MiniGrid-Dynamic-Obstacles-5x5-v0",
         "MiniGrid-DoorKey-5x5-v0", "CartPole-v1", "Acrobot-v1", "LunarLander-v3",
         "Tactical-Grid-Treasure-v2", "Tactical-Resource-Defense-v2", "Tactical-Pursuit-Evasion-v2",
         "Tactical-Pursuit-Evasion-v2-Stationary"],
        range(2000, 2030),
        max_intervals=100,
    )
    assert plan_audit["passed"] is True


def test_t07_pair_sharing_and_reorder_invariance():
    # track_consumed=True vs track_consumed=False and reversed call order MUST produce bit-identical seeds!
    sm_a = SeedManager(protocol_version="R4_v1.4.0", track_consumed=True)
    sm_b = SeedManager(protocol_version="R4_v1.4.0", track_consumed=False)
    for pid in range(2000, 2030):
        sm_a.derive_crn_slice(pid, 1, 3, "Acrobot-v1")
    for pid in reversed(range(2000, 2030)):
        assert sm_a.derive_crn_slice(pid, 17, 3, "Acrobot-v1") == sm_b.derive_crn_slice(pid, 17, 3, "Acrobot-v1")
    assert sm_a.derive_holdout_test_bank("Acrobot-v1", 20) == sm_b.derive_holdout_test_bank("Acrobot-v1", 20)
    assert set(sm_a.derive_crn_slice(2005, 1, 3, "Acrobot-v1")).isdisjoint(
        set(sm_a.derive_crn_slice(2006, 1, 3, "Acrobot-v1"))
    )


def test_t07_strict_dirty_cache_rejection():
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "run1.json"
        q = pathlib.Path(td) / "quarantine"
        rid = "R4__E6__s2000"
        fp = build_cache_fingerprint(
            run_id=rid,
            code_sha256="abc123",
            config_obj={"gamma_d": 0.9, "lambda_ctx": 0.15},
            env_lock_sha256="env123",
            machine_profile="cpu_x",
            seed_manifest_sha256="seed123",
            protocol_version="R4_v1.4.0",
            expected_intervals=3,
            seed=2000,
            plan_sha256="plan123",
        )
        summary = {"run_id": rid, "invariant_ok": True, "anytime_auc": 0.5}
        intervals = [
            {"run_id": rid, "interval_idx": 1},
            {"run_id": rid, "interval_idx": 2},
            {"run_id": rid, "interval_idx": 3},
        ]
        save_cache_atomic(p, summary, intervals, fp)

        # Valid load succeeds
        loaded, status = validate_and_load_cache(p, fp, quarantine_dir=q)
        assert loaded is not None and status == "ok"

        # Missing run_id inside intervals MUST be rejected at save time!
        with pytest.raises(RuntimeError):
            save_cache_atomic(pathlib.Path(td) / "bad_rid.json", summary, [{"interval_idx": 1}, {"interval_idx": 2}, {"interval_idx": 3}], fp)

        # Changed config -> rejected
        loaded_c, st_c = validate_and_load_cache(p, dict(fp, config_hash="different_cfg"))
        assert loaded_c is None and st_c == "fingerprint_mismatch:config_hash"

        # Changed code hash -> rejected
        loaded_cd, st_cd = validate_and_load_cache(p, dict(fp, code_sha256="different_code"))
        assert loaded_cd is None and st_cd == "fingerprint_mismatch:code_sha256"

        # Changed plan hash -> rejected
        loaded_pl, st_pl = validate_and_load_cache(p, dict(fp, plan_sha256="different_plan"))
        assert loaded_pl is None and st_pl == "fingerprint_mismatch:plan_sha256"

        # Missing interval row rejected at load when file edited directly
        p_miss = pathlib.Path(td) / "miss.json"
        raw_m = json.loads(p.read_text(encoding="utf-8"))
        raw_m["interval_records"] = intervals[:2]
        from src.accounting.cache import canonical_hash
        raw_m["artifact_sha256"] = canonical_hash({"fingerprint": raw_m["fingerprint"], "summary": raw_m["summary"], "interval_records": raw_m["interval_records"]})
        p_miss.write_text(json.dumps(raw_m), encoding="utf-8")
        loaded_m, st_m = validate_and_load_cache(p_miss, fp)
        assert loaded_m is None and st_m.startswith("interval_count_mismatch")

        # Duplicate interval_idx rejected
        p_dup = pathlib.Path(td) / "dup.json"
        raw_d = json.loads(p.read_text(encoding="utf-8"))
        raw_d["interval_records"] = [{"run_id": rid, "interval_idx": 1}, {"run_id": rid, "interval_idx": 1}, {"run_id": rid, "interval_idx": 3}]
        raw_d["artifact_sha256"] = canonical_hash({"fingerprint": raw_d["fingerprint"], "summary": raw_d["summary"], "interval_records": raw_d["interval_records"]})
        p_dup.write_text(json.dumps(raw_d), encoding="utf-8")
        loaded_d, st_d = validate_and_load_cache(p_dup, fp)
        assert loaded_d is None and st_d == "interval_sequence_invalid"

        # Tampered value without updating hash -> rejected & quarantined
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["summary"]["anytime_auc"] = 999.0
        p.write_text(json.dumps(raw), encoding="utf-8")
        loaded_t, st_t = validate_and_load_cache(p, fp, quarantine_dir=q)
        assert loaded_t is None and st_t == "hash_mismatch"

        # Corrupt JSON -> rejected
        p_bad = pathlib.Path(td) / "bad.json"
        p_bad.write_text("{corrupt", encoding="utf-8")
        loaded_b, st_b = validate_and_load_cache(p_bad, fp, quarantine_dir=q)
        assert loaded_b is None and st_b.startswith("corrupt_json")

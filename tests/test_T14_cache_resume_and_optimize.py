"""T14: Hardened cache fingerprinting, crash-resume idempotence, --max-runs DRAFT isolation, and python -O enforcement (Section 05)."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

R4_ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE_ROOT = R4_ROOT / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from pipeline.runner import compute_code_tree_hash, machine_profile_id, run_block, PROTOCOL_VERSION
from src.accounting.cache import build_cache_fingerprint, save_cache_atomic, validate_and_load_cache


def _setup_mini_lock(tmp: pathlib.Path):
    (tmp / "protocol").mkdir(parents=True, exist_ok=True)
    (tmp / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "logs").mkdir(parents=True, exist_ok=True)
    code_hash, _ = compute_code_tree_hash(CODE_ROOT)
    lock_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "code_tree_sha256": code_hash,
        "env_lock_sha256": "env_test_sha",
        "seed_manifest_sha256": "seed_test_sha",
        "plan_sha256": "plan_test_sha",
        "machine_profile": machine_profile_id(),
        "native_calibration": {
            "LunarLander-v3": {"static_delta_max_ms": 40.0, "static_delta_min_ms": 5.0},
            "MiniGrid-Dynamic-Obstacles-5x5-v0": {"static_delta_max_ms": 40.0, "static_delta_min_ms": 5.0},
            "Tactical-Pursuit-Evasion-v2": {"static_delta_max_ms": 40.0, "static_delta_min_ms": 5.0},
        },
    }
    (tmp / "protocol" / "lock.json").write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")


def test_t14_max_runs_writes_draft_never_overwrites_canonical_and_resume_is_idempotent():
    with tempfile.TemporaryDirectory(prefix="t14_resume_") as td:
        tmp = pathlib.Path(td)
        _setup_mini_lock(tmp)
        # Seed a sentinel canonical full block file
        canon_sum = tmp / "data" / "E6_summary.jsonl"
        sentinel = '{"sentinel": "MUST_NOT_BE_OVERWRITTEN"}\n'
        canon_sum.write_text(sentinel, encoding="utf-8")

        # Run 1 job via max_runs=1 (partial run)
        r1 = run_block("E6", tmp, CODE_ROOT, workers=1, max_runs=1)
        assert r1["status"] == "DRAFT_PARTIAL"
        assert r1["n_runs"] == 1 and r1["cached"] == 0
        # Canonical file MUST remain completely untouched!
        assert canon_sum.read_text(encoding="utf-8") == sentinel
        assert (tmp / "data" / "drafts" / "E6_DRAFT_partial_1_summary.jsonl").exists()

        # Resume with max_runs=2 -> job 1 MUST come from cache (zero duplicated work), job 2 newly executed!
        r2 = run_block("E6", tmp, CODE_ROOT, workers=1, max_runs=2)
        assert r2["status"] == "DRAFT_PARTIAL"
        assert r2["n_runs"] == 2 and r2["cached"] == 1
        assert canon_sum.read_text(encoding="utf-8") == sentinel

        # Verify job log recorded attempt statuses cleanly
        log_lines = [json.loads(ln) for ln in (tmp / "logs" / "E6_job_log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(log_lines) == 3  # 1 ok + 1 cached + 1 ok
        assert any(l["status"] == "cached" for l in log_lines)


def test_t14_changed_code_hash_rejects_same_run_id_cache():
    with tempfile.TemporaryDirectory(prefix="t14_codehash_") as td:
        p = pathlib.Path(td) / "R4__E6__s2000.json"
        fp1 = build_cache_fingerprint(
            run_id="R4__E6__s2000", code_sha256="code_v1", config_obj={"a": 1},
            env_lock_sha256="env1", machine_profile="m1", seed_manifest_sha256="s1",
            protocol_version=PROTOCOL_VERSION, expected_intervals=2, seed=2000, plan_sha256="p1",
        )
        save_cache_atomic(
            p,
            {"run_id": "R4__E6__s2000", "invariant_ok": True, "anytime_auc": 1.0},
            [{"run_id": "R4__E6__s2000", "interval_idx": 1}, {"run_id": "R4__E6__s2000", "interval_idx": 2}],
            fp1,
        )
        fp2 = dict(fp1, code_sha256="code_v2")
        loaded, reason = validate_and_load_cache(p, fp2)
        assert loaded is None and reason == "fingerprint_mismatch:code_sha256"


def test_t14_optimize_mode_python_O_still_enforces_critical_checks():
    """Running Python with -O strips assert statements; critical R4 validations MUST still fail loudly!"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(CODE_ROOT)
    # 1. validate_run_payload rejects run_id mismatch even under python -O
    r1 = subprocess.run(
        [sys.executable, "-O", "-c",
         "from src.accounting.cache import validate_run_payload; "
         "validate_run_payload({'run_id': 'A', 'invariant_ok': True}, [{'run_id': 'B', 'interval_idx': 1}], 'A', 1)"],
        capture_output=True, text=True, env=env,
    )
    assert r1.returncode != 0 and "RuntimeError" in r1.stderr

    # 2. assert_identity_binding rejects mismatch even under python -O
    r2 = subprocess.run(
        [sys.executable, "-O", "-c",
         "import numpy as np; from src.policies.identity import PolicySnapshot, EvalRecord, assert_identity_binding; "
         "from src.policies.normalizer import RunningObsNormalizer; "
         "n = RunningObsNormalizer(2).snapshot(); "
         "sn = PolicySnapshot.create(np.zeros(2), 'lin', 2, 2, n, 'a', 'deterministic', 'e', 1, 0); "
         "rec = EvalRecord('WRONG_ID', (1,), (0.0,), 0.0, None, 0.0, (0.0,), 'b', 0, n.sha256, 'deterministic', 1, 1); "
         "assert_identity_binding(sn, rec, 'opt_test')"],
        capture_output=True, text=True, env=env,
    )
    assert r2.returncode != 0 and "RuntimeError" in r2.stderr

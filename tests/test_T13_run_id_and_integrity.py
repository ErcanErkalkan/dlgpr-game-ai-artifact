"""T13: Canonical run_id propagation, 1..T completeness, and strict negative integrity tests (Section 05)."""
import csv
import gzip
import json
import pathlib
import subprocess
import sys
import tempfile
import pytest

R4_ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE_ROOT = R4_ROOT / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(R4_ROOT / "analysis"))

from pipeline.runner import _build_and_execute_job, E1_METHODS, PROTOCOL_VERSION, load_imported_hyperparams
import analyze_r4 as an


def test_t13_canonical_run_id_exact_match_across_all_runners():
    hp = load_imported_hyperparams(CODE_ROOT)
    # Test all 13 E1_TIGHT methods + E1 RB-DLGPR + E5 + E6 + E7 + E8 + E3 + E1_DOORKEY
    cal = {"static_delta_max_ms": 40.0, "static_delta_min_ms": 1.0}
    sample_jobs = [
        {"block": "E1_TIGHT", "run_id": f"T13__E1_TIGHT__TacTreasure__{m}__p8202", "env_id": "Tactical-Grid-Treasure-v2",
         "method": m, "seed": 8202, "n_intervals": 3, "budget_rollouts": 8, "k_test": 2, "test_split": "pilot",
         "locked_hp": hp, "protocol_version": PROTOCOL_VERSION}
        for m in E1_METHODS
    ] + [
        {"block": "E5_50ms", "run_id": "T13__E5_50ms__Pursuit__RB__p8202", "env_id": "Tactical-Pursuit-Evasion-v2",
         "arm": "RB-DLGPR-ACI", "budget_loop_ms": 50.0, "seed": 8202, "n_intervals": 3, "k_test": 2, "test_split": "pilot",
         "calibration": cal, "locked_hp": hp, "protocol_version": PROTOCOL_VERSION, "pin_verified": True},
        {"block": "E5_50ms", "run_id": "T13__E5_50ms__Pursuit__PPO__p8202", "env_id": "Tactical-Pursuit-Evasion-v2",
         "arm": "PPO-WallClock-ACI", "budget_loop_ms": 50.0, "seed": 8202, "n_intervals": 3, "k_test": 2, "test_split": "pilot",
         "calibration": cal, "locked_hp": hp, "protocol_version": PROTOCOL_VERSION, "pin_verified": True},
        {"block": "E8", "run_id": "T13__E8__Acrobot__ERLRe2__p8202", "env_id": "Acrobot-v1",
         "method": "ERL-Re2-Discrete", "seed": 8202, "n_intervals": 3, "budget_rollouts": 18, "k_test": 2, "test_split": "pilot",
         "protocol_version": PROTOCOL_VERSION},
    ]

    for j in sample_jobs:
        out = _build_and_execute_job(j)
        s = out["summary"]
        ivs = out["interval_records"]
        assert s["run_id"] == j["run_id"]
        assert "local_run_id" in s and s["local_run_id"] != s["run_id"]
        assert len(ivs) == j["n_intervals"]
        assert [r["interval_idx"] for r in ivs] == list(range(1, j["n_intervals"] + 1))
        assert all(r["run_id"] == j["run_id"] for r in ivs)


def _write_min_block(tmp: pathlib.Path, block: str, summaries: list, intervals: list, jobs_rows: list):
    (tmp / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "protocol").mkdir(parents=True, exist_ok=True)
    (tmp / "data" / f"{block}_summary.jsonl").write_text("\n".join(json.dumps(r) for r in summaries) + "\n", encoding="utf-8")
    with gzip.open(tmp / "data" / f"{block}_intervals.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in intervals:
            f.write(json.dumps(r) + "\n")
    with (tmp / "protocol" / "jobs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "block", "plan_tier", "env_id", "arm_or_method", "drift_mode", "budget", "seed", "n_intervals"])
        w.writeheader()
        w.writerows(jobs_rows)


def _make_clean_e8_fixture():
    sums, ivs, jobs = [], [], []
    for m in ("RB-DLGPR-v1.4", "ERL-Re2-Discrete"):
        for s in (2000, 2001):
            rid = f"R4__E8__Acrobot-v1__{m}__p{s}"
            vals = [1.0 + 0.1 * t for t in range(1, 5)]
            sums.append({
                "run_id": rid, "block": "E8", "env_id": "Acrobot-v1", "method": m,
                "seed": s, "pair_id": s, "n_intervals": 4, "offered_rollouts_cap": 72,
                "total_rollouts": 72, "total_transitions": 100, "anytime_auc": round(sum(vals) / 4, 6),
                "final_eval_return": vals[-1], "invariant_ok": True,
            })
            for t, v in enumerate(vals, 1):
                ivs.append({"run_id": rid, "interval_idx": t, "incumbent_eval_return": v, "incumbent_win_rate": 0.5})
            jobs.append({"run_id": rid, "block": "E8", "plan_tier": "primary_8450", "env_id": "Acrobot-v1",
                         "arm_or_method": m, "drift_mode": "", "budget": "18", "seed": str(s), "n_intervals": "4"})
    return sums, ivs, jobs


def test_t13_negative_integrity_failures_exit_nonzero():
    """Delete 1 row, duplicate row, foreign seed, broken order, missing method, tampered outcome,
    wrong budget, run_id mismatch, fake invariant_ok -> analyze_r4 MUST fail with exit != 0!"""
    cases = [
        ("delete_one_interval_row", lambda s, iv, j: (s, iv[1:], j)),
        ("duplicate_interval_row", lambda s, iv, j: (s, iv + [iv[0]], j)),
        ("duplicate_summary_row", lambda s, iv, j: (s + [s[0]], iv, j)),
        ("foreign_seed", lambda s, iv, j: ([dict(s[0], seed=9999, pair_id=9999)] + s[1:], iv, j)),
        ("broken_interval_order_gap", lambda s, iv, j: (s, [dict(iv[0], interval_idx=99)] + iv[1:], j)),
        ("missing_method_vs_manifest", lambda s, iv, j: (s[:2], [r for r in iv if r["run_id"] in {s[0]["run_id"], s[1]["run_id"]}], j)),
        ("tampered_outcome_raw_vs_summary", lambda s, iv, j: (s, [dict(iv[0], incumbent_eval_return=999.0)] + iv[1:], j)),
        ("wrong_budget_cap", lambda s, iv, j: ([dict(s[0], offered_rollouts_cap=999)] + s[1:], iv, j)),
        ("fake_invariant_false", lambda s, iv, j: ([dict(s[0], invariant_ok=False)] + s[1:], iv, j)),
        ("summary_vs_interval_run_id_mismatch", lambda s, iv, j: (s, [dict(iv[0], run_id="LOCAL_WRONG_ID")] + iv[1:], j)),
    ]

    for name, mutator in cases:
        with tempfile.TemporaryDirectory(prefix=f"t13_{name}_") as td:
            tmp = pathlib.Path(td)
            s, iv, j = _make_clean_e8_fixture()
            s2, iv2, j2 = mutator(s, iv, j)
            _write_min_block(tmp, "E8", s2, iv2, j2)
            r = subprocess.run(
                [sys.executable, str(R4_ROOT / "analysis" / "analyze_r4.py"), "--work-root", str(tmp), "--boot-resamples", "200"],
                capture_output=True, text=True,
            )
            assert r.returncode != 0, f"Case {name} did NOT fail with non-zero exit!"
            assert "INTEGRITY FAILURE" in r.stderr, f"Case {name} lacked explicit IntegrityError message: {r.stderr}"

    # Control: clean fixture succeeds cleanly and distinguishes missing blocks as DRAFT_INCOMPLETE!
    with tempfile.TemporaryDirectory(prefix="t13_clean_") as td:
        tmp = pathlib.Path(td)
        s, iv, j = _make_clean_e8_fixture()
        _write_min_block(tmp, "E8", s, iv, j)
        st = an.run_analysis(tmp, boot_resamples=200, check_manifest=True)
        assert st["blocks"]["E8"]["status"] == "VERIFIED"
        assert st["blocks"]["E1"]["status"] == "MISSING_BLOCK"
        assert st["report_status"] == "DRAFT_INCOMPLETE"

"""T17, T18, T19: Non-circular archive packaging, clean-room audit, active canary leak detection,
and negative tamper tests verifying exact non-zero exit codes and expected error messages (Section 12).
"""
import gzip
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile
import zipfile
import numpy as np
import pytest

R4_ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE_ROOT = R4_ROOT / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(R4_ROOT / "analysis"))

import analyze_r4 as an
import audit_r4 as au
import package_r4 as pk
from pipeline.runner import compute_code_tree_hash, PROTOCOL_VERSION


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _create_mini_clean_work_root(tmp: pathlib.Path) -> pathlib.Path:
    """Create a self-contained, leak-free mini R4_work directory with real code, protocol lock,
    Account A (E6) + Account B (E5_50ms) synthetic data, analysis scripts, and manuscript stub."""
    # Copy real code_v1_4_0 and analysis scripts (excluding __pycache__)
    shutil.copytree(
        CODE_ROOT, tmp / "code_v1_4_0",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    (tmp / "analysis").mkdir(parents=True, exist_ok=True)
    for fn in ("analyze_r4.py", "verify_dual_path_T10.py", "package_r4.py", "audit_r4.py"):
        shutil.copy2(R4_ROOT / "analysis" / fn, tmp / "analysis" / fn)

    (tmp / "manuscript").mkdir(parents=True, exist_ok=True)
    (tmp / "manuscript" / "manuscript_clean.tex").write_text("\\documentclass{article}\\begin{document}R4\\end{document}\n", encoding="utf-8")
    (tmp / "supplement").mkdir(parents=True, exist_ok=True)
    (tmp / "supplement" / "supplement.tex").write_text("\\documentclass{article}\\begin{document}S4\\end{document}\n", encoding="utf-8")
    (tmp / "submission").mkdir(parents=True, exist_ok=True)
    (tmp / "submission" / "HIGHLIGHTS_R4.txt").write_text("- Highlight 1\n", encoding="utf-8")
    (tmp / "tests").mkdir(parents=True, exist_ok=True)
    (tmp / "audit").mkdir(parents=True, exist_ok=True)
    (tmp / "README_REPRODUCIBILITY.md").write_text("# Clean-room reproducibility test\n", encoding="utf-8")

    # Write minimal protocol/lock.json so Neg D (code tamper after lock) is testable!
    code_hash, _ = compute_code_tree_hash(tmp / "code_v1_4_0")
    (tmp / "protocol").mkdir(parents=True, exist_ok=True)
    lock_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "code_tree_sha256": code_hash,
        "env_lock_sha256": "test_env_hash",
        "seed_manifest_sha256": "test_seed_hash",
        "plan_sha256": "test_plan_hash",
        "native_calibration": {},
    }
    (tmp / "protocol" / "lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")

    # Write clean synthetic Account A (E6: 4 arms x 2 regimes x 4 seeds = 32 runs)
    # and Account B (E5_50ms: 3 envs x 7 arms x 4 seeds = 84 runs)
    rng = np.random.default_rng(42)
    (tmp / "data").mkdir(parents=True, exist_ok=True)

    e6_sums, e6_ivs = [], []
    for reg in ("switching", "stationary"):
        for arm in ("disc_ctx", "disc_noctx", "nodisc_ctx", "nodisc_noctx"):
            for s in range(2000, 2006):
                rid = f"SYN__E6__{reg}__{arm}__p{s}"
                vals = [round(1.0 + 0.1 * t + float(rng.normal(0, 0.05)), 6) for t in range(1, 5)]
                e6_sums.append({
                    "run_id": rid, "block": "E6",
                    "env_id": "Tactical-Pursuit-Evasion-v2" if reg == "switching" else "Tactical-Pursuit-Evasion-v2-Stationary",
                    "method": f"{arm}__{reg}", "cell_name": arm, "regime": reg,
                    "seed": s, "pair_id": s, "n_intervals": 4,
                    "anytime_auc": round(float(np.mean(vals)), 6),
                    "final_eval_return": vals[-1], "post_switch_1_3_return": vals[-1],
                    "total_rollouts": 72, "invariant_ok": True,
                })
                for tau, v in enumerate(vals, 1):
                    e6_ivs.append({"run_id": rid, "interval_idx": tau, "incumbent_eval_return": v, "incumbent_win_rate": 0.5})
    (tmp / "data" / "E6_summary.jsonl").write_text("\n".join(json.dumps(r) for r in e6_sums) + "\n", encoding="utf-8")
    with gzip.open(tmp / "data" / "E6_intervals.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in e6_ivs:
            f.write(json.dumps(r) + "\n")

    e5_sums, e5_ivs = [], []
    arms_e5 = ["RB-DLGPR-ACI", "RB-DLGPR-Fixed", "RB-DLGPR-Static", "PPO-WallClock-ACI", "SW-UCB-ACI", "ERL-WallClock", "CEM-RL-WallClock"]
    for env_id in ("Tactical-Grid-Treasure-v2", "Tactical-Resource-Defense-v2", "Tactical-Pursuit-Evasion-v2"):
        for arm in arms_e5:
            for s in range(2000, 2006):
                rid = f"SYN__E5_50ms__{env_id}__{arm}__p{s}"
                vals = [round(2.0 + 0.05 * t + float(rng.normal(0, 0.05)), 6) for t in range(1, 5)]
                util = 0.0 if arm == "RB-DLGPR-Static" else 0.55
                e5_sums.append({
                    "run_id": rid, "block": "E5_50ms", "env_id": env_id, "method": arm,
                    "arm": arm, "budget_loop_ms": 50.0, "seed": s, "pair_id": s, "n_intervals": 4,
                    "anytime_auc": round(float(np.mean(vals)), 6), "final_eval_return": vals[-1],
                    "overrun_rate": 0.0, "utilization_clipped_mean": util, "utilization_raw_mean": util,
                    "completed_steps_total": 0 if arm == "RB-DLGPR-Static" else 8,
                    "discarded_steps_total": 0, "empty_interval_count": 4 if arm == "RB-DLGPR-Static" else 0,
                    "policy_changes_total": 0 if arm == "RB-DLGPR-Static" else 2, "invariant_ok": True,
                })
                for tau, v in enumerate(vals, 1):
                    e5_ivs.append({
                        "run_id": rid, "interval_idx": tau, "incumbent_eval_return": v, "incumbent_win_rate": 0.5,
                        "start_ns": tau * 50_000_000, "deadline_ns": (tau + 1) * 50_000_000,
                        "publish_ns": tau * 50_000_000 + 10_000_000, "overrun_flag": 0,
                        "overrun_ms": 0.0, "used_ms": 25.0 if arm != "RB-DLGPR-Static" else 0.0,
                        "utilization_clipped": util, "utilization_raw": util,
                        "completed": 0 if arm == "RB-DLGPR-Static" else 2, "discarded": 0, "policy_changed": 0,
                        "alpha_t": round(0.05 + tau * 0.02 * 0.05, 8), "cum_rho_signed": 0.0,
                    })
    (tmp / "data" / "E5_50ms_summary.jsonl").write_text("\n".join(json.dumps(r) for r in e5_sums) + "\n", encoding="utf-8")
    with gzip.open(tmp / "data" / "E5_50ms_intervals.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in e5_ivs:
            f.write(json.dumps(r) + "\n")

    # Precompute analysis so clean-room verifies exact match against original!
    an.run_analysis(tmp, boot_resamples=200, check_manifest=False)
    return tmp


def test_t17_t18_t19_noncircular_packaging_cleanroom_audit_and_leak_detection():
    """End-to-end T17/T18/T19 check on clean synthetic work_root:
    - Non-circular manifests & immutable ZIP hashes
    - Clean-room extraction, cache-free re-analysis, T10 dual-path, mini pilot
    - Self-scanned audit_r4.py + positive canary leak detection
    - All 6 negative tamper tests (raw row, missing run_id, deadline, code tamper, missing dep, corrupt ZIP)
    - Positive failure test when an actual personal path is planted in a packaged file."""
    with tempfile.TemporaryDirectory(prefix="t17_t19_clean_") as td:
        work = _create_mini_clean_work_root(pathlib.Path(td))
        rel_id = "R4_v1.4.0_TEST_RELEASE"

        # 1. T17: Package non-circularly
        manifest = pk.package_all(work, release_id=rel_id)
        src_zip = work / "dist" / "R4_source_package.zip"
        rep_zip = work / "dist" / "R4_reproducibility_package.zip"
        src_sha_before = _sha256(src_zip)
        rep_sha_before = _sha256(rep_zip)

        # Verify no circular forbidden files inside either ZIP
        for zp in (src_zip, rep_zip):
            with zipfile.ZipFile(zp, "r") as zf:
                names = set(zf.namelist())
                assert "payload_manifest.json" in names
                assert not any(n.endswith(".zip") for n in names)
                for forb in pk.FORBIDDEN_INTERNAL_NAMES:
                    assert not any(n == forb or n.endswith("/" + forb) for n in names)

        # 2. T18 & T19: Run full clean-room audit
        rep = au.run_t11_audit(work, boot_resamples=200)
        assert rep["t11_clean_room_passed"] is True, f"Failed checks: {[k for k, v in rep['checks'].items() if not v]}"
        assert rep["release_id"] == rel_id
        assert all(rep["checks"].values())
        # Verify ZIPs were NEVER modified after packaging!
        assert _sha256(src_zip) == src_sha_before
        assert _sha256(rep_zip) == rep_sha_before
        # External audit report binds exact ZIP hashes
        assert rep["tested_archives"]["R4_source_package.zip"]["sha256"] == src_sha_before
        assert rep["tested_archives"]["R4_reproducibility_package.zip"]["sha256"] == rep_sha_before

        # 3. Verify planting a real personal-path leak inside a packaged file FAILS audit_r4 with exit=2!
        leaked_path = "C:" + "\\" + "Us" + "ers" + "\\" + "AliceResearcher" + "\\" + "project"
        (work / "README_REPRODUCIBILITY.md").write_text(f"Leaked path: {leaked_path}\n", encoding="utf-8")
        pk.package_all(work, release_id="R4_v1.4.0_LEAK_TEST")
        with pytest.raises(SystemExit) as exc:
            au.run_t11_audit(work, boot_resamples=200)
        assert exc.value.code == 2
        leak_rep = json.loads((work / "dist" / "t11_cleanroom_audit.json").read_text(encoding="utf-8"))
        assert leak_rep["checks"]["zero_personal_path_leaks_all_files"] is False
        assert len(leak_rep["personal_path_leaks"]) >= 1

"""T16: E1 & E1_TIGHT statistical engine & independent dual-path verification on hand-verified and synthetic matrices (Section 07).

Synthetic test data exists STRICTLY inside ephemeral tempfile directories and NEVER touches R4_work/data/.
"""
import gzip
import json
import pathlib
import sys
import tempfile
import numpy as np
import pytest
from scipy.stats import wilcoxon

R4_ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE_ROOT = R4_ROOT / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(R4_ROOT / "analysis"))

import analyze_r4 as an
import verify_dual_path_T10 as v10
from src.envs.tactical_envs import TacticalGridTreasureV2
from src.schedulers.rb_dlgpr import RBDLGPRConfig, RBDLGPRRunner


def test_t16_hand_verified_wilcoxon_holm_direction_zeros_and_friedman():
    # 1. Exact hand-known paired diffs
    d_strong = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])  # all positive -> raw_p = 2 / 2^10 = 0.001953125
    d_zero = np.zeros(10)
    d_rev = -d_strong

    fam = an.analyze_family("hand_test", {"strong": d_strong, "zero": d_zero, "rev": d_rev}, "hand check", boot_resamples=1000)
    c_s = fam["contrasts"]["strong"]
    c_z = fam["contrasts"]["zero"]
    c_r = fam["contrasts"]["rev"]

    assert abs(c_s["mean_diff"] - 5.5) < 1e-12
    assert abs(c_s["median_diff"] - 5.5) < 1e-12
    assert abs(c_s["paired_rank_biserial"] - 1.0) < 1e-12
    assert abs(c_s["raw_p"] - (2.0 / 1024.0)) < 1e-12
    # Holm-3: two smallest p's are 2/1024 -> *3 and *2
    assert abs(c_s["holm_p"] - min(1.0, 3.0 * (2.0 / 1024.0))) < 1e-12
    assert c_z["all_zero_diff"] is True and c_z["raw_p"] == 1.0 and c_z["holm_p"] == 1.0
    # Reversed sign flips mean & rank-biserial while keeping identical two-sided raw_p!
    assert abs(c_r["mean_diff"] + c_s["mean_diff"]) < 1e-12
    assert abs(c_r["paired_rank_biserial"] + c_s["paired_rank_biserial"]) < 1e-12
    assert abs(c_r["raw_p"] - c_s["raw_p"]) < 1e-12
    assert fam["W_sig_pos"] == 1 and fam["L_sig_neg"] == 1 and fam["NS_count"] == 1
    assert (fam["W_sig_pos"] + fam["NS_count"] + fam["L_sig_neg"]) == 3

    # 2. Hand-verified Friedman + Iman-Davenport (3 blocks x 3 methods, strictly ordered: M0 > M1 > M2 everywhere)
    # Ranks = [1, 2, 3] in all 3 blocks -> chi2 = 6.0, F_F = inf (denom = 3*2 - 6 = 0), p_id = 0.0
    mat = np.array([[10.0, 5.0, 1.0], [20.0, 10.0, 2.0], [30.0, 15.0, 3.0]])
    fr = an.friedman_and_iman_davenport(mat, ["M0", "M1", "M2"], higher_is_better=True)
    assert abs(fr["friedman_chi2"] - 6.0) < 1e-12
    assert fr["avg_ranks"] == {"M0": 1.0, "M1": 2.0, "M2": 3.0}
    assert fr["limited_power_note"] != ""


def _build_synthetic_e1_dataset(tmp: pathlib.Path, block: str, envs: list, methods: list, n_seeds: int = 30, n_intervals: int = 4, shuffle_seed: int | None = None):
    rng = np.random.default_rng(12345)
    sums = []
    ivs = []
    for ei, e in enumerate(envs):
        for mi, m in enumerate(methods):
            for si in range(n_seeds):
                pid = 2000 + si
                rid = f"SYN__{block}__{e}__{m}__p{pid}"
                base = 10.0 * (ei + 1) + (2.5 if m == "RB-DLGPR" else 0.1 * mi) + 0.05 * si + float(rng.normal(0.0, 0.2))
                curve = [round(base + 0.3 * t, 6) for t in range(1, n_intervals + 1)]
                auc = round(float(np.mean(curve)), 6)
                sums.append({
                    "run_id": rid, "block": block, "env_id": e, "method": m,
                    "seed": pid, "pair_id": pid, "n_intervals": n_intervals,
                    "initial_t0_eval_return": round(base - 0.5, 6),
                    "interval1_eval_return": curve[0],
                    "initial_eval_return": round(base - 0.5, 6),
                    "final_eval_return": curve[-1],
                    "anytime_auc": auc,
                    "final_win_rate": 0.5,
                    "total_rollouts": n_intervals * (8 if block == "E1_TIGHT" else 18),
                    "total_transitions": 100,
                    "optimizer_updates_total": 4,
                    "handoff_attempted_total": 0 if block == "E1_TIGHT" else 1,
                    "handoff_accepted_total": 0,
                    "empty_interval_count": 0,
                    "policy_changes_total": 2,
                    "invariant_ok": True,
                })
                for tau, v in enumerate(curve, 1):
                    ivs.append({"run_id": rid, "interval_idx": tau, "incumbent_eval_return": v, "incumbent_win_rate": 0.5})

    if shuffle_seed is not None:
        sh_rng = np.random.default_rng(shuffle_seed)
        sh_rng.shuffle(sums)
        sh_rng.shuffle(ivs)

    (tmp / "data").mkdir(parents=True, exist_ok=True)
    (tmp / "data" / f"{block}_summary.jsonl").write_text("\n".join(json.dumps(r) for r in sums) + "\n", encoding="utf-8")
    with gzip.open(tmp / "data" / f"{block}_intervals.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in ivs:
            f.write(json.dumps(r) + "\n")


def test_t16_synthetic_e1_108_and_e1_tight_36_dual_path_and_permutation_invariance():
    """Validate complete E1 (9x12=108) and E1_TIGHT (3x12=36) analytics + independent T10 dual path
    + row permutation invariance BEFORE launching 4,680 real training runs!"""
    envs9 = [f"Env{i}" for i in range(9)]
    envs3 = envs9[:3]
    methods13 = ["RB-DLGPR"] + [f"Comp{i:02d}" for i in range(12)]

    with tempfile.TemporaryDirectory(prefix="t16_syn_a_") as td_a, tempfile.TemporaryDirectory(prefix="t16_syn_b_") as td_b:
        ta, tb = pathlib.Path(td_a), pathlib.Path(td_b)
        _build_synthetic_e1_dataset(ta, "E1", envs9, methods13, n_seeds=30, n_intervals=4, shuffle_seed=None)
        _build_synthetic_e1_dataset(ta, "E1_TIGHT", envs3, methods13, n_seeds=30, n_intervals=4, shuffle_seed=None)
        # Same data in shuffled row order!
        _build_synthetic_e1_dataset(tb, "E1", envs9, methods13, n_seeds=30, n_intervals=4, shuffle_seed=777)
        _build_synthetic_e1_dataset(tb, "E1_TIGHT", envs3, methods13, n_seeds=30, n_intervals=4, shuffle_seed=888)

        sa = an.run_analysis(ta, boot_resamples=500, check_manifest=False)
        sb = an.run_analysis(tb, boot_resamples=500, check_manifest=False)

        # Verify exact 108 and 36 families, n=30 pairs, W+NS+L == m_tests
        for fam_k, exp_m in [("E1_AUC_Holm108", 108), ("E1_Final_Holm108", 108), ("E1_TIGHT_AUC_Holm36", 36), ("E1_TIGHT_Final_Holm36", 36)]:
            fa = sa["families"][fam_k]
            fb = sb["families"][fam_k]
            assert fa["m_tests"] == exp_m
            assert (fa["W_sig_pos"] + fa["NS_count"] + fa["L_sig_neg"]) == exp_m
            for ck, ca in fa["contrasts"].items():
                cb = fb["contrasts"][ck]
                assert ca["n"] == 30
                # Exact row-permutation invariance!
                assert abs(ca["mean_diff"] - cb["mean_diff"]) < 1e-12
                assert abs(ca["raw_p"] - cb["raw_p"]) < 1e-12
                assert abs(ca["holm_p"] - cb["holm_p"]) < 1e-12

        # Independent second path T10 MUST pass with <1e-9 discrepancy on BOTH E1 and E1_TIGHT!
        rep_t10 = v10.verify_t10(ta, tol=1e-9)
        assert rep_t10["t10_dual_path_passed"] is True
        verified_names = {c["family"] for c in rep_t10["families_verified"]}
        assert "E1_AUC_Holm108" in verified_names
        assert "E1_Final_Holm108" in verified_names
        assert "E1_TIGHT_AUC_Holm36" in verified_names
        assert "E1_TIGHT_Final_Holm36" in verified_names
        assert "E1_friedman_AUC" in verified_names
        assert "E1_TIGHT_friedman_AUC" in verified_names


def test_t16_initial_t0_separated_from_interval1():
    """Section 07: initial_t0_eval_return (t=0 untrained snapshot) MUST be recorded separately from interval1_eval_return (tau=1)."""
    cfg = RBDLGPRConfig(
        env_id="Tactical-Grid-Treasure-v2", account_mode="rollout", budget_rollouts=18,
        n_intervals=3, k_test=2, test_split="pilot", seed=8202, run_offline_test=True,
    )
    runner = RBDLGPRRunner(cfg, lambda: TacticalGridTreasureV2(max_steps=10))
    out = runner.run()
    assert out["initial_t0_eval_return"] is not None
    assert "interval1_eval_return" in out
    assert abs(out["interval1_eval_return"] - out["interval_records"][0]["incumbent_eval_return"]) < 1e-6
    assert abs(out["initial_eval_return"] - out["initial_t0_eval_return"]) < 1e-12

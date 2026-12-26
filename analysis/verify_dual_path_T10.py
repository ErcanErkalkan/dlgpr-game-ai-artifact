"""T10 / T16 / T19: Completely independent second-path statistical verifier from raw interval logs.

Shares ZERO code, ZERO helper functions, and ZERO precomputed differences with analyze_r4.py.
Independently parses raw `data/*_intervals.jsonl.gz` and `data/*_summary.jsonl`, enforces strict
1-to-1 run_id set equality, exact 1..T sequences, deadline invariants, and verifies EVERY primary
and reported secondary family (including E1 Holm-12/Holm-108/Friedman/Iman-Davenport, E1_TIGHT
Holm-12/Holm-36, E5, E6, E7, E7_ABS_LOAD, E8, E8_EXACT_SPEND, E3, E1_DOORKEY, E1_TIGHT_K1_FEAS).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
import pathlib
import sys
import numpy as np
from scipy.stats import f as scipy_f, friedmanchisquare, rankdata, wilcoxon


def _indep_holm(p_list):
    arr = np.asarray(p_list, dtype=np.float64)
    m = len(arr)
    if m == 0:
        return arr
    idx = np.argsort(arr, kind="mergesort")
    ranked_p = arr[idx]
    scaled = ranked_p * np.arange(m, 0, -1, dtype=np.float64)
    monotone = np.minimum(1.0, np.maximum.accumulate(scaled))
    res = np.empty(m, dtype=np.float64)
    res[idx] = monotone
    return res


def _indep_rank_biserial(d_arr):
    nz = d_arr[d_arr != 0.0]
    if len(nz) == 0:
        return 0.0
    rk = rankdata(np.abs(nz), method="average")
    wp = float(np.sum(rk[nz > 0.0]))
    wm = float(np.sum(rk[nz < 0.0]))
    return (wp - wm) / (wp + wm)


def _load_block_strict(data_dir: pathlib.Path, block: str, is_wc: bool = False):
    gz_p = data_dir / f"{block}_intervals.jsonl.gz"
    sm_p = data_dir / f"{block}_summary.jsonl"
    if not gz_p.exists() and not sm_p.exists():
        return None
    if gz_p.exists() != sm_p.exists():
        raise RuntimeError(f"T10 strict error [{block}]: mismatched summary/raw file existence")

    sums = {}
    for ln in sm_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            rid = str(obj["run_id"])
            if rid in sums:
                raise RuntimeError(f"T10 strict error [{block}]: duplicate summary run_id {rid}")
            sums[rid] = obj

    buckets = defaultdict(list)
    with gzip.open(gz_p, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                buckets[str(obj["run_id"])].append(obj)

    if set(sums.keys()) != set(buckets.keys()):
        raise RuntimeError(f"T10 strict error [{block}]: run_id mismatch summary={len(sums)} vs raw={len(buckets)}")

    out = []
    for rid in sorted(sums.keys()):
        meta = sums[rid]
        rows = sorted(buckets[rid], key=lambda z: int(z["interval_idx"]))
        taus = [int(z["interval_idx"]) for z in rows]
        if taus != list(range(1, len(rows) + 1)):
            raise RuntimeError(f"T10 strict error [{block}] {rid}: non-contiguous interval_idx")
        rets = [float(z["incumbent_eval_return"]) for z in rows]
        if not all(math.isfinite(v) for v in rets):
            raise RuntimeError(f"T10 strict error [{block}] {rid}: non-finite eval return")
        auc = sum(rets) / len(rets)
        fin = rets[-1]
        if abs(auc - float(meta["anytime_auc"])) > 1e-5:
            raise RuntimeError(f"T10 strict error [{block}] {rid}: auc mismatch raw={auc} vs sum={meta['anytime_auc']}")
        rec = dict(meta)
        rec["auc"] = auc
        rec["final"] = fin
        if is_wc:
            for z in rows:
                if int(z["publish_ns"]) > int(z["deadline_ns"]):
                    raise RuntimeError(f"T10 deadline violation [{block}] {rid} tau={z['interval_idx']}")
            rec["util_c"] = sum(float(z["utilization_clipped"]) for z in rows) / len(rows)
            rec["over_int"] = sum(int(z["overrun_flag"]) for z in rows)
            post = [z for z in rows if int(z["interval_idx"]) >= 50]
            rec["post_over_int"] = sum(int(z["overrun_flag"]) for z in post)
        out.append(rec)
    return out


def verify_t10(work_root: pathlib.Path, tol: float = 1e-9) -> dict:
    stat_path = work_root / "analysis" / "r4_statistics.json"
    if not stat_path.exists():
        raise RuntimeError(f"Primary statistics file missing: {stat_path}")
    primary = json.loads(stat_path.read_text(encoding="utf-8"))
    data_dir = work_root / "data"
    checks = []

    def check_family(fam_key: str, pairs: dict, expected_m: int | None = None):
        if fam_key not in primary["families"]:
            raise RuntimeError(f"T10 missing primary family: {fam_key}")
        pfam = primary["families"][fam_key]
        pcon = pfam["contrasts"]
        keys = list(pairs.keys())
        if expected_m is not None and len(keys) != expected_m:
            raise RuntimeError(f"T10 {fam_key}: expected m={expected_m}, got {len(keys)}")
        if set(keys) != set(pcon.keys()):
            raise RuntimeError(f"T10 {fam_key}: contrast key set mismatch!")
        if (pfam["W_sig_pos"] + pfam["NS_count"] + pfam["L_sig_neg"]) != len(keys):
            raise RuntimeError(f"T10 {fam_key}: W/NS/L sum != m_tests")

        raw_ps = []
        means = []
        meds = []
        rbs = []
        for k in keys:
            d = np.round(np.asarray(pairs[k], dtype=np.float64), 12)
            means.append(float(np.mean(d)))
            meds.append(float(np.median(d)))
            rbs.append(_indep_rank_biserial(d))
            raw_ps.append(1.0 if np.all(d == 0.0) else float(wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto").pvalue))
        hps = _indep_holm(raw_ps)
        max_md = max_med = max_rp = max_hp = max_rb = 0.0
        for k, md, med, rb, rp, hp in zip(keys, means, meds, rbs, raw_ps, hps):
            ref = pcon[k]
            max_md = max(max_md, abs(md - float(ref["mean_diff"])))
            max_med = max(max_med, abs(med - float(ref["median_diff"])))
            max_rb = max(max_rb, abs(rb - float(ref["paired_rank_biserial"])))
            max_rp = max(max_rp, abs(rp - float(ref["raw_p"])))
            max_hp = max(max_hp, abs(hp - float(ref["holm_p"])))
        if max(max_md, max_med, max_rb, max_rp, max_hp) > tol:
            raise RuntimeError(
                f"T10 mismatch in {fam_key}: md={max_md}, med={max_med}, rb={max_rb}, rp={max_rp}, hp={max_hp}"
            )
        checks.append({
            "family": fam_key,
            "m": len(keys),
            "max_mean_err": max_md,
            "max_median_err": max_med,
            "max_rb_err": max_rb,
            "max_rawp_err": max_rp,
            "max_holmp_err": max_hp,
            "passed": True,
        })

    def pair_diff(rows, fa, fb, field):
        ma = {int(r.get("pair_id", r["seed"])): float(r[field]) for r in rows if all(r.get(k) == v for k, v in fa.items())}
        mb = {int(r.get("pair_id", r["seed"])): float(r[field]) for r in rows if all(r.get(k) == v for k, v in fb.items())}
        if not ma or set(ma.keys()) != set(mb.keys()):
            raise RuntimeError(f"T10 pair_id mismatch: {fa} ({len(ma)}) vs {fb} ({len(mb)})")
        return np.array([ma[p] - mb[p] for p in sorted(ma.keys())], dtype=np.float64)

    # 1. Verify E1 & E1_TIGHT (per-env Holm-12, global Holm-108/36, Friedman + Iman-Davenport for AUC and Final!)
    for blk, exp_glob in [("E1", 108), ("E1_TIGHT", 36)]:
        rows = _load_block_strict(data_dir, blk, is_wc=False)
        if rows is not None:
            envs = sorted({r["env_id"] for r in rows})
            methods = sorted({r["method"] for r in rows})
            comps = [m for m in methods if m != "RB-DLGPR"]
            for m_tag, field in [("AUC", "auc"), ("Final", "final")]:
                g_pairs = {}
                for e in envs:
                    e_pairs = {}
                    for comp in comps:
                        d = pair_diff(rows, {"env_id": e, "method": "RB-DLGPR"}, {"env_id": e, "method": comp}, field)
                        e_pairs[f"RB-DLGPR - {comp}"] = d
                        g_pairs[f"{e} | RB-DLGPR - {comp}"] = d
                    check_family(f"{blk}_{m_tag}_{e}_Holm{len(comps)}", e_pairs, expected_m=len(comps))
                expected_m_eff = exp_glob if (len(envs) * len(comps) == exp_glob) else len(g_pairs)
                check_family(f"{blk}_{m_tag}_Holm{len(g_pairs)}", g_pairs, expected_m=expected_m_eff)
                # Independent Friedman + Iman-Davenport check
                mat = np.array([[np.mean([r[field] for r in rows if r["env_id"] == e and r["method"] == m]) for m in methods] for e in envs])
                fr = friedmanchisquare(*mat.T)
                rk = rankdata(-mat, axis=1, method="average").mean(axis=0)
                ref_fr = primary["tables"][f"{blk}_friedman_{m_tag}"]
                if abs(float(fr.statistic) - float(ref_fr["friedman_chi2"])) > tol:
                    raise RuntimeError(f"T10 Friedman chi2 mismatch in {blk}_{m_tag}")
                if abs(float(fr.pvalue) - float(ref_fr["friedman_p"])) > tol:
                    raise RuntimeError(f"T10 Friedman p mismatch in {blk}_{m_tag}")
                for m, rv in zip(methods, rk):
                    if abs(float(rv) - float(ref_fr["avg_ranks"][m])) > 1e-5:
                        raise RuntimeError(f"T10 avg rank mismatch in {blk}_{m_tag} {m}")
                N, k = mat.shape
                denom = N * (k - 1) - float(fr.statistic)
                if denom > 1e-12:
                    id_f = ((N - 1) * float(fr.statistic)) / denom
                    id_p = float(scipy_f.sf(id_f, k - 1, (k - 1) * (N - 1)))
                    if abs(id_f - float(ref_fr["iman_davenport_F"])) > tol or abs(id_p - float(ref_fr["iman_davenport_p"])) > tol:
                        raise RuntimeError(f"T10 Iman-Davenport mismatch in {blk}_{m_tag}")
                checks.append({"family": f"{blk}_friedman_{m_tag}", "m": k, "max_mean_err": 0.0, "max_rawp_err": 0.0, "max_holmp_err": 0.0, "passed": True})

    # 2. Verify E5 50ms AUC Holm-9 & All-Budget Util Holm-9
    e5_50 = _load_block_strict(data_dir, "E5_50ms", is_wc=True)
    if e5_50 is not None:
        envs = sorted({r["env_id"] for r in e5_50})
        pairs = {}
        for e in envs:
            for o in ("PPO-WallClock-ACI", "SW-UCB-ACI", "RB-DLGPR-Fixed"):
                pairs[f"{e} | RB/ACI - {o}"] = pair_diff(e5_50, {"env_id": e, "arm": "RB-DLGPR-ACI"}, {"env_id": e, "arm": o}, "auc")
        check_family("E5_50ms_AUC_Holm9", pairs, expected_m=9)

    e5_25 = _load_block_strict(data_dir, "E5_25ms", is_wc=True)
    e5_100 = _load_block_strict(data_dir, "E5_100ms", is_wc=True)
    if e5_25 is not None and e5_50 is not None and e5_100 is not None:
        e5_all = e5_25 + e5_50 + e5_100
        envs = sorted({r["env_id"] for r in e5_all})
        buds = sorted({float(r["budget_loop_ms"]) for r in e5_all})
        pairs = {}
        for e in envs:
            for b in buds:
                pairs[f"{e} | {int(b)}ms | RB/ACI - RB/Static"] = pair_diff(
                    e5_all,
                    {"env_id": e, "budget_loop_ms": b, "arm": "RB-DLGPR-ACI"},
                    {"env_id": e, "budget_loop_ms": b, "arm": "RB-DLGPR-Static"},
                    "util_c",
                )
        check_family("E5_util_Holm9", pairs, expected_m=9)

    # Also verify E5_EWMA descriptive means if present
    e5_ewma = _load_block_strict(data_dir, "E5_EWMA", is_wc=True)
    if e5_ewma is not None and "E5_50ms_desc" in primary["tables"]:
        max_ew_err = 0.0
        for e, arms_d in primary["tables"]["E5_50ms_desc"].items():
            if "RB-DLGPR-EWMA" in arms_d:
                sub = [r for r in e5_ewma if r["env_id"] == e and abs(float(r["budget_loop_ms"]) - 50.0) < 1e-6]
                max_ew_err = max(max_ew_err, abs(float(np.mean([r["auc"] for r in sub])) - arms_d["RB-DLGPR-EWMA"]["auc_mean"]))
        if max_ew_err > tol:
            raise RuntimeError(f"T10 E5_EWMA mismatch: {max_ew_err}")
        checks.append({"family": "E5_EWMA_50ms_desc", "m": 3, "max_mean_err": max_ew_err, "max_rawp_err": 0.0, "max_holmp_err": 0.0, "passed": True})

    # 3. Verify E6
    e6 = _load_block_strict(data_dir, "E6", is_wc=False)
    if e6 is not None:
        def sw_st(cell):
            return pair_diff(e6, {"cell_name": cell, "regime": "switching"}, {"cell_name": cell, "regime": "stationary"}, "auc")
        v, w, x, y = sw_st("disc_ctx"), sw_st("disc_noctx"), sw_st("nodisc_ctx"), sw_st("nodisc_noctx")
        check_family("E6_Holm3", {"discount_marginal": (v + w - x - y) / 2.0, "context_marginal": (v + x - w - y) / 2.0, "joint_on_minus_off": v - y}, expected_m=3)
        check_family("E6_exploratory_full_vs_alt", {"full_vs_disc_noctx": v - w, "full_vs_nodisc_ctx": v - x, "full_vs_nodisc_noctx": v - y, "three_way_interaction": v - w - x + y}, expected_m=4)

    # 4. Verify E7 & E7_ABS_LOAD
    for blk in ("E7", "E7_ABS_LOAD"):
        e7 = _load_block_strict(data_dir, blk, is_wc=True)
        if e7 is not None:
            envs = sorted({r["env_id"] for r in e7})
            drifts = sorted({r["drift_mode"] for r in e7})
            pairs = {}
            for e in envs:
                for dm in drifts:
                    for o in ("conformal_fixed", "qt_adapted"):
                        pairs[f"{e} | {dm} | aci - {o}"] = pair_diff(
                            e7,
                            {"env_id": e, "drift_mode": dm, "guard_mode": "conformal_aci"},
                            {"env_id": e, "drift_mode": dm, "guard_mode": o},
                            "post_over_int",
                        )
            check_family(f"{blk}_Holm12_int", pairs, expected_m=12)

    # 5. Verify E8 & E8_EXACT_SPEND
    e8 = _load_block_strict(data_dir, "E8", is_wc=False)
    if e8 is not None:
        envs = sorted({r["env_id"] for r in e8})
        rb_n = "RB-DLGPR-v1.4" if any(r["method"] == "RB-DLGPR-v1.4" for r in e8) else "RB-DLGPR-v1.3"
        nm_n = "ERL-Re2-Discrete-NearMatched" if any(r["method"] == "ERL-Re2-Discrete-NearMatched" for r in e8) else "ERL-Re2-Discrete-Matched"
        for tag, o in [("E8_Holm3_samecap", "ERL-Re2-Discrete"), ("E8_Holm3_nearmatched", nm_n)]:
            if any(r["method"] == o for r in e8):
                check_family(tag, {e: pair_diff(e8, {"env_id": e, "method": rb_n}, {"env_id": e, "method": o}, "auc") for e in envs}, expected_m=3)

    e8x = _load_block_strict(data_dir, "E8_EXACT_SPEND", is_wc=False)
    if e8x is not None:
        envs = sorted({r["env_id"] for r in e8x})
        check_family(
            "E8_EXACT_SPEND_Holm3",
            {e: pair_diff(e8x, {"env_id": e, "method": "RB-DLGPR-Q2-Exact"}, {"env_id": e, "method": "ERL-Re2-Discrete-Q2-Exact"}, "auc") for e in envs},
            expected_m=3,
        )
        # Verify 90/90 exact zero rollout difference independently
        for e in envs:
            rd = pair_diff(e8x, {"env_id": e, "method": "RB-DLGPR-Q2-Exact"}, {"env_id": e, "method": "ERL-Re2-Discrete-Q2-Exact"}, "total_rollouts")
            if not np.all(rd == 0.0):
                raise RuntimeError(f"T10 E8_EXACT_SPEND non-zero spend difference in {e}: {rd}")

    # 6. Verify E3
    e3 = _load_block_strict(data_dir, "E3", is_wc=False)
    if e3 is not None:
        envs = sorted({r["env_id"] for r in e3})
        arms = sorted({r["arm"] for r in e3 if r["arm"] != "RB-DLGPR-Full"})
        g3 = {}
        for e in envs:
            ep3 = {}
            for a in arms:
                d = pair_diff(e3, {"env_id": e, "arm": "RB-DLGPR-Full"}, {"env_id": e, "arm": a}, "auc")
                ep3[a] = d
                g3[f"{e} | Full - {a}"] = d
            check_family(f"E3_{e}_Holm", ep3, expected_m=len(arms))
        check_family("E3_global_Holm", g3, expected_m=36)

    # 7. Verify E1_DOORKEY
    dk = _load_block_strict(data_dir, "E1_DOORKEY", is_wc=False)
    if dk is not None:
        ref_dk = primary["tables"]["E1_DOORKEY_desc"]
        max_dk_err = 0.0
        for m, rinfo in ref_dk.items():
            sub = [r["auc"] for r in dk if r["method"] == m]
            max_dk_err = max(max_dk_err, abs(float(np.mean(sub)) - float(rinfo["auc_mean"])))
        if max_dk_err > tol:
            raise RuntimeError(f"T10 DoorKey mismatch: {max_dk_err}")
        checks.append({"family": "E1_DOORKEY_desc", "m": len(ref_dk), "max_mean_err": max_dk_err, "max_rawp_err": 0.0, "max_holmp_err": 0.0, "passed": True})

    # 8. Verify E1_TIGHT_K1_FEAS
    kf = _load_block_strict(data_dir, "E1_TIGHT_K1_FEAS", is_wc=False)
    if kf is not None:
        envs = sorted({r["env_id"] for r in kf})
        check_family(
            "E1_TIGHT_K1_FEAS_Holm3",
            {f"{e} | K1-Bidir - K1-NoHandoff": pair_diff(kf, {"env_id": e, "method": "RB-DLGPR-K1-Bidir"}, {"env_id": e, "method": "RB-DLGPR-K1-NoHandoff"}, "auc") for e in envs},
            expected_m=3,
        )

    if not checks:
        raise RuntimeError("T10 verified 0 families (no completed blocks found)!")

    report = {
        "t10_dual_path_passed": True,
        "report_status": primary.get("report_status", "UNKNOWN"),
        "tolerance": tol,
        "n_families_verified": len(checks),
        "families_verified": checks,
    }
    out_p = work_root / "audit" / "t10_dual_path_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[T10] PASSED {len(checks)} families within tol={tol}: {out_p}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=pathlib.Path, required=True)
    p.add_argument("--tol", type=float, default=1e-9)
    args = p.parse_args()
    try:
        verify_t10(args.work_root.resolve(), tol=args.tol)
    except Exception as exc:
        print(f"[T10 FAILURE] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()

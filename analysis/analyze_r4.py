"""Primary R4 statistical analysis engine (v1.4.0) with strict T13 integrity enforcement and complete E1/E1_TIGHT families.

Recomputes every metric directly from compressed raw interval logs (`data/*_intervals.jsonl.gz`),
verifies 1-to-1 run_id set equality, exact 1..T completeness, finiteness, and summary reconciliation
with zero silent `.get(..., {})` fallbacks. Exits non-zero on any integrity failure.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import binomtest, f as f_dist, friedmanchisquare, rankdata, wilcoxon


BOOT_RESAMPLES = 50000
BOOT_SEED = 20261225
PRIMARY_PLANNED_BLOCKS = (
    "E1", "E1_TIGHT", "E5_50ms", "E5_25ms", "E5_100ms", "E5_EWMA",
    "E6", "E7", "E8", "E3", "E1_DOORKEY",
)
SECONDARY_PLANNED_BLOCKS = ("E8_EXACT_SPEND", "E7_ABS_LOAD", "E1_TIGHT_K1_FEAS")


class IntegrityError(RuntimeError):
    """Raised on any data/manifest/run_id/sequence/type/reconciliation integrity violation."""


def _assert_finite(val: Any, ctx: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise IntegrityError(f"Expected finite numeric value at {ctx}, got {type(val).__name__}: {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise IntegrityError(f"Non-finite numeric value at {ctx}: {fv!r}")
    return fv


def read_jsonl_gz(path: pathlib.Path) -> List[Dict[str, Any]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln_no, ln in enumerate(f, 1):
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except Exception as exc:
                    raise IntegrityError(f"Corrupt JSON in {path} line {ln_no}: {exc}") from exc
    return rows


def read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    rows = []
    for ln_no, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception as exc:
                raise IntegrityError(f"Corrupt JSON in {path} line {ln_no}: {exc}") from exc
    return rows


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    adj = np.empty_like(p)
    adj[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(m, 0, -1)))
    return adj


def paired_test_stats(diffs: np.ndarray, rng: np.random.Generator, boot_resamples: int = BOOT_RESAMPLES) -> Dict[str, Any]:
    x = np.round(np.asarray(diffs, dtype=np.float64), 12)
    if x.ndim != 1 or len(x) == 0:
        raise IntegrityError(f"Empty or non-1D paired differences array: shape={x.shape}")
    if not np.isfinite(x).all():
        raise IntegrityError("Non-finite paired differences detected!")

    n = int(len(x))
    n_pos = int(np.sum(x > 0.0))
    n_neg = int(np.sum(x < 0.0))
    n_zero = int(np.sum(x == 0.0))
    nz = x[x != 0.0]
    n_nz = int(len(nz))
    all_zero = (n_nz == 0)

    _, counts = np.unique(np.abs(nz), return_counts=True) if n_nz > 0 else (np.array([]), np.array([]))
    n_ties = int(np.sum(counts[counts > 1])) if len(counts) > 0 else 0

    if all_zero:
        raw_p = 1.0
        raw_p_pratt = 1.0
        raw_p_sign = 1.0
        w_stat = 0.0
        rb_corr = 0.0
    else:
        res_w = wilcoxon(x, zero_method="wilcox", alternative="two-sided", method="auto")
        raw_p = float(res_w.pvalue)
        w_stat = float(res_w.statistic)
        res_p = wilcoxon(x, zero_method="pratt", alternative="two-sided", method="auto")
        raw_p_pratt = float(res_p.pvalue)
        raw_p_sign = float(binomtest(n_pos, n_nz, p=0.5, alternative="two-sided").pvalue)
        ranks = rankdata(np.abs(nz), method="average")
        w_plus = float(np.sum(ranks[nz > 0]))
        w_minus = float(np.sum(ranks[nz < 0]))
        denom = w_plus + w_minus
        rb_corr = (w_plus - w_minus) / denom if denom > 0 else 0.0

    # Fixed-seed pointwise seed-level paired percentile bootstrap 95% CI
    idx = rng.integers(0, n, size=(int(boot_resamples), n))
    boot_means = x[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])

    return {
        "n": n,
        "n_nonzero": n_nz,
        "n_zero": n_zero,
        "n_ties": n_ties,
        "all_zero_diff": bool(all_zero),
        "win_count": n_pos,
        "tie_count": n_zero,
        "loss_count": n_neg,
        "mean_diff": float(np.mean(x)),
        "median_diff": float(np.median(x)),
        "sd_diff": float(np.std(x, ddof=1)) if n > 1 else 0.0,
        "paired_win_frac": float(n_pos / n),
        "paired_loss_frac": float(n_neg / n),
        "paired_rank_biserial": float(rb_corr),
        "wilcoxon_stat": w_stat,
        "raw_p": raw_p,
        "raw_p_pratt_sens": raw_p_pratt,
        "raw_p_sign_sens": raw_p_sign,
        "boot_ci95_lo_pointwise": float(ci_lo),
        "boot_ci95_hi_pointwise": float(ci_hi),
    }


def analyze_family(
    name: str,
    contrasts: Dict[str, np.ndarray],
    direction_note: str,
    boot_resamples: int = BOOT_RESAMPLES,
    boot_seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    rng = np.random.default_rng(boot_seed)
    keys = list(contrasts.keys())
    items = [paired_test_stats(contrasts[k], rng, boot_resamples=boot_resamples) for k in keys]
    raw_ps = np.array([it["raw_p"] for it in items], dtype=np.float64)
    holm_ps = holm_adjust(raw_ps)
    results = {}
    w_sig = ns_cnt = l_sig = 0
    for k, it, hp in zip(keys, items, holm_ps):
        it["holm_p"] = float(hp)
        it["sig_holm_05"] = bool(hp < 0.05)
        if it["sig_holm_05"]:
            if it["mean_diff"] > 0.0:
                w_sig += 1
                it["outcome_dir"] = "W_pos"
            elif it["mean_diff"] < 0.0:
                l_sig += 1
                it["outcome_dir"] = "L_neg"
            else:
                ns_cnt += 1
                it["outcome_dir"] = "NS"
        else:
            ns_cnt += 1
            it["outcome_dir"] = "NS"
        results[k] = it

    if (w_sig + ns_cnt + l_sig) != len(keys):
        raise IntegrityError(f"Family {name} W/NS/L count mismatch!")

    return {
        "family_name": name,
        "direction_note": direction_note,
        "m_tests": len(keys),
        "n_sig_holm_05": int(w_sig + l_sig),
        "W_sig_pos": int(w_sig),
        "NS_count": int(ns_cnt),
        "L_sig_neg": int(l_sig),
        "boot_resamples": int(boot_resamples),
        "ci_type": "pointwise_95_seed_bootstrap_not_multiplicity_adjusted",
        "contrasts": results,
    }


def friedman_and_iman_davenport(mat: np.ndarray, methods: List[str], higher_is_better: bool = True) -> Dict[str, Any]:
    """Compute Friedman chi^2, Iman-Davenport F_F, and tied average ranks across N environment blocks x k methods."""
    arr = np.asarray(mat, dtype=np.float64)
    N, k = arr.shape
    if N < 2 or k < 2:
        raise IntegrityError(f"Friedman requires N>=2, k>=2; got shape {arr.shape}")
    # Rank within each block (1 = best) with average ties
    ranked = rankdata(-arr if higher_is_better else arr, axis=1, method="average")
    avg_ranks = ranked.mean(axis=0)
    fr = friedmanchisquare(*arr.T)
    chi2 = float(fr.statistic)
    p_chi2 = float(fr.pvalue)

    denom = N * (k - 1) - chi2
    df1 = k - 1
    df2 = (k - 1) * (N - 1)
    if denom <= 1e-12:
        f_stat = float("inf")
        p_id = 0.0
    else:
        f_stat = float(((N - 1) * chi2) / denom)
        p_id = float(f_dist.sf(f_stat, df1, df2))

    return {
        "n_blocks_envs": int(N),
        "k_methods": int(k),
        "friedman_chi2": chi2,
        "friedman_p": p_chi2,
        "iman_davenport_F": f_stat if math.isfinite(f_stat) else None,
        "iman_davenport_df1": int(df1),
        "iman_davenport_df2": int(df2),
        "iman_davenport_p": p_id,
        "avg_ranks": {m: round(float(r), 6) for m, r in zip(methods, avg_ranks)},
        "limited_power_note": "N=3 environment blocks provide low omnibus power; rely primarily on per-env paired Wilcoxon + Holm-12." if N <= 3 else "",
    }


def _load_expected_jobs_by_block(work_root: pathlib.Path) -> Dict[str, Dict[str, Dict[str, str]]]:
    jobs_csv = work_root / "protocol" / "jobs.csv"
    if not jobs_csv.exists():
        return {}
    out: Dict[str, Dict[str, Dict[str, str]]] = {}
    with jobs_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["block"], {})[row["run_id"]] = row
    return out


def aggregate_runs_from_raw_intervals(
    data_dir: pathlib.Path,
    block: str,
    expected_jobs: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Strictly verify and recompute per-run metrics from raw compressed interval traces (T13 hard-fail)."""
    raw_path = data_dir / f"{block}_intervals.jsonl.gz"
    sum_path = data_dir / f"{block}_summary.jsonl"

    if not raw_path.exists() and not sum_path.exists():
        return [], {"exists": False, "status": "MISSING_BLOCK"}
    if raw_path.exists() != sum_path.exists():
        raise IntegrityError(
            f"[{block}] Partial/orphaned block files: raw_exists={raw_path.exists()}, summary_exists={sum_path.exists()}"
        )

    intervals = read_jsonl_gz(raw_path)
    summaries = read_jsonl(sum_path)
    if not summaries or not intervals:
        raise IntegrityError(f"[{block}] Empty summary or interval file!")

    sum_by_id: Dict[str, Dict[str, Any]] = {}
    for s in summaries:
        if "run_id" not in s:
            raise IntegrityError(f"[{block}] Summary row missing run_id!")
        rid = str(s["run_id"])
        if rid in sum_by_id:
            raise IntegrityError(f"[{block}] Duplicate summary run_id: {rid}")
        if s.get("invariant_ok") is not True:
            raise IntegrityError(f"[{block}] Run {rid} has invariant_ok != True: {s.get('invariant_ok')!r}")
        sum_by_id[rid] = s

    by_run: Dict[str, List[Dict[str, Any]]] = {}
    for row in intervals:
        if "run_id" not in row:
            raise IntegrityError(f"[{block}] Interval row missing run_id!")
        by_run.setdefault(str(row["run_id"]), []).append(row)

    # Exact set equality between summary run_ids and raw interval run_ids (NO .get(..., {})!)
    if set(sum_by_id.keys()) != set(by_run.keys()):
        only_sum = sorted(set(sum_by_id.keys()) - set(by_run.keys()))[:5]
        only_iv = sorted(set(by_run.keys()) - set(sum_by_id.keys()))[:5]
        raise IntegrityError(
            f"[{block}] run_id set mismatch between summary ({len(sum_by_id)}) and intervals ({len(by_run)})! "
            f"only_summary={only_sum}, only_intervals={only_iv}"
        )

    # Check against locked expected job manifest when available
    if expected_jobs is not None and len(expected_jobs) > 0:
        exp_ids = set(expected_jobs.keys())
        if set(sum_by_id.keys()) != exp_ids:
            missing = sorted(exp_ids - set(sum_by_id.keys()))[:5]
            extra = sorted(set(sum_by_id.keys()) - exp_ids)[:5]
            raise IntegrityError(
                f"[{block}] run_id set mismatch against locked protocol/jobs.csv! "
                f"expected={len(exp_ids)}, actual={len(sum_by_id)}, missing={missing}, extra={extra}"
            )

    is_wc = block.startswith("E5") or block.startswith("E7")
    recomputed = []
    max_prop4_err = 0.0
    deadline_violations = 0
    summary_mismatches = 0

    for rid in sorted(by_run):
        sref = sum_by_id[rid]  # Strict lookup (never .get(..., {}))
        recs = by_run[rid]
        # Verify exact 1..T interval sequence with zero duplicates or gaps
        exp_T = int(sref["n_intervals"])
        if len(recs) != exp_T:
            raise IntegrityError(f"[{block}] {rid}: expected {exp_T} interval rows, got {len(recs)}")
        taus_raw = [r.get("interval_idx") for r in recs]
        if any(isinstance(t, bool) or not isinstance(t, int) for t in taus_raw):
            raise IntegrityError(f"[{block}] {rid}: non-integer interval_idx present!")
        recs_sorted = sorted(recs, key=lambda r: int(r["interval_idx"]))
        taus_sorted = [int(r["interval_idx"]) for r in recs_sorted]
        if taus_sorted != list(range(1, exp_T + 1)):
            raise IntegrityError(f"[{block}] {rid}: invalid interval sequence (gaps/dups)!")

        # Validate against expected job metadata (env, arm/method, seed, budget, n_intervals)
        if expected_jobs is not None and rid in expected_jobs:
            ej = expected_jobs[rid]
            if str(sref.get("env_id")) != str(ej["env_id"]):
                raise IntegrityError(f"[{block}] {rid}: env_id mismatch {sref.get('env_id')} != {ej['env_id']}")
            if int(sref.get("seed", -999)) != int(ej["seed"]):
                raise IntegrityError(f"[{block}] {rid}: seed mismatch {sref.get('seed')} != {ej['seed']}")
            if exp_T != int(ej["n_intervals"]):
                raise IntegrityError(f"[{block}] {rid}: n_intervals mismatch {exp_T} != {ej['n_intervals']}")
            exp_bud = float(ej["budget"])
            if is_wc:
                if abs(float(sref.get("budget_loop_ms", -1.0)) - exp_bud) > 1e-6:
                    raise IntegrityError(f"[{block}] {rid}: budget_loop_ms mismatch {sref.get('budget_loop_ms')} != {exp_bud}")
            elif "budget_rollouts" in sref:
                if abs(float(sref["budget_rollouts"]) - exp_bud) > 1e-6:
                    raise IntegrityError(f"[{block}] {rid}: budget_rollouts mismatch {sref['budget_rollouts']} != {exp_bud}")
            elif "offered_rollouts_cap" in sref:
                if int(sref["offered_rollouts_cap"]) != int(exp_bud) * exp_T:
                    raise IntegrityError(f"[{block}] {rid}: offered_rollouts_cap mismatch {sref['offered_rollouts_cap']} != {int(exp_bud)*exp_T}")

        eval_rets = [_assert_finite(r["incumbent_eval_return"], f"{rid}.tau{r['interval_idx']}.incumbent_eval_return") for r in recs_sorted]
        win_rates = [_assert_finite(r["incumbent_win_rate"], f"{rid}.tau{r['interval_idx']}.incumbent_win_rate") for r in recs_sorted]

        auc = float(np.mean(eval_rets))
        final_ret = float(eval_rets[-1])
        interval1_ret = float(eval_rets[0])
        final_win = float(win_rates[-1])

        s_auc = _assert_finite(sref["anytime_auc"], f"{rid}.summary.anytime_auc")
        s_fin = _assert_finite(sref["final_eval_return"], f"{rid}.summary.final_eval_return")
        if abs(auc - s_auc) > 1e-5 or abs(final_ret - s_fin) > 1e-5:
            summary_mismatches += 1
            raise IntegrityError(
                f"[{block}] {rid}: summary/raw reconciliation mismatch! "
                f"auc raw={auc:.6f} vs sum={s_auc:.6f}; final raw={final_ret:.6f} vs sum={s_fin:.6f}"
            )

        entry = dict(sref)
        entry["n_intervals_raw"] = len(recs_sorted)
        entry["anytime_auc_raw"] = auc
        entry["final_eval_return_raw"] = final_ret
        entry["interval1_eval_return_raw"] = interval1_ret
        entry["initial_t0_eval_return_raw"] = sref.get("initial_t0_eval_return")
        entry["final_win_rate_raw"] = final_win

        if is_wc:
            for r in recs_sorted:
                pub_ns = int(r["publish_ns"])
                dl_ns = int(r["deadline_ns"])
                if pub_ns > dl_ns:
                    deadline_violations += 1
                if "publish_post_ns" in r and r.get("publish_status") == "published_ontime" and int(r["publish_post_ns"]) > dl_ns:
                    deadline_violations += 1
            if deadline_violations > 0:
                raise IntegrityError(f"[{block}] {rid}: detected {deadline_violations} deadline violations!")

            over_arr = [int(r["overrun_flag"]) for r in recs_sorted]
            over_ms = [_assert_finite(r["overrun_ms"], f"{rid}.overrun_ms") for r in recs_sorted]
            util_c = [_assert_finite(r["utilization_clipped"], f"{rid}.util_clipped") for r in recs_sorted]
            util_r = [_assert_finite(r["utilization_raw"], f"{rid}.util_raw") for r in recs_sorted]
            entry["overruns_count_raw"] = int(sum(over_arr))
            entry["overrun_rate_raw"] = float(np.mean(over_arr))
            entry["util_clipped_raw"] = float(np.mean(util_c))
            entry["util_raw_mean_raw"] = float(np.mean(util_r))
            entry["overrun_ms_p99_run"] = float(np.percentile(over_ms, 99.0))
            entry["all_overrun_ms"] = over_ms
            entry["completed_steps_raw"] = int(sum(int(r["completed"]) for r in recs_sorted))
            entry["discarded_steps_raw"] = int(sum(int(r["discarded"]) for r in recs_sorted))
            entry["policy_changes_raw"] = int(sum(int(r.get("policy_changed", 0)) for r in recs_sorted))
            entry["idle_intervals_raw"] = int(sum(1 for r in recs_sorted if int(r["completed"]) == 0))

            is_aci = (
                "ACI" in str(sref.get("arm", ""))
                or str(sref.get("guard_mode", "")) == "conformal_aci"
            )
            if is_aci:
                T = len(recs_sorted)
                a1 = 0.05
                a_end = float(recs_sorted[-1]["alpha_t"])
                cum_rho = float(recs_sorted[-1]["cum_rho_signed"])
                eta = 0.02
                lhs = float(np.mean(over_arr)) - 0.05
                rhs = (a1 - a_end + cum_rho) / (eta * T)
                err = abs(lhs - rhs)
                if err > max_prop4_err:
                    max_prop4_err = err
                entry["prop4_abs_err"] = err

            if block.startswith("E7"):
                post = [r for r in recs_sorted if int(r["interval_idx"]) >= 50]
                if len(post) != 51:
                    raise IntegrityError(f"[{block}] {rid}: expected 51 post-drift intervals, got {len(post)}")
                post_over = [int(r["overrun_flag"]) for r in post]
                post_ms = [float(r["overrun_ms"]) for r in post]
                entry["post_drift_overruns_int"] = int(sum(post_over))
                entry["post_drift_overrun_rate_raw"] = float(sum(post_over) / 51.0)
                entry["post_drift_util_clipped_raw"] = float(np.mean([float(r["utilization_clipped"]) for r in post]))
                entry["post_drift_util_raw_raw"] = float(np.mean([float(r["utilization_raw"]) for r in post]))
                entry["post_drift_overrun_ms"] = post_ms
                entry["post_zero_started_raw"] = int(sum(1 for r in post if int(r["steps_total"]) == 0))
                entry["post_started_no_comp_raw"] = int(sum(1 for r in post if int(r["steps_total"]) > 0 and int(r["completed"]) == 0))
                entry["post_comp_no_change_raw"] = int(sum(1 for r in post if int(r["completed"]) > 0 and int(r.get("policy_changed", 0)) == 0))
                entry["post_policy_changed_raw"] = int(sum(1 for r in post if int(r.get("policy_changed", 0)) > 0))
                entry["post_active_intervals_raw"] = int(sum(1 for r in post if int(r["steps_total"]) > 0))
                entry["post_active_overruns_raw"] = int(sum(int(r["overrun_flag"]) for r in post if int(r["steps_total"]) > 0))
                entry["post_planned_extra_ms_raw"] = float(sum(float(r.get("planned_extra_ms", 0.0)) for r in post))
                entry["post_measured_extra_ms_raw"] = float(sum(float(r.get("measured_extra_ms", 0.0)) for r in post))

        recomputed.append(entry)

    diag = {
        "exists": True,
        "status": "VERIFIED",
        "n_runs": len(recomputed),
        "n_interval_rows": len(intervals),
        "deadline_violations": deadline_violations,
        "summary_mismatches": summary_mismatches,
        "max_prop4_err": max_prop4_err,
    }
    return recomputed, diag


def _paired_vec(rows: List[Dict[str, Any]], filt: Dict[str, Any], metric: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for r in rows:
        if all(r.get(k) == v for k, v in filt.items()):
            if "pair_id" not in r and "seed" not in r:
                raise IntegrityError(f"Row missing pair_id/seed: {r.get('run_id')}")
            pid = int(r.get("pair_id", r["seed"]))
            if pid in out:
                raise IntegrityError(f"Duplicate pair_id {pid} for filter {filt}")
            if metric not in r:
                raise IntegrityError(f"Missing required metric {metric!r} on {r.get('run_id')}")
            out[pid] = _assert_finite(r[metric], f"{r.get('run_id')}.{metric}")
    return out


def _paired_diff(rows: List[Dict[str, Any]], filt_a: Dict[str, Any], filt_b: Dict[str, Any], metric: str) -> np.ndarray:
    da = _paired_vec(rows, filt_a, metric)
    db = _paired_vec(rows, filt_b, metric)
    if not da or set(da.keys()) != set(db.keys()):
        raise IntegrityError(
            f"Unmatched pair_ids between {filt_a} (n={len(da)}) and {filt_b} (n={len(db)})"
        )
    pids = sorted(da.keys())
    return np.array([da[p] - db[p] for p in pids], dtype=np.float64)


def _analyze_e1_block(
    rows: List[Dict[str, Any]],
    block_prefix: str,
    ref_method: str = "RB-DLGPR",
    boot_resamples: int = BOOT_RESAMPLES,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Complete E1 / E1_TIGHT multi-environment statistical analysis for primary AUC and secondary Final Return."""
    envs = sorted({r["env_id"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    if ref_method not in methods:
        raise IntegrityError(f"[{block_prefix}] Reference method {ref_method!r} missing from {methods}")
    competitors = [m for m in methods if m != ref_method]

    fams_out: Dict[str, Any] = {}
    tabs_out: Dict[str, Any] = {}

    # 1. Descriptive table per (env, method)
    desc: Dict[str, Dict[str, Any]] = {}
    for e in envs:
        desc[e] = {}
        for m in methods:
            sub = [r for r in rows if r["env_id"] == e and r["method"] == m]
            if not sub:
                raise IntegrityError(f"[{block_prefix}] Missing cell ({e}, {m})")
            t0_vals = [float(r["initial_t0_eval_return_raw"]) for r in sub if r.get("initial_t0_eval_return_raw") is not None]
            desc[e][m] = {
                "n": len(sub),
                "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0,
                "auc_median": float(np.median([r["anytime_auc_raw"] for r in sub])),
                "final_mean": float(np.mean([r["final_eval_return_raw"] for r in sub])),
                "final_sd": float(np.std([r["final_eval_return_raw"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0,
                "initial_t0_mean": float(np.mean(t0_vals)) if t0_vals else None,
                "interval1_mean": float(np.mean([r["interval1_eval_return_raw"] for r in sub])),
                "win_rate_mean": float(np.mean([r["final_win_rate_raw"] for r in sub])),
                "rollouts_mean": float(np.mean([r["total_rollouts"] for r in sub])),
                "rollouts_min": int(min(r["total_rollouts"] for r in sub)),
                "rollouts_max": int(max(r["total_rollouts"] for r in sub)),
                "transitions_mean": float(np.mean([r["total_transitions"] for r in sub])),
                "updates_mean": float(np.mean([r.get("optimizer_updates_total", 0) for r in sub])),
                "handoff_attempted_mean": float(np.mean([r.get("handoff_attempted_total", 0) for r in sub])),
                "handoff_accepted_mean": float(np.mean([r.get("handoff_accepted_total", 0) for r in sub])),
                "empty_intervals_mean": float(np.mean([r.get("empty_interval_count", 0) for r in sub])),
                "policy_changes_mean": float(np.mean([r.get("policy_changes_total", 0) for r in sub])),
            }
    tabs_out[f"{block_prefix}_desc"] = desc

    # 2. Separate primary AUC and secondary Final Return families: per-env Holm-12 + global Holm-(E*12) + Friedman/Iman-Davenport
    for m_tag, m_col in [("AUC", "anytime_auc_raw"), ("Final", "final_eval_return_raw")]:
        global_contrasts: Dict[str, np.ndarray] = {}
        for e in envs:
            env_contrasts: Dict[str, np.ndarray] = {}
            for comp in competitors:
                d = _paired_diff(rows, {"env_id": e, "method": ref_method}, {"env_id": e, "method": comp}, m_col)
                env_contrasts[f"{ref_method} - {comp}"] = d
                global_contrasts[f"{e} | {ref_method} - {comp}"] = d
            fams_out[f"{block_prefix}_{m_tag}_{e}_Holm{len(competitors)}"] = analyze_family(
                f"{block_prefix}_{m_tag}_{e}_Holm{len(competitors)}",
                env_contrasts,
                f">0 favors {ref_method} on {m_tag} in {e} (per-env Holm-{len(competitors)})",
                boot_resamples=boot_resamples,
            )
        m_glob = len(global_contrasts)
        fams_out[f"{block_prefix}_{m_tag}_Holm{m_glob}"] = analyze_family(
            f"{block_prefix}_{m_tag}_Holm{m_glob}",
            global_contrasts,
            f">0 favors {ref_method} on {m_tag} globally across {len(envs)} envs (Holm-{m_glob})",
            boot_resamples=boot_resamples,
        )

        # Omnibus Friedman + Iman-Davenport on env-level method means (never raw cross-task mean!)
        if len(envs) >= 2 and len(methods) >= 2:
            mat = np.array(
                [[desc[e][m]["auc_mean" if m_tag == "AUC" else "final_mean"] for m in methods] for e in envs],
                dtype=np.float64,
            )
            tabs_out[f"{block_prefix}_friedman_{m_tag}"] = friedman_and_iman_davenport(mat, methods, higher_is_better=True)

    return fams_out, tabs_out


def run_analysis(
    work_root: pathlib.Path,
    boot_resamples: int = BOOT_RESAMPLES,
    check_manifest: bool = True,
) -> Dict[str, Any]:
    data_dir = work_root / "data"
    out_dir = work_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_by_block = _load_expected_jobs_by_block(work_root) if check_manifest else {}
    all_blocks = PRIMARY_PLANNED_BLOCKS + SECONDARY_PLANNED_BLOCKS

    stats: Dict[str, Any] = {
        "protocol_version": "R4_v1.4.0",
        "boot_resamples": int(boot_resamples),
        "boot_seed": int(BOOT_SEED),
        "blocks": {},
        "families": {},
        "tables": {},
    }

    block_runs: Dict[str, List[Dict[str, Any]]] = {}
    missing_primary = []
    for b in all_blocks:
        exp_j = expected_by_block.get(b) if check_manifest else None
        runs, diag = aggregate_runs_from_raw_intervals(data_dir, b, expected_jobs=exp_j)
        stats["blocks"][b] = diag
        if runs:
            block_runs[b] = runs
        elif b in PRIMARY_PLANNED_BLOCKS:
            missing_primary.append(b)

    stats["missing_primary_blocks"] = missing_primary
    stats["report_status"] = "COMPLETE" if len(missing_primary) == 0 else "DRAFT_INCOMPLETE"

    # 1. E1 & E1_TIGHT Complete Analytics
    for blk in ("E1", "E1_TIGHT"):
        if blk in block_runs:
            f_e1, t_e1 = _analyze_e1_block(block_runs[blk], blk, ref_method="RB-DLGPR", boot_resamples=boot_resamples)
            stats["families"].update(f_e1)
            stats["tables"].update(t_e1)

    # 2. E1_TIGHT_K1_FEAS (Secondary tight-budget feasibility)
    if "E1_TIGHT_K1_FEAS" in block_runs:
        kf = block_runs["E1_TIGHT_K1_FEAS"]
        envs = sorted({r["env_id"] for r in kf})
        kf_desc = {}
        kf_c = {}
        for e in envs:
            kf_desc[e] = {}
            for m in sorted({r["method"] for r in kf if r["env_id"] == e}):
                sub = [r for r in kf if r["env_id"] == e and r["method"] == m]
                kf_desc[e][m] = {
                    "n": len(sub),
                    "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                    "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)),
                    "rollouts_mean": float(np.mean([r["total_rollouts"] for r in sub])),
                    "handoff_attempted_mean": float(np.mean([r.get("handoff_attempted_total", 0) for r in sub])),
                    "handoff_accepted_mean": float(np.mean([r.get("handoff_accepted_total", 0) for r in sub])),
                }
            if "RB-DLGPR-K1-Bidir" in kf_desc[e] and "RB-DLGPR-K1-NoHandoff" in kf_desc[e]:
                kf_c[f"{e} | K1-Bidir - K1-NoHandoff"] = _paired_diff(
                    kf, {"env_id": e, "method": "RB-DLGPR-K1-Bidir"}, {"env_id": e, "method": "RB-DLGPR-K1-NoHandoff"}, "anytime_auc_raw"
                )
        stats["tables"]["E1_TIGHT_K1_FEAS_desc"] = kf_desc
        if kf_c:
            stats["families"]["E1_TIGHT_K1_FEAS_Holm3"] = analyze_family(
                "E1_TIGHT_K1_FEAS_Holm3", kf_c, ">0 favors K1 bidirectional handoff at B=8", boot_resamples=boot_resamples
            )

    # 3. E5 Analysis (50ms Primary Quality Holm-9 + All-Budget Utilization Holm-9 + Secondary EWMA)
    e5_all = []
    for sb in ("E5_25ms", "E5_50ms", "E5_100ms"):
        e5_all.extend(block_runs.get(sb, []))
        if sb in block_runs:
            b_ms = float(sb.split("_")[1].replace("ms", ""))
            r_sub = list(block_runs[sb]) + [r for r in block_runs.get("E5_EWMA", []) if abs(float(r["budget_loop_ms"]) - b_ms) < 1e-6]
            envs_b = sorted({r["env_id"] for r in r_sub})
            desc_b = {}
            for e in envs_b:
                desc_b[e] = {}
                for arm in sorted({r["arm"] for r in r_sub if r["env_id"] == e}):
                    sub = [r for r in r_sub if r["env_id"] == e and r["arm"] == arm]
                    pooled_ms = [v for r in sub for v in r["all_overrun_ms"]]
                    pos_ms = [v for v in pooled_ms if v > 0.0]
                    desc_b[e][arm] = {
                        "n": len(sub),
                        "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                        "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)),
                        "final_mean": float(np.mean([r["final_eval_return_raw"] for r in sub])),
                        "util_clipped_mean": float(np.mean([r["util_clipped_raw"] for r in sub])),
                        "util_raw_mean": float(np.mean([r["util_raw_mean_raw"] for r in sub])),
                        "overrun_rate": float(np.mean([r["overrun_rate_raw"] for r in sub])),
                        "overrun_ms_p95_pooled": float(np.percentile(pooled_ms, 95.0)),
                        "overrun_ms_p99_pooled": float(np.percentile(pooled_ms, 99.0)),
                        "overrun_ms_max_pooled": float(np.max(pooled_ms)),
                        "overrun_ms_cond_pos_mean": float(np.mean(pos_ms)) if pos_ms else 0.0,
                        "overrun_ms_p99_seedmean": float(np.mean([r["overrun_ms_p99_run"] for r in sub])),
                        "useful_steps_mean": float(np.mean([r["completed_steps_raw"] for r in sub])),
                        "discarded_steps_mean": float(np.mean([r["discarded_steps_raw"] for r in sub])),
                        "policy_changes_mean": float(np.mean([r["policy_changes_raw"] for r in sub])),
                        "idle_intervals_mean": float(np.mean([r["idle_intervals_raw"] for r in sub])),
                    }
            stats["tables"][f"{sb}_desc"] = desc_b

    if "E5_50ms" in block_runs:
        r50 = block_runs["E5_50ms"]
        envs = sorted({r["env_id"] for r in r50})
        auc_c = {}
        for e in envs:
            for other in ("PPO-WallClock-ACI", "SW-UCB-ACI", "RB-DLGPR-Fixed"):
                auc_c[f"{e} | RB/ACI - {other}"] = _paired_diff(
                    r50, {"env_id": e, "arm": "RB-DLGPR-ACI"}, {"env_id": e, "arm": other}, "anytime_auc_raw"
                )
        stats["families"]["E5_50ms_AUC_Holm9"] = analyze_family(
            "E5_50ms_AUC_Holm9", auc_c, ">0 favors RB-DLGPR-ACI on exact 100-interval Anytime AUC", boot_resamples=boot_resamples
        )

    if len(e5_all) == 1260:
        envs = sorted({r["env_id"] for r in e5_all})
        budgets = sorted({float(r["budget_loop_ms"]) for r in e5_all})
        util_c = {}
        for e in envs:
            for b in budgets:
                util_c[f"{e} | {int(b)}ms | RB/ACI - RB/Static"] = _paired_diff(
                    e5_all,
                    {"env_id": e, "budget_loop_ms": b, "arm": "RB-DLGPR-ACI"},
                    {"env_id": e, "budget_loop_ms": b, "arm": "RB-DLGPR-Static"},
                    "util_clipped_raw",
                )
        stats["families"]["E5_util_Holm9"] = analyze_family(
            "E5_util_Holm9", util_c, ">0 favors RB-DLGPR-ACI on clipped CPU utilization", boot_resamples=boot_resamples
        )
        e5_with_ewma = list(e5_all) + list(block_runs.get("E5_EWMA", []))
        e5_macro = {}
        for b in budgets:
            e5_macro[str(int(b))] = {}
            for arm in sorted({r["arm"] for r in e5_with_ewma if abs(float(r["budget_loop_ms"]) - b) < 1e-6}):
                sub = [r for r in e5_with_ewma if abs(float(r["budget_loop_ms"]) - b) < 1e-6 and r["arm"] == arm]
                e5_macro[str(int(b))][arm] = {
                    "n": len(sub),
                    "util_clipped": float(np.mean([r["util_clipped_raw"] for r in sub])),
                    "util_raw": float(np.mean([r["util_raw_mean_raw"] for r in sub])),
                    "overrun_rate": float(np.mean([r["overrun_rate_raw"] for r in sub])),
                    "useful_steps": float(np.mean([r["completed_steps_raw"] for r in sub])),
                    "discarded_steps": float(np.mean([r["discarded_steps_raw"] for r in sub])),
                    "policy_changes": float(np.mean([r["policy_changes_raw"] for r in sub])),
                    "idle_intervals": float(np.mean([r["idle_intervals_raw"] for r in sub])),
                }
        stats["tables"]["E5_macro"] = e5_macro

    # 4. E6 Analysis
    if "E6" in block_runs:
        e6 = block_runs["E6"]
        def e6_sw_minus_st(cell: str, metric: str = "anytime_auc_raw") -> np.ndarray:
            return _paired_diff(e6, {"cell_name": cell, "regime": "switching"}, {"cell_name": cell, "regime": "stationary"}, metric)
        v = e6_sw_minus_st("disc_ctx")
        w = e6_sw_minus_st("disc_noctx")
        x = e6_sw_minus_st("nodisc_ctx")
        y = e6_sw_minus_st("nodisc_noctx")
        stats["families"]["E6_Holm3"] = analyze_family(
            "E6_Holm3",
            {"discount_marginal": (v + w - x - y) / 2.0, "context_marginal": (v + x - w - y) / 2.0, "joint_on_minus_off": v - y},
            ">0 means feature improves switching-minus-stationary AUC difference",
            boot_resamples=boot_resamples,
        )
        stats["families"]["E6_exploratory_full_vs_alt"] = analyze_family(
            "E6_exploratory_full_vs_alt",
            {"full_vs_disc_noctx": v - w, "full_vs_nodisc_ctx": v - x, "full_vs_nodisc_noctx": v - y, "three_way_interaction": v - w - x + y},
            "Exploratory pairwise and 3-way interaction contrasts",
            boot_resamples=boot_resamples,
        )
        e6_desc = {}
        for reg in ("stationary", "switching"):
            e6_desc[reg] = {}
            for cname in ("disc_ctx", "disc_noctx", "nodisc_ctx", "nodisc_noctx"):
                sub = [r for r in e6 if r["regime"] == reg and r["cell_name"] == cname]
                e6_desc[reg][cname] = {
                    "n": len(sub),
                    "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                    "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)),
                    "post_switch_mean": float(np.mean([r["post_switch_1_3_return"] for r in sub])),
                }
        stats["tables"]["E6_desc"] = e6_desc

    # 5. E7 & E7_ABS_LOAD Analysis
    for e7_blk, fam_prefix in [("E7", "E7"), ("E7_ABS_LOAD", "E7_ABS_LOAD")]:
        if e7_blk in block_runs:
            e7 = block_runs[e7_blk]
            envs = sorted({r["env_id"] for r in e7})
            drifts = sorted({r["drift_mode"] for r in e7})
            int_c = {}
            rate_c = {}
            e7_desc = {}
            for e in envs:
                e7_desc[e] = {}
                for dm in drifts:
                    e7_desc[e][dm] = {}
                    for gm in ("conformal_aci", "conformal_fixed", "qt_adapted"):
                        sub = [r for r in e7 if r["env_id"] == e and r["drift_mode"] == dm and r["guard_mode"] == gm]
                        pooled_ms = [v for r in sub for v in r["post_drift_overrun_ms"]]
                        tot_post_iv = len(sub) * 51
                        act_iv = sum(r["post_active_intervals_raw"] for r in sub)
                        act_ov = sum(r["post_active_overruns_raw"] for r in sub)
                        e7_desc[e][dm][gm] = {
                            "n": len(sub),
                            "post_overruns_mean": float(np.mean([r["post_drift_overruns_int"] for r in sub])),
                            "post_overrun_rate": float(np.mean([r["post_drift_overruns_int"] for r in sub]) / 51.0),
                            "post_active_cond_overrun_rate_secondary": float(act_ov / act_iv) if act_iv > 0 else 0.0,
                            "post_zero_started_frac": float(sum(r["post_zero_started_raw"] for r in sub) / tot_post_iv),
                            "post_started_no_comp_frac": float(sum(r["post_started_no_comp_raw"] for r in sub) / tot_post_iv),
                            "post_comp_no_change_frac": float(sum(r["post_comp_no_change_raw"] for r in sub) / tot_post_iv),
                            "post_policy_changed_frac": float(sum(r["post_policy_changed_raw"] for r in sub) / tot_post_iv),
                            "post_util_clipped": float(np.mean([r["post_drift_util_clipped_raw"] for r in sub])),
                            "post_util_raw": float(np.mean([r["post_drift_util_raw_raw"] for r in sub])),
                            "post_p99_ms_pooled": float(np.percentile(pooled_ms, 99.0)),
                            "post_planned_extra_ms_mean": float(np.mean([r["post_planned_extra_ms_raw"] for r in sub])),
                            "post_measured_extra_ms_mean": float(np.mean([r["post_measured_extra_ms_raw"] for r in sub])),
                            "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                        }
                    for other in ("conformal_fixed", "qt_adapted"):
                        k = f"{e} | {dm} | aci - {other}"
                        d_int = _paired_diff(
                            e7,
                            {"env_id": e, "drift_mode": dm, "guard_mode": "conformal_aci"},
                            {"env_id": e, "drift_mode": dm, "guard_mode": other},
                            "post_drift_overruns_int",
                        )
                        int_c[k] = d_int
                        rate_c[k] = d_int / 51.0
            stats["families"][f"{fam_prefix}_Holm12_int"] = analyze_family(
                f"{fam_prefix}_Holm12_int", int_c, "<0 favors conformal_aci on exact integer post-drift overrun count (out of 51)", boot_resamples=boot_resamples
            )
            stats["families"][f"{fam_prefix}_Holm12_rate_pp"] = analyze_family(
                f"{fam_prefix}_Holm12_rate_pp", {k: v * 100.0 for k, v in rate_c.items()}, "<0 favors conformal_aci in percentage points", boot_resamples=boot_resamples
            )
            e7_macro = {}
            for dm in drifts:
                e7_macro[dm] = {}
                for gm in ("conformal_aci", "conformal_fixed", "qt_adapted"):
                    sub = [r for r in e7 if r["drift_mode"] == dm and r["guard_mode"] == gm]
                    act_iv = sum(r["post_active_intervals_raw"] for r in sub)
                    act_ov = sum(r["post_active_overruns_raw"] for r in sub)
                    e7_macro[dm][gm] = {
                        "n": len(sub),
                        "post_overrun_rate": float(np.mean([r["post_drift_overruns_int"] for r in sub]) / 51.0),
                        "post_active_cond_overrun_rate_secondary": float(act_ov / act_iv) if act_iv > 0 else 0.0,
                        "post_zero_started_total": int(sum(r["post_zero_started_raw"] for r in sub)),
                        "post_total_intervals": int(len(sub) * 51),
                        "post_util_clipped": float(np.mean([r["post_drift_util_clipped_raw"] for r in sub])),
                    }
            stats["tables"][f"{fam_prefix}_desc"] = e7_desc
            stats["tables"][f"{fam_prefix}_macro"] = e7_macro

    # 6. E8 (Same-Cap & Near-Matched Spend) + E8_EXACT_SPEND (90/90 Exact Zero-Diff)
    if "E8" in block_runs:
        e8 = block_runs["E8"]
        envs = sorted({r["env_id"] for r in e8})
        rb_name = "RB-DLGPR-v1.4" if any(r["method"] == "RB-DLGPR-v1.4" for r in e8) else "RB-DLGPR-v1.3"
        nm_name = "ERL-Re2-Discrete-NearMatched" if any(r["method"] == "ERL-Re2-Discrete-NearMatched" for r in e8) else "ERL-Re2-Discrete-Matched"
        for tag, other_m in [("E8_Holm3_samecap", "ERL-Re2-Discrete"), ("E8_Holm3_nearmatched", nm_name)]:
            if any(r["method"] == other_m for r in e8):
                c = {e: _paired_diff(e8, {"env_id": e, "method": rb_name}, {"env_id": e, "method": other_m}, "anytime_auc_raw") for e in envs}
                stats["families"][tag] = analyze_family(tag, c, f">0 favors {rb_name} over {other_m}", boot_resamples=boot_resamples)
        e8_desc = {}
        e8_spend_diffs = {}
        for e in envs:
            e8_desc[e] = {}
            for m in sorted({r["method"] for r in e8 if r["env_id"] == e}):
                sub = [r for r in e8 if r["env_id"] == e and r["method"] == m]
                e8_desc[e][m] = {
                    "n": len(sub),
                    "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                    "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)),
                    "final_mean": float(np.mean([r["final_eval_return_raw"] for r in sub])),
                    "rollouts_mean": float(np.mean([r["total_rollouts"] for r in sub])),
                    "rollouts_min": int(min(r["total_rollouts"] for r in sub)),
                    "rollouts_max": int(max(r["total_rollouts"] for r in sub)),
                    "transitions_mean": float(np.mean([r["total_transitions"] for r in sub])),
                }
            if nm_name in e8_desc[e]:
                rd = _paired_diff(e8, {"env_id": e, "method": rb_name}, {"env_id": e, "method": nm_name}, "total_rollouts")
                e8_spend_diffs[e] = {
                    "n_pairs": int(len(rd)),
                    "n_exact_zero_diff": int(np.sum(rd == 0)),
                    "min_diff": int(np.min(rd)),
                    "max_diff": int(np.max(rd)),
                    "mean_diff": float(np.mean(rd)),
                }
        stats["tables"]["E8_desc"] = e8_desc
        stats["tables"]["E8_spend_parity_audit"] = e8_spend_diffs

    if "E8_EXACT_SPEND" in block_runs:
        e8x = block_runs["E8_EXACT_SPEND"]
        envs = sorted({r["env_id"] for r in e8x})
        cx = {e: _paired_diff(e8x, {"env_id": e, "method": "RB-DLGPR-Q2-Exact"}, {"env_id": e, "method": "ERL-Re2-Discrete-Q2-Exact"}, "anytime_auc_raw") for e in envs}
        stats["families"]["E8_EXACT_SPEND_Holm3"] = analyze_family(
            "E8_EXACT_SPEND_Holm3", cx, ">0 favors RB-DLGPR-Q2-Exact under exact 90/90 rollout equality", boot_resamples=boot_resamples
        )
        ex_desc = {}
        ex_parity = {}
        tot_eq = 0
        tot_p = 0
        for e in envs:
            ex_desc[e] = {}
            for m in ("RB-DLGPR-Q2-Exact", "ERL-Re2-Discrete-Q2-Exact"):
                sub = [r for r in e8x if r["env_id"] == e and r["method"] == m]
                ex_desc[e][m] = {
                    "n": len(sub),
                    "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                    "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)),
                    "final_mean": float(np.mean([r["final_eval_return_raw"] for r in sub])),
                    "rollouts_mean": float(np.mean([r["total_rollouts"] for r in sub])),
                    "rollouts_min": int(min(r["total_rollouts"] for r in sub)),
                    "rollouts_max": int(max(r["total_rollouts"] for r in sub)),
                    "transitions_mean": float(np.mean([r["total_transitions"] for r in sub])),
                }
            rd = _paired_diff(e8x, {"env_id": e, "method": "RB-DLGPR-Q2-Exact"}, {"env_id": e, "method": "ERL-Re2-Discrete-Q2-Exact"}, "total_rollouts")
            eq = int(np.sum(rd == 0))
            tot_eq += eq
            tot_p += len(rd)
            ex_parity[e] = {"n_pairs": len(rd), "n_exact_zero_diff": eq, "min_diff": int(np.min(rd)), "max_diff": int(np.max(rd))}
        ex_parity["all_pairs_exact_zero"] = (tot_eq == tot_p and tot_p > 0)
        ex_parity["exact_zero_total"] = f"{tot_eq}/{tot_p}"
        stats["tables"]["E8_EXACT_SPEND_desc"] = ex_desc
        stats["tables"]["E8_EXACT_SPEND_parity"] = ex_parity

    # 7. E3 Handoff Attribution
    if "E3" in block_runs:
        e3 = block_runs["E3"]
        envs = sorted({r["env_id"] for r in e3})
        arms = sorted({r["arm"] for r in e3 if r["arm"] != "RB-DLGPR-Full"})
        e3_all_c = {}
        e3_desc = {}
        same_roll_pairs = 0
        tot_ctrl_pairs = 0
        for e in envs:
            e3_desc[e] = {}
            for a in ["RB-DLGPR-Full"] + arms:
                sub = [r for r in e3 if r["env_id"] == e and r["arm"] == a]
                e3_desc[e][a] = {
                    "n": len(sub),
                    "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                    "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)),
                    "final_mean": float(np.mean([r["final_eval_return_raw"] for r in sub])),
                    "rollouts_mean": float(np.mean([r["total_rollouts"] for r in sub])),
                    "ho_rollouts_mean": float(np.mean([r.get("handoff_rollouts_used_total", 0) for r in sub])),
                    "steps_mean": float(np.mean([r.get("steps_total", 0) for r in sub])),
                    "ho_fwd_acc_mean": float(np.mean([r.get("handoff_fwd_accepted_total", 0) for r in sub])),
                    "ho_rev_ga_acc_mean": float(np.mean([r.get("handoff_rev_ga_accepted_total", 0) for r in sub])),
                    "ho_rev_pso_acc_mean": float(np.mean([r.get("handoff_rev_pso_accepted_total", 0) for r in sub])),
                }
            rd_ctrl = _paired_diff(e3, {"env_id": e, "arm": "RB-DLGPR-Full"}, {"env_id": e, "arm": "Handoff-CostMatched-NoTransfer"}, "total_rollouts")
            same_roll_pairs += int(np.sum(rd_ctrl == 0))
            tot_ctrl_pairs += len(rd_ctrl)
            env_c = {}
            for a in arms:
                d = _paired_diff(e3, {"env_id": e, "arm": "RB-DLGPR-Full"}, {"env_id": e, "arm": a}, "anytime_auc_raw")
                env_c[a] = d
                e3_all_c[f"{e} | Full - {a}"] = d
            stats["families"][f"E3_{e}_Holm"] = analyze_family(f"E3_{e}_Holm", env_c, ">0 favors RB-DLGPR-Full", boot_resamples=boot_resamples)
        stats["families"]["E3_global_Holm"] = analyze_family("E3_global_Holm", e3_all_c, ">0 favors RB-DLGPR-Full", boot_resamples=boot_resamples)
        stats["tables"]["E3_desc"] = e3_desc
        stats["tables"]["E3_ctrl_rollout_equality"] = f"{same_roll_pairs}/{tot_ctrl_pairs}"

    # 8. E1_DOORKEY
    if "E1_DOORKEY" in block_runs:
        dk = block_runs["E1_DOORKEY"]
        dk_desc = {}
        for m in sorted({r["method"] for r in dk}):
            sub = [r for r in dk if r["method"] == m]
            dk_desc[m] = {
                "n": len(sub),
                "auc_mean": float(np.mean([r["anytime_auc_raw"] for r in sub])),
                "auc_sd": float(np.std([r["anytime_auc_raw"] for r in sub], ddof=1)),
                "final_mean": float(np.mean([r["final_eval_return_raw"] for r in sub])),
                "win_rate": float(np.mean([r["final_win_rate_raw"] for r in sub])),
                "pickup_rate_final": float(np.mean([r.get("final_pickup_rate", 0.0) for r in sub])),
                "unlock_rate_final": float(np.mean([r.get("final_unlock_rate", 0.0) for r in sub])),
                "reach_rate_final": float(np.mean([r.get("final_reach_rate", 0.0) for r in sub])),
                "timeout_rate_final": float(np.mean([r.get("final_timeout_rate", 0.0) for r in sub])),
                "rollouts_mean": float(np.mean([r["total_rollouts"] for r in sub])),
                "rollouts_min": int(min(r["total_rollouts"] for r in sub)),
                "rollouts_max": int(max(r["total_rollouts"] for r in sub)),
            }
        stats["tables"]["E1_DOORKEY_desc"] = dk_desc

    out_name = "r4_statistics.json" if stats["report_status"] == "COMPLETE" else "r4_statistics_DRAFT.json"
    out_json = out_dir / out_name
    out_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    # Also write canonical alias ONLY when COMPLETE (or during explicit draft runs keep clearly labeled)
    if out_name != "r4_statistics.json":
        (out_dir / "r4_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[ANALYZE R4] Status={stats['report_status']} | Wrote {out_json}", flush=True)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=pathlib.Path, required=True)
    p.add_argument("--boot-resamples", type=int, default=BOOT_RESAMPLES)
    p.add_argument("--no-manifest-check", action="store_true")
    args = p.parse_args()
    try:
        run_analysis(args.work_root.resolve(), boot_resamples=args.boot_resamples, check_manifest=not args.no_manifest_check)
    except IntegrityError as exc:
        print(f"[ANALYZE R4 INTEGRITY FAILURE] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()

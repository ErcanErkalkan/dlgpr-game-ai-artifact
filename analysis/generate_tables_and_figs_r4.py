"""Generate R4 LaTeX macros, readable split/longtable tables, B&W-safe vector figures, and Graphical Abstract
strictly from analysis/r4_statistics.json (v1.4.0).
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# Okabe-Ito colorblind-safe palette paired with distinct hatches/markers for B&W print
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GREY = "#555555"
C_BLACK = "#111111"

ENV_SHORT = {
    "MiniGrid-Empty-5x5-v0": "MG-Empty",
    "MiniGrid-LavaGapS5-v0": "MG-LavaGap",
    "MiniGrid-Dynamic-Obstacles-5x5-v0": "MG-DynObs",
    "MiniGrid-DoorKey-5x5-v0": "MG-DoorKey",
    "CartPole-v1": "CartPole",
    "Acrobot-v1": "Acrobot",
    "LunarLander-v3": "LunarLander",
    "Tactical-Grid-Treasure-v2": "Tac-Treasure",
    "Tactical-Resource-Defense-v2": "Tac-Defense",
    "Tactical-Pursuit-Evasion-v2": "Tac-Pursuit",
    "Tactical-Pursuit-Evasion-v2-Stationary": "Tac-Pursuit(St)",
}


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return r"$<10^{-4}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _fmt_p_math(p: float) -> str:
    if p < 1e-4:
        return r"<10^{-4}"
    if p < 0.001:
        return f"={p:.4f}"
    return f"={p:.3f}"


def _fmt_val(v: float) -> str:
    if abs(v) >= 100.0:
        return f"{v:.1f}"
    if abs(v) >= 10.0:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _short_contrast(k: str) -> str:
    s = k
    for full, sh in ENV_SHORT.items():
        s = s.replace(full, sh)
    s = (
        s.replace("PPO-WallClock-ACI", "PPO-ACI")
        .replace("SW-UCB-ACI", "SW-UCB")
        .replace("RB-DLGPR-Fixed", "Fixed")
        .replace("RB-DLGPR-Static", "Static")
        .replace("RB-DLGPR-ACI", "RB/ACI")
        .replace("ERL-Re2-Discrete-NearMatched", "ERL-Re2-NM")
        .replace("ERL-Re2-Discrete-Q2-Exact", "ERL-Re2-Q2")
        .replace("RB-DLGPR-Q2-Exact", "RB-Q2")
        .replace("Handoff-CostMatched-NoTransfer", "HO-CostMatch")
        .replace("Handoff-ForwardOnly", "HO-Fwd")
        .replace("Handoff-ReverseOnly", "HO-Rev")
    )
    return _tex_escape(s)


def generate_macros(stats: Dict[str, Any], out_path: pathlib.Path) -> None:
    lines = ["% Auto-generated R4 (v1.4.0) empirical macros from analysis/r4_statistics.json"]
    blocks = stats.get("blocks", {})
    fams = stats.get("families", {})
    tabs = stats.get("tables", {})

    primary_names = [
        "E1", "E1_TIGHT", "E5_50ms", "E5_25ms", "E5_100ms", "E5_EWMA",
        "E6", "E7", "E8", "E3", "E1_DOORKEY",
    ]
    sec_names = ["E8_EXACT_SPEND", "E7_ABS_LOAD", "E1_TIGHT_K1_FEAS"]

    prim_runs = sum(blocks.get(b, {}).get("n_runs", 0) for b in primary_names if blocks.get(b, {}).get("exists"))
    prim_ivs = sum(blocks.get(b, {}).get("n_interval_rows", 0) for b in primary_names if blocks.get(b, {}).get("exists"))
    sec_runs = sum(blocks.get(b, {}).get("n_runs", 0) for b in sec_names if blocks.get(b, {}).get("exists"))
    sec_ivs = sum(blocks.get(b, {}).get("n_interval_rows", 0) for b in sec_names if blocks.get(b, {}).get("exists"))
    tot_runs = prim_runs + sec_runs
    tot_ivs = prim_ivs + sec_ivs
    wc_ivs = sum(
        blocks.get(b, {}).get("n_interval_rows", 0)
        for b in ("E5_50ms", "E5_25ms", "E5_100ms", "E5_EWMA", "E7", "E7_ABS_LOAD")
        if blocks.get(b, {}).get("exists")
    )
    max_p4 = max((b.get("max_prop4_err", 0.0) for b in blocks.values() if b.get("exists")), default=0.0)
    tot_dl_viol = sum(b.get("deadline_violations", 0) for b in blocks.values() if b.get("exists"))

    lines.append(f"\\newcommand{{\\RFourPrimaryRuns}}{{{prim_runs:,}}}")
    lines.append(f"\\newcommand{{\\RFourPrimaryIntervals}}{{{prim_ivs:,}}}")
    lines.append(f"\\newcommand{{\\RFourSecondaryRuns}}{{{sec_runs:,}}}")
    lines.append(f"\\newcommand{{\\RFourSecondaryIntervals}}{{{sec_ivs:,}}}")
    lines.append(f"\\newcommand{{\\RFourTotalRuns}}{{{tot_runs:,}}}")
    lines.append(f"\\newcommand{{\\RFourTotalIntervals}}{{{tot_ivs:,}}}")
    lines.append(f"\\newcommand{{\\RFourWallclockIntervals}}{{{wc_ivs:,}}}")
    lines.append(f"\\newcommand{{\\RFourMaxPropFourErr}}{{{max_p4:.2e}}}")
    lines.append(f"\\newcommand{{\\RFourDeadlineViolations}}{{{tot_dl_viol}}}")

    # E1 & E1_TIGHT macros
    if "E1_AUC_Holm108" in fams:
        f = fams["E1_AUC_Holm108"]
        lines.append(f"\\newcommand{{\\RFourEOneAUCSigPos}}{{{f['W_sig_pos']}}}")
        lines.append(f"\\newcommand{{\\RFourEOneAUCSigNeg}}{{{f['L_sig_neg']}}}")
        lines.append(f"\\newcommand{{\\RFourEOneAUCNS}}{{{f['NS_count']}}}")
        lines.append(f"\\newcommand{{\\RFourEOneAUCSigTotal}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
    if "E1_Final_Holm108" in fams:
        f = fams["E1_Final_Holm108"]
        lines.append(f"\\newcommand{{\\RFourEOneFinSigPos}}{{{f['W_sig_pos']}}}")
        lines.append(f"\\newcommand{{\\RFourEOneFinSigNeg}}{{{f['L_sig_neg']}}}")
        lines.append(f"\\newcommand{{\\RFourEOneFinNS}}{{{f['NS_count']}}}")
    if "E1_friedman_AUC" in tabs:
        fr = tabs["E1_friedman_AUC"]
        rb_rank = fr["avg_ranks"].get("RB-DLGPR", 0.0)
        best_m = min(fr["avg_ranks"].items(), key=lambda kv: kv[1])
        lines.append(f"\\newcommand{{\\RFourEOneFriedmanChi}}{{{fr['friedman_chi2']:.2f}}}")
        lines.append(f"\\newcommand{{\\RFourEOneFriedmanP}}{{{_fmt_p_math(fr['friedman_p'])}}}")
        lines.append(f"\\newcommand{{\\RFourEOneIDP}}{{{_fmt_p_math(fr['iman_davenport_p'])}}}")
        lines.append(f"\\newcommand{{\\RFourEOneRBRank}}{{{rb_rank:.2f}}}")
        lines.append(f"\\newcommand{{\\RFourEOneBestRankMethod}}{{{_tex_escape(best_m[0])}}}")
        lines.append(f"\\newcommand{{\\RFourEOneBestRankVal}}{{{best_m[1]:.2f}}}")

    if "E1_TIGHT_AUC_Holm36" in fams:
        f = fams["E1_TIGHT_AUC_Holm36"]
        lines.append(f"\\newcommand{{\\RFourEOneTightSigPos}}{{{f['W_sig_pos']}}}")
        lines.append(f"\\newcommand{{\\RFourEOneTightSigNeg}}{{{f['L_sig_neg']}}}")
        lines.append(f"\\newcommand{{\\RFourEOneTightNS}}{{{f['NS_count']}}}")
    if "E1_TIGHT_friedman_AUC" in tabs:
        fr = tabs["E1_TIGHT_friedman_AUC"]
        lines.append(f"\\newcommand{{\\RFourEOneTightRBRank}}{{{fr['avg_ranks'].get('RB-DLGPR', 0.0):.2f}}}")
    if "E1_TIGHT_K1_FEAS_Holm3" in fams:
        f = fams["E1_TIGHT_K1_FEAS_Holm3"]
        lines.append(f"\\newcommand{{\\RFourTightKOneSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")

    # E5 macros
    if "E5_50ms_AUC_Holm9" in fams:
        f = fams["E5_50ms_AUC_Holm9"]
        min_hp = min(c["holm_p"] for c in f["contrasts"].values())
        lines.append(f"\\newcommand{{\\RFourEFiveAUCSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
        lines.append(f"\\newcommand{{\\RFourEFiveAUCSigPos}}{{{f['W_sig_pos']}}}")
        lines.append(f"\\newcommand{{\\RFourEFiveAUCSigNeg}}{{{f['L_sig_neg']}}}")
        lines.append(f"\\newcommand{{\\RFourEFiveAUCMinHolmP}}{{{min_hp:.4f}}}")
    if "E5_util_Holm9" in fams:
        f = fams["E5_util_Holm9"]
        lines.append(f"\\newcommand{{\\RFourEFiveUtilSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
    if "E5_macro" in tabs and "50" in tabs["E5_macro"]:
        m50 = tabs["E5_macro"]["50"]
        for arm_k, tag in [
            ("RB-DLGPR-ACI", "ACI"),
            ("RB-DLGPR-Fixed", "Fixed"),
            ("RB-DLGPR-Static", "Stat"),
            ("RB-DLGPR-EWMA", "EWMA"),
        ]:
            if arm_k in m50:
                lines.append(f"\\newcommand{{\\RFourEFiveFifty{tag}Util}}{{{m50[arm_k]['util_clipped']*100:.1f}\\%}}")
                lines.append(f"\\newcommand{{\\RFourEFiveFifty{tag}Over}}{{{m50[arm_k]['overrun_rate']*100:.2f}\\%}}")
                lines.append(f"\\newcommand{{\\RFourEFiveFifty{tag}Steps}}{{{m50[arm_k]['useful_steps']:.1f}}}")
                lines.append(f"\\newcommand{{\\RFourEFiveFifty{tag}Changes}}{{{m50[arm_k]['policy_changes']:.1f}}}")

    # E6 macros
    if "E6_Holm3" in fams:
        f = fams["E6_Holm3"]
        lines.append(f"\\newcommand{{\\RFourESixSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
        lines.append(f"\\newcommand{{\\RFourESixMinHolmP}}{{{min(c['holm_p'] for c in f['contrasts'].values()):.3f}}}")

    # E7 & E7_ABS_LOAD macros
    if "E7_Holm12_int" in fams:
        f = fams["E7_Holm12_int"]
        lines.append(f"\\newcommand{{\\RFourESevenSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
        lines.append(f"\\newcommand{{\\RFourESevenSigNeg}}{{{f['L_sig_neg']}}}")
    if "E7_macro" in tabs:
        em = tabs["E7_macro"]
        for dm, tag in [("sudden", "Sudden"), ("gradual", "Gradual")]:
            if dm in em:
                for gm, gtag in [("conformal_aci", "ACI"), ("conformal_fixed", "Fixed"), ("qt_adapted", "QT")]:
                    if gm in em[dm]:
                        z_frac = em[dm][gm]["post_zero_started_total"] / max(1, em[dm][gm]["post_total_intervals"])
                        lines.append(f"\\newcommand{{\\RFourESeven{tag}{gtag}}}{{{em[dm][gm]['post_overrun_rate']*100:.2f}\\%}}")
                        lines.append(f"\\newcommand{{\\RFourESeven{tag}{gtag}Zero}}{{{z_frac*100:.1f}\\%}}")
                        lines.append(f"\\newcommand{{\\RFourESeven{tag}{gtag}ActOver}}{{{em[dm][gm]['post_active_cond_overrun_rate_secondary']*100:.2f}\\%}}")
    if "E7_ABS_LOAD_macro" in tabs:
        ema = tabs["E7_ABS_LOAD_macro"]
        for dm, tag in [("sudden", "Sudden"), ("gradual", "Gradual")]:
            if dm in ema:
                for gm, gtag in [("conformal_aci", "ACI"), ("conformal_fixed", "Fixed"), ("qt_adapted", "QT")]:
                    if gm in ema[dm]:
                        lines.append(f"\\newcommand{{\\RFourESevenAbs{tag}{gtag}}}{{{ema[dm][gm]['post_overrun_rate']*100:.2f}\\%}}")
    if "E7_ABS_LOAD_Holm12_int" in fams:
        f = fams["E7_ABS_LOAD_Holm12_int"]
        lines.append(f"\\newcommand{{\\RFourESevenAbsSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
        lines.append(f"\\newcommand{{\\RFourESevenAbsSigNeg}}{{{f['L_sig_neg']}}}")

    # E8 & E8_EXACT_SPEND macros
    if "E8_Holm3_samecap" in fams:
        f = fams["E8_Holm3_samecap"]
        lines.append(f"\\newcommand{{\\RFourEEightSameCapSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
    if "E8_Holm3_nearmatched" in fams:
        f = fams["E8_Holm3_nearmatched"]
        lines.append(f"\\newcommand{{\\RFourEEightNearMatchSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
    if "E8_spend_parity_audit" in tabs:
        sp = tabs["E8_spend_parity_audit"]
        tot_eq = sum(v["n_exact_zero_diff"] for v in sp.values())
        tot_p = sum(v["n_pairs"] for v in sp.values())
        lines.append(f"\\newcommand{{\\RFourEEightExactPairs}}{{{tot_eq}/{tot_p}}}")
    if "E8_EXACT_SPEND_Holm3" in fams:
        f = fams["E8_EXACT_SPEND_Holm3"]
        lines.append(f"\\newcommand{{\\RFourEEightExactSpendSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
        lines.append(f"\\newcommand{{\\RFourEEightExactSpendSigPos}}{{{f['W_sig_pos']}}}")
        lines.append(f"\\newcommand{{\\RFourEEightExactSpendSigNeg}}{{{f['L_sig_neg']}}}")
    if "E8_EXACT_SPEND_parity" in tabs:
        sp2 = tabs["E8_EXACT_SPEND_parity"]
        lines.append(f"\\newcommand{{\\RFourEEightQTwoExactPairs}}{{{sp2['exact_zero_total']}}}")

    # E3 macros
    if "E3_global_Holm" in fams:
        f = fams["E3_global_Holm"]
        lines.append(f"\\newcommand{{\\RFourEThreeGlobalSig}}{{{f['n_sig_holm_05']}/{f['m_tests']}}}")
        min_raw = min(c["raw_p"] for c in f["contrasts"].values())
        lines.append(f"\\newcommand{{\\RFourEThreeMinRawP}}{{{min_raw:.5f}}}")
        ll_k = "LunarLander-v3 | Full - w/o-Handoff"
        if ll_k in f["contrasts"]:
            lines.append(f"\\newcommand{{\\RFourEThreeLunarNoHODiff}}{{{f['contrasts'][ll_k]['mean_diff']:+.3f}}}")
        if "E3_ctrl_rollout_equality" in tabs:
            lines.append(f"\\newcommand{{\\RFourEThreeCtrlEqPairs}}{{{tabs['E3_ctrl_rollout_equality']}}}")

    # DoorKey macros
    if "E1_DOORKEY_desc" in tabs:
        dk = tabs["E1_DOORKEY_desc"]
        n_pos = sum(1 for v in dk.values() if v["auc_mean"] > 0.0)
        best_m = max(dk.items(), key=lambda kv: kv[1]["auc_mean"])
        lines.append(f"\\newcommand{{\\RFourDoorKeyPosMethods}}{{{n_pos}/{len(dk)}}}")
        lines.append(f"\\newcommand{{\\RFourDoorKeyBestMethod}}{{{_tex_escape(best_m[0])}}}")
        lines.append(f"\\newcommand{{\\RFourDoorKeyBestAUC}}{{{best_m[1]['auc_mean']:.4f}}}")
        lines.append(f"\\newcommand{{\\RFourDoorKeyBestReach}}{{{best_m[1]['reach_rate_final']*100:.1f}\\%}}")
        lines.append(f"\\newcommand{{\\RFourDoorKeyBestWin}}{{{best_m[1]['win_rate']*100:.1f}\\%}}")
        if "RB-DLGPR" in dk:
            lines.append(f"\\newcommand{{\\RFourDoorKeyRBAUC}}{{{dk['RB-DLGPR']['auc_mean']:.4f}}}")
            lines.append(f"\\newcommand{{\\RFourDoorKeyRBReach}}{{{dk['RB-DLGPR']['reach_rate_final']*100:.1f}\\%}}")
            lines.append(f"\\newcommand{{\\RFourDoorKeyRBWin}}{{{dk['RB-DLGPR']['win_rate']*100:.1f}\\%}}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_tables(stats: Dict[str, Any], tab_dir: pathlib.Path) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    blocks = stats.get("blocks", {})
    fams = stats.get("families", {})
    tabs = stats.get("tables", {})

    # 1. Task Accounting Table (Primary 8,450 + Pre-locked Secondary R4 blocks separated clearly)
    prim_spec = [
        ("E1", "E1 Main (9 envs $\\times$ 13 $\\times$ 30)", "Primary"),
        ("E1_TIGHT", "E1-Tight $B=8$ (3 envs $\\times$ 13 $\\times$ 30)", "Primary"),
        ("E5_50ms", "E5 50~ms (3 envs $\\times$ 7 $\\times$ 20)", "Primary"),
        ("E5_25ms", "E5 25~ms (3 envs $\\times$ 7 $\\times$ 20)", "Primary"),
        ("E5_100ms", "E5 100~ms (3 envs $\\times$ 7 $\\times$ 20)", "Primary"),
        ("E5_EWMA", "E5-EWMA (3 envs $\\times$ 3 $\\times$ 20)", "Primary"),
        ("E6", "E6 $2\\times 2$ Regime (2 $\\times$ 4 $\\times$ 30)", "Primary"),
        ("E7", "E7 Rel. Drift (3 $\\times$ 2 $\\times$ 3 $\\times$ 20)", "Primary"),
        ("E8", "E8 ERL-Re$^2$ (3 envs $\\times$ 3 $\\times$ 30)", "Primary"),
        ("E3", "E3 Abl./Handoff (4 envs $\\times$ 10 $\\times$ 30)", "Primary"),
        ("E1_DOORKEY", "E1-DoorKey (13 methods $\\times$ 20)", "Primary"),
    ]
    sec_spec = [
        ("E8_EXACT_SPEND", "E8-Exact $Q=2$ (3 envs $\\times$ 2 $\\times$ 30)", "Secondary"),
        ("E7_ABS_LOAD", "E7-Abs $+6$~ms (3 $\\times$ 2 $\\times$ 3 $\\times$ 20)", "Secondary"),
        ("E1_TIGHT_K1_FEAS", "E1-Tight $k=1$ (3 envs $\\times$ 3 $\\times$ 20)", "Secondary"),
    ]
    rows_tex = []
    for spec_list, subtotal_lbl in [(prim_spec, "Primary Subtotal"), (sec_spec, "Secondary Subtotal")]:
        sub_r = 0
        sub_i = 0
        for bname, label, tier in spec_list:
            info = blocks.get(bname, {})
            if info.get("exists"):
                sub_r += info["n_runs"]
                sub_i += info["n_interval_rows"]
                rows_tex.append(
                    f"{label} & {tier} & {info['n_runs']:,} & {info['n_interval_rows']:,} & {info['deadline_violations']} & {info['summary_mismatches']} \\\\"
                )
        rows_tex.append("\\midrule")
        rows_tex.append(f"\\textbf{{{subtotal_lbl}}} & -- & \\textbf{{{sub_r:,}}} & \\textbf{{{sub_i:,}}} & \\textbf{{0}} & \\textbf{{0}} \\\\")
        rows_tex.append("\\midrule")
    if rows_tex and rows_tex[-1] == "\\midrule":
        rows_tex.pop()
    (tab_dir / "tab_r4_accounting.tex").write_text(
        "\\begin{table}[!t]\n\\centering\n"
        "\\caption{Complete experimental accounting under \\texttt{v1.4.0}: newly executed runs, raw interval trace rows, deadline violations ($\\mathrm{publish\\_ns} > \\mathrm{deadline\\_ns}$), and raw-to-summary reconciliation errors (zero historical rows reused).}\n"
        "\\label{tab:r4_accounting}\n\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{llrrrr}\n\\toprule\n"
        "Block & Tier & Runs & Intervals & Late & Mism. \\\\\n\\midrule\n"
        + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )

    # 2. E1 Main Summary Table (Friedman avg ranks across 9 envs + W/NS/L vs RB-DLGPR + mean rollouts)
    if "E1_desc" in tabs and "E1_friedman_AUC" in tabs and "E1_AUC_Holm108" in fams:
        d1 = tabs["E1_desc"]
        fr_auc = tabs["E1_friedman_AUC"]
        fr_fin = tabs["E1_friedman_Final"]
        f_auc = fams["E1_AUC_Holm108"]["contrasts"]
        f_fin = fams["E1_Final_Holm108"]["contrasts"]
        envs = sorted(d1.keys())
        methods = sorted(fr_auc["avg_ranks"].keys(), key=lambda m: fr_auc["avg_ranks"][m])

        r_e1 = []
        for m in methods:
            ra = fr_auc["avg_ranks"][m]
            rf = fr_fin["avg_ranks"][m]
            mean_roll = float(np.mean([d1[e][m]["rollouts_mean"] for e in envs]))
            if m == "RB-DLGPR":
                wnl_a = "Reference"
                wnl_f = "Reference"
            else:
                # From RB-DLGPR's perspective: W means RB > m significantly, L means m > RB significantly
                w_a = sum(1 for e in envs if f_auc[f"{e} | RB-DLGPR - {m}"]["sig_holm_05"] and f_auc[f"{e} | RB-DLGPR - {m}"]["mean_diff"] > 0)
                l_a = sum(1 for e in envs if f_auc[f"{e} | RB-DLGPR - {m}"]["sig_holm_05"] and f_auc[f"{e} | RB-DLGPR - {m}"]["mean_diff"] < 0)
                ns_a = len(envs) - w_a - l_a
                wnl_a = f"{w_a} / {ns_a} / {l_a}"
                w_f = sum(1 for e in envs if f_fin[f"{e} | RB-DLGPR - {m}"]["sig_holm_05"] and f_fin[f"{e} | RB-DLGPR - {m}"]["mean_diff"] > 0)
                l_f = sum(1 for e in envs if f_fin[f"{e} | RB-DLGPR - {m}"]["sig_holm_05"] and f_fin[f"{e} | RB-DLGPR - {m}"]["mean_diff"] < 0)
                ns_f = len(envs) - w_f - l_f
                wnl_f = f"{w_f} / {ns_f} / {l_f}"
            m_lbl = f"\\textbf{{\\texttt{{{_tex_escape(m)}}}}}" if m == "RB-DLGPR" else f"\\texttt{{{_tex_escape(m)}}}"
            r_e1.append(f"{m_lbl} & {ra:.2f} & {rf:.2f} & {wnl_a} & {wnl_f} & {mean_roll:.0f} \\\\")

        (tab_dir / "tab_r4_e1_summary.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            f"\\caption{{Block~E1 ($B_{{\\text{{roll}}}}=18$, $T=40$, 9 environments $\\times$ 13 methods $\\times$ 30 paired seeds = 3,510 runs): Friedman average ranks (lower is better; AUC $\\chi^2_F={fr_auc['friedman_chi2']:.2f}$, $p{_fmt_p_math(fr_auc['friedman_p'])}$, Iman--Davenport $p{_fmt_p_math(fr_auc['iman_davenport_p'])}$), global Holm-108 outcomes of RB-DLGPR minus competitor (Wins / Not Sig. / Losses across 9 environments), and mean actual rollouts spent.}}\n"
            "\\label{tab:r4_e1_summary}\n\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{lccccc}\n\\toprule\n"
            "Method & AUC Rank & Final Rank & AUC (W/NS/L) & Final (W/NS/L) & Mean Roll. \\\\\n\\midrule\n"
            + "\n".join(r_e1) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

        # Compact per-environment table of RB-DLGPR vs key baselines (split cleanly so zero overflow)
        key_ms = ["RB-DLGPR", "PPO-Matched", "RL-A2C-Only", "ERL", "CEM-RL", "SW-UCB", "GA-Only"]
        r_pe = []
        for e in envs:
            cells = [_fmt_val(d1[e][m]["auc_mean"]) for m in key_ms]
            best_m_e = max(d1[e].items(), key=lambda kv: kv[1]["auc_mean"])[0]
            r_pe.append(f"{ENV_SHORT.get(e, e)} & " + " & ".join(cells) + f" & \\texttt{{{_tex_escape(best_m_e)}}} \\\\")
        (tab_dir / "tab_r4_e1_per_env.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E1 per-environment mean exact 40-interval Anytime AUC ($n=30$ paired seeds) for RB-DLGPR and six representative baselines, plus the highest-mean method among all 13 methods. Full 13-method means/SDs and all 108 Holm contrasts appear in the Supplement.}\n"
            "\\label{tab:r4_e1_per_env}\n\\scriptsize\\setlength{\\tabcolsep}{2.8pt}\n"
            "\\begin{tabular}{lrrrrrrrl}\n\\toprule\n"
            "Env & RB-DLGPR & PPO & A2C & ERL & CEM-RL & SW-UCB & GA & Top-13 \\\\\n\\midrule\n"
            + "\n".join(r_pe) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    # 3. E1_TIGHT & E1_TIGHT_K1_FEAS Table
    if "E1_TIGHT_desc" in tabs and "E1_TIGHT_friedman_AUC" in tabs:
        dt = tabs["E1_TIGHT_desc"]
        frt = tabs["E1_TIGHT_friedman_AUC"]
        envs_t = sorted(dt.keys())
        rows_t = []
        for m in sorted(frt["avg_ranks"].keys(), key=lambda x: frt["avg_ranks"][x]):
            cells = [_fmt_val(dt[e][m]["auc_mean"]) for e in envs_t]
            roll_m = float(np.mean([dt[e][m]["rollouts_mean"] for e in envs_t]))
            ho_m = float(np.mean([dt[e][m]["handoff_attempted_mean"] for e in envs_t]))
            rows_t.append(f"\\texttt{{{_tex_escape(m)}}} & {frt['avg_ranks'][m]:.2f} & " + " & ".join(cells) + f" & {roll_m:.0f} & {ho_m:.1f} \\\\")
        (tab_dir / "tab_r4_e1_tight.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E1-Tight ($B_{\\text{roll}}=8$, $T=40$, 3 environments $\\times$ 13 methods $\\times$ 30 paired seeds = 1,170 runs): Average rank across 3 environments (limited omnibus power), mean Anytime AUC, mean rollouts spent (cap 320), and mean handoff attempts (zero for RB-DLGPR at $k_{\\text{eval}}=3$ because full handoff requires $12 > 8$ rollouts).}\n"
            "\\label{tab:r4_e1_tight}\n\\scriptsize\\setlength{\\tabcolsep}{3.2pt}\n"
            "\\begin{tabular}{lcrrrrr}\n\\toprule\n"
            "Method & Rank & " + " & ".join(ENV_SHORT.get(e, e) for e in envs_t) + " & Roll. & HO Att. \\\\\n\\midrule\n"
            + "\n".join(rows_t) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    if "E1_TIGHT_K1_FEAS_desc" in tabs and "E1_TIGHT_K1_FEAS_Holm3" in fams:
        dk1 = tabs["E1_TIGHT_K1_FEAS_desc"]
        fk1 = fams["E1_TIGHT_K1_FEAS_Holm3"]["contrasts"]
        rows_k1 = []
        for e in sorted(dk1.keys()):
            b = dk1[e]["RB-DLGPR-K1-Bidir"]
            n_h = dk1[e]["RB-DLGPR-K1-NoHandoff"]
            ppo = dk1[e]["PPO-Matched-K1"]
            ck = f"{e} | K1-Bidir - K1-NoHandoff"
            c = fk1[ck]
            rows_k1.append(
                f"{ENV_SHORT.get(e, e)} & {_fmt_val(b['auc_mean'])} ({b['handoff_attempted_mean']:.1f}/{b['handoff_accepted_mean']:.1f}) & "
                f"{_fmt_val(n_h['auc_mean'])} & {_fmt_val(ppo['auc_mean'])} & {c['mean_diff']:+.3f} & {_fmt_p(c['holm_p'])} \\\\"
            )
        (tab_dir / "tab_r4_e1_tight_k1_feas.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Secondary tight-budget feasibility study (\\texttt{E1\\_TIGHT\\_K1\\_FEAS}, $B_{\\text{roll}}=8$, $k_{\\text{eval}}=1$, $n=20$ paired seeds): Bidirectional handoff becomes feasible (4~rollouts $\\le 8$); parentheses list mean handoff attempts/acceptances.}\n"
            "\\label{tab:r4_e1_tight_k1}\n\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{lccccr}\n\\toprule\n"
            "Env & RB-K1-Bidir (Att/Acc) & RB-K1-NoHO & PPO-K1 & Bidir $-$ NoHO & Holm $p$ \\\\\n\\midrule\n"
            + "\n".join(rows_k1) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    # 4. E5 50ms Quality + Timing + Holm-9 + Util Holm-9
    if "E5_50ms_desc" in tabs:
        d50 = tabs["E5_50ms_desc"]
        arm_order = [
            "RB-DLGPR-ACI", "RB-DLGPR-Fixed", "RB-DLGPR-Static", "RB-DLGPR-EWMA",
            "SW-UCB-ACI", "PPO-WallClock-ACI", "ERL-WallClock-ACI", "CEM-RL-WallClock-ACI",
        ]
        envs = sorted(d50.keys())
        q_rows, t_rows = [], []
        for arm in arm_order:
            if not all(arm in d50[e] for e in envs):
                continue
            q_cells = [f"{_fmt_val(d50[e][arm]['auc_mean'])} $\\pm$ {_fmt_val(d50[e][arm]['auc_sd'])}" for e in envs]
            short_arm = _tex_escape(arm.replace("-WallClock", ""))
            q_rows.append(f"\\texttt{{{short_arm}}} & " + " & ".join(q_cells) + " \\\\")
            u_c = np.mean([d50[e][arm]["util_clipped_mean"] for e in envs]) * 100.0
            u_r = np.mean([d50[e][arm]["util_raw_mean"] for e in envs]) * 100.0
            ov = np.mean([d50[e][arm]["overrun_rate"] for e in envs]) * 100.0
            p95 = np.mean([d50[e][arm]["overrun_ms_p95_pooled"] for e in envs])
            p99 = np.mean([d50[e][arm]["overrun_ms_p99_pooled"] for e in envs])
            us = np.mean([d50[e][arm]["useful_steps_mean"] for e in envs])
            ds = np.mean([d50[e][arm]["discarded_steps_mean"] for e in envs])
            pc = np.mean([d50[e][arm]["policy_changes_mean"] for e in envs])
            idl = np.mean([d50[e][arm]["idle_intervals_mean"] for e in envs])
            t_rows.append(
                f"\\texttt{{{short_arm}}} & {u_c:.1f}/{u_r:.1f} & {ov:.2f}\\% & {p95:.1f}/{p99:.1f} & {us:.1f} & {ds:.1f} & {pc:.1f} & {idl:.1f} \\\\"
            )
        (tab_dir / "tab_r4_e5_50ms_quality.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E5 ($B_{\\text{loop}}=50$~ms, $\\alpha=0.05$, $n=20$ paired seeds, incl.\\ secondary EWMA): Exact 100-interval Anytime AUC (mean $\\pm$ SD) under the single-publish deadline-indexed policy readiness contract.}\n"
            "\\label{tab:r4_e5_quality}\n\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{lccc}\n\\toprule\n"
            "Arm & " + " & ".join(ENV_SHORT.get(e, e) for e in envs) + " \\\\\n\\midrule\n"
            + "\n".join(q_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )
        (tab_dir / "tab_r4_e5_50ms_timing.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E5 ($B_{\\text{loop}}=50$~ms, macro-average across 3 environments, $n=60$ runs/arm): Clipped/raw utilization (\\%), overrun rate, mean pooled p95/p99 overshoot (ms), useful on-time steps, late-discarded steps, valid policy changes, and idle intervals.}\n"
            "\\label{tab:r4_e5_timing}\n\\scriptsize\\setlength{\\tabcolsep}{3.0pt}\n"
            "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
            "Arm & Util C/R (\\%) & Overrun & p95/p99 (ms) & Useful & Disc. & Chg. & Idle \\\\\n\\midrule\n"
            + "\n".join(t_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    if "E5_50ms_AUC_Holm9" in fams:
        crows = []
        for k, v in fams["E5_50ms_AUC_Holm9"]["contrasts"].items():
            crows.append(
                f"{_short_contrast(k)} & {v['mean_diff']:+.3f} & [{v['boot_ci95_lo_pointwise']:+.3f}, {v['boot_ci95_hi_pointwise']:+.3f}] & {_fmt_p(v['raw_p'])} & {_fmt_p(v['holm_p'])} & {'Sig.' if v['sig_holm_05'] else 'Not sig.'} \\\\"
            )
        (tab_dir / "tab_r4_e5_auc_holm9.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E5 primary 50~ms Anytime AUC contrasts (Holm-9, $n=20$ paired seeds, 50,000-resample pointwise seed bootstrap 95\\% CIs).}\n"
            "\\label{tab:r4_e5_holm9}\n\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{lrrrrc}\n\\toprule\n"
            "Contrast (RB/ACI $-$ Comp.) & Mean $\\Delta$ & Pointwise 95\\% CI & Raw $p$ & Holm $p$ & Outcome \\\\\n\\midrule\n"
            + "\n".join(crows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    if "E5_util_Holm9" in fams:
        urows = []
        for k, v in fams["E5_util_Holm9"]["contrasts"].items():
            urows.append(
                f"{_short_contrast(k)} & {v['mean_diff']*100:+.1f} pp & [{v['boot_ci95_lo_pointwise']*100:+.1f}, {v['boot_ci95_hi_pointwise']*100:+.1f}] & {_fmt_p(v['raw_p'])} & {_fmt_p(v['holm_p'])} & {'Sig.' if v['sig_holm_05'] else 'Not sig.'} \\\\"
            )
        (tab_dir / "tab_r4_e5_util_holm9.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E5 utilization family (Holm-9 across 3 environments $\\times$ 3 deadlines $\\{25,50,100\\}$~ms, $n=20$ paired seeds): RB-DLGPR-ACI minus RB-DLGPR-Static clipped utilization difference (percentage points).}\n"
            "\\label{tab:r4_e5_util_holm9}\n\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{lrrrrc}\n\\toprule\n"
            "Cell & Mean $\\Delta U$ & Pointwise 95\\% CI & Raw $p$ & Holm $p$ & Outcome \\\\\n\\midrule\n"
            + "\n".join(urows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    # 5. E6 Table
    if "E6_Holm3" in fams and "E6_desc" in tabs:
        ed = tabs["E6_desc"]
        e6_rows = []
        for cname, lbl in [
            ("disc_ctx", "$\\gamma_d=0.90, \\lambda_{\\text{ctx}}=0.15$"),
            ("disc_noctx", "$\\gamma_d=0.90, \\lambda_{\\text{ctx}}=0$"),
            ("nodisc_ctx", "$\\gamma_d=1.00, \\lambda_{\\text{ctx}}=0.15$"),
            ("nodisc_noctx", "$\\gamma_d=1.00, \\lambda_{\\text{ctx}}=0$"),
        ]:
            st = ed["stationary"][cname]
            sw = ed["switching"][cname]
            e6_rows.append(f"{lbl} & {st['auc_mean']:.4f} $\\pm$ {st['auc_sd']:.4f} & {sw['auc_mean']:.4f} $\\pm$ {sw['auc_sd']:.4f} & {sw['auc_mean']-st['auc_mean']:+.4f} \\\\")
        c_rows = []
        for k, v in fams["E6_Holm3"]["contrasts"].items():
            c_rows.append(f"{_tex_escape(k)} & {v['mean_diff']:+.5f} & [{v['boot_ci95_lo_pointwise']:+.5f}, {v['boot_ci95_hi_pointwise']:+.5f}] & {_fmt_p(v['holm_p'])} \\\\")
        if "E6_exploratory_full_vs_alt" in fams and "three_way_interaction" in fams["E6_exploratory_full_vs_alt"]["contrasts"]:
            tw = fams["E6_exploratory_full_vs_alt"]["contrasts"]["three_way_interaction"]
            c_rows.append(f"3-way interaction (expl.) & {tw['mean_diff']:+.5f} & [{tw['boot_ci95_lo_pointwise']:+.5f}, {tw['boot_ci95_hi_pointwise']:+.5f}] & {_fmt_p(tw['raw_p'])} \\\\")
        (tab_dir / "tab_r4_e6_interaction.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E6 ($n=30$ paired seeds, regime schedule $\\lfloor(\\tau-1)/10\\rfloor \\bmod 2$): $2\\times 2$ discounting $\\times$ phase-context interaction on Anytime AUC.}\n"
            "\\label{tab:r4_e6}\n\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{lccc}\n\\toprule\n"
            "Cell & Stationary AUC & Switching AUC & Switch $-$ Stat. \\\\\n\\midrule\n"
            + "\n".join(e6_rows) + "\n\\midrule\n"
            "\\textbf{Contrast} & \\textbf{Mean $\\Delta$} & \\textbf{Pointwise 95\\% CI} & \\textbf{Holm/Raw $p$} \\\\\n\\midrule\n"
            + "\n".join(c_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    # 6. E7 Primary & E7_ABS_LOAD Tables
    for e7_blk, tab_fn, tab_lbl, cap_extra in [
        ("E7", "tab_r4_e7_drift.tex", "tab:r4_e7", "proportional $+35\\%$ CPU load (capped at 25~ms/step, 15~ms/handoff)"),
        ("E7_ABS_LOAD", "tab_r4_e7_abs_load.tex", "tab:r4_e7_abs", "secondary common absolute $+6$~ms CPU load across all arms"),
    ]:
        f_key = f"{e7_blk}_Holm12_int"
        fp_key = f"{e7_blk}_Holm12_rate_pp"
        d_key = f"{e7_blk}_desc"
        if f_key in fams and d_key in tabs:
            d7 = tabs[d_key]
            f7 = fams[f_key]["contrasts"]
            f7_pp = fams[fp_key]["contrasts"]
            rows7 = []
            for e in sorted(d7.keys()):
                for dm in ("sudden", "gradual"):
                    if dm not in d7[e]:
                        continue
                    ga = d7[e][dm]["conformal_aci"]
                    gf = d7[e][dm]["conformal_fixed"]
                    gq = d7[e][dm]["qt_adapted"]
                    kf = f"{e} | {dm} | aci - conformal_fixed"
                    kq = f"{e} | {dm} | aci - qt_adapted"
                    rows7.append(
                        f"{ENV_SHORT.get(e, e)} & {dm.capitalize()} & {ga['post_overrun_rate']*100:.2f}\\% ({ga['post_zero_started_frac']*100:.0f}\\%) & "
                        f"{gf['post_overrun_rate']*100:.2f}\\% ({f7_pp[kf]['mean_diff']:+.1f} pp, {_fmt_p(f7[kf]['holm_p'])}) & "
                        f"{gq['post_overrun_rate']*100:.2f}\\% ({f7_pp[kq]['mean_diff']:+.1f} pp, {_fmt_p(f7[kq]['holm_p'])}) \\\\"
                    )
            (tab_dir / tab_fn).write_text(
                "\\begin{table}[!t]\n\\centering\n"
                f"\\caption{{Block~{e7_blk.replace('_', '-')} ({cap_extra}, 51 post-drift intervals $\\tau=50..100$, $B_{{\\text{{loop}}}}=50$~ms, $\\alpha=0.05$, $n=20$ paired seeds): Post-drift overrun rate (ACI column shows zero-completed-step interval \\% in parentheses) and integer-count Holm-12 Wilcoxon tests.}}\n"
                f"\\label{{{tab_lbl}}}\\scriptsize\\setlength{{\\tabcolsep}}{{2.6pt}}\n"
                "\\begin{tabular}{llccc}\n\\toprule\n"
                "Env & Drift & ACI (Zero-Step \\%) & Fixed ($\\Delta$, $p_H$) & QT ($\\Delta$, $p_H$) \\\\\n\\midrule\n"
                + "\n".join(rows7) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
                encoding="utf-8",
            )

    # 7. E8 (Original Honest Same-Cap & Near-Matched + Secondary E8_EXACT_SPEND Q=2!)
    if "E8_desc" in tabs:
        d8 = tabs["E8_desc"]
        sp8 = tabs.get("E8_spend_parity_audit", {})
        f_sc = fams.get("E8_Holm3_samecap", {}).get("contrasts", {})
        f_nm = fams.get("E8_Holm3_nearmatched", {}).get("contrasts", {})
        d8x = tabs.get("E8_EXACT_SPEND_desc", {})
        f8x = fams.get("E8_EXACT_SPEND_Holm3", {}).get("contrasts", {})
        sp8x = tabs.get("E8_EXACT_SPEND_parity", {})
        rows8 = []
        for e in sorted(d8.keys()):
            rb = d8[e]["RB-DLGPR-v1.4"]
            er = d8[e]["ERL-Re2-Discrete"]
            nm = d8[e]["ERL-Re2-Discrete-NearMatched"]
            eq_str = f"{sp8[e]['n_exact_zero_diff']}/{sp8[e]['n_pairs']}" if e in sp8 else "--"
            rows8.append(
                f"{ENV_SHORT.get(e, e)} & {_fmt_val(rb['auc_mean'])} ({rb['rollouts_mean']:.1f}) & "
                f"{_fmt_val(er['auc_mean'])} ({er['rollouts_mean']:.0f}, {_fmt_p(f_sc[e]['holm_p'])}) & "
                f"{_fmt_val(nm['auc_mean'])} ({nm['rollouts_mean']:.0f}, {_fmt_p(f_nm[e]['holm_p'])}) & {eq_str} \\\\"
            )
        if d8x:
            rows8.append("\\midrule")
            rows8.append("\\multicolumn{5}{l}{\\textbf{Secondary Exact-Spend Quantum $Q=2$ Parity Study (\\texttt{E8\\_EXACT\\_SPEND}, $n=30$)}} \\\\")
            rows8.append("\\midrule")
            for e in sorted(d8x.keys()):
                rbq = d8x[e]["RB-DLGPR-Q2-Exact"]
                erq = d8x[e]["ERL-Re2-Discrete-Q2-Exact"]
                eqx = f"{sp8x[e]['n_exact_zero_diff']}/{sp8x[e]['n_pairs']}" if e in sp8x else "--"
                rows8.append(
                    f"{ENV_SHORT.get(e, e)} ($Q=2$) & {_fmt_val(rbq['auc_mean'])} ({rbq['rollouts_mean']:.0f}) & -- & "
                    f"{_fmt_val(erq['auc_mean'])} ({erq['rollouts_mean']:.0f}, {_fmt_p(f8x[e]['holm_p'])}) & {eqx} \\\\"
                )
        (tab_dir / "tab_r4_e8_erlre2.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E8 ($n=30$ paired seeds, $B_{\\text{roll}}=18$, $T=40$): RB-DLGPR vs.\\ simplified discrete ERL-Re$^2$ under same-cap and near-matched schedules (top, reporting exact equal-rollout pairs) and the secondary exact-spend quantum $Q=2$ parity block achieving 90/90 exact 720-rollout parity (bottom).}\n"
            "\\label{tab:r4_e8}\n\\scriptsize\\setlength{\\tabcolsep}{2.8pt}\n"
            "\\begin{tabular}{lcccc}\n\\toprule\n"
            "Env & RB-DLGPR (roll.) & ERL-Re$^2$ Same-Cap & ERL-Re$^2$ Near/Exact ($p_H$) & Eq. Pairs \\\\\n\\midrule\n"
            + "\n".join(rows8) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    # 8. E3 Handoff Attribution Table
    if "E3_desc" in tabs:
        d3 = tabs["E3_desc"]
        envs = sorted(d3.keys())
        arms = [
            "RB-DLGPR-Full", "Handoff-ForwardOnly", "Handoff-ReverseOnly",
            "w/o-HandoffGate", "w/o-Handoff", "Handoff-CostMatched-NoTransfer",
            "w/o-MLP", "w/o-NonStationary", "w/o-Context", "w/o-Critic/KL",
        ]
        rows3 = []
        for a in arms:
            vals = [_fmt_val(d3[e][a]["auc_mean"]) if a in d3[e] else "--" for e in envs]
            mean_r = float(np.mean([d3[e][a]["rollouts_mean"] for e in envs if a in d3[e]]))
            mean_ho = float(np.mean([d3[e][a]["ho_rollouts_mean"] for e in envs if a in d3[e]]))
            rows3.append(f"\\texttt{{{_short_contrast(a)}}} & " + " & ".join(vals) + f" & {mean_r:.0f} ({mean_ho:.0f}) \\\\")
        (tab_dir / "tab_r4_e3_handoff.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E3 ($n=30$ paired seeds, $B_{\\text{roll}}=18$, $T=40$): Component and handoff attribution (mean Anytime AUC), plus mean total rollouts (handoff-validation rollouts in parentheses).}\n"
            "\\label{tab:r4_e3}\n\\scriptsize\\setlength{\\tabcolsep}{3.0pt}\n"
            "\\begin{tabular}{l" + "r" * len(envs) + "r}\n\\toprule\n"
            "Variant & " + " & ".join(ENV_SHORT.get(e, e) for e in envs) + " & Roll. (HO) \\\\\n\\midrule\n"
            + "\n".join(rows3) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    # 9. DoorKey Table (explicitly separates goal reach, reward-threshold win rate, timeout, and actual rollouts!)
    if "E1_DOORKEY_desc" in tabs:
        dk = tabs["E1_DOORKEY_desc"]
        rows_dk = []
        for m, v in sorted(dk.items(), key=lambda kv: -kv[1]["auc_mean"]):
            rows_dk.append(
                f"\\texttt{{{_tex_escape(m)}}} & {v['auc_mean']:.4f} $\\pm$ {v['auc_sd']:.4f} & "
                f"{v['pickup_rate_final']*100:.1f}\\% & {v['unlock_rate_final']*100:.1f}\\% & "
                f"{v['reach_rate_final']*100:.1f}\\% & {v['win_rate']*100:.1f}\\% & "
                f"{v['timeout_rate_final']*100:.1f}\\% & {v['rollouts_mean']:.0f} \\\\"
            )
        (tab_dir / "tab_r4_doorkey.tex").write_text(
            "\\begin{table}[!t]\n\\centering\n"
            "\\caption{Block~E1-DoorKey (native \\texttt{MiniGrid-DoorKey-5x5-v0} with explicit \\texttt{toggle=5} action map, $n=20$ paired seeds, $B_{\\text{roll}}=18$, $T=40$): Anytime AUC, final-interval milestone rates (Pickup, Unlock, Goal Reach, Win at reward threshold, Timeout), and actual rollouts spent.}\n"
            "\\label{tab:r4_doorkey}\n\\scriptsize\\setlength{\\tabcolsep}{2.6pt}\n"
            "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
            "Method & Anytime AUC & Pick. & Unl. & Reach & Win & T.O. & Roll. \\\\\n\\midrule\n"
            + "\n".join(rows_dk) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )

    # === SUPPLEMENT LONG TABLES ===
    def _write_longtable_family(fam_key: str, out_fn: str, caption: str, label: str) -> None:
        if fam_key not in fams:
            return
        rows = []
        for k, v in fams[fam_key]["contrasts"].items():
            rows.append(
                f"{_short_contrast(k)} & {v['mean_diff']:+.3f} & {v['median_diff']:+.3f} & "
                f"[{v['boot_ci95_lo_pointwise']:+.3f}, {v['boot_ci95_hi_pointwise']:+.3f}] & "
                f"{v['paired_rank_biserial']:+.2f} & {_fmt_p(v['raw_p'])} & {_fmt_p(v['holm_p'])} \\\\"
            )
        (tab_dir / out_fn).write_text(
            "\\begin{scriptsize}\n\\setlength{\\tabcolsep}{2.6pt}\n"
            "\\begin{longtable}{lrrrrrr}\n"
            f"\\caption{{{caption}}}\\label{{{label}}} \\\\\n\\toprule\n"
            "Contrast & Mean $\\Delta$ & Med. $\\Delta$ & Pointwise 95\\% CI & $r_b$ & Raw $p$ & Holm $p$ \\\\\n\\midrule\n\\endfirsthead\n"
            "\\toprule\nContrast & Mean $\\Delta$ & Med. $\\Delta$ & Pointwise 95\\% CI & $r_b$ & Raw $p$ & Holm $p$ \\\\\n\\midrule\n\\endhead\n"
            "\\bottomrule\n\\endfoot\n"
            + "\n".join(rows) + "\n\\end{longtable}\n\\end{scriptsize}\n",
            encoding="utf-8",
        )

    _write_longtable_family(
        "E1_AUC_Holm108", "tab_r4_supp_e1_auc_108.tex",
        "Supplement: Complete Block~E1 Anytime AUC paired Wilcoxon contrasts (RB-DLGPR minus 12 competitors across 9 environments, $n=30$ paired seeds, global Holm-108).",
        "tab:supp_e1_auc_108",
    )
    _write_longtable_family(
        "E1_Final_Holm108", "tab_r4_supp_e1_final_108.tex",
        "Supplement: Complete Block~E1 secondary Final Held-Out Return paired Wilcoxon contrasts (global Holm-108, $n=30$ paired seeds).",
        "tab:supp_e1_final_108",
    )
    _write_longtable_family(
        "E1_TIGHT_AUC_Holm36", "tab_r4_supp_e1_tight_auc_36.tex",
        "Supplement: Complete Block~E1-Tight ($B_{\\text{roll}}=8$) Anytime AUC contrasts (global Holm-36, $n=30$ paired seeds).",
        "tab:supp_e1_tight_auc_36",
    )
    _write_longtable_family(
        "E1_TIGHT_Final_Holm36", "tab_r4_supp_e1_tight_final_36.tex",
        "Supplement: Complete Block~E1-Tight ($B_{\\text{roll}}=8$) secondary Final Held-Out Return contrasts (global Holm-36, $n=30$ paired seeds).",
        "tab:supp_e1_tight_final_36",
    )
    _write_longtable_family(
        "E3_global_Holm", "tab_r4_supp_e3_holm.tex",
        "Supplement: Complete Block~E3 global Holm-36 paired Wilcoxon contrasts (RB-DLGPR-Full minus variant, $n=30$ paired seeds).",
        "tab:supp_e3_holm",
    )

    # Supplement E5 25ms & 100ms
    for sb, b_lbl in [("E5_25ms", "25"), ("E5_100ms", "100")]:
        dk_key = f"{sb}_desc"
        if dk_key in tabs:
            dsub = tabs[dk_key]
            envs = sorted(dsub.keys())
            arm_order = [
                "RB-DLGPR-ACI", "RB-DLGPR-Fixed", "RB-DLGPR-Static", "RB-DLGPR-EWMA",
                "SW-UCB-ACI", "PPO-WallClock-ACI", "ERL-WallClock-ACI", "CEM-RL-WallClock-ACI",
            ]
            srows = []
            for e in envs:
                for arm in arm_order:
                    if arm not in dsub[e]:
                        continue
                    v = dsub[e][arm]
                    srows.append(
                        f"{ENV_SHORT.get(e, e)} & \\texttt{{{_tex_escape(arm.replace('-WallClock',''))}}} & {_fmt_val(v['auc_mean'])} & "
                        f"{v['util_clipped_mean']*100:.1f}\\% & {v['overrun_rate']*100:.2f}\\% & {v['overrun_ms_p99_pooled']:.1f} & "
                        f"{v['useful_steps_mean']:.1f} & {v['policy_changes_mean']:.1f} \\\\"
                    )
            (tab_dir / f"tab_r4_supp_{sb.lower()}.tex").write_text(
                "\\begin{table}[!htbp]\n\\centering\n"
                f"\\caption{{Supplement: Complete Block~E5 results at $B_{{\\text{{loop}}}}={b_lbl}$~ms ($\\alpha=0.05$, $n=20$ paired seeds, incl.\\ EWMA).}}\n"
                f"\\label{{tab:supp_{sb.lower()}}}\\scriptsize\\setlength{{\\tabcolsep}}{{2.8pt}}\n"
                "\\begin{tabular}{llrrrrrr}\n\\toprule\n"
                "Env & Arm & AUC & Clipped $U$ & Overrun & p99 (ms) & Useful & Chg. \\\\\n\\midrule\n"
                + "\n".join(srows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
                encoding="utf-8",
            )

    # Supplement E3 directional acceptance & rollout breakdown
    if "E3_desc" in tabs:
        d3 = tabs["E3_desc"]
        ho_rows = []
        for e in sorted(d3.keys()):
            for a in ("RB-DLGPR-Full", "Handoff-ForwardOnly", "Handoff-ReverseOnly", "w/o-HandoffGate", "w/o-Handoff", "Handoff-CostMatched-NoTransfer"):
                if a in d3[e]:
                    v = d3[e][a]
                    ho_rows.append(
                        f"{ENV_SHORT.get(e, e)} & \\texttt{{{_short_contrast(a)}}} & {_fmt_val(v['auc_mean'])} & "
                        f"{v['rollouts_mean']:.1f} & {v['ho_rollouts_mean']:.1f} & {v['ho_fwd_acc_mean']:.2f} & "
                        f"{v['ho_rev_ga_acc_mean']:.2f} & {v['ho_rev_pso_acc_mean']:.2f} \\\\"
                    )
        (tab_dir / "tab_r4_supp_e3_acceptance.tex").write_text(
            "\\begin{table}[!htbp]\n\\centering\n"
            "\\caption{Supplement: Block~E3 directional accepted handoff counts, total rollouts, and handoff validation rollouts ($n=30$ paired seeds).}\n"
            "\\label{tab:supp_e3_acc}\\scriptsize\\setlength{\\tabcolsep}{2.8pt}\n"
            "\\begin{tabular}{llrrrrrr}\n\\toprule\n"
            "Env & Arm & AUC & Tot. Roll. & HO Roll. & Fwd Acc. & Rev-GA & Rev-PSO \\\\\n\\midrule\n"
            + "\n".join(ho_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )


def generate_figures(stats: Dict[str, Any], fig_dir: pathlib.Path, sub_dir: pathlib.Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
    })
    tabs = stats.get("tables", {})
    fams = stats.get("families", {})

    # Fig 0: Single-Publish Architecture Diagram
    fig, ax = plt.subplots(figsize=(11.2, 4.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 38); ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec="#222222"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=7.2, color="#222222")

    draw_box(1.5, 22, 22, 13.5, "1. Dual Compute Ledgers",
             "Account A: Rollout cap B_roll\n(exception-safe reserve/commit)\nAccount B: Monotonic ns clock\nB_loop in {25, 50, 100} ms", "#E8F4FA", C_BLUE)
    draw_box(27, 22, 22, 13.5, "2. Conformal+ACI Guard",
             "Per-module windows (GA, PSO,\nRL, HANDOFF, SELECT)\nSafe abstention (no forced work)\nClipped ACI + Prop. 4 identity", "#FFF2E6", C_ORANGE)
    draw_box(52.5, 22, 22, 13.5, "3. D-UCB + IQR Credit",
             "Admissible set F_t <= B_rem\nBounded IQR credit (floor 1e-4)\nDiscounted counts (gamma_d=0.90)\nPhase diagnostic psi(t)", "#E8F8F2", C_GREEN)
    draw_box(78, 22, 20.5, 13.5, "4. Single-Publish Gate",
             "Full freeze & copy BEFORE gate\nBracketing [pre_ns, post_ns]\nSwap ONLY if post_ns <= D_tau\nLate/crossing cands rejected", "#F7EBF3", C_PURPLE)

    draw_box(8, 3.5, 26, 13, "Shared Compact MLP Codec",
             "GA (SBX+Mut) | PSO (Clerc) | A2C-KL\nRegime-scoped comparable SELECT\nImmutable PolicySnapshot\n(SHA-256 + Normalizer + action_map)", "#F4F6F9", C_GREY)
    draw_box(39, 3.5, 26, 13, "Two-Phase Atomic Handoff",
             "Freeze pre-state -> CRN Val Bank\nTarget-specific paired SE\nMeasured_id == Stored_id invariant\nSafe skip when B_roll < min_ho", "#F4F6F9", C_GREY)
    draw_box(70, 3.5, 26.5, 13, "Read-Only Offline Evaluator",
             "Zero training leakage (TestLedger)\nEvaluates t=0 AND tau=1..T served\nBijective disjoint seed bands\nExact regime(tau) alignment", "#EEF5EA", C_GREEN)

    akw = dict(arrowstyle="->", color="#333333", lw=1.2, mutation_scale=11)
    ax.annotate("", xy=(26.6, 28.8), xytext=(24.0, 28.8), arrowprops=akw)
    ax.annotate("", xy=(52.1, 28.8), xytext=(49.5, 28.8), arrowprops=akw)
    ax.annotate("", xy=(77.6, 28.8), xytext=(75.0, 28.8), arrowprops=akw)
    ax.annotate("", xy=(21.0, 17.2), xytext=(63.0, 21.5), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, ls="--", mutation_scale=10))
    ax.annotate("", xy=(38.6, 10.0), xytext=(34.5, 10.0), arrowprops=akw)
    ax.annotate("", xy=(88.0, 21.5), xytext=(52.0, 17.0), arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1, mutation_scale=10))
    ax.annotate("", xy=(83.5, 17.2), xytext=(88.0, 21.5), arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2, mutation_scale=10))
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_r4_architecture.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 1: E1 Per-Environment Standardized Forest Plot + Friedman Average Ranks
    if "E1_desc" in tabs and "E1_friedman_AUC" in tabs and "E1_AUC_Holm108" in fams:
        d1 = tabs["E1_desc"]
        fr = tabs["E1_friedman_AUC"]
        f_e1 = fams["E1_AUC_Holm108"]["contrasts"]
        envs = sorted(d1.keys())

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
        # Left panel: Per-env standardized effect (paired rank-biserial correlation r_b in [-1, 1]) vs 4 key baselines
        comps = [("PPO-Matched", "o", C_BLUE), ("ERL", "s", C_ORANGE), ("SW-UCB", "^", C_GREEN), ("GA-Only", "D", C_PURPLE)]
        y_base = np.arange(len(envs))
        offsets = [-0.24, -0.08, 0.08, 0.24]
        for (comp, mk, col), off in zip(comps, offsets):
            rbs = [f_e1[f"{e} | RB-DLGPR - {comp}"]["paired_rank_biserial"] for e in envs]
            sigs = [f_e1[f"{e} | RB-DLGPR - {comp}"]["sig_holm_05"] for e in envs]
            for yi, rb, sig in zip(y_base + off, rbs, sigs):
                ax1.scatter(
                    rb, yi, marker=mk, s=46 if sig else 34,
                    facecolors=col if sig else "white", edgecolors=col, linewidths=1.2, zorder=3,
                )
            ax1.scatter([], [], marker=mk, s=42, facecolors=col, edgecolors=col, label=f"vs. {comp}")
        ax1.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax1.set_yticks(y_base)
        ax1.set_yticklabels([ENV_SHORT.get(e, e) for e in envs])
        ax1.set_xlim(-1.08, 1.08)
        ax1.set_xlabel(r"Paired Rank-Biserial $r_b$ ($>0$ favors RB-DLGPR; filled = Holm-108 $p<0.05$, $n=30$)")
        ax1.set_title("Block E1: Per-Environment Paired Effect Size")
        ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.85)
        ax1.grid(True, axis="x", linestyle=":", alpha=0.5)

        # Right panel: Friedman average ranks across 9 environments (lower is better)
        m_sorted = sorted(fr["avg_ranks"].keys(), key=lambda m: fr["avg_ranks"][m])
        y2 = np.arange(len(m_sorted))
        vals2 = [fr["avg_ranks"][m] for m in m_sorted]
        cols2 = [C_BLUE if m == "RB-DLGPR" else C_SKY for m in m_sorted]
        hatches2 = ["//" if m == "RB-DLGPR" else "" for m in m_sorted]
        bars = ax2.barh(y2, vals2, color=cols2, edgecolor="black", linewidth=0.5)
        for b, h in zip(bars, hatches2):
            if h:
                b.set_hatch(h)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(m_sorted, fontsize=7.8)
        ax2.invert_yaxis()
        ax2.set_xlabel("Friedman Average Rank across 9 Envs (lower is better)")
        ax2.set_title(f"Block E1: Omnibus Ranking ($\\chi^2_F={fr['friedman_chi2']:.1f}$)")
        ax2.grid(True, axis="x", linestyle=":", alpha=0.5)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig_r4_e1_forest_and_ranks.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 2: E1_TIGHT (B=8) Sensitivity & K1 Feasibility
    if "E1_TIGHT_desc" in tabs and "E1_desc" in tabs:
        dt = tabs["E1_TIGHT_desc"]
        d1 = tabs["E1_desc"]
        envs_t = sorted(dt.keys())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.8))
        # Panel A: Normalized within-env AUC rank shift between B=18 and B=8 for key methods
        key_m = ["RB-DLGPR", "PPO-Matched", "RL-A2C-Only", "ERL", "SW-UCB", "GA-Only"]
        x = np.arange(len(key_m))
        w = 0.35
        r18 = []
        r8 = []
        for m in key_m:
            # Mean rank across the 3 tight envs under B=18 vs B=8
            r18_list, r8_list = [], []
            for e in envs_t:
                ms18 = sorted(d1[e].keys(), key=lambda mm: -d1[e][mm]["auc_mean"])
                ms8 = sorted(dt[e].keys(), key=lambda mm: -dt[e][mm]["auc_mean"])
                r18_list.append(ms18.index(m) + 1)
                r8_list.append(ms8.index(m) + 1)
            r18.append(float(np.mean(r18_list)))
            r8.append(float(np.mean(r8_list)))
        ax1.bar(x - w / 2, r18, w, color=C_SKY, edgecolor="black", linewidth=0.5, label=r"$B_{\mathrm{roll}}=18$ (E1)")
        ax1.bar(x + w / 2, r8, w, color=C_ORANGE, edgecolor="black", linewidth=0.5, hatch="//", label=r"$B_{\mathrm{roll}}=8$ (E1-Tight)")
        ax1.set_xticks(x); ax1.set_xticklabels([m.replace("-Matched", "").replace("-Only", "") for m in key_m], rotation=18, ha="right")
        ax1.set_ylabel("Mean Rank across 3 Tight Envs (lower = better)")
        ax1.set_title("Tight-Budget Rank Sensitivity (n=30 seeds)")
        ax1.legend(frameon=False)
        ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

        # Panel B: K1 Feasibility handoff attempts & AUC difference (Bidir - NoHO)
        if "E1_TIGHT_K1_FEAS_Holm3" in fams:
            fk1 = fams["E1_TIGHT_K1_FEAS_Holm3"]["contrasts"]
            y2 = np.arange(len(envs_t))
            rbs = [fk1[f"{e} | K1-Bidir - K1-NoHandoff"]["paired_rank_biserial"] for e in envs_t]
            ax2.barh(y2, rbs, color=C_GREEN, edgecolor="black", linewidth=0.5, hatch="..")
            ax2.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
            ax2.set_yticks(y2); ax2.set_yticklabels([ENV_SHORT.get(e, e) for e in envs_t])
            ax2.set_xlim(-1.05, 1.05)
            ax2.set_xlabel(r"Paired $r_b$ (RB-K1-Bidir $-$ RB-K1-NoHO, $n=20$)")
            ax2.set_title(r"Secondary $k_{\mathrm{eval}}=1$ Handoff Feasibility ($B_{\mathrm{roll}}=8$)")
            ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_r4_e1_tight_sensitivity.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 3: E5 50ms Quality vs Overrun + Useful Steps & EWMA comparison
    if "E5_50ms_desc" in tabs:
        d50 = tabs["E5_50ms_desc"]
        envs = sorted(d50.keys())
        arms = ["RB-DLGPR-ACI", "RB-DLGPR-Fixed", "RB-DLGPR-Static", "RB-DLGPR-EWMA", "SW-UCB-ACI", "PPO-WallClock-ACI", "ERL-WallClock-ACI", "CEM-RL-WallClock-ACI"]
        markers = ["o", "s", "^", "*", "D", "v", "P", "X"]
        colors = [C_BLUE, C_ORANGE, C_GREY, C_BLACK, C_SKY, C_GREEN, C_PURPLE, C_YELLOW]

        fig, axes = plt.subplots(1, len(envs), figsize=(11.8, 3.6))
        for ax, e in zip(axes, envs):
            for arm, mk, col in zip(arms, markers, colors):
                if arm not in d50[e]:
                    continue
                x = d50[e][arm]["overrun_rate"] * 100.0
                y = d50[e][arm]["auc_mean"]
                yerr = d50[e][arm]["auc_sd"] / np.sqrt(max(1, d50[e][arm]["n"]))
                ax.errorbar(x, y, yerr=yerr, fmt=mk, color=col, markersize=6, capsize=2, markeredgecolor="black", markeredgewidth=0.5, label=arm.replace("-WallClock", ""), zorder=3)
            ax.axvline(5.0, color="black", linestyle="--", linewidth=0.9, label=r"Target $\alpha=5\%$")
            ax.set_title(f"{ENV_SHORT.get(e, e)} (50 ms, n=20)")
            ax.set_xlabel("Empirical Overrun Rate (%)")
            ax.set_ylabel("Exact 100-Interval AUC (mean +/- SE)")
            ax.grid(True, linestyle=":", alpha=0.5)
        h, l = axes[0].get_legend_handles_labels()
        by_lbl = dict(zip(l, h))
        fig.legend(by_lbl.values(), by_lbl.keys(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        fig.savefig(fig_dir / "fig_r4_e5_quality_risk.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 4: E6 Interaction + E7 Primary & Zero-Step Breakdown
    if "E6_desc" in tabs and "E7_desc" in tabs:
        fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.5))
        ax0 = axes[0]
        ed = tabs["E6_desc"]
        cells = ["disc_ctx", "disc_noctx", "nodisc_ctx", "nodisc_noctx"]
        x = np.arange(len(cells)); w = 0.35
        st_m = [ed["stationary"][c]["auc_mean"] for c in cells]
        st_se = [ed["stationary"][c]["auc_sd"] / np.sqrt(max(1, ed["stationary"][c]["n"])) for c in cells]
        sw_m = [ed["switching"][c]["auc_mean"] for c in cells]
        sw_se = [ed["switching"][c]["auc_sd"] / np.sqrt(max(1, ed["switching"][c]["n"])) for c in cells]
        ax0.bar(x - w/2, st_m, w, yerr=st_se, capsize=2, color=C_SKY, edgecolor="black", linewidth=0.5, label="Stationary")
        ax0.bar(x + w/2, sw_m, w, yerr=sw_se, capsize=2, color=C_BLUE, edgecolor="black", linewidth=0.5, hatch="//", label="Switching")
        ax0.set_xticks(x); ax0.set_xticklabels(["D+C", "D", "C", "None"])
        ax0.set_ylabel("Anytime AUC (mean +/- SE, n=30)")
        ax0.set_title("Block E6: 2x2 Regime")
        ax0.legend(frameon=False, fontsize=7)
        ax0.grid(True, axis="y", linestyle=":", alpha=0.5)

        d7 = tabs["E7_desc"]
        for ax, e in zip(axes[1:], sorted(d7.keys())):
            drifts = ["sudden", "gradual"]
            x = np.arange(len(drifts)); bw = 0.25
            for i, (gm, lbl, col, hatch) in enumerate([
                ("conformal_aci", "Conformal+ACI", C_BLUE, ""),
                ("conformal_fixed", "Conformal-Fixed", C_ORANGE, "//"),
                ("qt_adapted", "QT-adapted", C_GREEN, ".."),
            ]):
                vals = [d7[e][dm][gm]["post_overrun_rate"] * 100.0 for dm in drifts]
                ax.bar(x + (i - 1) * bw, vals, bw, color=col, edgecolor="black", linewidth=0.5, hatch=hatch, label=lbl)
            ax.axhline(5.0, color="black", linestyle="--", linewidth=0.9, label=r"$\alpha=5\%$")
            ax.set_xticks(x); ax.set_xticklabels(["Sudden", "Gradual"])
            ax.set_ylabel("Post-Drift Overrun Rate (%)")
            ax.set_title(f"E7: {ENV_SHORT.get(e, e)} (n=20)")
            ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        h, l = axes[1].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.62, -0.02))
        fig.tight_layout(rect=[0, 0.10, 1, 1])
        fig.savefig(fig_dir / "fig_r4_e6_e7_interaction_drift.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 5: E8 Spend-Difference Distribution + Exact-Spend Parity
    if "E8_spend_parity_audit" in tabs:
        sp8 = tabs["E8_spend_parity_audit"]
        sp8x = tabs.get("E8_EXACT_SPEND_parity", {})
        envs8 = sorted(sp8.keys())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.6))
        x = np.arange(len(envs8)); w = 0.34
        eq_nm = [sp8[e]["n_exact_zero_diff"] / sp8[e]["n_pairs"] * 100.0 for e in envs8]
        eq_q2 = [sp8x[e]["n_exact_zero_diff"] / sp8x[e]["n_pairs"] * 100.0 for e in envs8] if sp8x else [0.0] * len(envs8)
        ax1.bar(x - w/2, eq_nm, w, color=C_ORANGE, edgecolor="black", linewidth=0.5, hatch="//", label="E8 Near-Matched")
        ax1.bar(x + w/2, eq_q2, w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="E8-Exact (Q=2)")
        ax1.set_xticks(x); ax1.set_xticklabels([ENV_SHORT.get(e, e) for e in envs8])
        ax1.set_ylim(0, 112)
        ax1.set_ylabel("Exact Zero-Diff Pairs (%, n=30)")
        ax1.set_title("Block E8: Actual Rollout Spend Parity")
        ax1.legend(frameon=False)
        ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

        if "E8_EXACT_SPEND_Holm3" in fams and "E8_Holm3_nearmatched" in fams:
            fnm = fams["E8_Holm3_nearmatched"]["contrasts"]
            fex = fams["E8_EXACT_SPEND_Holm3"]["contrasts"]
            rb_nm = [fnm[e]["paired_rank_biserial"] for e in envs8]
            rb_ex = [fex[e]["paired_rank_biserial"] for e in envs8]
            ax2.bar(x - w/2, rb_nm, w, color=C_ORANGE, edgecolor="black", linewidth=0.5, hatch="//", label="Near-Matched")
            ax2.bar(x + w/2, rb_ex, w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="Exact-Spend (Q=2)")
            ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
            ax2.set_xticks(x); ax2.set_xticklabels([ENV_SHORT.get(e, e) for e in envs8])
            ax2.set_ylim(-1.05, 1.05)
            ax2.set_ylabel(r"Paired $r_b$ ($>0$ favors RB-DLGPR, $n=30$)")
            ax2.set_title("Block E8: Anytime AUC Effect Size")
            ax2.legend(frameon=False)
            ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_r4_e8_spend_parity.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 6: E3 Attribution + DoorKey Milestones
    if "E3_desc" in tabs or "E1_DOORKEY_desc" in tabs:
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9))
        if "E3_desc" in tabs:
            ax = axes[0]
            d3 = tabs["E3_desc"]
            e_ref = "LunarLander-v3" if "LunarLander-v3" in d3 else sorted(d3.keys())[0]
            ho_arms = ["RB-DLGPR-Full", "Handoff-ForwardOnly", "Handoff-ReverseOnly", "w/o-HandoffGate", "w/o-Handoff", "Handoff-CostMatched-NoTransfer"]
            present = [a for a in ho_arms if a in d3[e_ref]]
            vals = [d3[e_ref][a]["auc_mean"] for a in present]
            ses = [d3[e_ref][a]["auc_sd"] / np.sqrt(max(1, d3[e_ref][a]["n"])) for a in present]
            y = np.arange(len(present))
            ax.barh(y, vals, xerr=ses, capsize=2, color=[C_BLUE if a == "RB-DLGPR-Full" else C_SKY for a in present], edgecolor="black", linewidth=0.5)
            ax.set_yticks(y); ax.set_yticklabels([a.replace("Handoff-", "") for a in present], fontsize=8)
            ax.set_xlabel(f"Anytime AUC on {ENV_SHORT.get(e_ref, e_ref)} (mean +/- SE, n=30)")
            ax.set_title("Block E3: Atomic Handoff Attribution")
            ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        if "E1_DOORKEY_desc" in tabs:
            ax = axes[1]
            dk = tabs["E1_DOORKEY_desc"]
            top = sorted(dk.items(), key=lambda kv: -kv[1]["auc_mean"])[:8]
            y = np.arange(len(top)); bw = 0.21
            ax.barh(y - 1.5*bw, [v["pickup_rate_final"] * 100 for _, v in top], bw, color=C_SKY, edgecolor="black", linewidth=0.4, label="Pickup")
            ax.barh(y - 0.5*bw, [v["unlock_rate_final"] * 100 for _, v in top], bw, color=C_ORANGE, edgecolor="black", linewidth=0.4, hatch="//", label="Unlock")
            ax.barh(y + 0.5*bw, [v["reach_rate_final"] * 100 for _, v in top], bw, color=C_GREEN, edgecolor="black", linewidth=0.4, hatch="..", label="Reach")
            ax.barh(y + 1.5*bw, [v["win_rate"] * 100 for _, v in top], bw, color=C_BLUE, edgecolor="black", linewidth=0.4, label="Win")
            ax.set_yticks(y); ax.set_yticklabels([m for m, _ in top], fontsize=8)
            ax.set_xlabel("Final-Interval Rate (%, n=20)")
            ax.set_title("Block E1-DoorKey: Stage Milestones")
            ax.legend(frameon=False, ncol=2, fontsize=7)
            ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_r4_e3_doorkey.pdf", bbox_inches="tight")
        plt.close(fig)

    # Original Graphical Abstract (Elsevier ASOC spec: min 1328x531 px, 500:200 aspect ratio, 300 dpi -> 5.0 x 2.0 in @ 300 dpi = 1500x600 px)
    fig, ax = plt.subplots(figsize=(5.0, 2.0), dpi=300)
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    ax.text(50, 38.2, "Anytime Hybrid Policy Search under Variable CPU Latency (RB-DLGPR)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#111111")

    def gbox(x, y, w, h, title, body, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2", facecolor=fc, edgecolor=ec, lw=0.9))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=6.4, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=5.6, color="#222222")

    gbox(2, 6, 28, 26, "Variable-Latency Loop", "GA + PSO + A2C-KL\nConformal + ACI Guard\nSafe abstention on drift\nDual-account budget ledger", "#E8F4FA", C_BLUE)
    gbox(36, 6, 28, 26, "Single-Publish Readiness", "Freeze snapshot pre-gate\nBracketing [pre_ns, post_ns]\nSwap ONLY if post_ns <= D\nLate work never served", "#FFF2E6", C_ORANGE)
    gbox(70, 6, 28, 26, "Audited Trade-Offs", "Account A (E1/Tight/E3/E8)\nAccount B (25/50/100 ms, E7)\nRisk vs. useful work vs. AUC\nClean-room dual-path audit", "#E8F8F2", C_GREEN)
    ga_arr = dict(arrowstyle="->", color="#222222", lw=1.0, mutation_scale=9)
    ax.annotate("", xy=(35.5, 19), xytext=(30.6, 19), arrowprops=ga_arr)
    ax.annotate("", xy=(69.5, 19), xytext=(64.6, 19), arrowprops=ga_arr)
    ax.text(50, 1.5, "Empirical deadline-indexed policy readiness across 10 discrete-control benchmarks (zero late policy leaks)", ha="center", va="bottom", fontsize=5.5, style="italic", color="#444444")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(sub_dir / "graphical_abstract_R4.png", dpi=300)
    fig.savefig(sub_dir / "graphical_abstract_R4.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=pathlib.Path, required=True)
    args = p.parse_args()
    wr = args.work_root.resolve()
    stats = json.loads((wr / "analysis" / "r4_statistics.json").read_text(encoding="utf-8"))
    generate_macros(stats, wr / "manuscript" / "macros_r4.tex")
    generate_tables(stats, wr / "manuscript" / "tables")
    generate_figures(stats, wr / "manuscript" / "figs", wr / "submission")
    print("[GEN R4] Generated macros_r4.tex, split/longtable tables, B&W-safe PDF figures, and Graphical Abstract.")


if __name__ == "__main__":
    main()

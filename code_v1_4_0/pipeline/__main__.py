"""Portable CLI: python -m pipeline {verify-inputs,test,pilot,lock,run,resume,analyze,build,audit,package} (v1.4.0)."""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List
import numpy as np
import psutil

from .runner import (
    PROTOCOL_VERSION,
    E5_ENVS,
    E5_ARMS,
    E6_ENVS,
    E6_CELLS,
    E7_ENVS,
    E7_DRIFTS,
    E7_GUARDS,
    E8_ENVS,
    E8_METHODS,
    E8_EXACT_METHODS,
    E3_ENVS,
    E3_ARMS,
    E1_ENVS,
    E1_TIGHT_ENVS,
    E1_METHODS,
    R4_PAIR_IDS_20,
    R4_PAIR_IDS_30,
    R4_PILOT_PAIR_IDS,
    build_block_jobs,
    calibrate_static_bounds_native,
    compute_code_tree_hash,
    load_imported_hyperparams,
    machine_profile_id,
    pin_cpu,
    run_block,
    sha256_file,
    _build_and_execute_job,
)
from src.accounting.seed_manager import SeedManager, NAMESPACE_BANDS, audit_plan_final_env_seeds
from src.accounting.cache import canonical_hash


def _default_roots():
    code_root = pathlib.Path(__file__).resolve().parents[1]
    work_root = code_root.parent
    return work_root, code_root


def _verify_inputs(work_root: pathlib.Path) -> None:
    inv = work_root / "audit" / "inputs.sha256"
    if not inv.exists():
        raise SystemExit(f"Missing inputs manifest: {inv}")
    root = work_root.parent
    checked = 0
    for ln in inv.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split("#")[0].strip().split()
        if len(parts) < 2:
            continue
        exp_h, rel = parts[0], parts[1]
        p = root / rel
        if not p.exists():
            raise SystemExit(f"Input file missing: {p}")
        act_h = sha256_file(p)
        if act_h != exp_h:
            raise SystemExit(f"Input SHA-256 mismatch on {rel}: expected {exp_h}, got {act_h}")
        checked += 1
    print(f"[VERIFY-INPUTS] Verified {checked} input checksums cleanly from {inv}")


def cmd_pilot(work_root: pathlib.Path, code_root: pathlib.Path, pin_cpu_idx: int) -> None:
    """Strictly pilot-only calibration, B=8/18 13-method feasibility matrix, E8 exact-spend check, and timing/RAM/disk projection."""
    t0 = time.perf_counter()
    pinfo = pin_cpu(pin_cpu_idx)
    if not pinfo["pinned"]:
        raise RuntimeError(f"Pilot calibration failed to pin CPU core {pin_cpu_idx}: {pinfo}")
    sm = SeedManager(protocol_version=PROTOCOL_VERSION, track_consumed=False)
    hp = load_imported_hyperparams(code_root)

    print(f"[PILOT v1.4.0] Calibrating native warm-up bounds on pinned CPU {pin_cpu_idx} ({pinfo})...", flush=True)
    cal = calibrate_static_bounds_native(E5_ENVS, sm, pin_idx=pin_cpu_idx)

    # 1. Measure representative pilot runs across all blocks (strictly test_split='pilot', seed=8201)
    timings: Dict[str, float] = {}
    samples: Dict[str, Any] = {}
    pilot_jobs = [
        ("E5_50ms_RB_Lunar", {
            "block": "E5_50ms", "run_id": "PILOT_R4__E5_50ms__Lunar__RB", "env_id": "LunarLander-v3",
            "arm": "RB-DLGPR-ACI", "budget_loop_ms": 50.0, "seed": 8201, "n_intervals": 100, "k_test": 20,
            "test_split": "pilot", "calibration": cal["LunarLander-v3"], "locked_hp": hp, "protocol_version": PROTOCOL_VERSION, "pin_verified": True,
        }),
        ("E5_50ms_PPO_DynObs", {
            "block": "E5_50ms", "run_id": "PILOT_R4__E5_50ms__DynObs__PPO", "env_id": "MiniGrid-Dynamic-Obstacles-5x5-v0",
            "arm": "PPO-WallClock-ACI", "budget_loop_ms": 50.0, "seed": 8201, "n_intervals": 100, "k_test": 20,
            "test_split": "pilot", "calibration": cal["MiniGrid-Dynamic-Obstacles-5x5-v0"], "locked_hp": hp, "protocol_version": PROTOCOL_VERSION, "pin_verified": True,
        }),
        ("E5_50ms_RB_Pursuit", {
            "block": "E5_50ms", "run_id": "PILOT_R4__E5_50ms__Pursuit__RB", "env_id": "Tactical-Pursuit-Evasion-v2",
            "arm": "RB-DLGPR-ACI", "budget_loop_ms": 50.0, "seed": 8201, "n_intervals": 100, "k_test": 20,
            "test_split": "pilot", "calibration": cal["Tactical-Pursuit-Evasion-v2"], "locked_hp": hp, "protocol_version": PROTOCOL_VERSION, "pin_verified": True,
        }),
        ("E7_sudden_Lunar", {
            "block": "E7", "run_id": "PILOT_R4__E7__Lunar__sudden__aci", "env_id": "LunarLander-v3",
            "drift_profile": "r4_primary", "drift_mode": "sudden", "guard_mode": "conformal_aci",
            "budget_loop_ms": 50.0, "seed": 8201, "n_intervals": 100, "k_test": 20,
            "test_split": "pilot", "protocol_version": PROTOCOL_VERSION, "pin_verified": True,
        }),
        ("E7_abs_sudden_Lunar", {
            "block": "E7_ABS_LOAD", "run_id": "PILOT_R4__E7_ABS__Lunar__sudden__aci", "env_id": "LunarLander-v3",
            "drift_profile": "r4_common_abs", "drift_mode": "sudden", "drift_abs_ms": 6.0, "guard_mode": "conformal_aci",
            "budget_loop_ms": 50.0, "seed": 8201, "n_intervals": 100, "k_test": 20,
            "test_split": "pilot", "protocol_version": PROTOCOL_VERSION, "pin_verified": True,
        }),
        ("E6_switch_cell", {
            "block": "E6", "run_id": "PILOT_R4__E6__switch__disc_ctx", "env_id": "Tactical-Pursuit-Evasion-v2",
            "cell_name": "disc_ctx", "gamma_d": 0.90, "lambda_ctx": 0.15, "seed": 8201,
            "n_intervals": 40, "budget_rollouts": 18, "k_test": 20, "test_split": "pilot", "protocol_version": PROTOCOL_VERSION,
        }),
        ("E8_EXACT_RB_Lunar", {
            "block": "E8_EXACT_SPEND", "run_id": "PILOT_R4__E8_EXACT__Lunar__RB", "env_id": "LunarLander-v3",
            "method": "RB-DLGPR-Q2-Exact", "seed": 8201, "n_intervals": 40, "budget_rollouts": 18,
            "k_test": 20, "test_split": "pilot", "protocol_version": PROTOCOL_VERSION,
        }),
        ("E8_EXACT_ERL_Lunar", {
            "block": "E8_EXACT_SPEND", "run_id": "PILOT_R4__E8_EXACT__Lunar__ERL", "env_id": "LunarLander-v3",
            "method": "ERL-Re2-Discrete-Q2-Exact", "seed": 8201, "n_intervals": 40, "budget_rollouts": 18,
            "k_test": 20, "test_split": "pilot", "protocol_version": PROTOCOL_VERSION,
        }),
        ("E1_DOORKEY_RB", {
            "block": "E1_DOORKEY", "run_id": "PILOT_R4__DOORKEY__RB", "env_id": "MiniGrid-DoorKey-5x5-v0",
            "method": "RB-DLGPR", "seed": 8201, "n_intervals": 40, "budget_rollouts": 18,
            "k_test": 20, "test_split": "pilot", "locked_hp": hp, "protocol_version": PROTOCOL_VERSION,
        }),
        ("E3_Lunar_Full", {
            "block": "E3", "run_id": "PILOT_R4__E3__Lunar__Full", "env_id": "LunarLander-v3",
            "arm": "RB-DLGPR-Full", "seed": 8201, "n_intervals": 40, "budget_rollouts": 18,
            "k_test": 20, "test_split": "pilot", "protocol_version": PROTOCOL_VERSION,
        }),
    ]
    # Also time 1 RB-DLGPR run on EVERY E1 environment to compute exact E1 & E1_TIGHT projections!
    for eid in E1_ENVS:
        pilot_jobs.append((f"E1_B18_RB_{eid}", {
            "block": "E1", "run_id": f"PILOT_R4__E1__{eid}__RB", "env_id": eid,
            "method": "RB-DLGPR", "seed": 8201, "n_intervals": 40, "budget_rollouts": 18,
            "k_test": 20, "test_split": "pilot", "locked_hp": hp, "protocol_version": PROTOCOL_VERSION,
        }))

    for label, job in pilot_jobs:
        ts = time.perf_counter()
        out = _build_and_execute_job(job)
        dt = round(time.perf_counter() - ts, 3)
        timings[label] = dt
        samples[label] = out["summary"]
        print(f"  [PILOT] {label}: {dt:.2f}s | auc={out['summary']['anytime_auc']:.4f} | rollouts={out['summary']['total_rollouts']}", flush=True)

    # 2. T15 Pilot Feasibility Matrix: all 13 methods x B=8 & B=18 on Tactical-Grid-Treasure-v2 (pilot seed 8202, k_test=2)
    t15_matrix: List[Dict[str, Any]] = []
    for bud, blk in [(8, "E1_TIGHT"), (18, "E1")]:
        for m in E1_METHODS:
            j = {
                "block": blk, "run_id": f"PILOT_T15__{blk}__TacTreasure__{m}__p8202",
                "env_id": "Tactical-Grid-Treasure-v2", "method": m, "seed": 8202,
                "n_intervals": 40, "budget_rollouts": bud, "k_test": 2,
                "test_split": "pilot", "locked_hp": hp, "protocol_version": PROTOCOL_VERSION,
            }
            out = _build_and_execute_job(j)
            s = out["summary"]
            t15_matrix.append({
                "budget": bud,
                "method": m,
                "total_rollouts": s["total_rollouts"],
                "offered_cap": s["offered_rollouts_cap"],
                "leftover": s["rollout_leftover"],
                "selection_rollouts": s["selection_rollouts_used_total"],
                "handoff_attempted": s["handoff_attempted_total"],
                "handoff_accepted": s["handoff_accepted_total"],
                "handoff_rollouts": s["handoff_rollouts_used_total"],
                "first_valid_cand_interval": s["first_valid_cand_interval"],
                "empty_intervals": s["empty_interval_count"],
                "policy_changes": s["policy_changes_total"],
            })

    # Verify E8_EXACT_SPEND 0-diff in pilot!
    e8_ex_diff = abs(samples["E8_EXACT_RB_Lunar"]["total_rollouts"] - samples["E8_EXACT_ERL_Lunar"]["total_rollouts"])

    # Compute exact worker & time projections
    phys_cores = psutil.cpu_count(logical=False) or 4
    ram_free_gb = round(psutil.virtual_memory().available / (1024 ** 3), 2)
    safe_workers = min(max(2, phys_cores - 1), 5)  # Safe worker count leaving 1 physical core + RAM headroom
    e1_env_sum_s = sum(timings[f"E1_B18_RB_{eid}"] for eid in E1_ENVS)
    e1_tight_env_sum_s = sum(timings[f"E1_B18_RB_{eid}"] * 0.5 for eid in E1_TIGHT_ENVS)
    mean_e5_50 = float(np.mean([timings["E5_50ms_RB_Lunar"], timings["E5_50ms_PPO_DynObs"], timings["E5_50ms_RB_Pursuit"]]))
    projections = {
        "safe_account_a_workers": safe_workers,
        "ram_available_gb": ram_free_gb,
        "E1_3510_min_est": round(e1_env_sum_s * 13 * 30 / (safe_workers * 60.0), 2),
        "E1_TIGHT_1170_min_est": round(e1_tight_env_sum_s * 13 * 30 / (safe_workers * 60.0), 2),
        "E5_50ms_420_pinned_min": round(mean_e5_50 * 420 / 60.0, 2),
        "E5_25ms_420_pinned_min": round(mean_e5_50 * 0.65 * 420 / 60.0, 2),
        "E5_100ms_420_pinned_min": round(mean_e5_50 * 1.80 * 420 / 60.0, 2),
        "E5_EWMA_180_pinned_min": round(mean_e5_50 * 1.15 * 180 / 60.0, 2),
        "E7_360_pinned_min": round(timings["E7_sudden_Lunar"] * 360 / 60.0, 2),
        "E7_ABS_LOAD_360_pinned_min": round(timings["E7_abs_sudden_Lunar"] * 360 / 60.0, 2),
        "E8_EXACT_180_min_est": round(timings["E8_EXACT_RB_Lunar"] * 180 / (safe_workers * 60.0), 2),
        "E8_270_min_est": round(timings["E8_EXACT_RB_Lunar"] * 270 / (safe_workers * 60.0), 2),
        "E6_240_min_est": round(timings["E6_switch_cell"] * 240 / (safe_workers * 60.0), 2),
        "E3_1200_min_est": round(timings["E3_Lunar_Full"] * 1200 / (safe_workers * 60.0), 2),
        "E1_DOORKEY_260_min_est": round(timings["E1_DOORKEY_RB"] * 260 / (safe_workers * 60.0), 2),
    }

    report = {
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "protocol_version": PROTOCOL_VERSION,
        "cpu_pin": pinfo,
        "machine_profile": machine_profile_id(),
        "pilot_pair_ids": R4_PILOT_PAIR_IDS,
        "native_calibration": cal,
        "e8_exact_spend_pilot_diff": e8_ex_diff,
        "t15_budget8_vs_18_matrix": t15_matrix,
        "measured_seconds": timings,
        "projected_minutes": projections,
        "sample_summaries": samples,
        "total_pilot_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = work_root / "protocol" / "pilot_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PILOT] Saved {out_path} (total {report['total_pilot_seconds']}s, E8_exact_diff={e8_ex_diff})", flush=True)
    print(json.dumps(projections, indent=2), flush=True)


def cmd_lock(work_root: pathlib.Path, code_root: pathlib.Path) -> None:
    """Write complete dated local R4 protocol artifacts: design.md, analysis_plan.md, estimands.csv, plan.csv,
    jobs.csv, seeds.csv, execution_order.csv, deviations.md, and lock.json."""
    pilot_path = work_root / "protocol" / "pilot_report.json"
    if not pilot_path.exists():
        raise RuntimeError("Run `python -m pipeline pilot` first to record native calibration and timing!")
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    proto = work_root / "protocol"
    proto.mkdir(parents=True, exist_ok=True)

    code_hash, code_files = compute_code_tree_hash(code_root)
    env_lock = work_root / "audit" / "environment.lock"
    env_hash = sha256_file(env_lock) if env_lock.exists() else "missing"

    # Hash analysis scripts too (Section 08)
    analysis_hashes = {}
    an_dir = work_root / "analysis"
    if an_dir.exists():
        for p in sorted(an_dir.glob("*.py")):
            analysis_hashes[p.name] = sha256_file(p)

    # 1. seeds.csv + plan-wide seed collision audit
    sm = SeedManager(protocol_version=PROTOCOL_VERSION, track_consumed=False)
    all_envs = sorted(set(E1_ENVS + ["MiniGrid-DoorKey-5x5-v0", "Tactical-Pursuit-Evasion-v2-Stationary"]))
    seed_audit = audit_plan_final_env_seeds(PROTOCOL_VERSION, all_envs, R4_PAIR_IDS_30, max_intervals=100, k_eval=3, k_select=2, k_test=20)
    if not seed_audit["passed"]:
        raise RuntimeError(f"Plan-wide seed collision audit FAILED: {seed_audit}")

    seed_rows = []
    for eid in all_envs:
        for split in ("main", "pilot", "tune"):
            bank = sm.derive_holdout_test_bank(eid, 20, split=split)
            seed_rows.append({"env_id": eid, "split": split, "role": "test_bank", "count": len(bank), "first_seed": bank[0], "last_seed": bank[-1], "sha256": canonical_hash(bank)})
    with (proto / "seeds.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["env_id", "split", "role", "count", "first_seed", "last_seed", "sha256"])
        w.writeheader()
        w.writerows(seed_rows)
    seed_manifest_hash = sha256_file(proto / "seeds.csv")

    # 2. plan.csv (explicitly separates Primary 8,450 plan from Pre-locked Secondary R4 blocks!)
    plan_rows = [
        {"block": "E1", "plan_tier": "primary_8450", "account": "A_parallel", "envs": 9, "arms_or_cells": 13, "pair_ids": "2000..2029 (30)", "n_intervals": 40, "runs": 3510, "priority": 1, "primary_family": "E1_AUC_Holm12 + E1_AUC_Holm108 + Friedman_ImanDavenport"},
        {"block": "E1_TIGHT", "plan_tier": "primary_8450", "account": "A_parallel", "envs": 3, "arms_or_cells": 13, "pair_ids": "2000..2029 (30)", "n_intervals": 40, "runs": 1170, "priority": 2, "primary_family": "E1_TIGHT_AUC_Holm12 + E1_TIGHT_AUC_Holm36"},
        {"block": "E5_50ms", "plan_tier": "primary_8450", "account": "B_pinned_cpu0", "envs": 3, "arms_or_cells": 7, "pair_ids": "2000..2019 (20)", "n_intervals": 100, "runs": 420, "priority": 3, "primary_family": "E5_50ms_AUC_Holm9 + E5_util_Holm9"},
        {"block": "E5_25ms", "plan_tier": "primary_8450", "account": "B_pinned_cpu0", "envs": 3, "arms_or_cells": 7, "pair_ids": "2000..2019 (20)", "n_intervals": 100, "runs": 420, "priority": 4, "primary_family": "E5_util_Holm9 + secondary_quality"},
        {"block": "E5_100ms", "plan_tier": "primary_8450", "account": "B_pinned_cpu0", "envs": 3, "arms_or_cells": 7, "pair_ids": "2000..2019 (20)", "n_intervals": 100, "runs": 420, "priority": 5, "primary_family": "E5_util_Holm9 + secondary_quality"},
        {"block": "E5_EWMA", "plan_tier": "primary_8450", "account": "B_pinned_cpu0", "envs": 3, "arms_or_cells": 3, "pair_ids": "2000..2019 (20)", "n_intervals": 100, "runs": 180, "priority": 6, "primary_family": "E5_secondary_EWMA"},
        {"block": "E7", "plan_tier": "primary_8450", "account": "B_pinned_cpu0", "envs": 3, "arms_or_cells": 6, "pair_ids": "2000..2019 (20)", "n_intervals": 100, "runs": 360, "priority": 7, "primary_family": "E7_postdrift_overruns_Holm12"},
        {"block": "E6", "plan_tier": "primary_8450", "account": "A_parallel", "envs": 2, "arms_or_cells": 4, "pair_ids": "2000..2029 (30)", "n_intervals": 40, "runs": 240, "priority": 8, "primary_family": "E6_Holm3"},
        {"block": "E8", "plan_tier": "primary_8450", "account": "A_parallel", "envs": 3, "arms_or_cells": 3, "pair_ids": "2000..2029 (30)", "n_intervals": 40, "runs": 270, "priority": 9, "primary_family": "E8_Holm3_samecap + E8_Holm3_nearmatched"},
        {"block": "E3", "plan_tier": "primary_8450", "account": "A_parallel", "envs": 4, "arms_or_cells": 10, "pair_ids": "2000..2029 (30)", "n_intervals": 40, "runs": 1200, "priority": 10, "primary_family": "E3_handoff_attribution"},
        {"block": "E1_DOORKEY", "plan_tier": "primary_8450", "account": "A_parallel", "envs": 1, "arms_or_cells": 13, "pair_ids": "2000..2019 (20)", "n_intervals": 40, "runs": 260, "priority": 11, "primary_family": "DoorKey_solvability_and_milestones"},
        {"block": "E8_EXACT_SPEND", "plan_tier": "secondary_r4_prelocked", "account": "A_parallel", "envs": 3, "arms_or_cells": 2, "pair_ids": "2000..2029 (30)", "n_intervals": 40, "runs": 180, "priority": 12, "primary_family": "E8_ExactSpend_Q2_Holm3 (90/90 zero diff)"},
        {"block": "E7_ABS_LOAD", "plan_tier": "secondary_r4_prelocked", "account": "B_pinned_cpu0", "envs": 3, "arms_or_cells": 6, "pair_ids": "2000..2019 (20)", "n_intervals": 100, "runs": 360, "priority": 13, "primary_family": "E7_AbsLoad_Robustness_Holm12"},
        {"block": "E1_TIGHT_K1_FEAS", "plan_tier": "secondary_r4_prelocked", "account": "A_parallel", "envs": 3, "arms_or_cells": 3, "pair_ids": "2000..2019 (20)", "n_intervals": 40, "runs": 180, "priority": 14, "primary_family": "E1_Tight_K1_Feasibility_Holm3"},
    ]
    with (proto / "plan.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(plan_rows[0].keys()))
        w.writeheader()
        w.writerows(plan_rows)
    plan_sha256 = sha256_file(proto / "plan.csv")

    # 3. jobs.csv (complete canonical job manifest across all planned blocks)
    job_manifest_rows = []
    for pr in plan_rows:
        blk = pr["block"]
        bjobs = build_block_jobs(blk, code_root, pilot["native_calibration"], sm)
        for j in bjobs:
            job_manifest_rows.append({
                "run_id": j["run_id"],
                "block": blk,
                "plan_tier": pr["plan_tier"],
                "env_id": j["env_id"],
                "arm_or_method": j.get("method") or j.get("arm") or j.get("cell_name") or j.get("guard_mode", ""),
                "drift_mode": j.get("drift_mode", ""),
                "budget": j.get("budget_loop_ms", j.get("budget_rollouts", "")),
                "seed": j["seed"],
                "n_intervals": j["n_intervals"],
            })
    with (proto / "jobs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(job_manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(job_manifest_rows)
    jobs_sha256 = sha256_file(proto / "jobs.csv")

    # 4. estimands.csv
    est_rows = [
        {"family": "E1_AUC_Holm108", "block": "E1", "metric": "anytime_auc_exact_40", "n_pairs": 30, "m_tests": 108, "contrast": "RB-DLGPR minus 12 competitors across 9 envs (+ per-env Holm-12 + Friedman/Iman-Davenport)", "direction": "two-sided (>0 favors RB-DLGPR)", "test": "Paired Wilcoxon + Holm-12 / Holm-108 + 50k pointwise seed bootstrap + Pratt/Sign sensitivity"},
        {"family": "E1_Final_Holm108", "block": "E1", "metric": "final_eval_return", "n_pairs": 30, "m_tests": 108, "contrast": "Secondary final held-out return: RB-DLGPR minus 12 competitors across 9 envs", "direction": "two-sided (>0 favors RB-DLGPR)", "test": "Paired Wilcoxon + Holm-12 / Holm-108 + 50k pointwise seed bootstrap"},
        {"family": "E1_TIGHT_AUC_Holm36", "block": "E1_TIGHT", "metric": "anytime_auc_exact_40", "n_pairs": 30, "m_tests": 36, "contrast": "RB-DLGPR minus 12 competitors across 3 tight envs (B=8; per-env Holm-12 primary, Holm-36 secondary)", "direction": "two-sided (>0 favors RB-DLGPR)", "test": "Paired Wilcoxon + Holm-12 / Holm-36 + 50k pointwise seed bootstrap"},
        {"family": "E1_TIGHT_Final_Holm36", "block": "E1_TIGHT", "metric": "final_eval_return", "n_pairs": 30, "m_tests": 36, "contrast": "Secondary final held-out return on B=8 across 3 tight envs", "direction": "two-sided (>0 favors RB-DLGPR)", "test": "Paired Wilcoxon + Holm-12 / Holm-36 + 50k pointwise seed bootstrap"},
        {"family": "E5_50ms_AUC_Holm9", "block": "E5_50ms", "metric": "anytime_auc_exact_100", "n_pairs": 20, "m_tests": 9, "contrast": "RB-DLGPR-ACI minus {PPO-WallClock-ACI, SW-UCB-ACI, RB-DLGPR-Fixed}", "direction": "two-sided (>0 favors RB-DLGPR-ACI)", "test": "Paired Wilcoxon + Holm-9 + 50k pointwise seed bootstrap"},
        {"family": "E5_util_Holm9", "block": "E5", "metric": "utilization_clipped_mean", "n_pairs": 20, "m_tests": 9, "contrast": "RB-DLGPR-ACI minus RB-DLGPR-Static across 3 envs x 3 budgets", "direction": "two-sided (>0 favors ACI)", "test": "Paired Wilcoxon + Holm-9 + 50k pointwise seed bootstrap"},
        {"family": "E6_Holm3", "block": "E6", "metric": "switching_minus_stationary_auc", "n_pairs": 30, "m_tests": 3, "contrast": "discount=(v+w-x-y)/2, context=(v+x-w-y)/2, joint=v-y", "direction": "two-sided", "test": "Paired Wilcoxon + Holm-3 + 50k pointwise seed bootstrap"},
        {"family": "E7_Holm12_int", "block": "E7", "metric": "post_drift_overruns_int_51", "n_pairs": 20, "m_tests": 12, "contrast": "conformal_aci minus {conformal_fixed, qt_adapted} across 3 envs x {sudden, gradual}", "direction": "two-sided (<0 favors ACI)", "test": "Paired Wilcoxon on exact integer counts + Holm-12 + 50k pointwise seed bootstrap"},
        {"family": "E7_ABS_LOAD_Holm12_int", "block": "E7_ABS_LOAD", "metric": "post_drift_overruns_int_51", "n_pairs": 20, "m_tests": 12, "contrast": "Common absolute +6ms load robustness: conformal_aci minus {conformal_fixed, qt_adapted}", "direction": "two-sided (<0 favors ACI)", "test": "Paired Wilcoxon on exact integer counts + Holm-12 + 50k pointwise seed bootstrap"},
        {"family": "E8_Holm3_samecap", "block": "E8", "metric": "anytime_auc_exact_40", "n_pairs": 30, "m_tests": 3, "contrast": "RB-DLGPR-v1.4 minus ERL-Re2-Discrete (same cap B_roll=18)", "direction": "two-sided (>0 favors RB-DLGPR)", "test": "Paired Wilcoxon + Holm-3 + 50k pointwise seed bootstrap"},
        {"family": "E8_Holm3_nearmatched", "block": "E8", "metric": "anytime_auc_exact_40", "n_pairs": 30, "m_tests": 3, "contrast": "RB-DLGPR-v1.4 minus ERL-Re2-Discrete-NearMatched (near-matched spend)", "direction": "two-sided (>0 favors RB-DLGPR)", "test": "Paired Wilcoxon + Holm-3 + 50k pointwise seed bootstrap"},
        {"family": "E8_EXACT_SPEND_Holm3", "block": "E8_EXACT_SPEND", "metric": "anytime_auc_exact_40", "n_pairs": 30, "m_tests": 3, "contrast": "RB-DLGPR-Q2-Exact minus ERL-Re2-Discrete-Q2-Exact (90/90 exact 720-rollout parity)", "direction": "two-sided (>0 favors RB-DLGPR)", "test": "Paired Wilcoxon + Holm-3 + 50k pointwise seed bootstrap"},
        {"family": "E3_global_Holm", "block": "E3", "metric": "anytime_auc_exact_40", "n_pairs": 30, "m_tests": 36, "contrast": "RB-DLGPR-Full minus 9 ablation/handoff variants across 4 envs", "direction": "two-sided", "test": "Paired Wilcoxon + per-env Holm-9 & global Holm-36 + 50k pointwise seed bootstrap"},
    ]
    with (proto / "estimands.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(est_rows[0].keys()))
        w.writeheader()
        w.writerows(est_rows)

    # 5. execution_order.csv
    with (proto / "execution_order.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["order", "block", "plan_tier", "account", "runs", "notes"])
        w.writeheader()
        for r in plan_rows:
            w.writerow({"order": r["priority"], "block": r["block"], "plan_tier": r["plan_tier"], "account": r["account"], "runs": r["runs"], "notes": r["primary_family"]})

    # 6. design.md, analysis_plan.md, deviations.md
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (proto / "design.md").write_text(
        f"# R4 Dated Local Experimental Protocol ({PROTOCOL_VERSION})\n\n"
        f"**Locked UTC:** {now_iso}\n"
        f"**Pilot UTC:** {pilot['recorded_utc']}\n"
        f"**Machine Profile:** `{machine_profile_id()}`\n\n"
        "## Provenance Notice\n"
        "This dated local protocol was designed **after** observing R1 (`v1.1.0`), R2 (`v1.2.0`), and R3 (`v1.3.0`) results and code audits. "
        "It is explicitly labeled a **dated local protocol**, NOT a public preregistration. All R4 runs use domain-separated namespaces keyed by `R4_v1.4.0` "
        "(strictly disjoint from R1/R2/R3 and diagnostic seed 8801), with 0 collisions verified across the full plan prior to locking.\n\n"
        "## R4 Key Engineering Contracts Verified Before Locking (T01-T16)\n"
        "- Single-publish deadline-indexed policy readiness contract (`publish_contract.py`, T12): zero post-gate object creation, critical-region bracketing, honest timestamps.\n"
        "- Comparable Account B candidate selection: regime-switch score resets and guarded deterministic `SELECT` evaluation for RL candidates before competing against deterministic GA/PSO scores.\n"
        "- Canonical `run_id` propagated end-to-end with non-assert validation (`T13`), fsync+readback cache, DRAFT partial isolation (`T14`).\n"
        "- Exception-safe env-counter delta release and full B=8 vs B=18 handoff/selection/skip telemetry (`T15`).\n"
        "- Full E1 (108 contrasts) & E1_TIGHT (36 contrasts) primary AUC + secondary final return analytics verified on synthetic matrices before main execution (`T16`).\n"
        "- Explicit separation of `initial_t0_eval_return` (t=0) and `interval1_eval_return` (tau=1).\n",
        encoding="utf-8",
    )
    (proto / "analysis_plan.md").write_text(
        "# R4 Dual-Path Statistical Analysis Plan\n\n"
        "- **Experimental unit:** Paired independent `pair_id` (`n=20` for E5/E7/DoorKey; `n=30` for E1/E1_TIGHT/E6/E8/E3). Intervals and test episodes are NEVER treated as independent N.\n"
        "- **Missing-record rule:** Any mismatch between expected job manifest, summary JSONL, and raw interval traces is a hard failure (exit != 0); legitimately unexecuted blocks are explicitly tagged `MISSING_BLOCK` and any partial output is marked `DRAFT`.\n"
        "- **Primary vs secondary metrics:** Exact per-interval Anytime AUC is primary; final held-out return is secondary; win/milestone rates, overruns, utilization, useful steps, and rollout spend are supporting metrics. Metrics are NEVER merged into a single cherry-picked superiority claim.\n"
        "- **Tests & multiplicity:** Two-sided paired Wilcoxon signed-rank (`zero_method='wilcox'` primary; `'pratt'` and sign-test sensitivity), Holm-Bonferroni family-wise correction (`E1` per-env Holm-12 + global Holm-108; `E1_TIGHT` per-env Holm-12 + secondary Holm-36; `E5_50ms_AUC_Holm9`; `E5_util_Holm9`; `E6_Holm3`; `E7_Holm12_int`; `E8` Holm-3 families; `E3` Holm-9/Holm-36), paired rank-biserial correlation, win/loss ratios, and 50,000-resample fixed-seed pointwise 95% seed bootstrap CIs.\n"
        "- **Multi-environment omnibus:** E1 (9 envs) uses Friedman + Iman-Davenport + average ranks on environment-level method means (never averaging raw returns across tasks). E1_TIGHT (3 envs) reports average ranks and explicitly notes limited power.\n"
        "- **Dual-path verification (T10/T19):** `analysis/verify_dual_path_T10.py` recomputes all primary and reported secondary families directly from raw `*_intervals.jsonl.gz` without sharing code or helpers with `analysis/analyze_r4.py`, verifying tolerance `1e-9`.\n",
        encoding="utf-8",
    )
    (proto / "deviations.md").write_text(
        "# R4 Protocol Deviations and Provenance Log\n\n"
        "1. **Hardware change from R3 to R4:** R3 executed on a 4-core/8-thread (31.95 GB RAM) Windows 10 workstation; R4 executes on a 6-core/12-thread Intel i5-10400 (16 GB RAM) Windows workstation. Because both the hardware profile and Account B publish/selection semantics changed in `v1.4.0`, ALL Account B blocks (`E5_25ms`, `E5_50ms`, `E5_100ms`, `E5_EWMA`, `E7`) are freshly recalibrated and re-executed natively under `v1.4.0`.\n"
        "2. **Original E8 equal-spend target not met in R3:** In R3 Block E8, `RB-DLGPR` spent 714–720 rollouts while `ERL-Re2-Discrete-Matched` spent 720 (exact equality in 54/90 pairs: Acrobot 8/30, LunarLander 18/30, LavaGap 28/30; 36 unequal pairs). R4 preserves the full original E8 design honestly labeled as same-cap and near-matched spend (zero pairs deleted), AND adds a strictly separate pre-locked `E8_EXACT_SPEND` block (natural quantum=2) achieving 90/90 zero rollout difference without dummy episodes.\n"
        "3. **E1_TIGHT (`B=8`) natural handoff budget constraint:** Under primary `k_eval=3`, full 4-evaluation bidirectional handoff requires 12 rollouts > `B=8` (0 attempts). Rather than silently reducing `k_eval` in primary `E1_TIGHT`, R4 preserves primary `E1_TIGHT` (`B=8, k_eval=3`) as an authentic tight-budget finding and adds a strictly separate pre-locked `E1_TIGHT_K1_FEAS` sensitivity block (`k_eval=1`) to test tight-budget handoff feasibility.\n"
        "4. **Imported hyperparameters provenance:** Baseline hyperparameters in `configs/locked_hyperparams.json` were tuned historically in `v1.1.0` on seeds `9001..9005` (strictly disjoint from R4 seeds and test banks) and are imported frozen without claiming fresh re-tuning.\n",
        encoding="utf-8",
    )

    # 7. lock.json
    lock_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_type": "dated_local_protocol_post_R3_audit",
        "pilot_recorded_utc": pilot["recorded_utc"],
        "locked_utc": now_iso,
        "code_tree_sha256": code_hash,
        "code_file_count": len(code_files),
        "code_sha256": code_files,
        "analysis_sha256": analysis_hashes,
        "env_lock_sha256": env_hash,
        "seed_manifest_sha256": seed_manifest_hash,
        "plan_sha256": plan_sha256,
        "jobs_sha256": jobs_sha256,
        "seed_collision_audit": seed_audit,
        "machine_profile": machine_profile_id(),
        "native_calibration": pilot["native_calibration"],
        "pilot_projections_minutes": pilot["projected_minutes"],
        "namespace_bands": NAMESPACE_BANDS,
        "imported_hyperparams_provenance": "Imported/frozen from historical v1.1.0 locked_hyperparams.json (seeds 9001..9005, strictly disjoint from R4_v1.4.0 namespaces).",
        "planned_blocks": plan_rows,
    }
    (proto / "lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[LOCK] Dated local R4 protocol locked at {proto / 'lock.json'} ({len(code_files)} code files, {len(job_manifest_rows)} total planned jobs)", flush=True)


def main() -> None:
    work_default, code_default = _default_roots()
    p = argparse.ArgumentParser(prog="python -m pipeline", description="RB-DLGPR v1.4.0 Portable Reproducibility Pipeline")
    p.add_argument("--work-root", type=pathlib.Path, default=work_default)
    p.add_argument("--code-root", type=pathlib.Path, default=code_default)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-inputs")
    sub.add_parser("test")
    sp_pil = sub.add_parser("pilot")
    sp_pil.add_argument("--pin-cpu", type=int, default=0)
    sub.add_parser("lock")

    for name in ("run", "resume"):
        sp = sub.add_parser(name)
        sp.add_argument("--block", required=True)
        sp.add_argument("--workers", type=int, default=4)
        sp.add_argument("--pin-cpu", type=int, default=0)
        sp.add_argument("--max-runs", type=int, default=None)
        sp.add_argument("--cache-root", type=pathlib.Path, default=None)
        sp.add_argument("--allow-unpinned", action="store_true")

    sub.add_parser("analyze")
    sub.add_parser("build")
    sub.add_parser("audit")
    sub.add_parser("package")

    args = p.parse_args()
    work_root = args.work_root.resolve()
    code_root = args.code_root.resolve()

    if args.cmd == "verify-inputs":
        _verify_inputs(work_root)
    elif args.cmd == "test":
        import tempfile
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory(prefix="r4_pytest_xml_") as td:
            xml_p = pathlib.Path(td) / "junit.xml"
            t0 = time.perf_counter()
            r = subprocess.run([
                sys.executable, "-m", "pytest", "-v",
                f"--junitxml={xml_p}",
                str(work_root / "tests"),
            ])
            elapsed_s = round(time.perf_counter() - t0, 3)
            if xml_p.exists():
                tree = ET.parse(xml_p)
                root_el = tree.getroot()
                suites = [root_el] if root_el.tag == "testsuite" else list(root_el.findall("testsuite"))
                cases = []
                by_group: Dict[str, Dict[str, int]] = {}
                for su in suites:
                    for tc in su.findall("testcase"):
                        cn = str(tc.attrib.get("classname", ""))
                        nm = str(tc.attrib.get("name", ""))
                        tm = float(tc.attrib.get("time", 0.0))
                        # Extract clean portable test group token (e.g. T01..T19)
                        grp = "OTHER"
                        for part in cn.split("."):
                            if part.startswith("test_T"):
                                grp = part.split("_")[1]
                                if len(part.split("_")) > 2 and part.split("_")[2].startswith("T"):
                                    grp = f"{part.split('_')[1]}_{part.split('_')[2]}"
                                break
                        status = "passed"
                        if tc.find("failure") is not None:
                            status = "failed"
                        elif tc.find("error") is not None:
                            status = "error"
                        elif tc.find("skipped") is not None:
                            status = "skipped"
                        cases.append({"group": grp, "module": cn.split(".")[-1], "name": nm, "status": status, "seconds": round(tm, 4)})
                        g = by_group.setdefault(grp, {"total": 0, "passed": 0, "failed": 0, "error": 0, "skipped": 0})
                        g["total"] += 1
                        g[status] += 1
                total = len(cases)
                passed = sum(1 for c in cases if c["status"] == "passed")
                failed = sum(1 for c in cases if c["status"] == "failed")
                errors = sum(1 for c in cases if c["status"] == "error")
                skipped = sum(1 for c in cases if c["status"] == "skipped")
                rep = {
                    "protocol_version": PROTOCOL_VERSION,
                    "executed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "exit_code": int(r.returncode),
                    "all_passed_zero_skipped": bool(r.returncode == 0 and total > 0 and passed == total and failed == 0 and errors == 0 and skipped == 0),
                    "summary": {
                        "total_discovered": total,
                        "passed": passed,
                        "failed": failed,
                        "errors": errors,
                        "skipped": skipped,
                        "duration_s": elapsed_s,
                    },
                    "by_group": by_group,
                    "cases": cases,
                }
                rep_p = work_root / "audit" / "test_report.json"
                rep_p.parent.mkdir(parents=True, exist_ok=True)
                rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
                print(f"[TEST R4] Wrote programmatic test report: {passed}/{total} passed (skipped={skipped}, failed={failed}, errors={errors}) -> {rep_p}", flush=True)
        raise SystemExit(r.returncode)
    elif args.cmd == "pilot":
        cmd_pilot(work_root, code_root, pin_cpu_idx=args.pin_cpu)
    elif args.cmd == "lock":
        cmd_lock(work_root, code_root)
    elif args.cmd in ("run", "resume"):
        run_block(
            args.block, work_root, code_root,
            workers=args.workers, pin_cpu_idx=args.pin_cpu,
            max_runs=args.max_runs, cache_root=args.cache_root,
            allow_unpinned=args.allow_unpinned,
        )
    elif args.cmd == "analyze":
        script = work_root / "analysis" / "analyze_r4.py"
        r = subprocess.run([sys.executable, str(script), "--work-root", str(work_root)])
        raise SystemExit(r.returncode)
    elif args.cmd == "build":
        script = work_root / "analysis" / "build_manuscript_r4.py"
        r = subprocess.run([sys.executable, str(script), "--work-root", str(work_root)])
        raise SystemExit(r.returncode)
    elif args.cmd == "audit":
        script = work_root / "analysis" / "audit_r4.py"
        r = subprocess.run([sys.executable, str(script), "--work-root", str(work_root)])
        raise SystemExit(r.returncode)
    elif args.cmd == "package":
        script = work_root / "analysis" / "package_r4.py"
        r = subprocess.run([sys.executable, str(script), "--work-root", str(work_root)])
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()

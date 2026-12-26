"""Portable R4 experiment runner (v1.4.0) with canonical run_id enforcement, non-assert runtime checks,
fsync-verified cache, DRAFT partial isolation, per-job logs, and strict CPU affinity verification."""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import gzip
import hashlib
import json
import pathlib
import platform
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.envs.factory import make_env
from src.schedulers.rb_dlgpr import RBDLGPRConfig, RBDLGPRRunner
from src.baselines.wallclock_e5 import (
    PPOWallClockRunner,
    ERLWallClockRunner,
    CEMRLWallClockRunner,
    ERLRe2DiscreteRunner,
)
from src.baselines.sota_baselines import (
    SingleParadigmRunner,
    PPOMatchedRunner,
    ERLBaselineRunner,
    CEMRLBaselineRunner,
    OpenAIESRunner,
)
from src.accounting.seed_manager import SeedManager
from src.accounting.cache import (
    build_cache_fingerprint,
    canonical_hash,
    save_cache_atomic,
    validate_and_load_cache,
    validate_run_payload,
)


PROTOCOL_VERSION = "R4_v1.4.0"

E5_ENVS = ["LunarLander-v3", "MiniGrid-Dynamic-Obstacles-5x5-v0", "Tactical-Pursuit-Evasion-v2"]
E5_ARMS = [
    "RB-DLGPR-ACI",
    "RB-DLGPR-Fixed",
    "RB-DLGPR-Static",
    "SW-UCB-ACI",
    "PPO-WallClock-ACI",
    "ERL-WallClock-ACI",
    "CEM-RL-WallClock-ACI",
]
E5_SECONDARY_ARMS = ["RB-DLGPR-EWMA"]
E6_ENVS = ["Tactical-Pursuit-Evasion-v2-Stationary", "Tactical-Pursuit-Evasion-v2"]
E6_CELLS = [
    ("disc_ctx", 0.90, 0.15),
    ("disc_noctx", 0.90, 0.00),
    ("nodisc_ctx", 1.00, 0.15),
    ("nodisc_noctx", 1.00, 0.00),
]
E7_ENVS = ["LunarLander-v3", "MiniGrid-Dynamic-Obstacles-5x5-v0", "Tactical-Pursuit-Evasion-v2"]
E7_DRIFTS = ["sudden", "gradual"]
E7_GUARDS = ["conformal_aci", "conformal_fixed", "qt_adapted"]
E8_ENVS = ["LunarLander-v3", "Acrobot-v1", "MiniGrid-LavaGapS5-v0"]
E8_METHODS = ["RB-DLGPR-v1.4", "ERL-Re2-Discrete", "ERL-Re2-Discrete-NearMatched"]
E8_EXACT_METHODS = ["RB-DLGPR-Q2-Exact", "ERL-Re2-Discrete-Q2-Exact"]

E1_ENVS = [
    "MiniGrid-Empty-5x5-v0",
    "MiniGrid-LavaGapS5-v0",
    "MiniGrid-Dynamic-Obstacles-5x5-v0",
    "CartPole-v1",
    "Acrobot-v1",
    "LunarLander-v3",
    "Tactical-Grid-Treasure-v2",
    "Tactical-Resource-Defense-v2",
    "Tactical-Pursuit-Evasion-v2",
]
E1_TIGHT_ENVS = ["MiniGrid-LavaGapS5-v0", "Acrobot-v1", "Tactical-Grid-Treasure-v2"]
E1_METHODS = [
    "RB-DLGPR", "GA-Only", "PSO-Only", "RL-A2C-Only", "PPO-Matched",
    "ERL", "CEM-RL", "OpenAI-ES", "Static-RR", "Greedy-Imp",
    "SW-UCB", "FRR-MAB", "Thompson-Beta",
]
E1_TIGHT_FEAS_ARMS = ["RB-DLGPR-K1-Bidir", "RB-DLGPR-K1-NoHandoff", "PPO-Matched-K1"]
E3_ENVS = ["MiniGrid-LavaGapS5-v0", "Acrobot-v1", "LunarLander-v3", "Tactical-Grid-Treasure-v2"]
E3_ARMS = [
    "RB-DLGPR-Full",
    "Handoff-ForwardOnly",
    "Handoff-ReverseOnly",
    "w/o-HandoffGate",
    "w/o-Handoff",
    "Handoff-CostMatched-NoTransfer",
    "w/o-MLP",
    "w/o-NonStationary",
    "w/o-Context",
    "w/o-Critic/KL",
]

# R4 pair_ids: 2000..2029 (disjoint from R1/R2 1000..1029 and diagnostic 8801; namespace domain-separated by R4_v1.4.0!)
R4_PAIR_IDS_20 = list(range(2000, 2020))
R4_PAIR_IDS_30 = list(range(2000, 2030))
R4_PILOT_PAIR_IDS = [8201, 8202]  # Distinct from R3 pilot 8101/8102 and diagnostic 8801


def _init_worker():
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def pin_cpu(cpu_idx: int = 0) -> Dict[str, Any]:
    info: Dict[str, Any] = {"requested_cpu": int(cpu_idx), "pinned": False, "actual_affinity": None}
    try:
        import psutil
        p = psutil.Process()
        p.cpu_affinity([int(cpu_idx)])
        actual = list(p.cpu_affinity())
        info["actual_affinity"] = actual
        info["pinned"] = (actual == [int(cpu_idx)])
    except Exception as exc:
        info["error"] = str(exc)
    return info


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def compute_code_tree_hash(code_root: pathlib.Path) -> Tuple[str, Dict[str, str]]:
    file_hashes: Dict[str, str] = {}
    for p in sorted(code_root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(code_root)).replace("\\", "/")
        file_hashes[rel] = sha256_file(p)
    return canonical_hash(file_hashes), file_hashes


def machine_profile_id() -> str:
    import psutil
    return f"{platform.machine()}|{platform.system()}|p{psutil.cpu_count(logical=False)}l{psutil.cpu_count(logical=True)}"


def load_imported_hyperparams(code_root: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    hp_path = code_root / "configs" / "locked_hyperparams.json"
    if not hp_path.exists():
        return {}
    raw = json.loads(hp_path.read_text(encoding="utf-8"))
    return {k: v.get("best_hyperparams", {}) for k, v in raw.get("baselines", {}).items()}


def calibrate_static_bounds_native(envs: List[str], seed_manager: SeedManager, pin_idx: int = 0) -> Dict[str, Dict[str, float]]:
    """Measure native single-core warm-up p99.9 / median micro-step latencies on this workstation (pilot seeds only)."""
    pinfo = pin_cpu(pin_idx)
    if not pinfo["pinned"]:
        raise RuntimeError(f"Failed to verify CPU pin to core {pin_idx} during calibration: {pinfo}")
    out: Dict[str, Dict[str, float]] = {}
    for eid in envs:
        env_fn = lambda e=eid: make_env(e)
        durs = []
        for s_idx in range(3):
            cfg = RBDLGPRConfig(
                env_id=eid, account_mode="wallclock", guard_mode="naive_relaxed",
                static_delta_min_ms=0.01, budget_loop_ms=200.0, n_intervals=6,
                k_ga=1, k_pso=1, k_rl=1, k_eval=1, seed=8200 + s_idx,
                test_split="pilot", run_offline_test=False,
                protocol_version=PROTOCOL_VERSION,
            )
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=seed_manager).run()
            for sr in res["step_records"]:
                if sr["obs_duration_ms"] > 0:
                    durs.append(float(sr["obs_duration_ms"]))
        arr = np.asarray(durs, dtype=np.float64) if durs else np.array([10.0])
        out[eid] = {
            "n_samples": int(len(arr)),
            "median_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95.0)), 4),
            "p99_ms": round(float(np.percentile(arr, 99.0)), 4),
            "p999_ms": round(float(np.percentile(arr, 99.9)), 4),
            "max_ms": round(float(np.max(arr)), 4),
            "static_delta_max_ms": round(float(np.percentile(arr, 99.9)), 4),
            "static_delta_min_ms": round(float(np.median(arr)), 4),
        }
    return out


def _is_wallclock_block(block: str) -> bool:
    return block.startswith("E5") or block.startswith("E7")


def _build_and_execute_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one single run job with canonical run_id propagation and strict post-run payload validation."""
    block = job["block"]
    eid = job["env_id"]
    run_id = str(job["run_id"])
    env_fn = lambda: make_env(eid)
    pver = job.get("protocol_version", PROTOCOL_VERSION)
    sm = SeedManager(protocol_version=pver, track_consumed=False)
    hp = job.get("locked_hp", {})

    if block.startswith("E5"):
        arm = job["arm"]
        cal = job["calibration"]
        cfg = RBDLGPRConfig(
            env_id=eid,
            method_name=arm,
            run_id=run_id,
            account_mode="wallclock",
            budget_loop_ms=float(job["budget_loop_ms"]),
            alpha_target=0.05,
            seed=int(job["seed"]),
            n_intervals=int(job["n_intervals"]),
            k_ga=1, k_pso=1, k_rl=1, k_eval=1,
            k_test=int(job["k_test"]),
            test_split=job.get("test_split", "main"),
            static_delta_max_ms=float(cal["static_delta_max_ms"]),
            static_delta_min_ms=float(cal["static_delta_min_ms"]),
            protocol_version=pver,
        )
        if arm == "RB-DLGPR-ACI":
            cfg.guard_mode = "conformal_aci"
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif arm == "RB-DLGPR-Fixed":
            cfg.guard_mode = "conformal_fixed"
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif arm == "RB-DLGPR-Static":
            cfg.guard_mode = "static_strict"
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif arm == "RB-DLGPR-EWMA":
            cfg.guard_mode = "ewma_sigma"
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif arm == "SW-UCB-ACI":
            cfg.scheduler_type = "sw_ucb"
            cfg.guard_mode = "conformal_aci"
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif arm == "PPO-WallClock-ACI":
            p_hp = hp.get("PPO-Matched", {})
            res = PPOWallClockRunner(
                cfg, env_fn,
                lr=float(p_hp.get("lr", 3e-3)),
                clip_eps=float(p_hp.get("clip_eps", 0.3)),
                seed_manager=sm,
            ).run()
        elif arm == "ERL-WallClock-ACI":
            e_hp = hp.get("ERL", {})
            res = ERLWallClockRunner(
                cfg, env_fn,
                sync_every=int(e_hp.get("sync_every", 2)),
                rl_lr_actor=float(e_hp.get("rl_lr_actor", 6e-3)),
                seed_manager=sm,
            ).run()
        elif arm == "CEM-RL-WallClock-ACI":
            c_hp = hp.get("CEM-RL", {})
            res = CEMRLWallClockRunner(
                cfg, env_fn,
                sigma_init=float(c_hp.get("sigma_init", 0.2)),
                rl_lr_actor=float(c_hp.get("rl_lr_actor", 3e-3)),
                seed_manager=sm,
            ).run()
        else:
            raise ValueError(f"Unknown E5 arm: {arm}")

        recs = res["interval_records"]
        over_arr = [int(r["overrun_flag"]) for r in recs]
        over_ms = [float(r["overrun_ms"]) for r in recs]
        pos_over_ms = [v for v in over_ms if v > 0.0]
        summary = {
            "run_id": run_id,
            "local_run_id": res["local_run_id"],
            "protocol_version": pver,
            "block": block,
            "env_id": eid,
            "arm": arm,
            "budget_loop_ms": float(job["budget_loop_ms"]),
            "seed": int(job["seed"]),
            "pair_id": int(job["seed"]),
            "n_intervals": len(recs),
            "n_evaluated_intervals": int(res["n_evaluated_intervals"]),
            "initial_t0_eval_return": round(float(res["initial_t0_eval_return"]), 6) if res["initial_t0_eval_return"] is not None else None,
            "interval1_eval_return": round(float(res["interval1_eval_return"]), 6),
            "initial_eval_return": round(float(res["initial_eval_return"]), 6),
            "final_eval_return": round(float(res["final_eval_return"]), 6),
            "anytime_auc": round(float(res["anytime_auc"]), 6),
            "final_win_rate": round(float(res["final_win_rate"]), 6),
            "utilization_clipped_mean": round(float(np.mean([r["utilization_clipped"] for r in recs])), 6),
            "utilization_raw_mean": round(float(np.mean([r["utilization_raw"] for r in recs])), 6),
            "overruns_count": int(sum(over_arr)),
            "overrun_rate": round(float(np.mean(over_arr)), 6),
            "overrun_ms_mean": round(float(np.mean(over_ms)), 6),
            "overrun_ms_cond_pos_mean": round(float(np.mean(pos_over_ms)), 6) if pos_over_ms else 0.0,
            "overrun_ms_p95": round(float(np.percentile(over_ms, 95.0)), 6),
            "overrun_ms_p99": round(float(np.percentile(over_ms, 99.0)), 6),
            "overrun_ms_max": round(float(np.max(over_ms)), 6),
            "completed_steps_total": int(sum(r["completed"] for r in recs)),
            "discarded_steps_total": int(sum(r["discarded"] for r in recs)),
            "deferred_steps_total": int(sum(r["deferred"] for r in recs)),
            "useful_steps_total": int(sum(r["useful_steps"] for r in recs)),
            "policy_changes_total": int(res["policy_changes_total"]),
            "late_candidates_rejected_total": int(sum(r["late_candidates_rejected"] for r in recs)),
            "steps_total": int(sum(r["steps_total"] for r in recs)),
            "total_idle_intervals": int(res["total_idle_intervals"]),
            "max_consecutive_idle_intervals": int(res["max_consecutive_idle_intervals"]),
            "total_rollouts": int(res["total_rollouts"]),
            "total_transitions": int(res["total_transitions"]),
            "env_resets_counted": int(res["env_resets_counted"]),
            "env_steps_counted": int(res["env_steps_counted"]),
            "alpha_end": float(recs[-1]["alpha_t"]),
            "cum_rho_signed": float(recs[-1]["cum_rho_signed"]),
            "cum_rho_abs": float(recs[-1]["cum_rho_abs"]),
            "k_gt_n_queries": int(recs[-1]["k_gt_n_queries"]),
            "decisions_with_iqr_fallback": int(recs[-1]["decisions_with_iqr_fallback"]),
            "wc_regime_score_resets": int(res.get("wc_regime_score_resets", 0)),
            "train_wall_seconds": float(res["train_wall_seconds"]),
            "test_wall_seconds": float(res["test_wall_seconds"]),
            "all_publish_ontime": bool(all(r["publish_ns"] <= r["deadline_ns"] for r in recs)),
            "pin_verified": bool(job.get("pin_verified", False)),
            "invariant_ok": bool(res["invariant_ok"]),
        }
        validate_run_payload(summary, recs, run_id, int(job["n_intervals"]), is_wallclock=True)
        return {"summary": summary, "interval_records": recs}

    if block == "E6":
        cfg = RBDLGPRConfig(
            env_id=eid,
            method_name=f"E6-{job['cell_name']}",
            run_id=run_id,
            account_mode="rollout",
            budget_rollouts=int(job["budget_rollouts"]),
            n_intervals=int(job["n_intervals"]),
            seed=int(job["seed"]),
            gamma_d=float(job["gamma_d"]),
            lambda_ctx=float(job["lambda_ctx"]),
            k_test=int(job["k_test"]),
            test_split=job.get("test_split", "main"),
            protocol_version=pver,
        )
        res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        recs = res["interval_records"]
        post_sw = [r["incumbent_eval_return"] for r in recs if r["interval_idx"] in (11, 12, 13, 21, 22, 23, 31, 32, 33)]
        summary = {
            "run_id": run_id,
            "local_run_id": res["local_run_id"],
            "protocol_version": pver,
            "block": "E6",
            "env_id": eid,
            "regime": "stationary" if "Stationary" in eid else "switching",
            "cell_name": job["cell_name"],
            "gamma_d": float(job["gamma_d"]),
            "lambda_ctx": float(job["lambda_ctx"]),
            "seed": int(job["seed"]),
            "pair_id": int(job["seed"]),
            "n_intervals": len(recs),
            "n_evaluated_intervals": int(res["n_evaluated_intervals"]),
            "initial_t0_eval_return": round(float(res["initial_t0_eval_return"]), 6) if res["initial_t0_eval_return"] is not None else None,
            "interval1_eval_return": round(float(res["interval1_eval_return"]), 6),
            "initial_eval_return": round(float(res["initial_eval_return"]), 6),
            "final_eval_return": round(float(res["final_eval_return"]), 6),
            "anytime_auc": round(float(res["anytime_auc"]), 6),
            "post_switch_1_3_return": round(float(np.mean(post_sw)), 6) if post_sw else 0.0,
            "final_win_rate": round(float(res["final_win_rate"]), 6),
            "offered_rollouts_cap": int(res["offered_rollouts_cap"]),
            "total_rollouts": int(res["total_rollouts"]),
            "rollout_leftover": int(res["rollout_leftover"]),
            "total_transitions": int(res["total_transitions"]),
            "env_resets_counted": int(res["env_resets_counted"]),
            "env_steps_counted": int(res["env_steps_counted"]),
            "train_wall_seconds": float(res["train_wall_seconds"]),
            "invariant_ok": bool(res["invariant_ok"]),
        }
        validate_run_payload(summary, recs, run_id, int(job["n_intervals"]), is_wallclock=False)
        return {"summary": summary, "interval_records": recs}

    if block in ("E7", "E7_ABS_LOAD"):
        cfg = RBDLGPRConfig(
            env_id=eid,
            method_name=f"RB-DLGPR-{job['guard_mode']}",
            run_id=run_id,
            account_mode="wallclock",
            guard_mode=job["guard_mode"],
            budget_loop_ms=float(job["budget_loop_ms"]),
            alpha_target=0.05,
            seed=int(job["seed"]),
            n_intervals=int(job["n_intervals"]),
            k_ga=1, k_pso=1, k_rl=1, k_eval=1,
            k_test=int(job["k_test"]),
            test_split=job.get("test_split", "main"),
            drift_profile=job.get("drift_profile", "r4_primary"),
            drift_mode=job["drift_mode"],
            drift_start_interval=50,
            drift_overhead_frac=float(job.get("drift_overhead_frac", 0.35)),
            drift_abs_ms=float(job.get("drift_abs_ms", 6.0)),
            drift_jitter_prob=0.0,
            gradual_start_interval=50,
            gradual_ramp_len=30,
            protocol_version=pver,
        )
        res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        recs = res["interval_records"]
        pre = [r for r in recs if r["interval_idx"] < 50]
        post = [r for r in recs if r["interval_idx"] >= 50]
        post_over = [int(r["overrun_flag"]) for r in post]
        post_ms = [float(r["overrun_ms"]) for r in post]
        pos_post_ms = [v for v in post_ms if v > 0.0]
        post_zero_started = sum(1 for r in post if int(r["steps_total"]) == 0)
        post_started_no_complete = sum(1 for r in post if int(r["steps_total"]) > 0 and int(r["completed"]) == 0)
        post_completed_no_change = sum(1 for r in post if int(r["completed"]) > 0 and int(r["policy_changed"]) == 0)
        post_policy_changed = sum(1 for r in post if int(r["policy_changed"]) > 0)
        summary = {
            "run_id": run_id,
            "local_run_id": res["local_run_id"],
            "protocol_version": pver,
            "block": block,
            "env_id": eid,
            "drift_profile": cfg.drift_profile,
            "drift_mode": job["drift_mode"],
            "guard_mode": job["guard_mode"],
            "budget_loop_ms": float(job["budget_loop_ms"]),
            "seed": int(job["seed"]),
            "pair_id": int(job["seed"]),
            "n_intervals": len(recs),
            "n_evaluated_intervals": int(res["n_evaluated_intervals"]),
            "initial_t0_eval_return": round(float(res["initial_t0_eval_return"]), 6) if res["initial_t0_eval_return"] is not None else None,
            "interval1_eval_return": round(float(res["interval1_eval_return"]), 6),
            "initial_eval_return": round(float(res["initial_eval_return"]), 6),
            "final_eval_return": round(float(res["final_eval_return"]), 6),
            "anytime_auc": round(float(res["anytime_auc"]), 6),
            "pre_drift_intervals": len(pre),
            "pre_drift_overruns": int(sum(int(r["overrun_flag"]) for r in pre)),
            "pre_drift_overrun_rate": round(float(np.mean([r["overrun_flag"] for r in pre])), 6),
            "post_drift_intervals": len(post),
            "post_drift_overruns": int(sum(post_over)),
            "post_drift_overrun_rate": round(float(np.mean(post_over)), 6),
            "post_drift_util_clipped_mean": round(float(np.mean([r["utilization_clipped"] for r in post])), 6),
            "post_drift_util_raw_mean": round(float(np.mean([r["utilization_raw"] for r in post])), 6),
            "post_drift_overrun_ms_mean": round(float(np.mean(post_ms)), 6),
            "post_drift_overrun_ms_cond_pos": round(float(np.mean(pos_post_ms)), 6) if pos_post_ms else 0.0,
            "post_drift_overrun_ms_p95": round(float(np.percentile(post_ms, 95.0)), 6),
            "post_drift_overrun_ms_p99": round(float(np.percentile(post_ms, 99.0)), 6),
            "post_drift_overrun_ms_max": round(float(np.max(post_ms)), 6),
            "post_zero_started_intervals": int(post_zero_started),
            "post_started_no_complete_intervals": int(post_started_no_complete),
            "post_completed_no_change_intervals": int(post_completed_no_change),
            "post_policy_changed_intervals": int(post_policy_changed),
            "overall_overruns": int(sum(int(r["overrun_flag"]) for r in recs)),
            "overall_overrun_rate": round(float(np.mean([r["overrun_flag"] for r in recs])), 6),
            "planned_extra_ms_total": round(float(sum(r["planned_extra_ms"] for r in post)), 4),
            "measured_extra_ms_total": round(float(sum(r["measured_extra_ms"] for r in post)), 4),
            "completed_steps_total": int(sum(r["completed"] for r in recs)),
            "discarded_steps_total": int(sum(r["discarded"] for r in recs)),
            "useful_steps_total": int(sum(r["useful_steps"] for r in recs)),
            "policy_changes_total": int(res["policy_changes_total"]),
            "total_rollouts": int(res["total_rollouts"]),
            "total_transitions": int(res["total_transitions"]),
            "total_idle_intervals": int(res["total_idle_intervals"]),
            "alpha_end": float(recs[-1]["alpha_t"]),
            "cum_rho_signed": float(recs[-1]["cum_rho_signed"]),
            "cum_rho_abs": float(recs[-1]["cum_rho_abs"]),
            "k_gt_n_queries": int(recs[-1]["k_gt_n_queries"]),
            "all_publish_ontime": bool(all(r["publish_ns"] <= r["deadline_ns"] for r in recs)),
            "pin_verified": bool(job.get("pin_verified", False)),
            "invariant_ok": bool(res["invariant_ok"]),
        }
        validate_run_payload(summary, recs, run_id, int(job["n_intervals"]), is_wallclock=True)
        return {"summary": summary, "interval_records": recs}

    if block in ("E8", "E8_EXACT_SPEND"):
        method = job["method"]
        is_exact = (block == "E8_EXACT_SPEND")
        cfg = RBDLGPRConfig(
            env_id=eid,
            method_name=method,
            run_id=run_id,
            account_mode="rollout",
            budget_rollouts=int(job["budget_rollouts"]),
            n_intervals=int(job["n_intervals"]),
            seed=int(job["seed"]),
            k_ga=1 if is_exact else 2,
            k_pso=1 if is_exact else 2,
            k_rl=2,
            k_eval=2 if is_exact else 3,
            k_select=2,
            k_test=int(job["k_test"]),
            test_split=job.get("test_split", "main"),
            exact_spend_quantum_fill=is_exact,
            protocol_version=pver,
        )
        if method in ("RB-DLGPR-v1.4", "RB-DLGPR-Q2-Exact"):
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif method == "ERL-Re2-Discrete":
            res = ERLRe2DiscreteRunner(cfg, env_fn, fill_remaining_with_rl=False, seed_manager=sm).run()
        elif method in ("ERL-Re2-Discrete-NearMatched", "ERL-Re2-Discrete-Q2-Exact"):
            res = ERLRe2DiscreteRunner(cfg, env_fn, fill_remaining_with_rl=True, seed_manager=sm).run()
        else:
            raise ValueError(f"Unknown E8 method: {method}")
        recs = res["interval_records"]
        summary = {
            "run_id": run_id,
            "local_run_id": res["local_run_id"],
            "protocol_version": pver,
            "block": block,
            "env_id": eid,
            "method": method,
            "seed": int(job["seed"]),
            "pair_id": int(job["seed"]),
            "n_intervals": len(recs),
            "n_evaluated_intervals": int(res["n_evaluated_intervals"]),
            "initial_t0_eval_return": round(float(res["initial_t0_eval_return"]), 6) if res["initial_t0_eval_return"] is not None else None,
            "interval1_eval_return": round(float(res["interval1_eval_return"]), 6),
            "initial_eval_return": round(float(res["initial_eval_return"]), 6),
            "final_eval_return": round(float(res["final_eval_return"]), 6),
            "anytime_auc": round(float(res["anytime_auc"]), 6),
            "final_win_rate": round(float(res["final_win_rate"]), 6),
            "offered_rollouts_cap": int(res["offered_rollouts_cap"]),
            "total_rollouts": int(res["total_rollouts"]),
            "rollout_leftover": int(res["rollout_leftover"]),
            "total_transitions": int(res["total_transitions"]),
            "env_resets_counted": int(res["env_resets_counted"]),
            "env_steps_counted": int(res["env_steps_counted"]),
            "optimizer_updates_total": int(res["optimizer_updates_total"]),
            "train_wall_seconds": float(res["train_wall_seconds"]),
            "invariant_ok": bool(res["invariant_ok"]),
        }
        validate_run_payload(summary, recs, run_id, int(job["n_intervals"]), is_wallclock=False)
        return {"summary": summary, "interval_records": recs}

    if block == "E3":
        arm = job["arm"]
        cfg = RBDLGPRConfig(
            env_id=eid,
            method_name=arm,
            run_id=run_id,
            account_mode="rollout",
            budget_rollouts=int(job["budget_rollouts"]),
            n_intervals=int(job["n_intervals"]),
            seed=int(job["seed"]),
            k_test=int(job["k_test"]),
            test_split=job.get("test_split", "main"),
            protocol_version=pver,
        )
        if arm == "RB-DLGPR-Full":
            cfg.handoff_mode = "bidirectional"
        elif arm == "Handoff-ForwardOnly":
            cfg.handoff_mode = "forward_only"
        elif arm == "Handoff-ReverseOnly":
            cfg.handoff_mode = "reverse_only"
        elif arm == "w/o-HandoffGate":
            cfg.handoff_gated = False
        elif arm == "w/o-Handoff":
            cfg.enable_handoff = False
            cfg.handoff_mode = "none"
        elif arm == "Handoff-CostMatched-NoTransfer":
            cfg.enable_handoff = False
            cfg.handoff_mode = "none"
            cfg.handoff_cost_matched_control = True
        elif arm == "w/o-MLP":
            cfg.hidden_dim = 0
        elif arm == "w/o-NonStationary":
            cfg.gamma_d = 1.0
        elif arm == "w/o-Context":
            cfg.lambda_ctx = 0.0
        elif arm == "w/o-Critic/KL":
            cfg.use_critic_and_kl = False
        else:
            raise ValueError(f"Unknown E3 arm: {arm}")
        res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        recs = res["interval_records"]
        summary = {
            "run_id": run_id,
            "local_run_id": res["local_run_id"],
            "protocol_version": pver,
            "block": "E3",
            "env_id": eid,
            "arm": arm,
            "seed": int(job["seed"]),
            "pair_id": int(job["seed"]),
            "n_intervals": len(recs),
            "n_evaluated_intervals": int(res["n_evaluated_intervals"]),
            "initial_t0_eval_return": round(float(res["initial_t0_eval_return"]), 6) if res["initial_t0_eval_return"] is not None else None,
            "interval1_eval_return": round(float(res["interval1_eval_return"]), 6),
            "initial_eval_return": round(float(res["initial_eval_return"]), 6),
            "final_eval_return": round(float(res["final_eval_return"]), 6),
            "anytime_auc": round(float(res["anytime_auc"]), 6),
            "final_win_rate": round(float(res["final_win_rate"]), 6),
            "offered_rollouts_cap": int(res["offered_rollouts_cap"]),
            "total_rollouts": int(res["total_rollouts"]),
            "rollout_leftover": int(res["rollout_leftover"]),
            "total_transitions": int(res["total_transitions"]),
            "handoff_rollouts_used_total": int(res["handoff_rollouts_used_total"]),
            "selection_rollouts_used_total": int(res["selection_rollouts_used_total"]),
            "steps_total": int(sum(r["steps_total"] for r in recs)),
            "handoff_attempted_total": int(res["handoff_attempted_total"]),
            "handoff_accepted_total": int(res["handoff_accepted_total"]),
            "handoff_fwd_accepted_total": int(res["handoff_fwd_accepted_total"]),
            "handoff_rev_ga_accepted_total": int(res["handoff_rev_ga_accepted_total"]),
            "handoff_rev_pso_accepted_total": int(res["handoff_rev_pso_accepted_total"]),
            "train_wall_seconds": float(res["train_wall_seconds"]),
            "invariant_ok": bool(res["invariant_ok"]),
        }
        validate_run_payload(summary, recs, run_id, int(job["n_intervals"]), is_wallclock=False)
        return {"summary": summary, "interval_records": recs}

    if block in ("E1", "E1_TIGHT", "E1_DOORKEY", "E1_TIGHT_K1_FEAS"):
        method = job["method"]
        is_k1 = (block == "E1_TIGHT_K1_FEAS")
        cfg = RBDLGPRConfig(
            env_id=eid,
            method_name=method,
            run_id=run_id,
            account_mode="rollout",
            budget_rollouts=int(job["budget_rollouts"]),
            n_intervals=int(job["n_intervals"]),
            seed=int(job["seed"]),
            k_ga=1 if is_k1 else 2,
            k_pso=1 if is_k1 else 2,
            k_rl=2,
            k_eval=1 if is_k1 else 3,
            k_select=1 if is_k1 else 2,
            k_test=int(job["k_test"]),
            test_split=job.get("test_split", "main"),
            protocol_version=pver,
        )
        if is_k1:
            if method == "RB-DLGPR-K1-Bidir":
                cfg.enable_handoff = True
                cfg.handoff_mode = "bidirectional"
                res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
            elif method == "RB-DLGPR-K1-NoHandoff":
                cfg.enable_handoff = False
                cfg.handoff_mode = "none"
                res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
            elif method == "PPO-Matched-K1":
                m_hp = hp.get("PPO-Matched", {})
                res = PPOMatchedRunner(cfg, env_fn, lr=float(m_hp.get("lr", 3e-3)), clip_eps=float(m_hp.get("clip_eps", 0.3)), seed_manager=sm).run()
            else:
                raise ValueError(f"Unknown E1_TIGHT_K1_FEAS method: {method}")
        elif method == "RB-DLGPR":
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif method in ("Static-RR", "Greedy-Imp", "SW-UCB", "FRR-MAB", "Thompson-Beta"):
            smap = {"Static-RR": "static_rr", "Greedy-Imp": "greedy_imp", "SW-UCB": "sw_ucb", "FRR-MAB": "frr_mab", "Thompson-Beta": "thompson"}
            cfg.scheduler_type = smap[method]
            m_hp = hp.get(method, {})
            if "window_len" in m_hp:
                cfg.aos_window_len = int(m_hp["window_len"])
            if "c_ucb" in m_hp:
                cfg.c_ucb = float(m_hp["c_ucb"])
            if "gamma_d" in m_hp:
                cfg.gamma_d = float(m_hp["gamma_d"])
            if "prior_strength" in m_hp:
                cfg.thompson_prior = float(m_hp["prior_strength"])
            res = RBDLGPRRunner(cfg, env_fn, seed_manager=sm).run()
        elif method in ("GA-Only", "PSO-Only", "RL-A2C-Only"):
            m_hp = hp.get(method, {})
            res = SingleParadigmRunner(
                method, cfg, env_fn,
                ga_sigma_0=m_hp.get("sigma_0"), ga_p_c=m_hp.get("p_c"),
                pso_chi=m_hp.get("chi"), pso_v_max=m_hp.get("v_max"),
                rl_lr_actor=m_hp.get("lr_actor"), rl_ent_start=m_hp.get("ent_start"),
                seed_manager=sm,
            ).run()
        elif method == "PPO-Matched":
            m_hp = hp.get("PPO-Matched", {})
            res = PPOMatchedRunner(cfg, env_fn, lr=float(m_hp.get("lr", 3e-3)), clip_eps=float(m_hp.get("clip_eps", 0.3)), seed_manager=sm).run()
        elif method == "ERL":
            m_hp = hp.get("ERL", {})
            res = ERLBaselineRunner(cfg, env_fn, sync_every=int(m_hp.get("sync_every", 2)), rl_lr_actor=float(m_hp.get("rl_lr_actor", 6e-3)), seed_manager=sm).run()
        elif method == "CEM-RL":
            m_hp = hp.get("CEM-RL", {})
            res = CEMRLBaselineRunner(cfg, env_fn, sigma_init=float(m_hp.get("sigma_init", 0.2)), rl_lr_actor=float(m_hp.get("rl_lr_actor", 3e-3)), seed_manager=sm).run()
        elif method == "OpenAI-ES":
            m_hp = hp.get("OpenAI-ES", {})
            res = OpenAIESRunner(cfg, env_fn, sigma=float(m_hp.get("sigma", 0.1)), lr=float(m_hp.get("lr", 0.03)), seed_manager=sm).run()
        else:
            raise ValueError(f"Unknown E1 method: {method}")
        recs = res["interval_records"]
        summary = {
            "run_id": run_id,
            "local_run_id": res["local_run_id"],
            "protocol_version": pver,
            "block": block,
            "env_id": eid,
            "method": method,
            "budget_rollouts": int(job["budget_rollouts"]),
            "seed": int(job["seed"]),
            "pair_id": int(job["seed"]),
            "n_intervals": len(recs),
            "n_evaluated_intervals": int(res["n_evaluated_intervals"]),
            "initial_t0_eval_return": round(float(res["initial_t0_eval_return"]), 6) if res["initial_t0_eval_return"] is not None else None,
            "interval1_eval_return": round(float(res["interval1_eval_return"]), 6),
            "initial_eval_return": round(float(res["initial_eval_return"]), 6),
            "final_eval_return": round(float(res["final_eval_return"]), 6),
            "anytime_auc": round(float(res["anytime_auc"]), 6),
            "final_win_rate": round(float(res["final_win_rate"]), 6),
            "mean_pickup_rate": round(float(res.get("mean_pickup_rate", 0.0)), 6),
            "mean_unlock_rate": round(float(res.get("mean_unlock_rate", 0.0)), 6),
            "mean_reach_rate": round(float(res.get("mean_reach_rate", 0.0)), 6),
            "mean_timeout_rate": round(float(res.get("mean_timeout_rate", 0.0)), 6),
            "final_pickup_rate": round(float(res.get("final_pickup_rate", 0.0)), 6),
            "final_unlock_rate": round(float(res.get("final_unlock_rate", 0.0)), 6),
            "final_reach_rate": round(float(res.get("final_reach_rate", 0.0)), 6),
            "final_timeout_rate": round(float(res.get("final_timeout_rate", 0.0)), 6),
            "offered_rollouts_cap": int(res["offered_rollouts_cap"]),
            "total_rollouts": int(res["total_rollouts"]),
            "rollout_leftover": int(res["rollout_leftover"]),
            "total_transitions": int(res["total_transitions"]),
            "env_resets_counted": int(res["env_resets_counted"]),
            "env_steps_counted": int(res["env_steps_counted"]),
            "optimizer_updates_total": int(res["optimizer_updates_total"]),
            "first_valid_cand_interval": int(res.get("first_valid_cand_interval", 0)),
            "empty_interval_count": int(res.get("empty_interval_count", 0)),
            "policy_changes_total": int(res.get("policy_changes_total", 0)),
            "handoff_attempted_total": int(res.get("handoff_attempted_total", 0)),
            "handoff_accepted_total": int(res.get("handoff_accepted_total", 0)),
            "handoff_rollouts_used_total": int(res.get("handoff_rollouts_used_total", 0)),
            "selection_rollouts_used_total": int(res.get("selection_rollouts_used_total", 0)),
            "train_wall_seconds": float(res["train_wall_seconds"]),
            "invariant_ok": bool(res["invariant_ok"]),
        }
        validate_run_payload(summary, recs, run_id, int(job["n_intervals"]), is_wallclock=False)
        return {"summary": summary, "interval_records": recs}

    raise ValueError(f"Unsupported block: {block}")


def _run_job_with_cache(args: Tuple[Dict[str, Any], Dict[str, Any], str, str, bool]) -> Dict[str, Any]:
    job, fp, cache_path_str, quarantine_dir_str, is_wc = args
    cache_path = pathlib.Path(cache_path_str)
    q_dir = pathlib.Path(quarantine_dir_str)
    t0 = time.perf_counter()
    loaded, status = validate_and_load_cache(cache_path, fp, quarantine_dir=q_dir, is_wallclock=is_wc)
    if loaded is not None:
        return {
            "summary": loaded["summary"],
            "interval_records": loaded["interval_records"],
            "_cached": True,
            "_cache_status": status,
            "_elapsed_s": round(time.perf_counter() - t0, 4),
        }
    res = _build_and_execute_job(job)
    save_cache_atomic(cache_path, res["summary"], res["interval_records"], fp, is_wallclock=is_wc)
    return {
        "summary": res["summary"],
        "interval_records": res["interval_records"],
        "_cached": False,
        "_cache_status": status,
        "_elapsed_s": round(time.perf_counter() - t0, 4),
    }


def build_block_jobs(
    block: str,
    code_root: pathlib.Path,
    calibration: Dict[str, Dict[str, float]],
    seed_manager: SeedManager,
    pair_ids_override: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    hp = load_imported_hyperparams(code_root)
    jobs: List[Dict[str, Any]] = []

    if block in ("E5_50ms", "E5_25ms", "E5_100ms", "E5_EWMA"):
        arms = E5_SECONDARY_ARMS if block == "E5_EWMA" else E5_ARMS
        budgets = [50.0, 25.0, 100.0] if block == "E5_EWMA" else [float(block.split("_")[1].replace("ms", ""))]
        seeds = pair_ids_override or R4_PAIR_IDS_20
        for b_ms in budgets:
            for eid in E5_ENVS:
                for s in seeds:
                    ord_rng = np.random.default_rng(seed_manager.derive("exec_order", block, eid, int(b_ms), int(s)))
                    arm_order = list(arms)
                    ord_rng.shuffle(arm_order)
                    for order_pos, arm in enumerate(arm_order):
                        jobs.append({
                            "block": block,
                            "run_id": f"R4__{block}__{eid}__{arm}__b{int(b_ms)}ms__p{s}",
                            "env_id": eid,
                            "arm": arm,
                            "budget_loop_ms": b_ms,
                            "seed": int(s),
                            "order_in_block": order_pos,
                            "n_intervals": 100,
                            "k_test": 20,
                            "calibration": calibration[eid],
                            "locked_hp": hp,
                            "protocol_version": PROTOCOL_VERSION,
                        })
        return jobs

    if block == "E6":
        seeds = pair_ids_override or R4_PAIR_IDS_30
        for eid in E6_ENVS:
            for cname, gd, lc in E6_CELLS:
                for s in seeds:
                    jobs.append({
                        "block": "E6",
                        "run_id": f"R4__E6__{eid}__{cname}__p{s}",
                        "env_id": eid,
                        "cell_name": cname,
                        "gamma_d": gd,
                        "lambda_ctx": lc,
                        "seed": int(s),
                        "n_intervals": 40,
                        "budget_rollouts": 18,
                        "k_test": 20,
                        "protocol_version": PROTOCOL_VERSION,
                    })
        return jobs

    if block in ("E7", "E7_ABS_LOAD"):
        seeds = pair_ids_override or R4_PAIR_IDS_20
        prof = "r4_common_abs" if block == "E7_ABS_LOAD" else "r4_primary"
        for eid in E7_ENVS:
            for dm in E7_DRIFTS:
                for s in seeds:
                    ord_rng = np.random.default_rng(seed_manager.derive("exec_order", block, eid, dm, int(s)))
                    g_order = list(E7_GUARDS)
                    ord_rng.shuffle(g_order)
                    for order_pos, gm in enumerate(g_order):
                        jobs.append({
                            "block": block,
                            "run_id": f"R4__{block}__{eid}__{dm}__{gm}__b50ms__p{s}",
                            "env_id": eid,
                            "drift_profile": prof,
                            "drift_mode": dm,
                            "drift_overhead_frac": 0.35,
                            "drift_abs_ms": 6.0,
                            "guard_mode": gm,
                            "budget_loop_ms": 50.0,
                            "seed": int(s),
                            "order_in_block": order_pos,
                            "n_intervals": 100,
                            "k_test": 20,
                            "protocol_version": PROTOCOL_VERSION,
                        })
        return jobs

    if block == "E8":
        seeds = pair_ids_override or R4_PAIR_IDS_30
        for eid in E8_ENVS:
            for m in E8_METHODS:
                for s in seeds:
                    jobs.append({
                        "block": "E8",
                        "run_id": f"R4__E8__{eid}__{m}__p{s}",
                        "env_id": eid,
                        "method": m,
                        "seed": int(s),
                        "n_intervals": 40,
                        "budget_rollouts": 18,
                        "k_test": 20,
                        "protocol_version": PROTOCOL_VERSION,
                    })
        return jobs

    if block == "E8_EXACT_SPEND":
        seeds = pair_ids_override or R4_PAIR_IDS_30
        for eid in E8_ENVS:
            for m in E8_EXACT_METHODS:
                for s in seeds:
                    jobs.append({
                        "block": "E8_EXACT_SPEND",
                        "run_id": f"R4__E8_EXACT_SPEND__{eid}__{m}__p{s}",
                        "env_id": eid,
                        "method": m,
                        "seed": int(s),
                        "n_intervals": 40,
                        "budget_rollouts": 18,
                        "k_test": 20,
                        "protocol_version": PROTOCOL_VERSION,
                    })
        return jobs

    if block == "E3":
        seeds = pair_ids_override or R4_PAIR_IDS_30
        for eid in E3_ENVS:
            for arm in E3_ARMS:
                for s in seeds:
                    jobs.append({
                        "block": "E3",
                        "run_id": f"R4__E3__{eid}__{arm}__p{s}",
                        "env_id": eid,
                        "arm": arm,
                        "seed": int(s),
                        "n_intervals": 40,
                        "budget_rollouts": 18,
                        "k_test": 20,
                        "protocol_version": PROTOCOL_VERSION,
                    })
        return jobs

    if block == "E1_DOORKEY":
        seeds = pair_ids_override or R4_PAIR_IDS_20
        for m in E1_METHODS:
            for s in seeds:
                jobs.append({
                    "block": "E1_DOORKEY",
                    "run_id": f"R4__E1_DOORKEY__MiniGrid-DoorKey-5x5-v0__{m}__p{s}",
                    "env_id": "MiniGrid-DoorKey-5x5-v0",
                    "method": m,
                    "seed": int(s),
                    "n_intervals": 40,
                    "budget_rollouts": 18,
                    "k_test": 20,
                    "locked_hp": hp,
                    "protocol_version": PROTOCOL_VERSION,
                })
        return jobs

    if block == "E1":
        seeds = pair_ids_override or R4_PAIR_IDS_30
        for eid in E1_ENVS:
            for m in E1_METHODS:
                for s in seeds:
                    jobs.append({
                        "block": "E1",
                        "run_id": f"R4__E1__{eid}__{m}__p{s}",
                        "env_id": eid,
                        "method": m,
                        "seed": int(s),
                        "n_intervals": 40,
                        "budget_rollouts": 18,
                        "k_test": 20,
                        "locked_hp": hp,
                        "protocol_version": PROTOCOL_VERSION,
                    })
        return jobs

    if block == "E1_TIGHT":
        seeds = pair_ids_override or R4_PAIR_IDS_30
        for eid in E1_TIGHT_ENVS:
            for m in E1_METHODS:
                for s in seeds:
                    jobs.append({
                        "block": "E1_TIGHT",
                        "run_id": f"R4__E1_TIGHT__{eid}__{m}__p{s}",
                        "env_id": eid,
                        "method": m,
                        "seed": int(s),
                        "n_intervals": 40,
                        "budget_rollouts": 8,
                        "k_test": 20,
                        "locked_hp": hp,
                        "protocol_version": PROTOCOL_VERSION,
                    })
        return jobs

    if block == "E1_TIGHT_K1_FEAS":
        seeds = pair_ids_override or R4_PAIR_IDS_20
        for eid in E1_TIGHT_ENVS:
            for m in E1_TIGHT_FEAS_ARMS:
                for s in seeds:
                    jobs.append({
                        "block": "E1_TIGHT_K1_FEAS",
                        "run_id": f"R4__E1_TIGHT_K1_FEAS__{eid}__{m}__p{s}",
                        "env_id": eid,
                        "method": m,
                        "seed": int(s),
                        "n_intervals": 40,
                        "budget_rollouts": 8,
                        "k_test": 20,
                        "locked_hp": hp,
                        "protocol_version": PROTOCOL_VERSION,
                    })
        return jobs

    raise ValueError(f"Unknown block: {block}")


def write_jsonl_atomic(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".pid{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_jsonl_gz_atomic(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".pid{os.getpid()}.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _append_job_log(log_path: pathlib.Path, entry: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def run_block(
    block: str,
    work_root: pathlib.Path,
    code_root: pathlib.Path,
    workers: int = 4,
    pin_cpu_idx: int = 0,
    max_runs: Optional[int] = None,
    cache_root: Optional[pathlib.Path] = None,
    allow_unpinned: bool = False,
) -> Dict[str, Any]:
    lock_path = work_root / "protocol" / "lock.json"
    if not lock_path.exists():
        raise RuntimeError(f"Protocol lock not found at {lock_path}. Run `python -m pipeline lock` before running main experiments.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    cur_code_hash, _ = compute_code_tree_hash(code_root)
    if cur_code_hash != lock["code_tree_sha256"]:
        raise RuntimeError(
            f"Code tree modified after lock! Locked={lock['code_tree_sha256'][:12]}, current={cur_code_hash[:12]}. "
            "Re-verify tests and re-lock protocol."
        )

    sm = SeedManager(protocol_version=PROTOCOL_VERSION, track_consumed=False)
    full_jobs = build_block_jobs(block, code_root, lock["native_calibration"], sm)
    is_partial = (max_runs is not None and int(max_runs) < len(full_jobs))
    jobs = full_jobs[:int(max_runs)] if max_runs is not None else full_jobs

    is_wallclock = _is_wallclock_block(block)
    pinfo = {"pinned": False, "requested_cpu": int(pin_cpu_idx), "actual_affinity": None}
    if is_wallclock:
        pinfo = pin_cpu(pin_cpu_idx)
        if not pinfo["pinned"] and not allow_unpinned:
            raise RuntimeError(
                f"Account B block {block} requires verified CPU pinning to core {pin_cpu_idx}, got {pinfo}. "
                "Pass --allow-unpinned ONLY for explicitly separated unpinned runs."
            )
        for j in jobs:
            j["pin_verified"] = bool(pinfo["pinned"])

    base_cache = cache_root.resolve() if cache_root is not None else (work_root / "data" / "runs")
    runs_dir = base_cache / block
    q_dir = base_cache / "quarantine" / block
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_root / "logs" / f"{block}_job_log.jsonl"

    mprof = machine_profile_id()
    env_hash = lock["env_lock_sha256"]
    seed_hash = lock["seed_manifest_sha256"]
    plan_hash = lock.get("plan_sha256", "")

    task_args = []
    for j in jobs:
        cfg_for_hash = {k: v for k, v in j.items() if k not in ("order_in_block", "pin_verified")}
        fp = build_cache_fingerprint(
            run_id=j["run_id"],
            code_sha256=cur_code_hash,
            config_obj=cfg_for_hash,
            env_lock_sha256=env_hash,
            machine_profile=mprof,
            seed_manifest_sha256=seed_hash,
            protocol_version=PROTOCOL_VERSION,
            expected_intervals=int(j["n_intervals"]),
            seed=int(j["seed"]),
            plan_sha256=plan_hash,
        )
        cpath = runs_dir / f"{j['run_id']}.json"
        task_args.append((j, fp, str(cpath), str(q_dir), is_wallclock))

    t0 = time.perf_counter()
    summaries: List[Dict[str, Any]] = []
    all_intervals: List[Dict[str, Any]] = []
    cached = 0
    failed = 0

    def _record_result(out: Dict[str, Any]) -> None:
        nonlocal cached
        if out["_cached"]:
            cached += 1
        s = out["summary"]
        summaries.append(s)
        all_intervals.extend(out["interval_records"])
        _append_job_log(log_path, {
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "run_id": s["run_id"],
            "block": block,
            "status": "cached" if out["_cached"] else "ok",
            "restart_reason": out["_cache_status"],
            "elapsed_s": out["_elapsed_s"],
            "error": "",
        })

    if is_wallclock:
        print(f"[{block}] Running {len(task_args)} Account B pinned single-core jobs | {pinfo}", flush=True)
        for idx, arg in enumerate(task_args, 1):
            try:
                out = _run_job_with_cache(arg)
                _record_result(out)
            except Exception as exc:
                failed += 1
                _append_job_log(log_path, {
                    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "run_id": arg[0]["run_id"],
                    "block": block,
                    "status": "failed",
                    "restart_reason": "exception",
                    "elapsed_s": 0.0,
                    "error": repr(exc),
                })
                raise
            if idx % 20 == 0 or idx == len(task_args):
                s_last = out["summary"]
                print(
                    f"  [{block}] {idx}/{len(task_args)} (cached={cached}, last={s_last['run_id']}, "
                    f"auc={s_last['anytime_auc']:.3f}, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    else:
        eff_w = max(1, int(workers))
        print(f"[{block}] Running {len(task_args)} Account A parallel jobs on {eff_w} workers (cache={runs_dir})...", flush=True)
        if eff_w == 1:
            for idx, arg in enumerate(task_args, 1):
                out = _run_job_with_cache(arg)
                _record_result(out)
                if idx % 50 == 0 or idx == len(task_args):
                    print(f"  [{block}] {idx}/{len(task_args)} (cached={cached}, {time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=eff_w, initializer=_init_worker) as ex:
                futs = {ex.submit(_run_job_with_cache, a): a[0]["run_id"] for a in task_args}
                for idx, fut in enumerate(as_completed(futs), 1):
                    rid = futs[fut]
                    try:
                        out = fut.result()
                        _record_result(out)
                    except Exception as exc:
                        failed += 1
                        _append_job_log(log_path, {
                            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "run_id": rid,
                            "block": block,
                            "status": "failed",
                            "restart_reason": "exception",
                            "elapsed_s": 0.0,
                            "error": repr(exc),
                        })
                        raise
                    if idx % 50 == 0 or idx == len(task_args):
                        print(f"  [{block}] {idx}/{len(task_args)} (cached={cached}, {time.perf_counter()-t0:.1f}s)", flush=True)

    # Non-assert final block-level integrity verification (T13)
    expected_ids = {j["run_id"] for j in jobs}
    summary_ids = {s["run_id"] for s in summaries}
    interval_ids = {r["run_id"] for r in all_intervals}
    if len(summaries) != len(expected_ids) or summary_ids != expected_ids or interval_ids != expected_ids:
        raise RuntimeError(
            f"[{block}] Run ID integrity mismatch! expected={len(expected_ids)}, summaries={len(summary_ids)}, intervals={len(interval_ids)}"
        )

    summaries.sort(key=lambda r: r["run_id"])
    all_intervals.sort(key=lambda r: (r["run_id"], int(r["interval_idx"])))

    if is_partial:
        # STRICTLY isolate partial / --max-runs outputs into data/drafts/ (NEVER overwrite canonical full block files!)
        draft_dir = work_root / "data" / "drafts"
        sum_path = draft_dir / f"{block}_DRAFT_partial_{len(summaries)}_summary.jsonl"
        raw_path = draft_dir / f"{block}_DRAFT_partial_{len(summaries)}_intervals.jsonl.gz"
        for s in summaries:
            s["draft_status"] = "DRAFT_PARTIAL"
        write_jsonl_atomic(sum_path, summaries)
        write_jsonl_gz_atomic(raw_path, all_intervals)
        elapsed = round(time.perf_counter() - t0, 2)
        print(f"[{block}] DRAFT PARTIAL written ({len(summaries)}/{len(full_jobs)} runs, {cached} cached) -> {sum_path} in {elapsed}s", flush=True)
        return {"block": block, "status": "DRAFT_PARTIAL", "n_runs": len(summaries), "planned_runs": len(full_jobs), "cached": cached, "failed": failed, "n_intervals": len(all_intervals), "elapsed_s": elapsed}

    sum_path = work_root / "data" / f"{block}_summary.jsonl"
    raw_path = work_root / "data" / f"{block}_intervals.jsonl.gz"
    write_jsonl_atomic(sum_path, summaries)
    write_jsonl_gz_atomic(raw_path, all_intervals)

    if block in ("E5_50ms", "E5_25ms", "E5_100ms"):
        merged_by_id: Dict[str, Dict[str, Any]] = {}
        for sb in ("E5_50ms", "E5_25ms", "E5_100ms"):
            sp = work_root / "data" / f"{sb}_summary.jsonl"
            if sp.exists():
                for ln in sp.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        row = json.loads(ln)
                        merged_by_id[row["run_id"]] = row
        write_jsonl_atomic(work_root / "data" / "E5_summary.jsonl", [merged_by_id[k] for k in sorted(merged_by_id)])

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[{block}] COMPLETE: {len(summaries)} runs ({cached} cached), {len(all_intervals)} interval rows in {elapsed}s", flush=True)
    return {"block": block, "status": "COMPLETE", "n_runs": len(summaries), "planned_runs": len(full_jobs), "cached": cached, "failed": failed, "n_intervals": len(all_intervals), "elapsed_s": elapsed}

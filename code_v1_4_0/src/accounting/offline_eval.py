"""Post-training read-only offline evaluation of EVERY interval's on-time served_snapshot plus explicit t=0 baseline (v1.4.0).

Separates t=0 initial policy evaluation (`initial_t0_eval_return`) from tau=1 (`interval1_eval_return`)
so untrained starting performance is never conflated with post-interval-1 performance (Section 07).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from ..policies.base import PolicyInterface
from ..policies.identity import PolicySnapshot
from .budget_ledger import TestLedger
from .crn_evaluator import CRNEvaluator


def evaluate_served_trajectory_offline(
    env_builder: Callable[[], object],
    policy_template: PolicyInterface,
    served_snapshots: List[Tuple[int, int, PolicySnapshot]],
    test_seeds: List[int],
    win_threshold: float,
    env_id: str,
    architecture: str,
    test_ledger: TestLedger,
    use_exact_id_cache: bool = True,
    initial_snapshot: Optional[PolicySnapshot] = None,
) -> Dict[str, Any]:
    """Evaluate every interval (tau, regime_id, served_snapshot) strictly offline after training completes."""
    test_eval = CRNEvaluator(
        env_builder=env_builder,
        win_threshold=win_threshold,
        act_dim=policy_template.act_dim,
        env_id=env_id,
        architecture=architecture,
    )
    seed_key = tuple(int(s) for s in test_seeds)
    exact_cache: Dict[Tuple[str, int, Tuple[int, ...]], Dict[str, float]] = {}

    def _eval_one(tau: int, actual_regime: int, snap: PolicySnapshot) -> Tuple[Dict[str, float], float, bool]:
        ckey = (snap.policy_id, actual_regime, seed_key)
        t0 = time.perf_counter()
        if use_exact_id_cache and ckey in exact_cache:
            return exact_cache[ckey], (time.perf_counter() - t0) * 1000.0, True
        res = test_eval.evaluate_snapshot(
            policy=policy_template,
            snapshot=snap,
            seeds=list(seed_key),
            deterministic=True,
            collect_obs=False,
            interval_idx=tau,
            eval_bank_id="holdout_test",
        )
        test_ms = (time.perf_counter() - t0) * 1000.0
        test_ledger.record(res.rollouts_used, res.transitions_used, test_ms)
        row = {
            "mean_return": float(res.mean_return),
            "win_rate": float(res.win_rate),
            "pickup_rate": float(res.pickup_rate),
            "unlock_rate": float(res.unlock_rate),
            "reach_rate": float(res.reach_rate),
            "timeout_rate": float(res.timeout_rate),
        }
        exact_cache[ckey] = row
        return row, test_ms, False

    # Optional explicit t=0 initial policy baseline (before any interval updates)
    initial_t0_eval_return: Optional[float] = None
    initial_t0_win_rate: Optional[float] = None
    if initial_snapshot is not None:
        r0 = test_eval.current_regime_id(1)
        m0, _, _ = _eval_one(1, r0, initial_snapshot)
        initial_t0_eval_return = float(m0["mean_return"])
        initial_t0_win_rate = float(m0["win_rate"])

    per_interval: List[Dict[str, Any]] = []
    returns_curve: List[float] = []
    win_curve: List[float] = []

    for tau, expected_regime, snap in served_snapshots:
        actual_regime = test_eval.current_regime_id(tau)
        if actual_regime != int(expected_regime):
            raise RuntimeError(
                f"Offline test regime mismatch at interval {tau}: train_regime={expected_regime} != test_regime={actual_regime}"
            )
        m, test_ms, from_exact_cache = _eval_one(tau, actual_regime, snap)
        returns_curve.append(m["mean_return"])
        win_curve.append(m["win_rate"])
        per_interval.append({
            "interval_idx": int(tau),
            "regime_id": int(actual_regime),
            "served_policy_id": snap.policy_id,
            "eval_return": round(m["mean_return"], 6),
            "win_rate": round(m["win_rate"], 6),
            "pickup_rate": round(m["pickup_rate"], 6),
            "unlock_rate": round(m["unlock_rate"], 6),
            "reach_rate": round(m["reach_rate"], 6),
            "timeout_rate": round(m["timeout_rate"], 6),
            "test_ms": round(test_ms, 4),
            "exact_id_cache_hit": int(from_exact_cache),
        })

    interval1_ret = float(returns_curve[0]) if returns_curve else 0.0
    return {
        "n_evaluated_intervals": len(per_interval),
        "unique_policy_regime_evals": len(exact_cache),
        "initial_t0_eval_return": initial_t0_eval_return,
        "initial_t0_win_rate": initial_t0_win_rate,
        "interval1_eval_return": interval1_ret,
        # Keep backward-compatible field mapped clearly to t=0 when available, else None-safe tau=1
        "initial_eval_return": initial_t0_eval_return if initial_t0_eval_return is not None else interval1_ret,
        "final_eval_return": float(returns_curve[-1]) if returns_curve else 0.0,
        "anytime_auc": float(np.mean(returns_curve)) if returns_curve else 0.0,
        "final_win_rate": float(win_curve[-1]) if win_curve else 0.0,
        "mean_pickup_rate": float(np.mean([r["pickup_rate"] for r in per_interval])) if per_interval else 0.0,
        "mean_unlock_rate": float(np.mean([r["unlock_rate"] for r in per_interval])) if per_interval else 0.0,
        "mean_reach_rate": float(np.mean([r["reach_rate"] for r in per_interval])) if per_interval else 0.0,
        "mean_timeout_rate": float(np.mean([r["timeout_rate"] for r in per_interval])) if per_interval else 0.0,
        "final_pickup_rate": float(per_interval[-1]["pickup_rate"]) if per_interval else 0.0,
        "final_unlock_rate": float(per_interval[-1]["unlock_rate"]) if per_interval else 0.0,
        "final_reach_rate": float(per_interval[-1]["reach_rate"]) if per_interval else 0.0,
        "final_timeout_rate": float(per_interval[-1]["timeout_rate"]) if per_interval else 0.0,
        "per_interval": per_interval,
    }

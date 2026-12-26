"""Budgeted common deterministic incumbent selector with exception-safe rollout reconciliation (v1.4.0)."""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple
from ..policies.base import PolicyInterface
from ..policies.identity import EvalRecord, PolicySnapshot, assert_identity_binding
from .budget_ledger import BudgetLedger
from .crn_evaluator import CRNEvaluator


class CommonIncumbentSelector:
    """Compares candidate PolicySnapshots against the current incumbent on a fixed, budgeted deterministic selection bank."""

    def __init__(self, select_seeds: List[int], bank_id: str = "common_select"):
        self.select_seeds = [int(s) for s in select_seeds]
        self.bank_id = str(bank_id)
        self.incumbent_snapshot: Optional[PolicySnapshot] = None
        self.incumbent_record: Optional[EvalRecord] = None
        self.selection_checks = 0
        self.incumbent_updates = 0
        self.regime_reevals = 0
        self.last_interval_rollouts_used = 0
        self.last_interval_deferred = False

    def cost_rollouts(self) -> int:
        return len(self.select_seeds)

    def _eval_with_exception_safe_release(
        self,
        ledger: BudgetLedger,
        policy: PolicyInterface,
        evaluator: CRNEvaluator,
        snap: PolicySnapshot,
        interval_idx: int,
        ctx: str,
        env_counter_fn: Optional[Callable[[], Tuple[int, int]]] = None,
    ):
        cost = self.cost_rollouts()
        tok = ledger.reserve(cost, category="selection")
        r0, s0 = env_counter_fn() if env_counter_fn is not None else (0, 0)
        try:
            res = evaluator.evaluate_snapshot(
                policy, snap, self.select_seeds, deterministic=True,
                collect_obs=False, interval_idx=interval_idx, eval_bank_id=self.bank_id,
            )
            assert_identity_binding(snap, res.record, context=ctx)
            ledger.commit(tok, actual_rollouts=res.rollouts_used, transitions=res.transitions_used, category="selection")
            return res
        except Exception:
            if env_counter_fn is not None:
                r1, s1 = env_counter_fn()
                ledger.release(tok, actual_spent_rollouts=max(0, r1 - r0), transitions=max(0, s1 - s0))
            else:
                ledger.release(tok, actual_spent_rollouts=0, transitions=0)
            raise

    def initialize(
        self,
        policy: PolicyInterface,
        evaluator: CRNEvaluator,
        ledger: BudgetLedger,
        initial_snap: PolicySnapshot,
        interval_idx: int,
        env_counter_fn: Optional[Callable[[], Tuple[int, int]]] = None,
    ) -> PolicySnapshot:
        """Register initial snapshot. Evaluates on select_seeds if budget permits; else keeps initial_snap unevaluated."""
        self.incumbent_snapshot = initial_snap
        self.incumbent_record = None
        cost = self.cost_rollouts()
        if cost > 0 and (ledger.mode != "rollout" or ledger.remaining_rollouts() >= cost):
            res = self._eval_with_exception_safe_release(
                ledger, policy, evaluator, initial_snap, interval_idx, "CommonSelector.init", env_counter_fn
            )
            self.incumbent_record = res.record
        return self.incumbent_snapshot

    def consider(
        self,
        policy: PolicyInterface,
        evaluator: CRNEvaluator,
        ledger: BudgetLedger,
        candidate_snap: Optional[PolicySnapshot],
        interval_idx: int,
        env_counter_fn: Optional[Callable[[], Tuple[int, int]]] = None,
    ) -> Tuple[PolicySnapshot, bool]:
        """Budget-charged deterministic comparison on common selection bank.

        Re-evaluates incumbent automatically if regime changed since incumbent_record was measured!
        Returns (current_incumbent_snapshot, updated_bool).
        """
        self.last_interval_rollouts_used = 0
        self.last_interval_deferred = False

        if candidate_snap is None:
            return self.incumbent_snapshot, False
        if self.incumbent_snapshot is None:
            self.initialize(policy, evaluator, ledger, candidate_snap, interval_idx, env_counter_fn=env_counter_fn)
            return self.incumbent_snapshot, True
        if candidate_snap.policy_id == self.incumbent_snapshot.policy_id:
            return self.incumbent_snapshot, False

        cost = self.cost_rollouts()
        if cost <= 0:
            return self.incumbent_snapshot, False

        cur_regime = evaluator.current_regime_id(interval_idx)
        need_inc_reeval = (
            self.incumbent_record is None
            or self.incumbent_record.regime_id != cur_regime
            or self.incumbent_record.seed_tuple != tuple(self.select_seeds)
            or self.incumbent_record.measured_policy_id != self.incumbent_snapshot.policy_id
        )
        needed = cost * (2 if need_inc_reeval else 1)
        if ledger.mode == "rollout" and ledger.remaining_rollouts() < needed:
            self.last_interval_deferred = True
            return self.incumbent_snapshot, False

        if need_inc_reeval:
            res_i = self._eval_with_exception_safe_release(
                ledger, policy, evaluator, self.incumbent_snapshot, interval_idx, "CommonSelector.inc_reeval", env_counter_fn
            )
            self.incumbent_record = res_i.record
            self.regime_reevals += 1
            self.last_interval_rollouts_used += res_i.rollouts_used

        res_c = self._eval_with_exception_safe_release(
            ledger, policy, evaluator, candidate_snap, interval_idx, "CommonSelector.cand", env_counter_fn
        )
        self.last_interval_rollouts_used += res_c.rollouts_used

        self.selection_checks += 1
        if self.incumbent_record is None or not res_c.record.comparable_to(self.incumbent_record):
            raise RuntimeError("Selection records must be strictly comparable!")
        if res_c.record.mean_return > self.incumbent_record.mean_return:
            self.incumbent_snapshot = candidate_snap
            self.incumbent_record = res_c.record
            self.incumbent_updates += 1
            return self.incumbent_snapshot, True
        return self.incumbent_snapshot, False

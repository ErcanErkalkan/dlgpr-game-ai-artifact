"""Strict dual-account budget ledger with atomic reservation, cap enforcement, and independent env reconciliation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

from .clock import ClockInterface, MonotonicClock


class BudgetExceededError(RuntimeError):
    """Raised whenever an Account A charge or reservation would exceed per-interval rollout cap."""


class LedgerInvariantError(RuntimeError):
    """Raised when ledger invariants fail."""


@dataclass
class ReservationToken:
    token_id: int
    interval_idx: int
    reserved_rollouts: int
    category: str
    active: bool = True


def _validate_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}: {val!r}")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"{name} must be non-negative, got {iv}")
    return iv


@dataclass
class TestLedger:
    """Strictly separate read-only test evaluation ledger (never commingled with training budget)."""
    __test__ = False
    total_rollouts: int = 0
    total_transitions: int = 0
    total_test_ms: float = 0.0
    eval_calls: int = 0

    def record(self, rollouts: int, transitions: int, elapsed_ms: float = 0.0) -> None:
        self.total_rollouts += _validate_nonneg_int(rollouts, "test rollouts")
        self.total_transitions += _validate_nonneg_int(transitions, "test transitions")
        self.total_test_ms += max(0.0, float(elapsed_ms))
        self.eval_calls += 1


VALID_CATEGORIES = ("init", "atomic", "handoff_acc", "handoff_rej", "selection")


@dataclass
class BudgetLedger:
    """Strict Account A (rollout cap) and Account B (wall-clock observation) ledger (v1.4.0)."""
    mode: str = "rollout"  # "rollout" | "wallclock"
    budget_rollouts_per_interval: int = 18
    budget_loop_ms: float = 50.0
    clock: ClockInterface = field(default_factory=MonotonicClock)

    total_rollouts: int = 0
    total_transitions: int = 0
    init_rollouts_sum: int = 0
    atomic_rollouts_sum: int = 0
    handoff_acc_rollouts_sum: int = 0
    handoff_rej_rollouts_sum: int = 0
    selection_rollouts_sum: int = 0

    interval_active: bool = False
    current_interval_idx: int = 0
    intervals_started: int = 0
    interval_rollouts: int = 0
    interval_transitions: int = 0
    interval_reserved: int = 0
    interval_start_ns: int = 0
    interval_deadline_ns: int = 0
    interval_steps: int = 0

    _next_token_id: int = 1
    _active_tokens: Dict[int, ReservationToken] = field(default_factory=dict)
    _interval_rollout_history: List[int] = field(default_factory=list)
    _charge_log: List[Dict[str, Any]] = field(default_factory=list)

    step_records: List[Dict[str, Any]] = field(default_factory=list)
    interval_records: List[Dict[str, Any]] = field(default_factory=list)
    test_ledger: TestLedger = field(default_factory=TestLedger)

    @property
    def handoff_rollouts_sum(self) -> int:
        return self.handoff_acc_rollouts_sum + self.handoff_rej_rollouts_sum

    def start_interval(self, interval_idx: Optional[int] = None) -> int:
        if self._active_tokens:
            raise LedgerInvariantError("Cannot start a new interval with unreleased reservation tokens.")
        if self.interval_active:
            self.end_interval()
        self.intervals_started += 1
        self.current_interval_idx = self.intervals_started if interval_idx is None else int(interval_idx)
        self.interval_active = True
        self.interval_rollouts = 0
        self.interval_transitions = 0
        self.interval_reserved = 0
        self.interval_steps = 0
        self.interval_start_ns = self.clock.now_ns()
        self.interval_deadline_ns = self.interval_start_ns + int(round(float(self.budget_loop_ms) * 1_000_000.0))
        return self.interval_start_ns

    def end_interval(self) -> None:
        if self._active_tokens:
            raise LedgerInvariantError("Cannot end interval with unreleased reservation tokens.")
        if self.interval_active:
            if self.mode == "rollout" and self.interval_rollouts > self.budget_rollouts_per_interval:
                raise BudgetExceededError(
                    f"Interval {self.current_interval_idx} used {self.interval_rollouts} > cap {self.budget_rollouts_per_interval}"
                )
            self._interval_rollout_history.append(self.interval_rollouts)
            self.interval_active = False

    def elapsed_ns(self) -> int:
        return self.clock.now_ns() - self.interval_start_ns

    def elapsed_ms(self) -> float:
        return self.elapsed_ns() / 1_000_000.0

    def remaining_ns(self) -> int:
        return self.interval_deadline_ns - self.clock.now_ns()

    def remaining_ms(self) -> float:
        return self.remaining_ns() / 1_000_000.0

    def remaining_rollouts(self) -> int:
        return self.budget_rollouts_per_interval - self.interval_rollouts - self.interval_reserved

    def reserve(self, rollouts: int, category: str = "atomic") -> ReservationToken:
        if not self.interval_active:
            raise LedgerInvariantError("Cannot reserve outside an active interval.")
        if category not in VALID_CATEGORIES:
            raise ValueError(f"Unknown budget category: {category}")
        r = _validate_nonneg_int(rollouts, "reserve rollouts")
        if self.mode == "rollout" and (self.interval_rollouts + self.interval_reserved + r) > self.budget_rollouts_per_interval:
            raise BudgetExceededError(
                f"Reservation of {r} rollouts exceeds cap {self.budget_rollouts_per_interval} "
                f"(used={self.interval_rollouts}, reserved={self.interval_reserved})"
            )
        tid = self._next_token_id
        self._next_token_id += 1
        tok = ReservationToken(tid, self.current_interval_idx, r, category, active=True)
        self._active_tokens[tid] = tok
        self.interval_reserved += r
        return tok

    def commit(self, token: ReservationToken, actual_rollouts: int, transitions: int = 0, category: Optional[str] = None) -> None:
        if not token.active or token.token_id not in self._active_tokens:
            raise LedgerInvariantError(f"Reservation token {token.token_id} already finalized or invalid.")
        if token.interval_idx != self.current_interval_idx:
            raise LedgerInvariantError("Reservation token committed in wrong interval.")
        r = _validate_nonneg_int(actual_rollouts, "actual_rollouts")
        tr = _validate_nonneg_int(transitions, "transitions")
        cat = token.category if category is None else category
        if cat not in VALID_CATEGORIES:
            raise ValueError(f"Unknown budget category: {cat}")
        if self.mode == "rollout" and r > token.reserved_rollouts:
            raise BudgetExceededError(f"Actual rollouts {r} exceeded reserved {token.reserved_rollouts}.")
        self.interval_reserved -= token.reserved_rollouts
        token.active = False
        del self._active_tokens[token.token_id]
        self._apply_charge(r, tr, cat)

    def release(self, token: ReservationToken, actual_spent_rollouts: int = 0, transitions: int = 0) -> None:
        """Release reservation on error/abort while strictly preserving any actually spent rollouts."""
        if not token.active or token.token_id not in self._active_tokens:
            return
        self.commit(token, actual_rollouts=actual_spent_rollouts, transitions=transitions)

    def _apply_charge(self, r: int, tr: int, category: str) -> None:
        if not self.interval_active:
            raise LedgerInvariantError("Cannot charge outside an active interval.")
        if self.mode == "rollout" and (self.interval_rollouts + self.interval_reserved + r) > self.budget_rollouts_per_interval:
            raise BudgetExceededError(
                f"Account A cap exceeded: interval_used={self.interval_rollouts} + reserved={self.interval_reserved} + charge={r} "
                f"> cap={self.budget_rollouts_per_interval}"
            )
        self.interval_rollouts += r
        self.interval_transitions += tr
        self.total_rollouts += r
        self.total_transitions += tr
        if category == "init":
            self.init_rollouts_sum += r
        elif category == "atomic":
            self.atomic_rollouts_sum += r
            self.interval_steps += 1
        elif category == "handoff_acc":
            self.handoff_acc_rollouts_sum += r
        elif category == "handoff_rej":
            self.handoff_rej_rollouts_sum += r
        elif category == "selection":
            self.selection_rollouts_sum += r
        self._charge_log.append({
            "interval_idx": self.current_interval_idx,
            "category": category,
            "rollouts": r,
            "transitions": tr,
        })

    def charge_init(self, rollouts: int, transitions: int = 0) -> None:
        self._apply_charge(_validate_nonneg_int(rollouts, "init rollouts"), _validate_nonneg_int(transitions, "transitions"), "init")

    def charge_atomic(self, rollouts: int, transitions: int = 0) -> None:
        self._apply_charge(_validate_nonneg_int(rollouts, "atomic rollouts"), _validate_nonneg_int(transitions, "transitions"), "atomic")

    def charge_handoff(self, rollouts: int, transitions: int = 0, accepted: bool = True) -> None:
        cat = "handoff_acc" if accepted else "handoff_rej"
        self._apply_charge(_validate_nonneg_int(rollouts, "handoff rollouts"), _validate_nonneg_int(transitions, "transitions"), cat)

    def charge_selection(self, rollouts: int, transitions: int = 0) -> None:
        self._apply_charge(_validate_nonneg_int(rollouts, "selection rollouts"), _validate_nonneg_int(transitions, "transitions"), "selection")

    def verify_invariant(self, env_reset_count: Optional[int] = None, env_step_count: Optional[int] = None) -> bool:
        if self._active_tokens or self.interval_reserved != 0:
            return False
        itemized = (
            self.init_rollouts_sum
            + self.atomic_rollouts_sum
            + self.handoff_acc_rollouts_sum
            + self.handoff_rej_rollouts_sum
            + self.selection_rollouts_sum
        )
        if itemized != self.total_rollouts:
            return False
        log_r = sum(c["rollouts"] for c in self._charge_log)
        log_t = sum(c["transitions"] for c in self._charge_log)
        if log_r != self.total_rollouts or log_t != self.total_transitions:
            return False
        if self.total_rollouts < 0 or self.total_transitions < 0:
            return False

        if self.mode == "rollout":
            if self.interval_active:
                if not (0 <= self.interval_rollouts <= self.budget_rollouts_per_interval):
                    return False
                if self.remaining_rollouts() != (self.budget_rollouts_per_interval - self.interval_rollouts):
                    return False
            for used in self._interval_rollout_history:
                if not (0 <= used <= self.budget_rollouts_per_interval):
                    return False
            if self.total_rollouts > self.intervals_started * self.budget_rollouts_per_interval:
                return False

        if env_reset_count is not None and int(env_reset_count) != self.total_rollouts:
            return False
        if env_step_count is not None and int(env_step_count) != self.total_transitions:
            return False
        return True

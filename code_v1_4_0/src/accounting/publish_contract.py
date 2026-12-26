"""Single-publish deadline-indexed policy readiness contract for Account B (v1.4.0, T12).

Design contract (Section 04):
1. Four strictly separated states:
   - learning state (mutable weights/populations/live normalizer)
   - selected best candidate (comparable regime/mode-verified candidate)
   - prepared candidate (immutable PolicySnapshot fully copied, hashed, and frozen BEFORE the deadline gate)
   - served_snapshot (current deadline-indexed valid policy; always initialized to initial_snapshot at t=0)
2. Single-publish preparation:
   - ALL expensive work (parameter copying, NormalizerSnapshot freezing, SHA-256 policy_id,
     metadata attachment via a SINGLE PolicySnapshot.with_publish_ns call) finishes BEFORE the final
     deadline gate (`prep_done_ns = clock.now_ns()`).
   - ZERO object creation, copying, or second `with_publish_ns` calls occur after the final gate.
3. Critical-region bracketing & honest timestamps:
   - The atomic pointer swap is bracketed by `publish_pre_ns` and `publish_post_ns`.
   - `publish_uncertainty_ns = publish_post_ns - publish_pre_ns` and `clock_resolution_ns` are logged.
   - If `publish_pre_ns > deadline_ns` OR `publish_post_ns > deadline_ns` (deadline boundary crossed
     inside the critical region so readiness before deadline cannot be proved), the candidate receives
     ZERO credit for this interval, the offline-indexed served pointer reverts to `prev_served`, and
     the honest post-boundary timestamp is preserved (never backdated or clamped to deadline_ns).
4. Semantics:
   - Measures single-threaded "policy readiness by the deadline" / "deadline-indexed offline evaluation",
     NOT external real-time hardware interrupt certification.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Optional

from ..policies.identity import PolicySnapshot
from .clock import ClockInterface


def get_clock_resolution_ns(clock: ClockInterface) -> float:
    if hasattr(clock, "resolution_ns"):
        return float(getattr(clock, "resolution_ns"))
    try:
        return round(float(time.get_clock_info("perf_counter").resolution) * 1e9, 3)
    except Exception:
        return 100.0


@dataclass(frozen=True)
class PublishOutcome:
    committed: bool
    was_late: bool
    status: str
    prep_start_ns: int
    prep_done_ns: int
    publish_pre_ns: int
    publish_post_ns: int
    publish_uncertainty_ns: int
    clock_resolution_ns: float
    selected_id: str
    prev_served_id: str
    served_id: str
    served_publish_ns: int
    prep_ms: float


def prepare_and_publish_ontime(
    holder: Any,
    cand_snap: Optional[PolicySnapshot],
    deadline_ns: int,
    tau: int,
    regime_id: int,
    clock: ClockInterface,
    pre_commit_hook: Optional[Callable[[], None]] = None,
    post_swap_hook: Optional[Callable[[], None]] = None,
) -> PublishOutcome:
    """Execute the single-publish deadline-indexed readiness contract.

    `holder` must expose `served_snapshot: PolicySnapshot` and `served_publish_post_ns: int`.
    Optionally updates `holder.incumbent_theta` ONLY on verified on-time commit (outside critical region).
    """
    prev_snap: PolicySnapshot = holder.served_snapshot
    prev_id = prev_snap.policy_id
    prev_pub_ns = int(getattr(holder, "served_publish_post_ns", prev_snap.publish_ns))
    clk_res = get_clock_resolution_ns(clock)

    if cand_snap is None:
        now = clock.now_ns()
        return PublishOutcome(
            committed=False,
            was_late=False,
            status="no_candidate",
            prep_start_ns=now,
            prep_done_ns=now,
            publish_pre_ns=now,
            publish_post_ns=now,
            publish_uncertainty_ns=0,
            clock_resolution_ns=clk_res,
            selected_id="",
            prev_served_id=prev_id,
            served_id=prev_id,
            served_publish_ns=prev_pub_ns,
            prep_ms=0.0,
        )

    sel_id = cand_snap.policy_id

    # Gate 1: Reject immediately if clock already passed deadline before preparation starts.
    now0 = clock.now_ns()
    if now0 > deadline_ns:
        return PublishOutcome(
            committed=False,
            was_late=True,
            status="rejected_late_before_prep",
            prep_start_ns=now0,
            prep_done_ns=now0,
            publish_pre_ns=now0,
            publish_post_ns=now0,
            publish_uncertainty_ns=0,
            clock_resolution_ns=clk_res,
            selected_id=sel_id,
            prev_served_id=prev_id,
            served_id=prev_id,
            served_publish_ns=prev_pub_ns,
            prep_ms=0.0,
        )

    # Isolated staging preparation: ALL copying, freezing, and metadata stamping happen HERE (once!).
    prep_start_ns = now0
    prepared_snap = cand_snap.with_publish_ns(
        publish_ns=prep_start_ns,
        interval_idx=tau,
        regime_id=regime_id,
    )
    if pre_commit_hook is not None:
        pre_commit_hook()
    prep_done_ns = clock.now_ns()
    prep_ms = (prep_done_ns - prep_start_ns) / 1_000_000.0

    # Gate 2: Final pre-swap deadline check AFTER all preparation completed.
    publish_pre_ns = prep_done_ns
    if publish_pre_ns > deadline_ns:
        return PublishOutcome(
            committed=False,
            was_late=True,
            status="rejected_prep_exceeded_deadline",
            prep_start_ns=prep_start_ns,
            prep_done_ns=prep_done_ns,
            publish_pre_ns=publish_pre_ns,
            publish_post_ns=publish_pre_ns,
            publish_uncertainty_ns=0,
            clock_resolution_ns=clk_res,
            selected_id=sel_id,
            prev_served_id=prev_id,
            served_id=prev_id,
            served_publish_ns=prev_pub_ns,
            prep_ms=prep_ms,
        )

    # Critical region: single atomic reference assignment ONLY (ZERO object construction or copying!).
    holder.served_snapshot = prepared_snap
    if post_swap_hook is not None:
        post_swap_hook()
    publish_post_ns = clock.now_ns()
    uncertainty_ns = max(0, publish_post_ns - publish_pre_ns)

    # Gate 3: If deadline was crossed inside the critical region, readiness before deadline is unprovable ->
    # deny credit for this interval without backdating or clamping timestamps.
    if publish_post_ns > deadline_ns:
        holder.served_snapshot = prev_snap
        return PublishOutcome(
            committed=False,
            was_late=True,
            status="rejected_critical_region_crossed_deadline",
            prep_start_ns=prep_start_ns,
            prep_done_ns=prep_done_ns,
            publish_pre_ns=publish_pre_ns,
            publish_post_ns=publish_post_ns,
            publish_uncertainty_ns=uncertainty_ns,
            clock_resolution_ns=clk_res,
            selected_id=sel_id,
            prev_served_id=prev_id,
            served_id=prev_id,
            served_publish_ns=prev_pub_ns,
            prep_ms=prep_ms,
        )

    # Verified on-time readiness: publish_post_ns <= deadline_ns!
    holder.served_publish_post_ns = publish_post_ns
    if hasattr(holder, "incumbent_theta"):
        holder.incumbent_theta = prepared_snap.theta_copy()

    return PublishOutcome(
        committed=True,
        was_late=False,
        status="published_ontime",
        prep_start_ns=prep_start_ns,
        prep_done_ns=prep_done_ns,
        publish_pre_ns=publish_pre_ns,
        publish_post_ns=publish_post_ns,
        publish_uncertainty_ns=uncertainty_ns,
        clock_resolution_ns=clk_res,
        selected_id=sel_id,
        prev_served_id=prev_id,
        served_id=prepared_snap.policy_id,
        served_publish_ns=publish_post_ns,
        prep_ms=prep_ms,
    )

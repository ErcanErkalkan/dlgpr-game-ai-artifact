"""Two-phase atomic, identity-verified, target-paired CRN bidirectional handoff (v1.4.0).

Fixes R3-02:
1. Phase 1 captures immutable copies of all sources & targets BEFORE any mutation.
2. Forward gate (Evo -> RL) and Reverse gates (RL -> GA_worst, RL -> PSO_stagnant)
   are decided strictly from the immutable pre-handoff snapshots.
3. Reverse gates compute paired CRN difference SE directly from the actual compared
   pair (RL_old vs GA_worst and RL_old vs PSO_stagnant_pbest) on identical val_seeds,
   NEVER reusing SE(Evo - RL).
4. K_eval == 1 has no sample SE (se=None): either deferred (when allow_k1_point_rule=False)
   or explicitly labeled point-comparison rule (never statistical significance).
5. Blended forward transfer (0.5*rl_old + 0.5*evo) creates a NEW unevaluated policy
   and never copies an old score onto it.
6. Phase 2 commits all accepted updates atomically; reverse writes use rl_old_snap
   so measured_policy_id == stored_policy_id is guaranteed for every slot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from ..policies.base import PolicyInterface
from ..policies.identity import EvalRecord, PolicySnapshot, assert_identity_binding
from ..policies.normalizer import RunningObsNormalizer
from ..accounting.crn_evaluator import CRNEvaluator, EvalResult
from .ga_step import GALayer
from .pso_step import PSOLayer
from .rl_a2c_step import RLA2CLayer


@dataclass
class HandoffReport:
    accepted_any: bool
    rollouts_charged: int
    transitions_charged: int
    forward_attempted: bool = False
    forward_accepted: bool = False
    forward_blended: bool = False
    reverse_ga_attempted: bool = False
    reverse_ga_accepted: bool = False
    reverse_pso_attempted: bool = False
    reverse_pso_accepted: bool = False
    skipped_reason: str = ""
    k1_point_rule_used: int = 0
    zero_var_gate_used: int = 0
    evo_eval_record: Optional[EvalRecord] = None
    rl_old_eval_record: Optional[EvalRecord] = None


def _paired_se(r_a: np.ndarray, r_b: np.ndarray) -> Tuple[Optional[float], bool]:
    """Return (paired_se or None if K<2, is_zero_variance)."""
    if len(r_a) != len(r_b) or len(r_a) < 2:
        return None, False
    diffs = np.asarray(r_a, dtype=np.float64) - np.asarray(r_b, dtype=np.float64)
    sd = float(np.std(diffs, ddof=1))
    se = sd / float(np.sqrt(len(diffs)))
    return se, bool(se == 0.0)


class EliteGatedHandoff:
    """Two-phase atomic CRN-verified bidirectional handoff with strict PolicySnapshot identity binding."""

    def __init__(
        self,
        tau_gate: float = 0.5,
        d_min: float = 0.05,
        gated: bool = True,
        mode: str = "bidirectional",  # "bidirectional" | "forward_only" | "reverse_only" | "none"
        allow_k1_point_rule: bool = True,
        defer_on_k1: bool = False,
        allow_blend: bool = True,
    ):
        if mode not in ("bidirectional", "forward_only", "reverse_only", "none"):
            raise ValueError(f"Unknown handoff mode: {mode}")
        self.tau_gate = float(tau_gate)
        self.d_min = float(d_min)
        self.gated = bool(gated)
        self.mode = str(mode)
        self.allow_k1_point_rule = bool(allow_k1_point_rule)
        self.defer_on_k1 = bool(defer_on_k1)
        self.allow_blend = bool(allow_blend)
        self.k_eval1_point_fallback_count = 0
        self.zero_var_gate_count = 0

    def required_rollouts(self, k_eval: int) -> int:
        k = int(k_eval)
        if self.mode == "none":
            return 0
        if self.mode == "forward_only":
            return 2 * k
        if self.mode == "reverse_only":
            return 3 * k  # rl_old + ga_worst + pso_stagnant
        return 4 * k  # evo_src + rl_old + ga_worst + pso_stagnant

    def _make_snap(
        self,
        theta: np.ndarray,
        policy: PolicyInterface,
        evaluator: CRNEvaluator,
        normalizer: RunningObsNormalizer,
        interval_idx: int,
        eval_bank_id: str,
    ) -> PolicySnapshot:
        env = evaluator._get_env()
        norm_snap = normalizer.snapshot() if normalizer is not None else RunningObsNormalizer(policy.obs_dim).snapshot()
        return PolicySnapshot.create(
            theta=theta,
            architecture=evaluator.architecture,
            obs_dim=policy.obs_dim,
            act_dim=policy.act_dim,
            normalizer=norm_snap,
            action_map_id=str(getattr(env, "action_map_id", f"act{policy.act_dim}")),
            policy_mode="deterministic",
            env_id=evaluator.env_id,
            interval_idx=interval_idx,
            regime_id=evaluator.current_regime_id(interval_idx),
            eval_bank_id=eval_bank_id,
            encoder_version=str(getattr(env, "encoder_version", "v1.4.0")),
        )

    def _gate_passes(self, delta: float, se_diff: Optional[float], report: HandoffReport) -> bool:
        if not self.gated:
            return True
        if se_diff is None:
            if self.defer_on_k1 or not self.allow_k1_point_rule:
                return False
            self.k_eval1_point_fallback_count += 1
            report.k1_point_rule_used += 1
            return bool(delta > 0.0)
        if se_diff == 0.0:
            self.zero_var_gate_count += 1
            report.zero_var_gate_used += 1
            return bool(delta > 0.0)
        return bool(delta > self.tau_gate * se_diff)

    def execute(
        self,
        policy: PolicyInterface,
        evaluator: CRNEvaluator,
        val_seeds: List[int],
        normalizer: Optional[RunningObsNormalizer],
        ga: GALayer,
        pso: PSOLayer,
        rl: RLA2CLayer,
        interval_idx: int = 1,
        max_rollouts_allowed: Optional[int] = None,
    ) -> HandoffReport:
        """Execute two-phase atomic handoff. Never partially mutates state on failure."""
        report = HandoffReport(accepted_any=False, rollouts_charged=0, transitions_charged=0)
        if self.mode == "none" or not val_seeds:
            report.skipped_reason = "disabled_or_empty_val_seeds"
            return report

        k_eval = len(val_seeds)
        bank_id = f"handoff_val_t{interval_idx}"
        budget_left = max_rollouts_allowed if max_rollouts_allowed is not None else 10**9

        do_forward = self.mode in ("bidirectional", "forward_only")
        do_reverse = self.mode in ("bidirectional", "reverse_only")

        # === PHASE 1: IMMUTABLE SNAPSHOTS & BUDGET-CHECKED EVALUATIONS (ZERO MUTATION) ===
        evo_src_theta = ga.best_theta() if ga.best_fitness() >= pso.best_fitness() else pso.best_theta()
        rl_old_theta = np.array(rl.theta, dtype=np.float64, copy=True)
        w_ga = ga.worst_non_elite_index()
        ga_worst_theta = np.array(ga.pop[w_ga], dtype=np.float64, copy=True)
        st_pso = pso.most_stagnant_non_best_index()
        pso_stag_theta = np.array(pso.pbest_pos[st_pso], dtype=np.float64, copy=True)

        evo_snap = self._make_snap(evo_src_theta, policy, evaluator, normalizer, interval_idx, bank_id)
        rl_old_snap = self._make_snap(rl_old_theta, policy, evaluator, normalizer, interval_idx, bank_id)
        ga_worst_snap = self._make_snap(ga_worst_theta, policy, evaluator, normalizer, interval_idx, bank_id)
        pso_stag_snap = self._make_snap(pso_stag_theta, policy, evaluator, normalizer, interval_idx, bank_id)

        # Evaluate RL old once (shared by forward and reverse!)
        if budget_left < k_eval:
            report.skipped_reason = "insufficient_budget_rl"
            return report
        res_rl = evaluator.evaluate_snapshot(
            policy, rl_old_snap, val_seeds, deterministic=True, collect_obs=False,
            interval_idx=interval_idx, eval_bank_id=bank_id,
        )
        assert_identity_binding(rl_old_snap, res_rl.record, context="handoff.phase1.rl_old")
        report.rollouts_charged += res_rl.rollouts_used
        report.transitions_charged += res_rl.transitions_used
        report.rl_old_eval_record = res_rl.record
        budget_left -= res_rl.rollouts_used

        # Forward evaluation (Evo -> RL)
        planned_forward_theta: Optional[np.ndarray] = None
        planned_forward_verified_snap: Optional[PolicySnapshot] = None
        planned_forward_verified_rec: Optional[EvalRecord] = None
        planned_forward_blended = False

        if do_forward and budget_left >= k_eval:
            report.forward_attempted = True
            res_evo = evaluator.evaluate_snapshot(
                policy, evo_snap, val_seeds, deterministic=True, collect_obs=False,
                interval_idx=interval_idx, eval_bank_id=bank_id,
            )
            assert_identity_binding(evo_snap, res_evo.record, context="handoff.phase1.evo_src")
            report.rollouts_charged += res_evo.rollouts_used
            report.transitions_charged += res_evo.transitions_used
            report.evo_eval_record = res_evo.record
            budget_left -= res_evo.rollouts_used

            se_fwd, _ = _paired_se(res_evo.episode_returns, res_rl.episode_returns)
            delta_fwd = res_evo.mean_return - res_rl.mean_return
            if self._gate_passes(delta_fwd, se_fwd, report):
                strong_win = (not self.gated) or (
                    (se_fwd is None and delta_fwd > 0.0)
                    or (se_fwd is not None and delta_fwd > 2.0 * se_fwd)
                )
                if strong_win or not self.allow_blend:
                    planned_forward_theta = evo_snap.theta_copy()
                    planned_forward_verified_snap = evo_snap
                    planned_forward_verified_rec = res_evo.record
                    planned_forward_blended = False
                else:
                    # Blended policy is a NEW policy -> strictly unevaluated (no score transfer!)
                    planned_forward_theta = policy.clip_params(0.5 * rl_old_snap.theta + 0.5 * evo_snap.theta)
                    planned_forward_verified_snap = None
                    planned_forward_verified_rec = None
                    planned_forward_blended = True
        elif do_forward:
            report.skipped_reason = "insufficient_budget_forward"

        # Reverse evaluation (RL_old -> GA_worst and RL_old -> PSO_stagnant)
        # Diversity check computed from immutable pre-handoff elite descriptors
        elite_descs = [d for d in [ga.b_descs[ga.best_index()], pso.b_descs[pso.gbest_idx]] if d is not None]
        min_b_dist = min((float(np.linalg.norm(res_rl.behavioral_desc - d)) for d in elite_descs), default=1.0)
        cond_div = (not self.gated) or (min_b_dist > self.d_min)

        planned_reverse_ga = False
        planned_reverse_pso = False

        if do_reverse and budget_left >= k_eval:
            report.reverse_ga_attempted = True
            res_ga_w = evaluator.evaluate_snapshot(
                policy, ga_worst_snap, val_seeds, deterministic=True, collect_obs=False,
                interval_idx=interval_idx, eval_bank_id=bank_id,
            )
            assert_identity_binding(ga_worst_snap, res_ga_w.record, context="handoff.phase1.ga_worst")
            report.rollouts_charged += res_ga_w.rollouts_used
            report.transitions_charged += res_ga_w.transitions_used
            budget_left -= res_ga_w.rollouts_used

            se_rev_ga, _ = _paired_se(res_rl.episode_returns, res_ga_w.episode_returns)
            delta_rev_ga = res_rl.mean_return - res_ga_w.mean_return
            if cond_div and self._gate_passes(delta_rev_ga, se_rev_ga, report):
                planned_reverse_ga = True

        if do_reverse and budget_left >= k_eval:
            report.reverse_pso_attempted = True
            res_pso_st = evaluator.evaluate_snapshot(
                policy, pso_stag_snap, val_seeds, deterministic=True, collect_obs=False,
                interval_idx=interval_idx, eval_bank_id=bank_id,
            )
            assert_identity_binding(pso_stag_snap, res_pso_st.record, context="handoff.phase1.pso_stag")
            report.rollouts_charged += res_pso_st.rollouts_used
            report.transitions_charged += res_pso_st.transitions_used
            budget_left -= res_pso_st.rollouts_used

            se_rev_pso, _ = _paired_se(res_rl.episode_returns, res_pso_st.episode_returns)
            delta_rev_pso = res_rl.mean_return - res_pso_st.mean_return
            if cond_div and self._gate_passes(delta_rev_pso, se_rev_pso, report):
                planned_reverse_pso = True

        # === PHASE 2: ATOMIC COMMIT (using ONLY immutable pre-handoff snapshots & verified records) ===
        if planned_forward_theta is not None:
            rl.set_theta_from_handoff(
                planned_forward_theta,
                verified_record=planned_forward_verified_rec,
                verified_snap=planned_forward_verified_snap,
            )
            report.forward_accepted = True
            report.forward_blended = planned_forward_blended
            report.accepted_any = True

        if planned_reverse_ga:
            # STRICTLY writes rl_old_snap (measured policy!) with res_rl.record — NEVER mutated rl.theta!
            ga.set_slot(w_ga, rl_old_snap, res_rl.record)
            report.reverse_ga_accepted = True
            report.accepted_any = True

        if planned_reverse_pso:
            # STRICTLY writes rl_old_snap (measured policy!) with res_rl.record — NEVER mutated rl.theta!
            pso.set_pbest(st_pso, rl_old_snap, res_rl.record, reset_pos_and_vel=True)
            report.reverse_pso_accepted = True
            report.accepted_any = True

        return report

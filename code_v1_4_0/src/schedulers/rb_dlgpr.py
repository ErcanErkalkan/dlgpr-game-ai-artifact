"""RB-DLGPR v1.4.0 execution engine with single-publish deadline contract, comparable Account B selection,
canonical run_id propagation, exception-safe accounting, and full B=8/18 handoff telemetry."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from ..policies.linear import LinearSoftmaxPolicy
from ..policies.mlp import CompactMLPActor
from ..policies.normalizer import RunningObsNormalizer
from ..policies.identity import PolicySnapshot
from ..accounting.clock import ClockInterface, MonotonicClock
from ..accounting.budget_ledger import BudgetLedger
from ..accounting.common_selector import CommonIncumbentSelector
from ..accounting.crn_evaluator import CRNEvaluator
from ..accounting.offline_eval import evaluate_served_trajectory_offline
from ..accounting.publish_contract import PublishOutcome, get_clock_resolution_ns, prepare_and_publish_ontime
from ..accounting.seed_manager import SeedManager
from ..envs.factory import CountingEnvWrapper
from ..operators.ga_step import GALayer
from ..operators.pso_step import PSOLayer
from ..operators.rl_a2c_step import RLA2CLayer
from ..operators.handoff import EliteGatedHandoff
from ..guards.conformal_aci import ConformalACIGuard
from ..guards.static_strict import StaticStrictGuard
from ..guards.naive_relaxed import NaiveRelaxedGuard
from ..guards.ewma_sigma import EWMASigmaGuard
from ..guards.qt_adapted import QTAdaptedGuard
from .bandits import (
    DiscountedUCBScheduler,
    SlidingWindowUCBScheduler,
    FRRMABScheduler,
    ThompsonBetaScheduler,
    RoundRobinScheduler,
    GreedyImprovementScheduler,
)


@dataclass
class RBDLGPRConfig:
    env_id: str = "Tactical-Grid-Treasure-v2"
    method_name: str = "RB-DLGPR"
    run_id: Optional[str] = None  # Canonical job run_id passed once from runner
    scheduler_type: str = "d_ucb"
    guard_mode: str = "conformal_aci"
    account_mode: str = "rollout"  # "rollout" (Account A) | "wallclock" (Account B)
    seed: int = 2000  # pair_id
    n_intervals: int = 40
    budget_rollouts: int = 18
    budget_loop_ms: float = 50.0
    alpha_target: float = 0.05
    hidden_dim: int = 24
    c_max: float = 5.0
    k_ga: int = 2
    k_pso: int = 2
    k_rl: int = 2
    k_eval: int = 3
    k_select: int = 2
    k_test: int = 20
    gamma_d: float = 0.90
    c_ucb: float = 0.50
    lambda_ctx: float = 0.15
    aos_window_len: int = 30
    thompson_prior: float = 1.0
    tau_gate: float = 0.5
    d_min: float = 0.05
    h_sync: int = 3
    enable_handoff: bool = True
    handoff_gated: bool = True
    handoff_mode: str = "bidirectional"  # "bidirectional" | "forward_only" | "reverse_only" | "none"
    handoff_cost_matched_control: bool = False
    handoff_allow_k1_point_rule: bool = True
    use_critic_and_kl: bool = True
    static_delta_max_ms: float = 40.0
    static_delta_min_ms: float = 1.0
    guard_window_size: int = 100
    guard_n_min: int = 10
    guard_eta_aci: float = 0.02
    guard_delta_init_ms: float = 8.0
    guard_delta_max_cap_ms: float = 500.0
    guard_enable_bounded_probe: bool = False
    guard_probe_after_idle: int = 10
    ga_sigma_0: float = 0.15
    ga_p_c: float = 0.85
    pso_chi: float = 0.7298
    pso_v_max: float = 0.50
    rl_lr_actor: float = 3e-3
    rl_ent_start: float = 0.02
    test_split: str = "main"  # "main" | "pilot" | "tune"
    drift_profile: str = "r4_primary"  # "r4_primary" | "r4_common_abs" | "r3_primary" | "r2_legacy" | "none"
    drift_mode: str = "sudden"  # "sudden" | "gradual"
    drift_start_interval: Optional[int] = None
    drift_overhead_frac: float = 0.35
    drift_abs_ms: float = 6.0  # Used strictly when drift_profile == "r4_common_abs"
    drift_jitter_prob: float = 0.0
    drift_jitter_ms: float = 4.0
    gradual_start_interval: int = 50
    gradual_ramp_len: int = 30
    gradual_max_overhead_frac: float = 0.35
    gradual_max_jitter_prob: float = 0.0
    exact_spend_quantum_fill: bool = False  # Strictly for E8_EXACT_SPEND natural quantum=2 schedule
    run_offline_test: bool = True
    protocol_version: str = "R4_v1.4.0"


def _busy_compute_ms(target_ms: float, clock: Optional[ClockInterface] = None) -> float:
    """Deterministic real-CPU workload burn; returns measured elapsed ms."""
    if target_ms <= 0.0:
        return 0.0
    t0 = time.perf_counter_ns()
    t_end = t0 + int(round(target_ms * 1_000_000.0))
    a = np.array([[1.0001, 0.9999], [0.9998, 1.0002]], dtype=np.float64)
    x = np.array([1.0, 2.0], dtype=np.float64)
    while time.perf_counter_ns() < t_end:
        for _ in range(40):
            x = a @ x
            nrm = x[0] * x[0] + x[1] * x[1]
            if nrm > 1e6:
                x = x / np.sqrt(nrm)
    return (time.perf_counter_ns() - t0) / 1_000_000.0


def compute_drift_params(cfg: RBDLGPRConfig, tau: int) -> Tuple[float, float, bool]:
    """Compute (overhead_value, jitter_prob, drift_active) for interval tau.

    When drift_profile in ('r4_primary', 'r3_primary'): overhead_value is a fraction of raw op duration (e.g. 0.35).
    When drift_profile == 'r4_common_abs': overhead_value is an absolute millisecond trace (e.g. 6.0 ms) shared identically across arms.
    """
    if cfg.account_mode != "wallclock" or cfg.drift_start_interval is None or cfg.drift_profile == "none":
        return 0.0, 0.0, False

    t0 = int(cfg.drift_start_interval)
    if cfg.drift_profile in ("r4_primary", "r3_primary", "r4_common_abs"):
        if tau < t0:
            return 0.0, 0.0, False
        peak = float(cfg.drift_abs_ms) if cfg.drift_profile == "r4_common_abs" else float(cfg.drift_overhead_frac)
        if cfg.drift_mode == "gradual":
            step = max(1, tau - t0 + 1)
            prog = min(1.0, float(step) / float(max(cfg.gradual_ramp_len, 1)))
            return prog * peak, 0.0, True
        return peak, 0.0, True

    # Legacy R2 asymmetric/jitter profile (explicitly secondary)
    if cfg.drift_mode == "gradual":
        g0 = int(cfg.gradual_start_interval)
        if tau >= g0:
            prog = min(1.0, max(0.0, float(tau - g0) / max(float(cfg.n_intervals - g0), 1.0)))
            return prog * float(cfg.gradual_max_overhead_frac), prog * float(cfg.gradual_max_jitter_prob), bool(tau >= t0)
        return 0.0, 0.0, False
    if tau >= t0:
        return float(cfg.drift_overhead_frac), float(cfg.drift_jitter_prob), True
    return 0.0, 0.0, False


class RBDLGPRRunner:
    """Algorithm 1 execution engine (v1.4.0) with single-publish contract, identity, ledger, and full telemetry."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        clock: Optional[ClockInterface] = None,
        seed_manager: Optional[SeedManager] = None,
        test_seeds: Optional[List[int]] = None,
        pre_commit_hook: Optional[Callable[[], None]] = None,
        post_swap_hook: Optional[Callable[[], None]] = None,
    ):
        self.cfg = cfg
        self.raw_env_builder = env_builder
        self.clock = clock if clock is not None else MonotonicClock()
        self.seed_manager = seed_manager if seed_manager is not None else SeedManager(protocol_version=cfg.protocol_version)
        self.pre_commit_hook = pre_commit_hook
        self.post_swap_hook = post_swap_hook

        self._counting_envs: List[CountingEnvWrapper] = []

        def counted_env_builder():
            w = CountingEnvWrapper(env_builder())
            self._counting_envs.append(w)
            return w

        self.env_builder = counted_env_builder

        probe_env = env_builder()
        self.obs_dim = int(probe_env.obs_dim)
        self.act_dim = int(probe_env.act_dim)
        self.win_threshold = float(probe_env.win_threshold)
        self.action_map_id = str(getattr(probe_env, "action_map_id", f"act{self.act_dim}"))
        self.encoder_version = str(getattr(probe_env, "encoder_version", "v1.4.0"))
        self.architecture = "linear" if cfg.hidden_dim == 0 else f"mlp_h{cfg.hidden_dim}"

        init_rng = np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "policy", cfg.env_id))
        if cfg.hidden_dim == 0:
            self.policy = LinearSoftmaxPolicy(self.obs_dim, self.act_dim, c_max=cfg.c_max, rng=init_rng)
        else:
            self.policy = CompactMLPActor(self.obs_dim, self.act_dim, hidden_dim=cfg.hidden_dim, c_max=cfg.c_max, rng=init_rng)

        self.normalizer = RunningObsNormalizer(self.obs_dim)
        self.evaluator = CRNEvaluator(
            self.env_builder,
            win_threshold=self.win_threshold,
            act_dim=self.act_dim,
            env_id=cfg.env_id,
            architecture=self.architecture,
        )
        self.ledger = BudgetLedger(
            mode=cfg.account_mode,
            budget_rollouts_per_interval=cfg.budget_rollouts,
            budget_loop_ms=cfg.budget_loop_ms,
            clock=self.clock,
        )

        self.ga = GALayer(
            self.policy.param_dim,
            c_max=cfg.c_max,
            k_offspring=cfg.k_ga,
            sigma_0=cfg.ga_sigma_0,
            p_c=cfg.ga_p_c,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "ga", cfg.env_id)),
        )
        self.pso = PSOLayer(
            self.policy.param_dim,
            c_max=cfg.c_max,
            k_particles=cfg.k_pso,
            chi=cfg.pso_chi,
            v_max=cfg.pso_v_max,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "pso", cfg.env_id)),
        )
        self.rl = RLA2CLayer(
            self.policy,
            self.env_builder,
            hidden_dim=cfg.hidden_dim,
            k_episodes=cfg.k_rl,
            lr_actor=cfg.rl_lr_actor,
            ent_start=cfg.rl_ent_start,
            use_critic_and_kl=cfg.use_critic_and_kl,
            total_intervals=cfg.n_intervals,
            env_id=cfg.env_id,
            architecture=self.architecture,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "rl", cfg.env_id)),
        )
        eff_ho_mode = "none" if not cfg.enable_handoff else cfg.handoff_mode
        self.handoff = EliteGatedHandoff(
            tau_gate=cfg.tau_gate,
            d_min=cfg.d_min,
            gated=cfg.handoff_gated,
            mode=eff_ho_mode,
            allow_k1_point_rule=cfg.handoff_allow_k1_point_rule,
        )
        self.scheduler = self._build_scheduler()
        self.guard = self._build_guard()

        # Selection & test banks (strictly disjoint namespaces)
        k_sel_eff = 0 if cfg.account_mode == "wallclock" else min(cfg.k_select, max(1, cfg.budget_rollouts // 6))
        self.select_seeds = self.seed_manager.derive_select_bank(cfg.seed, k_sel_eff, cfg.env_id) if k_sel_eff > 0 else []
        self.selector = CommonIncumbentSelector(self.select_seeds, bank_id=f"sel_{cfg.env_id}_p{cfg.seed}")
        self.test_seeds = (
            [int(s) for s in test_seeds]
            if test_seeds is not None
            else self.seed_manager.derive_holdout_test_bank(cfg.env_id, k_test=cfg.k_test, split=cfg.test_split)
        )

        self.recent_returns = deque(maxlen=60)
        self.div_history = deque(maxlen=60)
        self.p_rl_ewma = 0.5
        self.intervals_without_gain = 0

        # Four explicit states: initial_snapshot -> served_snapshot + served_publish_post_ns
        t_init_ns = self.clock.now_ns()
        self.initial_snapshot = PolicySnapshot.create(
            theta=self.policy.get_flat_params(),
            architecture=self.architecture,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            normalizer=self.normalizer.snapshot(),
            action_map_id=self.action_map_id,
            policy_mode="deterministic",
            env_id=cfg.env_id,
            interval_idx=0,
            regime_id=0,
            eval_bank_id="initial",
            publish_ns=t_init_ns,
            encoder_version=self.encoder_version,
        )
        self.served_snapshot: PolicySnapshot = self.initial_snapshot
        self.served_publish_post_ns: int = t_init_ns
        self.incumbent_theta = self.initial_snapshot.theta_copy()
        self.snapshot_overhead_ms = 0.05

    def _build_scheduler(self):
        st = self.cfg.scheduler_type
        if st == "d_ucb":
            return DiscountedUCBScheduler(gamma_d=self.cfg.gamma_d, c_ucb=self.cfg.c_ucb, lambda_ctx=self.cfg.lambda_ctx)
        if st == "sw_ucb":
            return SlidingWindowUCBScheduler(window_len=self.cfg.aos_window_len, c_ucb=self.cfg.c_ucb)
        if st == "frr_mab":
            return FRRMABScheduler(window_len=self.cfg.aos_window_len, c_ucb=self.cfg.c_ucb)
        if st == "thompson":
            return ThompsonBetaScheduler(
                gamma_d=self.cfg.gamma_d,
                prior_strength=self.cfg.thompson_prior,
                rng=np.random.default_rng(self.seed_manager.derive_init_seed(self.cfg.seed, "thompson", self.cfg.env_id)),
            )
        if st == "static_rr":
            return RoundRobinScheduler()
        if st == "greedy_imp":
            return GreedyImprovementScheduler()
        raise ValueError(f"Unknown scheduler_type: {st}")

    def _build_guard(self):
        gm = self.cfg.guard_mode
        mods = ("GA", "PSO", "RL", "HANDOFF", "SELECT")
        if gm == "conformal_aci":
            return ConformalACIGuard(
                alpha_target=self.cfg.alpha_target,
                window_size=self.cfg.guard_window_size,
                n_min=self.cfg.guard_n_min,
                eta_aci=self.cfg.guard_eta_aci,
                delta_init_ms=self.cfg.guard_delta_init_ms,
                delta_max_cap_ms=self.cfg.guard_delta_max_cap_ms,
                enable_aci=True,
                modules=mods,
                enable_bounded_probe=self.cfg.guard_enable_bounded_probe,
                probe_after_idle_intervals=self.cfg.guard_probe_after_idle,
            )
        if gm == "conformal_fixed":
            return ConformalACIGuard(
                alpha_target=self.cfg.alpha_target,
                window_size=self.cfg.guard_window_size,
                n_min=self.cfg.guard_n_min,
                eta_aci=self.cfg.guard_eta_aci,
                delta_init_ms=self.cfg.guard_delta_init_ms,
                delta_max_cap_ms=self.cfg.guard_delta_max_cap_ms,
                enable_aci=False,
                modules=mods,
                enable_bounded_probe=self.cfg.guard_enable_bounded_probe,
                probe_after_idle_intervals=self.cfg.guard_probe_after_idle,
            )
        if gm == "static_strict":
            return StaticStrictGuard(delta_max_ms=self.cfg.static_delta_max_ms, modules=mods)
        if gm == "naive_relaxed":
            return NaiveRelaxedGuard(delta_min_ms=self.cfg.static_delta_min_ms, modules=mods)
        if gm == "ewma_sigma":
            return EWMASigmaGuard(alpha_target=self.cfg.alpha_target, init_ms=self.cfg.guard_delta_init_ms, modules=mods)
        if gm == "qt_adapted":
            return QTAdaptedGuard(
                alpha_target=self.cfg.alpha_target,
                window_size=self.cfg.guard_window_size,
                delta_init_ms=self.cfg.guard_delta_init_ms,
                delta_max_cap_ms=self.cfg.guard_delta_max_cap_ms,
                modules=mods,
            )
        raise ValueError(f"Unknown guard_mode: {gm}")

    def _step_rollout_cost(self, module: str) -> int:
        if module == "GA":
            return self.ga.k_offspring * self.cfg.k_eval
        if module == "PSO":
            return self.pso.k_particles * self.cfg.k_eval
        return self.rl.k_episodes

    def _compute_behavioral_diversity(self) -> float:
        descs = [d for d in (self.ga.b_descs + self.pso.b_descs) if d is not None]
        if len(descs) < 2:
            return 0.5
        arr = np.asarray(descs, dtype=np.float64)
        diffs = arr[:, None, :] - arr[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        mean_d = float(np.sum(dists) / (len(descs) * (len(descs) - 1)))
        self.div_history.append(mean_d)
        p95 = float(np.percentile(self.div_history, 95.0)) if len(self.div_history) >= 5 else max(mean_d, 0.25)
        return float(np.clip(mean_d / max(p95, 1e-4), 0.0, 1.0))

    def _compute_psi(self) -> Dict[str, float]:
        s_stag = min(1.0, self.intervals_without_gain / 5.0)
        d_beh = self._compute_behavioral_diversity()
        return {
            "GA": 0.5 * s_stag + 0.5 * (1.0 - d_beh),
            "PSO": d_beh * (1.0 - 0.5 * s_stag),
            "RL": float(np.clip(self.p_rl_ewma, 0.0, 1.0)),
        }

    def _compute_iqr_ref(self) -> float:
        if len(self.recent_returns) < 6:
            return 1.0
        q75, q25 = np.percentile(self.recent_returns, [75.0, 25.0])
        return max(float(q75 - q25), 1e-4)

    def _total_env_counts(self) -> Tuple[int, int]:
        return (
            sum(e.reset_count for e in self._counting_envs),
            sum(e.step_count_total for e in self._counting_envs),
        )

    def _update_wallclock_served_if_ontime(
        self,
        cand_snap: Optional[PolicySnapshot],
        cand_score: float,
        best_score_holder: List[float],
        tau: int,
        regime_id: int,
        deadline_ns: int,
        snap_ms_acc: List[float],
        eval_mode: str = "deterministic",
    ) -> PublishOutcome:
        """Single-publish contract (T12): prepares completely BEFORE final deadline gate; zero post-gate object creation."""
        if cand_snap is None:
            return prepare_and_publish_ontime(self, None, deadline_ns, tau, regime_id, self.clock)
        if eval_mode != "deterministic":
            # Never mix incomparable stochastic training scores against deterministic CRN incumbent scores!
            now = self.clock.now_ns()
            return PublishOutcome(
                committed=False, was_late=False, status="deferred_incomparable_mode",
                prep_start_ns=now, prep_done_ns=now, publish_pre_ns=now, publish_post_ns=now,
                publish_uncertainty_ns=0, clock_resolution_ns=get_clock_resolution_ns(self.clock),
                selected_id=cand_snap.policy_id, prev_served_id=self.served_snapshot.policy_id,
                served_id=self.served_snapshot.policy_id, served_publish_ns=self.served_publish_post_ns, prep_ms=0.0,
            )
        if self.clock.now_ns() > deadline_ns:
            return prepare_and_publish_ontime(self, cand_snap, deadline_ns, tau, regime_id, self.clock)
        if cand_score <= best_score_holder[0] and self.served_snapshot.interval_idx > 0:
            now = self.clock.now_ns()
            return PublishOutcome(
                committed=False, was_late=False, status="rejected_not_better",
                prep_start_ns=now, prep_done_ns=now, publish_pre_ns=now, publish_post_ns=now,
                publish_uncertainty_ns=0, clock_resolution_ns=get_clock_resolution_ns(self.clock),
                selected_id=cand_snap.policy_id, prev_served_id=self.served_snapshot.policy_id,
                served_id=self.served_snapshot.policy_id, served_publish_ns=self.served_publish_post_ns, prep_ms=0.0,
            )

        outcome = prepare_and_publish_ontime(
            holder=self,
            cand_snap=cand_snap,
            deadline_ns=deadline_ns,
            tau=tau,
            regime_id=regime_id,
            clock=self.clock,
            pre_commit_hook=self.pre_commit_hook,
            post_swap_hook=self.post_swap_hook,
        )
        snap_ms_acc[0] += outcome.prep_ms
        self.snapshot_overhead_ms = 0.8 * self.snapshot_overhead_ms + 0.2 * max(outcome.prep_ms, 0.01)
        if outcome.committed:
            best_score_holder[0] = cand_score
        return outcome

    def run(self) -> Dict[str, Any]:
        local_run_id = f"{self.cfg.env_id}__{self.cfg.method_name}__s{self.cfg.seed}"
        run_id = str(self.cfg.run_id) if self.cfg.run_id else local_run_id
        t_run_start = time.perf_counter()

        served_snapshots: List[Tuple[int, int, PolicySnapshot]] = []
        handoff_cost_rollouts = self.handoff.required_rollouts(self.cfg.k_eval) if self.cfg.enable_handoff else 0
        if self.cfg.handoff_cost_matched_control:
            handoff_cost_rollouts = 4 * self.cfg.k_eval

        # Account B: regime-scoped, mode-pure (deterministic CRN only!) incumbent score tracker
        wc_best_score = [-1e18]
        wc_last_regime_id: Optional[int] = None
        wc_regime_score_resets = 0
        cumulative_overrun_debt_ms = 0.0
        optimizer_updates_total = 0
        first_valid_cand_interval = 0
        empty_interval_count = 0
        clk_res_ns = get_clock_resolution_ns(self.clock)

        for tau in range(1, self.cfg.n_intervals + 1):
            self.evaluator.set_interval(tau)
            regime_id = self.evaluator.current_regime_id(tau)
            start_ns = self.ledger.start_interval(interval_idx=tau)
            deadline_ns = self.ledger.interval_deadline_ns

            # Reset Account B comparable score tracker whenever regime switches (prevents cross-regime stale ranking!)
            if self.cfg.account_mode == "wallclock":
                if wc_last_regime_id is not None and regime_id != wc_last_regime_id:
                    wc_best_score[0] = -1e18
                    wc_regime_score_resets += 1
                wc_last_regime_id = regime_id

            if tau == 1:
                self.served_snapshot = self.initial_snapshot.with_publish_ns(publish_ns=start_ns, interval_idx=0, regime_id=regime_id)
                self.served_publish_post_ns = start_ns
                if self.cfg.account_mode == "rollout":
                    self.selector.initialize(
                        self.policy, self.evaluator, self.ledger, self.served_snapshot,
                        interval_idx=tau, env_counter_fn=self._total_env_counts,
                    )

            crn_seeds = self.seed_manager.derive_crn_slice(self.cfg.seed, tau, self.cfg.k_eval, self.cfg.env_id)
            val_seeds = self.seed_manager.derive_val_slice(self.cfg.seed, tau, self.cfg.k_eval, self.cfg.env_id)
            drift_rng = np.random.default_rng(
                self.seed_manager.derive_drift_seed(self.cfg.seed, self.cfg.env_id, self.cfg.drift_mode, tau)
            )

            obs_interval_buf = []
            counts = {"GA": 0, "PSO": 0, "RL": 0}
            prev_inc_id = self.served_snapshot.policy_id
            prev_sel_ret = self.selector.incumbent_record.mean_return if self.selector.incumbent_record else -1e18

            step_idx = 0
            completed_steps = 0
            discarded_steps = 0
            deferred_steps = 0
            useful_steps = 0
            wc_sel_evals = 0
            wc_sel_deferred = 0
            late_candidates_rejected = 0
            first_dispatch_ns = 0
            last_finish_ns = start_ns
            last_prep_start_ns = self.served_publish_post_ns
            last_prep_done_ns = self.served_publish_post_ns
            last_pub_pre_ns = self.served_publish_post_ns
            last_pub_post_ns = self.served_publish_post_ns
            last_pub_uncertainty_ns = 0
            last_selected_id = ""
            last_publish_status = "unchanged"
            scheduler_ms = 0.0
            guard_ms = 0.0
            handoff_ms = 0.0
            normalization_ms = 0.0
            snap_ms_acc = [0.0]
            planned_extra_ms_total = 0.0
            measured_extra_ms_total = 0.0
            idle_reason = "none"
            interval_best_cand: Optional[PolicySnapshot] = None
            interval_best_cand_score = -1e18
            committed_id_in_interval = ""

            sync_interval = bool(
                (self.cfg.enable_handoff or self.cfg.handoff_cost_matched_control)
                and (tau % self.cfg.h_sync == 0)
            )
            drift_val_eff, drift_jprob_eff, drift_active = compute_drift_params(self.cfg, tau)

            # Reserve Account A selection budget (re-eval incumbent on regime switch + candidate check)
            sel_reserve = 0
            if self.cfg.account_mode == "rollout" and self.selector.cost_rollouts() > 0:
                need_inc = (
                    self.selector.incumbent_record is None
                    or self.selector.incumbent_record.regime_id != regime_id
                )
                sel_reserve = self.selector.cost_rollouts() * (2 if need_inc else 1)
                if sel_reserve >= self.cfg.budget_rollouts:
                    sel_reserve = 0

            # Track handoff budget request/reservation explicitly (Section 06)
            ho_requested_rollouts = handoff_cost_rollouts if sync_interval else 0
            ho_reserved_rollouts = 0
            ho_used_rollouts = 0
            ho_returned_rollouts = 0
            ho_skipped_reason = "not_sync_interval" if not sync_interval else "none"
            reserve_ms = 0.0

            while True:
                t_g0 = self.clock.now_ns()
                all_ready = self.ga.initialized and self.pso.initialized and self.rl.initialized
                if self.cfg.account_mode == "rollout":
                    if sync_interval and all_ready and (self.cfg.budget_rollouts - sel_reserve) > handoff_cost_rollouts:
                        reserve_roll = handoff_cost_rollouts
                        ho_reserved_rollouts = max(ho_reserved_rollouts, reserve_roll)
                    else:
                        reserve_roll = 0
                    b_rem = self.ledger.remaining_rollouts() - reserve_roll - sel_reserve
                    feasible = [m for m in ("GA", "PSO", "RL") if self._step_rollout_cost(m) <= b_rem]
                    guard_ms_map = {m: float(self._step_rollout_cost(m)) for m in ("GA", "PSO", "RL")}
                    guard_ms += (self.clock.now_ns() - t_g0) / 1_000_000.0
                else:
                    b_rem_ms = self.ledger.remaining_ms()
                    guard_ms_map, regimes_map, _ = self.guard.query_bounds_for_decision(("GA", "PSO", "RL"))
                    ho_bound = self.guard.bound_ms("HANDOFF")
                    reserve_ms = (
                        ho_bound
                        if (sync_interval and all_ready and self.cfg.budget_loop_ms > 2.2 * ho_bound)
                        else 0.0
                    )
                    safety = reserve_ms + self.snapshot_overhead_ms
                    feasible = [m for m in ("GA", "PSO", "RL") if (guard_ms_map[m] + safety) <= b_rem_ms]
                    guard_ms += (self.clock.now_ns() - t_g0) / 1_000_000.0

                    if not feasible and step_idx == 0:
                        if self.guard.should_allow_bounded_probe():
                            m_probe = min(("GA", "PSO", "RL"), key=lambda m: guard_ms_map[m])
                            feasible = [m_probe]
                            self.guard.record_probe_dispatch()
                        else:
                            if all(regimes_map.get(m) == "cold_start" for m in ("GA", "PSO", "RL")):
                                idle_reason = "cold_start_exceeds_budget"
                            elif any(regimes_map.get(m) == "k_gt_n_iqr_fallback" for m in ("GA", "PSO", "RL")):
                                idle_reason = "k_gt_n_iqr_fence"
                            else:
                                idle_reason = "guard_bound_exceeds_budget"

                if not feasible:
                    if step_idx > 0:
                        idle_reason = "remaining_budget_exhausted"
                    break

                t_sc0 = self.clock.now_ns()
                psi = self._compute_psi()
                m_sel, sel_score = self.scheduler.select(feasible, psi)
                sc_dt_ms = (self.clock.now_ns() - t_sc0) / 1_000_000.0
                scheduler_ms += sc_dt_ms
                self.guard.update_overhead(sc_dt_ms)

                if self.cfg.account_mode == "wallclock":
                    if self.ledger.remaining_ms() < guard_ms_map[m_sel] and not (step_idx == 0 and self.guard.probe_dispatch_count > 0):
                        if step_idx == 0:
                            idle_reason = "post_selection_recheck_exceeded"
                        break

                # Reserve Account A budget atomically with exception-safe CountingEnvWrapper delta release!
                step_cost = self._step_rollout_cost(m_sel)
                tok = self.ledger.reserve(step_cost, category="atomic")
                r_before, s_before = self._total_env_counts()
                t_s0 = self.clock.now_ns()
                if first_dispatch_ns == 0:
                    first_dispatch_ns = t_s0
                cand_eval_mode = "deterministic"
                try:
                    if m_sel == "GA":
                        out = self.ga.atomic_step(self.policy, self.evaluator, crn_seeds, self.normalizer, interval_idx=tau)
                        cand_snap = out.best_snapshot
                        cand_ret = out.post_return
                        cand_eval_mode = "deterministic"
                    elif m_sel == "PSO":
                        out = self.pso.atomic_step(self.policy, self.evaluator, crn_seeds, self.normalizer, interval_idx=tau)
                        cand_snap = out.best_snapshot
                        cand_ret = out.post_return
                        cand_eval_mode = "deterministic"
                    else:
                        rl_seeds = self.seed_manager.derive_rl_slice(
                            self.cfg.seed, tau, step_idx, self.rl.k_episodes, self.cfg.env_id, self.cfg.method_name
                        )
                        out = self.rl.atomic_step(self.policy, rl_seeds, self.normalizer, interval_idx=tau)
                        cand_snap = self.rl.last_measured_snapshot
                        cand_ret = out.post_return
                        cand_eval_mode = "stochastic"
                        optimizer_updates_total += 1
                        self.p_rl_ewma = 0.75 * self.p_rl_ewma + 0.25 * (1.0 if out.rl_productive else 0.0)
                    self.ledger.commit(tok, actual_rollouts=out.rollouts_charged, transitions=out.transitions_charged, category="atomic")
                except Exception:
                    r_after, s_after = self._total_env_counts()
                    self.ledger.release(
                        tok,
                        actual_spent_rollouts=max(0, r_after - r_before),
                        transitions=max(0, s_after - s_before),
                    )
                    raise

                raw_dur_ms = (self.clock.now_ns() - t_s0) / 1_000_000.0
                if drift_val_eff > 0.0 or drift_jprob_eff > 0.0:
                    if self.cfg.drift_profile == "r4_common_abs":
                        extra_ms = min(drift_val_eff, 25.0)
                    else:
                        extra_ms = drift_val_eff * raw_dur_ms
                        if drift_jprob_eff > 0.0 and drift_rng.random() < drift_jprob_eff:
                            extra_ms += float(self.cfg.drift_jitter_ms * (1.0 + 0.5 * drift_rng.pareto(3.0)))
                        extra_ms = min(extra_ms, 25.0)
                    planned_extra_ms_total += extra_ms
                    measured_extra_ms_total += _busy_compute_ms(extra_ms, self.clock)

                finish_ns = self.clock.now_ns()
                last_finish_ns = finish_ns
                obs_dur_ms = (finish_ns - t_s0) / 1_000_000.0

                self.guard.observe_step(m_sel, obs_dur_ms)
                counts[m_sel] += 1
                if len(out.obs_samples) > 0:
                    obs_interval_buf.append(out.obs_samples)

                self.recent_returns.append(out.post_return)
                iqr_ref = self._compute_iqr_ref()
                credit = float(np.clip(max(0.0, out.post_return - out.pre_return) / iqr_ref, 0.0, 1.0))
                self.scheduler.update(m_sel, credit)

                if self.cfg.account_mode == "wallclock":
                    if finish_ns <= deadline_ns:
                        completed_steps += 1
                        useful_steps += 1
                        # For RL in Account B, evaluate cand_snap deterministically on crn_seeds ONLY if SELECT guard admits WITHOUT stealing reserve_ms!
                        if m_sel == "RL" and cand_snap is not None:
                            sel_bound = self.guard.bound_ms("SELECT")
                            if self.ledger.remaining_ms() >= (sel_bound + reserve_ms + self.snapshot_overhead_ms):
                                det_cand = PolicySnapshot.create(
                                    theta=cand_snap.theta,
                                    architecture=self.architecture,
                                    obs_dim=self.obs_dim,
                                    act_dim=self.act_dim,
                                    normalizer=cand_snap.normalizer,
                                    action_map_id=self.action_map_id,
                                    policy_mode="deterministic",
                                    env_id=self.cfg.env_id,
                                    interval_idx=tau,
                                    regime_id=regime_id,
                                    eval_bank_id=f"wc_sel_t{tau}",
                                    encoder_version=self.encoder_version,
                                )
                                t_sel0 = self.clock.now_ns()
                                res_sel = self.evaluator.evaluate_snapshot(
                                    self.policy, det_cand, crn_seeds, deterministic=True,
                                    collect_obs=False, interval_idx=tau, eval_bank_id=f"wc_sel_t{tau}",
                                )
                                self.ledger.charge_selection(res_sel.rollouts_used, res_sel.transitions_used)
                                sel_finish_ns = self.clock.now_ns()
                                last_finish_ns = sel_finish_ns
                                self.guard.observe_step("SELECT", (sel_finish_ns - t_sel0) / 1_000_000.0)
                                wc_sel_evals += 1
                                if sel_finish_ns <= deadline_ns:
                                    cand_snap = det_cand
                                    cand_ret = res_sel.mean_return
                                    cand_eval_mode = "deterministic"
                                else:
                                    discarded_steps += 1
                                    late_candidates_rejected += 1
                                    break
                            else:
                                # Defer incomparable stochastic RL candidate cleanly (do NOT compare stochastic vs deterministic!)
                                wc_sel_deferred += 1
                                deferred_steps += 1
                                cand_eval_mode = "stochastic"

                        pub_out = self._update_wallclock_served_if_ontime(
                            cand_snap, cand_ret, wc_best_score, tau, regime_id, deadline_ns, snap_ms_acc, eval_mode=cand_eval_mode
                        )
                        if pub_out.selected_id:
                            last_selected_id = pub_out.selected_id
                        if pub_out.committed:
                            committed_id_in_interval = self.served_snapshot.policy_id
                            last_prep_start_ns = pub_out.prep_start_ns
                            last_prep_done_ns = pub_out.prep_done_ns
                            last_pub_pre_ns = pub_out.publish_pre_ns
                            last_pub_post_ns = pub_out.publish_post_ns
                            last_pub_uncertainty_ns = pub_out.publish_uncertainty_ns
                            last_publish_status = pub_out.status
                            if first_valid_cand_interval == 0:
                                first_valid_cand_interval = tau
                        elif pub_out.was_late:
                            discarded_steps += 1
                            late_candidates_rejected += 1
                            last_prep_start_ns = pub_out.prep_start_ns
                            last_prep_done_ns = pub_out.prep_done_ns
                            last_pub_pre_ns = pub_out.publish_pre_ns
                            last_pub_post_ns = pub_out.publish_post_ns
                            last_pub_uncertainty_ns = pub_out.publish_uncertainty_ns
                            last_publish_status = pub_out.status
                            break
                    else:
                        discarded_steps += 1
                        late_candidates_rejected += 1
                        last_publish_status = "rejected_step_overran_deadline"
                        break
                else:
                    completed_steps += 1
                    useful_steps += 1
                    if cand_snap is not None:
                        if first_valid_cand_interval == 0:
                            first_valid_cand_interval = tau
                        if cand_ret > interval_best_cand_score:
                            interval_best_cand = cand_snap
                            interval_best_cand_score = cand_ret

                self.ledger.step_records.append({
                    "run_id": run_id,
                    "local_run_id": local_run_id,
                    "env_id": self.cfg.env_id,
                    "method": self.cfg.method_name,
                    "seed": self.cfg.seed,
                    "interval_idx": tau,
                    "step_idx": step_idx,
                    "module": m_sel,
                    "guard_mode": self.cfg.guard_mode,
                    "alpha_target": self.cfg.alpha_target,
                    "alpha_t": round(self.guard.alpha_t, 6),
                    "guard_val": round(guard_ms_map[m_sel], 4),
                    "obs_duration_ms": round(obs_dur_ms, 4) if self.cfg.account_mode == "wallclock" else 0.0,
                    "rollouts_charged": out.rollouts_charged,
                    "pre_return": round(out.pre_return, 6),
                    "post_return": round(out.post_return, 6),
                    "pre_policy_id": out.pre_policy_id,
                    "post_policy_id": out.post_policy_id,
                    "credit_raw": round(credit, 6),
                    "score_selected": round(sel_score, 6),
                    "kl_div": round(out.kl_div, 6),
                    "kl_backtracks": out.kl_backtracks,
                    "ontime": int(finish_ns <= deadline_ns) if self.cfg.account_mode == "wallclock" else 1,
                })
                step_idx += 1

            # === TWO-PHASE ATOMIC HANDOFF (or budget-matched E3 control) ===
            handoff_attempted = False
            handoff_accepted = False
            fwd_att = rev_ga_att = rev_pso_att = False
            fwd_acc = rev_ga_acc = rev_pso_acc = False

            if sync_interval:
                if not (self.ga.initialized and self.pso.initialized and self.rl.initialized):
                    ho_skipped_reason = "layers_not_initialized"
                else:
                    if self.cfg.account_mode == "rollout":
                        avail_ho = self.ledger.remaining_rollouts() - sel_reserve
                        min_ho_needed = 2 * self.cfg.k_eval
                        if (self.cfg.budget_rollouts - sel_reserve) < min_ho_needed:
                            can_run = False
                            ho_skipped_reason = "insufficient_budget_cap_lt_min_handoff"
                        elif avail_ho < min_ho_needed:
                            can_run = False
                            ho_skipped_reason = "insufficient_remaining_budget"
                        else:
                            can_run = True
                    else:
                        ho_bound = self.guard.bound_ms("HANDOFF")
                        avail_ho = None
                        can_run = (self.ledger.remaining_ms() >= ho_bound + self.snapshot_overhead_ms) and (self.clock.now_ns() <= deadline_ns)
                        if not can_run:
                            ho_skipped_reason = "guard_bound_or_deadline_exceeded"

                    if can_run:
                        handoff_attempted = True
                        ho_skipped_reason = "none"
                        t_h0 = self.clock.now_ns()
                        if self.cfg.handoff_cost_matched_control:
                            n_evals = min(4, (avail_ho // self.cfg.k_eval) if avail_ho is not None else 4)
                            req_r = n_evals * self.cfg.k_eval
                            tok_h = self.ledger.reserve(req_r, category="handoff_rej")
                            r_hb, s_hb = self._total_env_counts()
                            try:
                                spent_r = 0
                                spent_t = 0
                                cands_ctrl = [
                                    self.ga.best_theta(),
                                    self.rl.theta,
                                    self.ga.pop[self.ga.worst_non_elite_index()],
                                    self.pso.pbest_pos[self.pso.most_stagnant_non_best_index()],
                                ]
                                for th_c in cands_ctrl[:n_evals]:
                                    r_c = self.evaluator.evaluate(
                                        self.policy, th_c, val_seeds, self.normalizer,
                                        deterministic=True, interval_idx=tau, eval_bank_id=f"ho_ctrl_t{tau}",
                                    )
                                    spent_r += r_c.rollouts_used
                                    spent_t += r_c.transitions_used
                                self.ledger.commit(tok_h, spent_r, spent_t, category="handoff_rej")
                                ho_used_rollouts = spent_r
                            except Exception:
                                r_ha, s_ha = self._total_env_counts()
                                self.ledger.release(tok_h, max(0, r_ha - r_hb), max(0, s_ha - s_hb))
                                raise
                            ho_dur_ms = (self.clock.now_ns() - t_h0) / 1_000_000.0
                            handoff_ms += ho_dur_ms
                            self.guard.observe_step("HANDOFF", ho_dur_ms)
                        else:
                            max_ho_res = min(handoff_cost_rollouts, avail_ho) if (self.cfg.account_mode == "rollout" and avail_ho is not None) else handoff_cost_rollouts
                            tok_h = self.ledger.reserve(max_ho_res, category="handoff_rej")
                            r_hb, s_hb = self._total_env_counts()
                            try:
                                ho_rep = self.handoff.execute(
                                    self.policy, self.evaluator, val_seeds, self.normalizer,
                                    self.ga, self.pso, self.rl, interval_idx=tau, max_rollouts_allowed=avail_ho,
                                )
                                cat_h = "handoff_acc" if ho_rep.accepted_any else "handoff_rej"
                                self.ledger.commit(tok_h, ho_rep.rollouts_charged, ho_rep.transitions_charged, category=cat_h)
                                ho_used_rollouts = ho_rep.rollouts_charged
                            except Exception:
                                r_ha, s_ha = self._total_env_counts()
                                self.ledger.release(tok_h, max(0, r_ha - r_hb), max(0, s_ha - s_hb))
                                raise

                            raw_h_ms = (self.clock.now_ns() - t_h0) / 1_000_000.0
                            if drift_val_eff > 0.0:
                                ex_h = min(drift_val_eff, 15.0) if self.cfg.drift_profile == "r4_common_abs" else min(drift_val_eff * raw_h_ms, 15.0)
                                planned_extra_ms_total += ex_h
                                measured_extra_ms_total += _busy_compute_ms(ex_h, self.clock)
                            ho_finish_ns = self.clock.now_ns()
                            last_finish_ns = ho_finish_ns
                            ho_dur_ms = (ho_finish_ns - t_h0) / 1_000_000.0
                            handoff_ms += ho_dur_ms
                            self.guard.observe_step("HANDOFF", ho_dur_ms)
                            handoff_accepted = ho_rep.accepted_any
                            fwd_att = ho_rep.forward_attempted
                            rev_ga_att = ho_rep.reverse_ga_attempted
                            rev_pso_att = ho_rep.reverse_pso_attempted
                            fwd_acc = ho_rep.forward_accepted
                            rev_ga_acc = ho_rep.reverse_ga_accepted
                            rev_pso_acc = ho_rep.reverse_pso_accepted

                            if handoff_accepted:
                                best_ho_snap = self.ga.best_snapshot() if self.ga.best_fitness() >= self.pso.best_fitness() else self.pso.best_snapshot()
                                best_ho_ret = max(self.ga.best_fitness(), self.pso.best_fitness())
                                if self.cfg.account_mode == "wallclock":
                                    if ho_finish_ns <= deadline_ns:
                                        pub_h = self._update_wallclock_served_if_ontime(
                                            best_ho_snap, best_ho_ret, wc_best_score, tau, regime_id, deadline_ns, snap_ms_acc, eval_mode="deterministic"
                                        )
                                        if pub_h.selected_id:
                                            last_selected_id = pub_h.selected_id
                                        if pub_h.committed:
                                            committed_id_in_interval = self.served_snapshot.policy_id
                                            last_prep_start_ns = pub_h.prep_start_ns
                                            last_prep_done_ns = pub_h.prep_done_ns
                                            last_pub_pre_ns = pub_h.publish_pre_ns
                                            last_pub_post_ns = pub_h.publish_post_ns
                                            last_pub_uncertainty_ns = pub_h.publish_uncertainty_ns
                                            last_publish_status = pub_h.status
                                        elif pub_h.was_late:
                                            discarded_steps += 1
                                            late_candidates_rejected += 1
                                            last_publish_status = pub_h.status
                                    else:
                                        discarded_steps += 1
                                        late_candidates_rejected += 1
                                        last_publish_status = "rejected_handoff_overran_deadline"
                                else:
                                    if best_ho_snap is not None and best_ho_ret > interval_best_cand_score:
                                        interval_best_cand = best_ho_snap
                                        interval_best_cand_score = best_ho_ret

            ho_returned_rollouts = max(0, ho_reserved_rollouts - ho_used_rollouts)

            # === ACCOUNT A BUDGETED COMMON INCUMBENT SELECTION ===
            sel_used_rollouts = 0
            if self.cfg.account_mode == "rollout":
                cands_to_check = []
                if interval_best_cand is not None:
                    cands_to_check.append(interval_best_cand)
                if self.rl.initialized and self.rl.current_eval_record is None:
                    rl_post_snap = PolicySnapshot.create(
                        theta=self.rl.theta,
                        architecture=self.architecture,
                        obs_dim=self.obs_dim,
                        act_dim=self.act_dim,
                        normalizer=self.normalizer.snapshot(),
                        action_map_id=self.action_map_id,
                        policy_mode="deterministic",
                        env_id=self.cfg.env_id,
                        interval_idx=tau,
                        regime_id=regime_id,
                        eval_bank_id="rl_post_candidate",
                        encoder_version=self.encoder_version,
                    )
                    cands_to_check.append(rl_post_snap)
                for cs in cands_to_check:
                    inc_snap, updated = self.selector.consider(
                        self.policy, self.evaluator, self.ledger, cs,
                        interval_idx=tau, env_counter_fn=self._total_env_counts,
                    )
                    sel_used_rollouts += self.selector.last_interval_rollouts_used
                    if updated:
                        now_a = self.clock.now_ns()
                        self.served_snapshot = inc_snap.with_publish_ns(now_a, tau, regime_id)
                        self.served_publish_post_ns = now_a
                        self.incumbent_theta = self.served_snapshot.theta_copy()
                        committed_id_in_interval = self.served_snapshot.policy_id
                        last_publish_status = "published_account_a"

                # Optional natural quantum fill strictly for E8_EXACT_SPEND (uses real RL updates + selection, zero dummy rollouts)
                if self.cfg.exact_spend_quantum_fill:
                    while self.ledger.remaining_rollouts() >= self.rl.k_episodes:
                        rem_now = self.ledger.remaining_rollouts()
                        if rem_now >= self.rl.k_episodes + self.selector.cost_rollouts():
                            rl_s = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_idx, self.rl.k_episodes, self.cfg.env_id, self.cfg.method_name)
                            tok_q = self.ledger.reserve(self.rl.k_episodes, category="atomic")
                            r_qb, s_qb = self._total_env_counts()
                            try:
                                out_q = self.rl.atomic_step(self.policy, rl_s, self.normalizer, interval_idx=tau)
                                self.ledger.commit(tok_q, out_q.rollouts_charged, out_q.transitions_charged, category="atomic")
                            except Exception:
                                r_qa, s_qa = self._total_env_counts()
                                self.ledger.release(tok_q, max(0, r_qa - r_qb), max(0, s_qa - s_qb))
                                raise
                            counts["RL"] += 1
                            completed_steps += 1
                            useful_steps += 1
                            optimizer_updates_total += 1
                            step_idx += 1
                            if len(out_q.obs_samples) > 0:
                                obs_interval_buf.append(out_q.obs_samples)
                            cand_q = PolicySnapshot.create(
                                theta=self.rl.theta, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                                normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                                policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                                eval_bank_id="rl_quantum_cand", encoder_version=self.encoder_version,
                            )
                            inc_snap, updated = self.selector.consider(
                                self.policy, self.evaluator, self.ledger, cand_q,
                                interval_idx=tau, env_counter_fn=self._total_env_counts,
                            )
                            sel_used_rollouts += self.selector.last_interval_rollouts_used
                            if updated:
                                now_a = self.clock.now_ns()
                                self.served_snapshot = inc_snap.with_publish_ns(now_a, tau, regime_id)
                                self.served_publish_post_ns = now_a
                                self.incumbent_theta = self.served_snapshot.theta_copy()
                                committed_id_in_interval = self.served_snapshot.policy_id
                        else:
                            # Spend exact remaining rl.k_episodes (e.g. 2) on a real RL step so 0 rollouts are wasted
                            rl_s = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_idx, self.rl.k_episodes, self.cfg.env_id, self.cfg.method_name)
                            tok_q = self.ledger.reserve(self.rl.k_episodes, category="atomic")
                            r_qb, s_qb = self._total_env_counts()
                            try:
                                out_q = self.rl.atomic_step(self.policy, rl_s, self.normalizer, interval_idx=tau)
                                self.ledger.commit(tok_q, out_q.rollouts_charged, out_q.transitions_charged, category="atomic")
                            except Exception:
                                r_qa, s_qa = self._total_env_counts()
                                self.ledger.release(tok_q, max(0, r_qa - r_qb), max(0, s_qa - s_qb))
                                raise
                            counts["RL"] += 1
                            completed_steps += 1
                            useful_steps += 1
                            optimizer_updates_total += 1
                            step_idx += 1
                            if len(out_q.obs_samples) > 0:
                                obs_interval_buf.append(out_q.obs_samples)
                            break

            # === SYNCHRONIZED OBSERVATION NORMALIZER UPDATE (STRICTLY INSIDE TIMER; ONLY AFFECTS FUTURE INTERVALS!) ===
            t_n0 = self.clock.now_ns()
            if obs_interval_buf:
                self.normalizer.update_batch(np.vstack(obs_interval_buf))
            normalization_ms = (self.clock.now_ns() - t_n0) / 1_000_000.0

            end_ns = self.clock.now_ns()
            used_ns = end_ns - start_ns
            used_ms = used_ns / 1_000_000.0
            budget_ns = deadline_ns - start_ns
            overrun_ms = max(0.0, (used_ns - budget_ns) / 1_000_000.0) if self.cfg.account_mode == "wallclock" else 0.0
            if self.cfg.account_mode == "wallclock":
                overrun_flag = self.guard.observe_interval(used_ms, self.cfg.budget_loop_ms, completed_steps=completed_steps)
                if not (bool(overrun_flag) == bool(used_ns > budget_ns) or abs(used_ms - self.cfg.budget_loop_ms) < 1e-9):
                    raise RuntimeError(f"Overrun flag/ns boundary inconsistency at tau={tau}")
                cumulative_overrun_debt_ms += overrun_ms
            else:
                overrun_flag = False

            if completed_steps == 0:
                empty_interval_count += 1

            # Non-assert strict Account B deadline enforcement (runs even under `python -O`!)
            if self.cfg.account_mode == "wallclock":
                if self.served_publish_post_ns > deadline_ns or self.served_snapshot.publish_ns > deadline_ns:
                    raise RuntimeError(
                        f"DEADLINE VIOLATION at tau={tau}: served_publish_post_ns={self.served_publish_post_ns}, "
                        f"snap.publish_ns={self.served_snapshot.publish_ns} > deadline_ns={deadline_ns}"
                    )

            # Stagnation tracking
            cur_sel_ret = self.selector.incumbent_record.mean_return if self.selector.incumbent_record else wc_best_score[0]
            if self.served_snapshot.policy_id == prev_inc_id and cur_sel_ret <= prev_sel_ret + 1e-8:
                self.intervals_without_gain += 1
                if self.intervals_without_gain >= 5:
                    self.ga.boost_mutation_on_stagnation()
            else:
                self.intervals_without_gain = 0

            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))
            iv_rollouts = self.ledger._interval_rollout_history[-1]
            leftover_iv = max(0, self.cfg.budget_rollouts - iv_rollouts) if self.cfg.account_mode == "rollout" else 0

            self.ledger.interval_records.append({
                "run_id": run_id,
                "local_run_id": local_run_id,
                "env_id": self.cfg.env_id,
                "method": self.cfg.method_name,
                "seed": self.cfg.seed,
                "interval_idx": tau,
                "regime_id": regime_id,
                "budget_loop_ms": self.cfg.budget_loop_ms,
                "start_ns": start_ns,
                "deadline_ns": deadline_ns,
                "first_dispatch_ns": first_dispatch_ns,
                "last_finish_ns": last_finish_ns,
                "prep_start_ns": last_prep_start_ns,
                "prep_done_ns": last_prep_done_ns,
                "publish_pre_ns": last_pub_pre_ns,
                "publish_post_ns": last_pub_post_ns,
                "publish_ns": self.served_publish_post_ns,
                "publish_uncertainty_ns": last_pub_uncertainty_ns,
                "clock_resolution_ns": clk_res_ns,
                "selected_id": last_selected_id,
                "prev_served_id": prev_inc_id,
                "committed_id": committed_id_in_interval,
                "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_inc_id),
                "publish_status": last_publish_status,
                "late_candidates_rejected": late_candidates_rejected,
                "used_ms": round(used_ms, 6) if self.cfg.account_mode == "wallclock" else 0.0,
                "utilization_clipped": round(min(used_ms, self.cfg.budget_loop_ms) / max(self.cfg.budget_loop_ms, 1e-6), 6) if self.cfg.account_mode == "wallclock" else 1.0,
                "utilization_raw": round(used_ms / max(self.cfg.budget_loop_ms, 1e-6), 6) if self.cfg.account_mode == "wallclock" else 1.0,
                "overrun_flag": int(overrun_flag),
                "overrun_ms": round(overrun_ms, 6),
                "cumulative_overrun_debt_ms": round(cumulative_overrun_debt_ms, 6),
                "completed": completed_steps,
                "discarded": discarded_steps,
                "deferred": deferred_steps,
                "useful_steps": useful_steps,
                "wc_sel_evals": wc_sel_evals,
                "wc_sel_deferred": wc_sel_deferred,
                "idle_reason": idle_reason,
                "alpha_t": round(self.guard.alpha_t, 8),
                "aci_z_t": round(float(getattr(self.guard, "last_z_t", self.guard.alpha_t)), 8),
                "aci_rho_signed": round(float(getattr(self.guard, "last_rho_signed", 0.0)), 10),
                "aci_rho_abs": round(float(getattr(self.guard, "last_rho_abs", 0.0)), 10),
                "cum_rho_signed": round(float(getattr(self.guard, "cum_rho_signed", 0.0)), 10),
                "cum_rho_abs": round(float(getattr(self.guard, "cum_rho_abs", 0.0)), 10),
                "k_gt_n_queries": int(getattr(self.guard, "k_gt_n_queries", 0)),
                "decisions_with_iqr_fallback": int(getattr(self.guard, "decisions_with_iqr_fallback", 0)),
                "drift_active": int(drift_active),
                "drift_frac_eff": round(float(drift_val_eff), 6),
                "planned_extra_ms": round(planned_extra_ms_total, 4),
                "measured_extra_ms": round(measured_extra_ms_total, 4),
                "interval_rollouts": iv_rollouts,
                "leftover_rollouts": leftover_iv,
                "sel_reserve_rollouts": sel_reserve,
                "sel_used_rollouts": sel_used_rollouts,
                "total_rollouts": self.ledger.total_rollouts,
                "transitions": self.ledger.interval_transitions,
                "total_transitions": self.ledger.total_transitions,
                "steps_ga": counts["GA"],
                "steps_pso": counts["PSO"],
                "steps_rl": counts["RL"],
                "steps_total": counts["GA"] + counts["PSO"] + counts["RL"],
                "handoff_attempted": int(handoff_attempted),
                "handoff_accepted": int(handoff_accepted),
                "handoff_fwd_attempted": int(fwd_att),
                "handoff_rev_ga_attempted": int(rev_ga_att),
                "handoff_rev_pso_attempted": int(rev_pso_att),
                "handoff_fwd_accepted": int(fwd_acc),
                "handoff_rev_ga_accepted": int(rev_ga_acc),
                "handoff_rev_pso_accepted": int(rev_pso_acc),
                "handoff_requested_rollouts": ho_requested_rollouts,
                "handoff_reserved_rollouts": ho_reserved_rollouts,
                "handoff_used_rollouts": ho_used_rollouts,
                "handoff_returned_rollouts": ho_returned_rollouts,
                "handoff_skipped_reason": ho_skipped_reason,
                "scheduler_ms": round(scheduler_ms, 6),
                "guard_ms": round(guard_ms, 6),
                "handoff_ms": round(handoff_ms, 6),
                "normalization_ms": round(normalization_ms, 6),
                "snapshot_ms": round(snap_ms_acc[0], 6),
                "test_ms": 0.0,
                "behavioral_diversity": round(self._compute_behavioral_diversity(), 6),
            })

        train_wall_seconds = time.perf_counter() - t_run_start

        env_resets, env_steps = self._total_env_counts()
        inv_ok = self.ledger.verify_invariant(env_reset_count=env_resets, env_step_count=env_steps)
        if not inv_ok:
            raise RuntimeError(
                f"Ledger/CountingEnvWrapper mismatch! ledger=({self.ledger.total_rollouts},{self.ledger.total_transitions}) "
                f"env=({env_resets},{env_steps})"
            )
        if not self.ga.verify_identities():
            raise RuntimeError("GA policy identity invariant failed!")
        if not self.pso.verify_identities():
            raise RuntimeError("PSO policy identity invariant failed!")

        if self.cfg.run_offline_test:
            eval_out = evaluate_served_trajectory_offline(
                env_builder=self.raw_env_builder,
                policy_template=self.policy,
                served_snapshots=served_snapshots,
                test_seeds=self.test_seeds,
                win_threshold=self.win_threshold,
                env_id=self.cfg.env_id,
                architecture=self.architecture,
                test_ledger=self.ledger.test_ledger,
                initial_snapshot=self.initial_snapshot,
            )
            for rec, ev_row in zip(self.ledger.interval_records, eval_out["per_interval"]):
                rec["incumbent_eval_return"] = ev_row["eval_return"]
                rec["incumbent_win_rate"] = ev_row["win_rate"]
                rec["test_ms"] = ev_row["test_ms"]
                rec["pickup_rate"] = ev_row["pickup_rate"]
                rec["unlock_rate"] = ev_row["unlock_rate"]
                rec["reach_rate"] = ev_row["reach_rate"]
                rec["timeout_rate"] = ev_row["timeout_rate"]
        else:
            eval_out = {
                "n_evaluated_intervals": 0,
                "unique_policy_regime_evals": 0,
                "initial_t0_eval_return": None,
                "initial_t0_win_rate": None,
                "interval1_eval_return": 0.0,
                "initial_eval_return": 0.0,
                "final_eval_return": 0.0,
                "anytime_auc": 0.0,
                "final_win_rate": 0.0,
                "mean_pickup_rate": 0.0,
                "mean_unlock_rate": 0.0,
                "mean_reach_rate": 0.0,
                "mean_timeout_rate": 0.0,
                "final_pickup_rate": 0.0,
                "final_unlock_rate": 0.0,
                "final_reach_rate": 0.0,
                "final_timeout_rate": 0.0,
                "per_interval": [],
            }

        return {
            "run_id": run_id,
            "local_run_id": local_run_id,
            "env_id": self.cfg.env_id,
            "method": self.cfg.method_name,
            "seed": self.cfg.seed,
            "protocol_version": self.cfg.protocol_version,
            "initial_t0_eval_return": eval_out["initial_t0_eval_return"],
            "interval1_eval_return": eval_out["interval1_eval_return"],
            "initial_eval_return": eval_out["initial_eval_return"],
            "final_eval_return": eval_out["final_eval_return"],
            "anytime_auc": eval_out["anytime_auc"],
            "final_win_rate": eval_out["final_win_rate"],
            "n_evaluated_intervals": eval_out["n_evaluated_intervals"],
            "unique_policy_regime_evals": eval_out["unique_policy_regime_evals"],
            "mean_pickup_rate": eval_out["mean_pickup_rate"],
            "mean_unlock_rate": eval_out["mean_unlock_rate"],
            "mean_reach_rate": eval_out["mean_reach_rate"],
            "mean_timeout_rate": eval_out["mean_timeout_rate"],
            "final_pickup_rate": eval_out["final_pickup_rate"],
            "final_unlock_rate": eval_out["final_unlock_rate"],
            "final_reach_rate": eval_out["final_reach_rate"],
            "final_timeout_rate": eval_out["final_timeout_rate"],
            "offered_rollouts_cap": self.cfg.n_intervals * self.cfg.budget_rollouts if self.cfg.account_mode == "rollout" else 0,
            "total_rollouts": self.ledger.total_rollouts,
            "rollout_leftover": max(0, self.cfg.n_intervals * self.cfg.budget_rollouts - self.ledger.total_rollouts) if self.cfg.account_mode == "rollout" else 0,
            "total_transitions": self.ledger.total_transitions,
            "env_resets_counted": env_resets,
            "env_steps_counted": env_steps,
            "optimizer_updates_total": optimizer_updates_total,
            "first_valid_cand_interval": first_valid_cand_interval,
            "empty_interval_count": empty_interval_count,
            "policy_changes_total": sum(r["policy_changed"] for r in self.ledger.interval_records),
            "wc_regime_score_resets": wc_regime_score_resets,
            "train_wall_seconds": round(train_wall_seconds, 4),
            "test_wall_seconds": round(self.ledger.test_ledger.total_test_ms / 1000.0, 4),
            "test_rollouts_separate": self.ledger.test_ledger.total_rollouts,
            "handoff_attempted_total": sum(r["handoff_attempted"] for r in self.ledger.interval_records),
            "handoff_accepted_total": sum(r["handoff_accepted"] for r in self.ledger.interval_records),
            "handoff_fwd_attempted_total": sum(r["handoff_fwd_attempted"] for r in self.ledger.interval_records),
            "handoff_rev_ga_attempted_total": sum(r["handoff_rev_ga_attempted"] for r in self.ledger.interval_records),
            "handoff_rev_pso_attempted_total": sum(r["handoff_rev_pso_attempted"] for r in self.ledger.interval_records),
            "handoff_fwd_accepted_total": sum(r["handoff_fwd_accepted"] for r in self.ledger.interval_records),
            "handoff_rev_ga_accepted_total": sum(r["handoff_rev_ga_accepted"] for r in self.ledger.interval_records),
            "handoff_rev_pso_accepted_total": sum(r["handoff_rev_pso_accepted"] for r in self.ledger.interval_records),
            "handoff_rollouts_used_total": sum(r["handoff_used_rollouts"] for r in self.ledger.interval_records),
            "selection_rollouts_used_total": self.ledger.selection_rollouts_sum,
            "steps_ga_total": sum(r["steps_ga"] for r in self.ledger.interval_records),
            "steps_pso_total": sum(r["steps_pso"] for r in self.ledger.interval_records),
            "steps_rl_total": sum(r["steps_rl"] for r in self.ledger.interval_records),
            "total_idle_intervals": self.guard.total_idle_intervals,
            "max_consecutive_idle_intervals": self.guard.max_consecutive_idle_intervals,
            "probe_dispatch_count": self.guard.probe_dispatch_count,
            "total_decisions": self.guard.total_decisions,
            "decisions_with_iqr_fallback": self.guard.decisions_with_iqr_fallback,
            "invariant_ok": inv_ok,
            "step_records": self.ledger.step_records,
            "interval_records": self.ledger.interval_records,
            "served_snapshots": served_snapshots,
        }

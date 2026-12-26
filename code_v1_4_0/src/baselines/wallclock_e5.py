"""Wall-clock Account B runners (PPO/ERL/CEM-RL) and Account A ERL-Re2-Discrete (v1.4.0).

All wall-clock runners enforce the EXACT same R4 single-publish deadline contract as RBDLGPRRunner:
- Monotonic nanosecond clock (injectable FakeClock + pre_commit_hook/post_swap_hook for T12)
- Single PolicySnapshot preparation strictly BEFORE the final deadline check (zero post-gate object creation)
- Critical-region bracketing (`publish_pre_ns`, `publish_post_ns`, `publish_uncertainty_ns`, `clock_resolution_ns`)
- Regime-switch score invalidation & comparable deterministic candidate selection (no stochastic vs deterministic mixing)
- Canonical `run_id` propagated from job spec (`local_run_id` preserved separately)
- Non-assert runtime invariant checks (enforced even under `python -O`)
- Post-training offline evaluation of ALL T intervals plus explicit t=0 initial snapshot (`initial_t0_eval_return`)
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from ..policies.mlp import CompactMLPActor, NumpyAdam, PrivateMLPCritic
from ..policies.normalizer import RunningObsNormalizer
from ..policies.identity import PolicySnapshot
from ..accounting.clock import ClockInterface, MonotonicClock
from ..accounting.budget_ledger import BudgetLedger
from ..accounting.common_selector import CommonIncumbentSelector
from ..accounting.crn_evaluator import CRNEvaluator
from ..accounting.offline_eval import evaluate_served_trajectory_offline
from ..accounting.publish_contract import get_clock_resolution_ns, prepare_and_publish_ontime
from ..accounting.seed_manager import SeedManager
from ..envs.factory import CountingEnvWrapper
from ..operators.ga_step import GALayer
from ..operators.rl_a2c_step import RLA2CLayer
from ..guards.conformal_aci import ConformalACIGuard
from ..schedulers.rb_dlgpr import RBDLGPRConfig


def _make_init_snap(policy, normalizer, env_id, arch, action_map_id, encoder_version, now_ns) -> PolicySnapshot:
    return PolicySnapshot.create(
        theta=policy.get_flat_params(),
        architecture=arch,
        obs_dim=policy.obs_dim,
        act_dim=policy.act_dim,
        normalizer=normalizer.snapshot(),
        action_map_id=action_map_id,
        policy_mode="deterministic",
        env_id=env_id,
        interval_idx=0,
        regime_id=0,
        eval_bank_id="initial",
        publish_ns=now_ns,
        encoder_version=encoder_version,
    )


class PPOWallClockRunner:
    """Account B wall-clock PPO baseline guarded by Conformal+ACI with single-publish deadline contract (v1.4.0)."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        lr: float = 3e-3,
        clip_eps: float = 0.3,
        epochs: int = 2,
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
        self.clip_eps = float(clip_eps)
        self.epochs = int(epochs)
        self.pre_commit_hook = pre_commit_hook
        self.post_swap_hook = post_swap_hook

        self._counting_envs: List[CountingEnvWrapper] = []

        def counted_env_builder():
            w = CountingEnvWrapper(env_builder())
            self._counting_envs.append(w)
            return w

        self.env_builder = counted_env_builder
        probe = env_builder()
        self.obs_dim = int(probe.obs_dim)
        self.act_dim = int(probe.act_dim)
        self.win_threshold = float(probe.win_threshold)
        self.action_map_id = str(getattr(probe, "action_map_id", f"act{self.act_dim}"))
        self.encoder_version = str(getattr(probe, "encoder_version", "v1.4.0"))
        self.architecture = f"mlp_h{max(cfg.hidden_dim, 16)}"

        rng = np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "ppo_wc", cfg.env_id))
        self.policy = CompactMLPActor(self.obs_dim, self.act_dim, hidden_dim=max(cfg.hidden_dim, 16), c_max=cfg.c_max, rng=rng)
        self.critic = PrivateMLPCritic(self.obs_dim, hidden_dim=max(cfg.hidden_dim, 16), lr=lr * 1.5, rng=rng)
        self.actor_opt = NumpyAdam(self.policy.param_dim, lr=lr)
        self.normalizer = RunningObsNormalizer(self.obs_dim)
        self.evaluator = CRNEvaluator(self.env_builder, self.win_threshold, self.act_dim, env_id=cfg.env_id, architecture=self.architecture)
        self.ledger = BudgetLedger(mode="wallclock", budget_loop_ms=cfg.budget_loop_ms, clock=self.clock)
        self.guard = ConformalACIGuard(
            alpha_target=cfg.alpha_target,
            window_size=cfg.guard_window_size,
            n_min=cfg.guard_n_min,
            eta_aci=cfg.guard_eta_aci,
            delta_init_ms=cfg.guard_delta_init_ms,
            delta_max_cap_ms=cfg.guard_delta_max_cap_ms,
            enable_aci=True,
            modules=("PPO_STEP",),
            enable_bounded_probe=cfg.guard_enable_bounded_probe,
            probe_after_idle_intervals=cfg.guard_probe_after_idle,
        )
        self.theta = self.policy.get_flat_params().copy()
        t_init = self.clock.now_ns()
        self.initial_snapshot = _make_init_snap(
            self.policy, self.normalizer, cfg.env_id, self.architecture, self.action_map_id, self.encoder_version, t_init
        )
        self.served_snapshot = self.initial_snapshot
        self.served_publish_post_ns = t_init
        self.test_seeds = (
            [int(s) for s in test_seeds]
            if test_seeds is not None
            else self.seed_manager.derive_holdout_test_bank(cfg.env_id, k_test=cfg.k_test, split=cfg.test_split)
        )

    def run(self) -> Dict[str, Any]:
        local_run_id = f"{self.cfg.env_id}__PPO-WallClock-ACI__s{self.cfg.seed}"
        run_id = str(self.cfg.run_id) if self.cfg.run_id else local_run_id
        t_run_start = time.perf_counter()
        env = self.env_builder()
        served_snapshots: List[Tuple[int, int, PolicySnapshot]] = []
        best_measured_ret = -1e18
        last_regime_id: Optional[int] = None
        regime_resets = 0
        cumulative_debt_ms = 0.0
        opt_updates = 0
        snap_ov_ms = 0.05
        clk_res_ns = get_clock_resolution_ns(self.clock)

        for tau in range(1, self.cfg.n_intervals + 1):
            if hasattr(env, "set_interval"):
                env.set_interval(tau)
            regime_id = int(getattr(env, "opponent_regime", 0))
            start_ns = self.ledger.start_interval(interval_idx=tau)
            deadline_ns = self.ledger.interval_deadline_ns

            # Reset regime-scoped best return whenever regime switches!
            if last_regime_id is not None and regime_id != last_regime_id:
                best_measured_ret = -1e18
                regime_resets += 1
            last_regime_id = regime_id

            if tau == 1:
                self.served_snapshot = self.initial_snapshot.with_publish_ns(start_ns, 0, regime_id)
                self.served_publish_post_ns = start_ns

            prev_served_id = self.served_snapshot.policy_id
            obs_raw_buf = []
            steps_done = 0
            completed = 0
            discarded = 0
            late_rejected = 0
            first_dispatch_ns = 0
            last_finish_ns = start_ns
            last_prep_start_ns = self.served_publish_post_ns
            last_prep_done_ns = self.served_publish_post_ns
            last_pub_pre_ns = self.served_publish_post_ns
            last_pub_post_ns = self.served_publish_post_ns
            last_pub_unc_ns = 0
            last_selected_id = ""
            last_pub_status = "unchanged"
            guard_ms = 0.0
            norm_ms = 0.0
            snap_ms = 0.0
            idle_reason = "none"
            committed_id = ""

            while True:
                t_g0 = self.clock.now_ns()
                b_rem_ms = self.ledger.remaining_ms()
                bounds, regimes, _ = self.guard.query_bounds_for_decision(("PPO_STEP",))
                g_bound = bounds["PPO_STEP"]
                g_dt = (self.clock.now_ns() - t_g0) / 1_000_000.0
                guard_ms += g_dt
                self.guard.update_overhead(g_dt)
                if (g_bound + snap_ov_ms) > b_rem_ms:
                    if steps_done == 0:
                        if self.guard.should_allow_bounded_probe():
                            self.guard.record_probe_dispatch()
                        else:
                            idle_reason = regimes.get("PPO_STEP", "guard_bound_exceeds_budget")
                            break
                    else:
                        idle_reason = "remaining_budget_exhausted"
                        break

                t_s0 = self.clock.now_ns()
                if first_dispatch_ns == 0:
                    first_dispatch_ns = t_s0

                norm_snap = self.normalizer.snapshot()
                pre_theta = self.theta.copy()
                pre_snap = PolicySnapshot.create(
                    theta=pre_theta,
                    architecture=self.architecture,
                    obs_dim=self.obs_dim,
                    act_dim=self.act_dim,
                    normalizer=norm_snap,
                    action_map_id=self.action_map_id,
                    policy_mode="stochastic",
                    env_id=self.cfg.env_id,
                    interval_idx=tau,
                    regime_id=regime_id,
                    eval_bank_id=f"ppo_wc_t{tau}",
                    encoder_version=self.encoder_version,
                )
                self.policy.set_flat_params(pre_snap.theta)
                s = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, steps_done, 1, self.cfg.env_id, "PPO-WallClock-ACI")[0]
                obs, _ = env.reset(seed=s)
                ep_rng = np.random.default_rng(s + 911)
                eo, ea, er, ev, elp = [], [], [], [], []
                done = False
                ep_ret = 0.0
                trans = 0
                term = False
                while not done:
                    raw_o = np.asarray(obs, dtype=np.float32)
                    if trans % 4 == 0:
                        obs_raw_buf.append(raw_o)
                    x = norm_snap.normalize(raw_o)
                    p = self.policy.probs(x)
                    a = int(ep_rng.choice(self.act_dim, p=p))
                    v_s = float(self.critic.predict(x))
                    obs, r, term, trunc, _ = env.step(a)
                    eo.append(x); ea.append(a); er.append(float(r)); ev.append(v_s); elp.append(float(np.log(max(p[a], 1e-12))))
                    ep_ret += float(r); trans += 1; done = bool(term or trunc)

                next_v = 0.0 if term else float(self.critic.predict(norm_snap.normalize(obs)))
                gae = 0.0
                T = len(er)
                adv = np.zeros(T, dtype=np.float64)
                vt = np.zeros(T, dtype=np.float64)
                for t in range(T - 1, -1, -1):
                    vn = next_v if t == T - 1 else ev[t + 1]
                    delta = er[t] + 0.99 * vn - ev[t]
                    gae = delta + 0.99 * 0.95 * gae
                    adv[t] = gae; vt[t] = gae + ev[t]
                obs_b = np.asarray(eo, dtype=np.float32)
                act_b = np.asarray(ea, dtype=np.int64)
                adv_b = (adv - adv.mean()) / (adv.std() + 1e-8)
                olp_b = np.asarray(elp, dtype=np.float64)
                for _ in range(self.epochs):
                    self.policy.set_flat_params(self.theta)
                    grad, _ = self.policy.ppo_clipped_grad_and_loss(obs_b, act_b, adv_b, olp_b, clip_eps=self.clip_eps, ent_coef=0.01)
                    self.theta = self.policy.clip_params(self.theta - self.actor_opt.compute_step(grad, grad_clip=1.0))
                self.critic.update(obs_b, vt, n_steps=2, grad_clip=1.0)
                opt_updates += 1

                finish_ns = self.clock.now_ns()
                last_finish_ns = finish_ns
                obs_dur_ms = (finish_ns - t_s0) / 1_000_000.0
                self.guard.observe_step("PPO_STEP", obs_dur_ms)
                self.ledger.charge_atomic(1, trans)
                steps_done += 1

                if finish_ns <= deadline_ns:
                    completed += 1
                    if ep_ret > best_measured_ret or self.served_snapshot.interval_idx == 0:
                        pub = prepare_and_publish_ontime(
                            holder=self, cand_snap=pre_snap, deadline_ns=deadline_ns,
                            tau=tau, regime_id=regime_id, clock=self.clock,
                            pre_commit_hook=self.pre_commit_hook, post_swap_hook=self.post_swap_hook,
                        )
                        snap_ms += pub.prep_ms
                        snap_ov_ms = 0.8 * snap_ov_ms + 0.2 * max(pub.prep_ms, 0.01)
                        last_selected_id = pub.selected_id
                        last_prep_start_ns = pub.prep_start_ns
                        last_prep_done_ns = pub.prep_done_ns
                        last_pub_pre_ns = pub.publish_pre_ns
                        last_pub_post_ns = pub.publish_post_ns
                        last_pub_unc_ns = pub.publish_uncertainty_ns
                        last_pub_status = pub.status
                        if pub.committed:
                            best_measured_ret = ep_ret
                            committed_id = self.served_snapshot.policy_id
                        elif pub.was_late:
                            discarded += 1
                            late_rejected += 1
                            break
                else:
                    discarded += 1
                    late_rejected += 1
                    last_pub_status = "rejected_step_overran_deadline"
                    break

            t_n0 = self.clock.now_ns()
            if obs_raw_buf:
                self.normalizer.update_batch(np.asarray(obs_raw_buf, dtype=np.float32))
            norm_ms = (self.clock.now_ns() - t_n0) / 1_000_000.0

            end_ns = self.clock.now_ns()
            used_ns = end_ns - start_ns
            used_ms = used_ns / 1_000_000.0
            budget_ns = deadline_ns - start_ns
            overrun_ms = max(0.0, (used_ns - budget_ns) / 1_000_000.0)
            overrun_flag = self.guard.observe_interval(used_ms, self.cfg.budget_loop_ms, completed_steps=completed)
            cumulative_debt_ms += overrun_ms

            if self.served_publish_post_ns > deadline_ns or self.served_snapshot.publish_ns > deadline_ns:
                raise RuntimeError(
                    f"PPO DEADLINE VIOLATION tau={tau}: publish_ns={self.served_publish_post_ns} > deadline_ns={deadline_ns}"
                )

            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))

            self.ledger.interval_records.append({
                "run_id": run_id,
                "local_run_id": local_run_id,
                "env_id": self.cfg.env_id,
                "method": "PPO-WallClock-ACI",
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
                "publish_uncertainty_ns": last_pub_unc_ns,
                "clock_resolution_ns": clk_res_ns,
                "selected_id": last_selected_id,
                "prev_served_id": prev_served_id,
                "committed_id": committed_id,
                "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "publish_status": last_pub_status,
                "late_candidates_rejected": late_rejected,
                "used_ms": round(used_ms, 6),
                "utilization_clipped": round(min(used_ms, self.cfg.budget_loop_ms) / max(self.cfg.budget_loop_ms, 1e-6), 6),
                "utilization_raw": round(used_ms / max(self.cfg.budget_loop_ms, 1e-6), 6),
                "overrun_flag": int(overrun_flag),
                "overrun_ms": round(overrun_ms, 6),
                "cumulative_overrun_debt_ms": round(cumulative_debt_ms, 6),
                "completed": completed,
                "discarded": discarded,
                "deferred": 0,
                "useful_steps": completed,
                "idle_reason": idle_reason,
                "alpha_t": round(self.guard.alpha_t, 8),
                "aci_z_t": round(self.guard.last_z_t, 8),
                "aci_rho_signed": round(self.guard.last_rho_signed, 10),
                "aci_rho_abs": round(self.guard.last_rho_abs, 10),
                "cum_rho_signed": round(self.guard.cum_rho_signed, 10),
                "cum_rho_abs": round(self.guard.cum_rho_abs, 10),
                "k_gt_n_queries": int(self.guard.k_gt_n_queries),
                "decisions_with_iqr_fallback": int(self.guard.decisions_with_iqr_fallback),
                "interval_rollouts": self.ledger._interval_rollout_history[-1],
                "total_rollouts": self.ledger.total_rollouts,
                "transitions": self.ledger.interval_transitions,
                "total_transitions": self.ledger.total_transitions,
                "steps_total": steps_done,
                "scheduler_ms": 0.0,
                "guard_ms": round(guard_ms, 6),
                "handoff_ms": 0.0,
                "normalization_ms": round(norm_ms, 6),
                "snapshot_ms": round(snap_ms, 6),
                "test_ms": 0.0,
            })

        train_wall_seconds = time.perf_counter() - t_run_start
        env_resets = sum(e.reset_count for e in self._counting_envs)
        env_steps = sum(e.step_count_total for e in self._counting_envs)
        inv_ok = self.ledger.verify_invariant(env_reset_count=env_resets, env_step_count=env_steps)
        if not inv_ok:
            raise RuntimeError("PPO-WallClock-ACI ledger/env count mismatch!")

        eval_out = (
            evaluate_served_trajectory_offline(
                self.raw_env_builder, self.policy, served_snapshots, self.test_seeds,
                self.win_threshold, self.cfg.env_id, self.architecture, self.ledger.test_ledger,
                initial_snapshot=self.initial_snapshot,
            )
            if self.cfg.run_offline_test
            else {"n_evaluated_intervals": 0, "unique_policy_regime_evals": 0, "initial_t0_eval_return": None, "interval1_eval_return": 0.0, "initial_eval_return": 0.0, "final_eval_return": 0.0, "anytime_auc": 0.0, "final_win_rate": 0.0, "per_interval": []}
        )
        for rec, ev_row in zip(self.ledger.interval_records, eval_out["per_interval"]):
            rec["incumbent_eval_return"] = ev_row["eval_return"]
            rec["incumbent_win_rate"] = ev_row["win_rate"]
            rec["test_ms"] = ev_row["test_ms"]

        return {
            "run_id": run_id,
            "local_run_id": local_run_id,
            "env_id": self.cfg.env_id,
            "method": "PPO-WallClock-ACI",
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
            "total_rollouts": self.ledger.total_rollouts,
            "total_transitions": self.ledger.total_transitions,
            "env_resets_counted": env_resets,
            "env_steps_counted": env_steps,
            "optimizer_updates_total": opt_updates,
            "policy_changes_total": sum(r["policy_changed"] for r in self.ledger.interval_records),
            "wc_regime_score_resets": regime_resets,
            "train_wall_seconds": round(train_wall_seconds, 4),
            "test_wall_seconds": round(self.ledger.test_ledger.total_test_ms / 1000.0, 4),
            "total_idle_intervals": self.guard.total_idle_intervals,
            "max_consecutive_idle_intervals": self.guard.max_consecutive_idle_intervals,
            "invariant_ok": inv_ok,
            "interval_records": self.ledger.interval_records,
            "served_snapshots": served_snapshots,
        }


class ERLWallClockRunner:
    """Account B wall-clock ERL baseline (GA + RL + sync) with single-publish & comparable selection contract (v1.4.0)."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        sync_every: int = 2,
        rl_lr_actor: float = 6e-3,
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
        self.sync_every = int(sync_every)
        self.pre_commit_hook = pre_commit_hook
        self.post_swap_hook = post_swap_hook

        self._counting_envs: List[CountingEnvWrapper] = []

        def counted_env_builder():
            w = CountingEnvWrapper(env_builder())
            self._counting_envs.append(w)
            return w

        self.env_builder = counted_env_builder
        probe = env_builder()
        self.obs_dim = int(probe.obs_dim)
        self.act_dim = int(probe.act_dim)
        self.win_threshold = float(probe.win_threshold)
        self.action_map_id = str(getattr(probe, "action_map_id", f"act{self.act_dim}"))
        self.encoder_version = str(getattr(probe, "encoder_version", "v1.4.0"))
        self.architecture = f"mlp_h{max(cfg.hidden_dim, 16)}"

        self.policy = CompactMLPActor(
            self.obs_dim, self.act_dim, hidden_dim=max(cfg.hidden_dim, 16), c_max=cfg.c_max,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "erl_wc", cfg.env_id)),
        )
        self.normalizer = RunningObsNormalizer(self.obs_dim)
        self.evaluator = CRNEvaluator(self.env_builder, self.win_threshold, self.act_dim, env_id=cfg.env_id, architecture=self.architecture)
        self.ledger = BudgetLedger(mode="wallclock", budget_loop_ms=cfg.budget_loop_ms, clock=self.clock)
        self.ga = GALayer(
            self.policy.param_dim, c_max=cfg.c_max, k_offspring=cfg.k_ga,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "erl_ga", cfg.env_id)),
        )
        self.rl = RLA2CLayer(
            self.policy, self.env_builder, hidden_dim=max(cfg.hidden_dim, 16), k_episodes=cfg.k_rl,
            lr_actor=float(rl_lr_actor), total_intervals=cfg.n_intervals, env_id=cfg.env_id,
            architecture=self.architecture,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "erl_rl", cfg.env_id)),
        )
        self.guard = ConformalACIGuard(
            alpha_target=cfg.alpha_target, window_size=cfg.guard_window_size, n_min=cfg.guard_n_min,
            eta_aci=cfg.guard_eta_aci, delta_init_ms=cfg.guard_delta_init_ms, delta_max_cap_ms=cfg.guard_delta_max_cap_ms,
            enable_aci=True, modules=("GA", "RL", "SELECT"),
            enable_bounded_probe=cfg.guard_enable_bounded_probe, probe_after_idle_intervals=cfg.guard_probe_after_idle,
        )
        t_init = self.clock.now_ns()
        self.initial_snapshot = _make_init_snap(
            self.policy, self.normalizer, cfg.env_id, self.architecture, self.action_map_id, self.encoder_version, t_init
        )
        self.served_snapshot = self.initial_snapshot
        self.served_publish_post_ns = t_init
        self.test_seeds = (
            [int(s) for s in test_seeds]
            if test_seeds is not None
            else self.seed_manager.derive_holdout_test_bank(cfg.env_id, k_test=cfg.k_test, split=cfg.test_split)
        )

    def run(self) -> Dict[str, Any]:
        local_run_id = f"{self.cfg.env_id}__ERL-WallClock-ACI__s{self.cfg.seed}"
        run_id = str(self.cfg.run_id) if self.cfg.run_id else local_run_id
        t_run_start = time.perf_counter()
        served_snapshots: List[Tuple[int, int, PolicySnapshot]] = []
        best_ret = -1e18
        last_regime_id: Optional[int] = None
        regime_resets = 0
        cumulative_debt_ms = 0.0
        opt_updates = 0
        snap_ov_ms = 0.05
        clk_res_ns = get_clock_resolution_ns(self.clock)

        for tau in range(1, self.cfg.n_intervals + 1):
            self.evaluator.set_interval(tau)
            regime_id = self.evaluator.current_regime_id(tau)
            start_ns = self.ledger.start_interval(interval_idx=tau)
            deadline_ns = self.ledger.interval_deadline_ns

            if last_regime_id is not None and regime_id != last_regime_id:
                best_ret = -1e18
                regime_resets += 1
            last_regime_id = regime_id

            if tau == 1:
                self.served_snapshot = self.initial_snapshot.with_publish_ns(start_ns, 0, regime_id)
                self.served_publish_post_ns = start_ns

            prev_served_id = self.served_snapshot.policy_id
            crn_seeds = self.seed_manager.derive_crn_slice(self.cfg.seed, tau, self.cfg.k_eval, self.cfg.env_id)
            obs_buf = []
            toggle = 0
            steps_done = 0
            completed = 0
            discarded = 0
            deferred = 0
            late_rejected = 0
            first_dispatch_ns = 0
            last_finish_ns = start_ns
            last_prep_start_ns = self.served_publish_post_ns
            last_prep_done_ns = self.served_publish_post_ns
            last_pub_pre_ns = self.served_publish_post_ns
            last_pub_post_ns = self.served_publish_post_ns
            last_pub_unc_ns = 0
            last_selected_id = ""
            last_pub_status = "unchanged"
            guard_ms = 0.0
            norm_ms = 0.0
            snap_ms = 0.0
            idle_reason = "none"
            committed_id = ""

            while True:
                t_g0 = self.clock.now_ns()
                b_rem_ms = self.ledger.remaining_ms()
                g_map, regimes, _ = self.guard.query_bounds_for_decision(("GA", "RL"))
                preferred = "GA" if (toggle % 2 == 0) else "RL"
                other = "RL" if preferred == "GA" else "GA"
                m_sel = (
                    preferred if (g_map[preferred] + snap_ov_ms) <= b_rem_ms
                    else (other if (g_map[other] + snap_ov_ms) <= b_rem_ms else None)
                )
                g_dt = (self.clock.now_ns() - t_g0) / 1_000_000.0
                guard_ms += g_dt
                self.guard.update_overhead(g_dt)
                if m_sel is None:
                    if steps_done == 0:
                        if self.guard.should_allow_bounded_probe():
                            m_sel = min(("GA", "RL"), key=lambda m: g_map[m])
                            self.guard.record_probe_dispatch()
                        else:
                            idle_reason = regimes.get(preferred, "guard_bound_exceeds_budget")
                            break
                    else:
                        idle_reason = "remaining_budget_exhausted"
                        break

                t_s0 = self.clock.now_ns()
                if first_dispatch_ns == 0:
                    first_dispatch_ns = t_s0
                cand_mode = "deterministic"
                if m_sel == "GA":
                    out = self.ga.atomic_step(self.policy, self.evaluator, crn_seeds, self.normalizer, interval_idx=tau)
                    cand_snap = out.best_snapshot
                    cand_ret = out.post_return
                else:
                    rl_seeds = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, toggle, self.rl.k_episodes, self.cfg.env_id, "ERL-WallClock-ACI")
                    out = self.rl.atomic_step(self.policy, rl_seeds, self.normalizer, interval_idx=tau)
                    cand_snap = self.rl.last_measured_snapshot
                    cand_ret = out.post_return
                    cand_mode = "stochastic"
                    opt_updates += 1

                finish_ns = self.clock.now_ns()
                last_finish_ns = finish_ns
                obs_dur_ms = (finish_ns - t_s0) / 1_000_000.0
                self.guard.observe_step(m_sel, obs_dur_ms)
                self.ledger.charge_atomic(out.rollouts_charged, out.transitions_charged)
                if len(out.obs_samples) > 0:
                    obs_buf.append(out.obs_samples)
                toggle += 1
                steps_done += 1

                if finish_ns <= deadline_ns:
                    completed += 1
                    # Evaluate RL candidate deterministically on crn_seeds before comparing with deterministic GA scores!
                    if cand_mode == "stochastic" and cand_snap is not None:
                        sel_b = self.guard.bound_ms("SELECT")
                        if self.ledger.remaining_ms() >= (sel_b + snap_ov_ms):
                            det_c = PolicySnapshot.create(
                                theta=cand_snap.theta, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                                normalizer=cand_snap.normalizer, action_map_id=self.action_map_id,
                                policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                                eval_bank_id=f"erl_wc_sel_t{tau}", encoder_version=self.encoder_version,
                            )
                            ts_el = self.clock.now_ns()
                            rs = self.evaluator.evaluate_snapshot(self.policy, det_c, crn_seeds, deterministic=True, collect_obs=False, interval_idx=tau, eval_bank_id=f"erl_wc_sel_t{tau}")
                            self.ledger.charge_selection(rs.rollouts_used, rs.transitions_used)
                            sel_fin = self.clock.now_ns()
                            last_finish_ns = sel_fin
                            self.guard.observe_step("SELECT", (sel_fin - ts_el) / 1_000_000.0)
                            if sel_fin <= deadline_ns:
                                cand_snap = det_c
                                cand_ret = rs.mean_return
                                cand_mode = "deterministic"
                            else:
                                discarded += 1
                                late_rejected += 1
                                break
                        else:
                            deferred += 1

                    if cand_mode == "deterministic" and cand_snap is not None and (cand_ret > best_ret or self.served_snapshot.interval_idx == 0):
                        pub = prepare_and_publish_ontime(
                            holder=self, cand_snap=cand_snap, deadline_ns=deadline_ns,
                            tau=tau, regime_id=regime_id, clock=self.clock,
                            pre_commit_hook=self.pre_commit_hook, post_swap_hook=self.post_swap_hook,
                        )
                        snap_ms += pub.prep_ms
                        snap_ov_ms = 0.8 * snap_ov_ms + 0.2 * max(pub.prep_ms, 0.01)
                        last_selected_id = pub.selected_id
                        last_prep_start_ns = pub.prep_start_ns
                        last_prep_done_ns = pub.prep_done_ns
                        last_pub_pre_ns = pub.publish_pre_ns
                        last_pub_post_ns = pub.publish_post_ns
                        last_pub_unc_ns = pub.publish_uncertainty_ns
                        last_pub_status = pub.status
                        if pub.committed:
                            best_ret = cand_ret
                            committed_id = self.served_snapshot.policy_id
                        elif pub.was_late:
                            discarded += 1
                            late_rejected += 1
                            break
                else:
                    discarded += 1
                    late_rejected += 1
                    last_pub_status = "rejected_step_overran_deadline"
                    break

            if tau % self.sync_every == 0 and self.ga.initialized and self.rl.last_measured_snapshot is not None and self.rl.last_measured_record is not None:
                w_idx = self.ga.worst_non_elite_index()
                self.ga.set_slot(w_idx, self.rl.last_measured_snapshot, self.rl.last_measured_record)

            t_n0 = self.clock.now_ns()
            if obs_buf:
                self.normalizer.update_batch(np.vstack(obs_buf))
            norm_ms = (self.clock.now_ns() - t_n0) / 1_000_000.0

            end_ns = self.clock.now_ns()
            used_ns = end_ns - start_ns
            used_ms = used_ns / 1_000_000.0
            budget_ns = deadline_ns - start_ns
            overrun_ms = max(0.0, (used_ns - budget_ns) / 1_000_000.0)
            overrun_flag = self.guard.observe_interval(used_ms, self.cfg.budget_loop_ms, completed_steps=completed)
            cumulative_debt_ms += overrun_ms
            if self.served_publish_post_ns > deadline_ns or self.served_snapshot.publish_ns > deadline_ns:
                raise RuntimeError(f"ERL-WC DEADLINE VIOLATION tau={tau}")

            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))

            self.ledger.interval_records.append({
                "run_id": run_id,
                "local_run_id": local_run_id,
                "env_id": self.cfg.env_id,
                "method": "ERL-WallClock-ACI",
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
                "publish_uncertainty_ns": last_pub_unc_ns,
                "clock_resolution_ns": clk_res_ns,
                "selected_id": last_selected_id,
                "prev_served_id": prev_served_id,
                "committed_id": committed_id,
                "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "publish_status": last_pub_status,
                "late_candidates_rejected": late_rejected,
                "used_ms": round(used_ms, 6),
                "utilization_clipped": round(min(used_ms, self.cfg.budget_loop_ms) / max(self.cfg.budget_loop_ms, 1e-6), 6),
                "utilization_raw": round(used_ms / max(self.cfg.budget_loop_ms, 1e-6), 6),
                "overrun_flag": int(overrun_flag),
                "overrun_ms": round(overrun_ms, 6),
                "cumulative_overrun_debt_ms": round(cumulative_debt_ms, 6),
                "completed": completed,
                "discarded": discarded,
                "deferred": deferred,
                "useful_steps": completed,
                "idle_reason": idle_reason,
                "alpha_t": round(self.guard.alpha_t, 8),
                "aci_z_t": round(self.guard.last_z_t, 8),
                "aci_rho_signed": round(self.guard.last_rho_signed, 10),
                "aci_rho_abs": round(self.guard.last_rho_abs, 10),
                "cum_rho_signed": round(self.guard.cum_rho_signed, 10),
                "cum_rho_abs": round(self.guard.cum_rho_abs, 10),
                "k_gt_n_queries": int(self.guard.k_gt_n_queries),
                "decisions_with_iqr_fallback": int(self.guard.decisions_with_iqr_fallback),
                "interval_rollouts": self.ledger._interval_rollout_history[-1],
                "total_rollouts": self.ledger.total_rollouts,
                "transitions": self.ledger.interval_transitions,
                "total_transitions": self.ledger.total_transitions,
                "steps_total": steps_done,
                "scheduler_ms": 0.0,
                "guard_ms": round(guard_ms, 6),
                "handoff_ms": 0.0,
                "normalization_ms": round(norm_ms, 6),
                "snapshot_ms": round(snap_ms, 6),
                "test_ms": 0.0,
            })

        train_wall_seconds = time.perf_counter() - t_run_start
        env_resets = sum(e.reset_count for e in self._counting_envs)
        env_steps = sum(e.step_count_total for e in self._counting_envs)
        inv_ok = self.ledger.verify_invariant(env_reset_count=env_resets, env_step_count=env_steps)
        if not (inv_ok and self.ga.verify_identities()):
            raise RuntimeError("ERL-WallClock-ACI ledger or GA identity invariant failed!")

        eval_out = (
            evaluate_served_trajectory_offline(
                self.raw_env_builder, self.policy, served_snapshots, self.test_seeds,
                self.win_threshold, self.cfg.env_id, self.architecture, self.ledger.test_ledger,
                initial_snapshot=self.initial_snapshot,
            )
            if self.cfg.run_offline_test
            else {"n_evaluated_intervals": 0, "unique_policy_regime_evals": 0, "initial_t0_eval_return": None, "interval1_eval_return": 0.0, "initial_eval_return": 0.0, "final_eval_return": 0.0, "anytime_auc": 0.0, "final_win_rate": 0.0, "per_interval": []}
        )
        for rec, ev_row in zip(self.ledger.interval_records, eval_out["per_interval"]):
            rec["incumbent_eval_return"] = ev_row["eval_return"]
            rec["incumbent_win_rate"] = ev_row["win_rate"]
            rec["test_ms"] = ev_row["test_ms"]

        return {
            "run_id": run_id,
            "local_run_id": local_run_id,
            "env_id": self.cfg.env_id,
            "method": "ERL-WallClock-ACI",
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
            "total_rollouts": self.ledger.total_rollouts,
            "total_transitions": self.ledger.total_transitions,
            "env_resets_counted": env_resets,
            "env_steps_counted": env_steps,
            "optimizer_updates_total": opt_updates,
            "policy_changes_total": sum(r["policy_changed"] for r in self.ledger.interval_records),
            "wc_regime_score_resets": regime_resets,
            "train_wall_seconds": round(train_wall_seconds, 4),
            "test_wall_seconds": round(self.ledger.test_ledger.total_test_ms / 1000.0, 4),
            "total_idle_intervals": self.guard.total_idle_intervals,
            "max_consecutive_idle_intervals": self.guard.max_consecutive_idle_intervals,
            "invariant_ok": inv_ok,
            "interval_records": self.ledger.interval_records,
            "served_snapshots": served_snapshots,
        }


class CEMRLWallClockRunner:
    """Account B wall-clock CEM-RL baseline guarded by Conformal+ACI with single-publish contract (v1.4.0)."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        sigma_init: float = 0.2,
        rl_lr_actor: float = 3e-3,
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
        probe = env_builder()
        self.obs_dim = int(probe.obs_dim)
        self.act_dim = int(probe.act_dim)
        self.win_threshold = float(probe.win_threshold)
        self.action_map_id = str(getattr(probe, "action_map_id", f"act{self.act_dim}"))
        self.encoder_version = str(getattr(probe, "encoder_version", "v1.4.0"))
        self.architecture = f"mlp_h{max(cfg.hidden_dim, 16)}"

        self.rng = np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "cemrl_wc", cfg.env_id))
        self.policy = CompactMLPActor(self.obs_dim, self.act_dim, hidden_dim=max(cfg.hidden_dim, 16), c_max=cfg.c_max, rng=self.rng)
        self.normalizer = RunningObsNormalizer(self.obs_dim)
        self.evaluator = CRNEvaluator(self.env_builder, self.win_threshold, self.act_dim, env_id=cfg.env_id, architecture=self.architecture)
        self.ledger = BudgetLedger(mode="wallclock", budget_loop_ms=cfg.budget_loop_ms, clock=self.clock)
        self.mu = self.policy.get_flat_params().copy()
        self.std = np.full_like(self.mu, float(sigma_init), dtype=np.float64)
        self.rl = RLA2CLayer(
            self.policy, self.env_builder, hidden_dim=max(cfg.hidden_dim, 16), k_episodes=cfg.k_rl,
            lr_actor=float(rl_lr_actor), total_intervals=cfg.n_intervals, env_id=cfg.env_id,
            architecture=self.architecture,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "cemrl_rl", cfg.env_id)),
        )
        self.guard = ConformalACIGuard(
            alpha_target=cfg.alpha_target, window_size=cfg.guard_window_size, n_min=cfg.guard_n_min,
            eta_aci=cfg.guard_eta_aci, delta_init_ms=cfg.guard_delta_init_ms, delta_max_cap_ms=cfg.guard_delta_max_cap_ms,
            enable_aci=True, modules=("CEM_EVAL", "CEM_RL"),
            enable_bounded_probe=cfg.guard_enable_bounded_probe, probe_after_idle_intervals=cfg.guard_probe_after_idle,
        )
        t_init = self.clock.now_ns()
        self.initial_snapshot = _make_init_snap(
            self.policy, self.normalizer, cfg.env_id, self.architecture, self.action_map_id, self.encoder_version, t_init
        )
        self.served_snapshot = self.initial_snapshot
        self.served_publish_post_ns = t_init
        self.test_seeds = (
            [int(s) for s in test_seeds]
            if test_seeds is not None
            else self.seed_manager.derive_holdout_test_bank(cfg.env_id, k_test=cfg.k_test, split=cfg.test_split)
        )

    def run(self) -> Dict[str, Any]:
        local_run_id = f"{self.cfg.env_id}__CEM-RL-WallClock-ACI__s{self.cfg.seed}"
        run_id = str(self.cfg.run_id) if self.cfg.run_id else local_run_id
        t_run_start = time.perf_counter()
        served_snapshots: List[Tuple[int, int, PolicySnapshot]] = []
        best_ret = -1e18
        last_regime_id: Optional[int] = None
        regime_resets = 0
        cumulative_debt_ms = 0.0
        opt_updates = 0
        snap_ov_ms = 0.05
        clk_res_ns = get_clock_resolution_ns(self.clock)

        for tau in range(1, self.cfg.n_intervals + 1):
            self.evaluator.set_interval(tau)
            regime_id = self.evaluator.current_regime_id(tau)
            start_ns = self.ledger.start_interval(interval_idx=tau)
            deadline_ns = self.ledger.interval_deadline_ns

            if last_regime_id is not None and regime_id != last_regime_id:
                best_ret = -1e18
                regime_resets += 1
            last_regime_id = regime_id

            if tau == 1:
                self.served_snapshot = self.initial_snapshot.with_publish_ns(start_ns, 0, regime_id)
                self.served_publish_post_ns = start_ns

            prev_served_id = self.served_snapshot.policy_id
            crn_seeds = self.seed_manager.derive_crn_slice(self.cfg.seed, tau, self.cfg.k_eval, self.cfg.env_id)
            cands, fits, obs_buf = [], [], []
            step_k = 0
            completed = 0
            discarded = 0
            late_rejected = 0
            first_dispatch_ns = 0
            last_finish_ns = start_ns
            last_prep_start_ns = self.served_publish_post_ns
            last_prep_done_ns = self.served_publish_post_ns
            last_pub_pre_ns = self.served_publish_post_ns
            last_pub_post_ns = self.served_publish_post_ns
            last_pub_unc_ns = 0
            last_selected_id = ""
            last_pub_status = "unchanged"
            guard_ms = 0.0
            norm_ms = 0.0
            snap_ms = 0.0
            idle_reason = "none"
            committed_id = ""

            while True:
                t_g0 = self.clock.now_ns()
                b_rem_ms = self.ledger.remaining_ms()
                g_map, regimes, _ = self.guard.query_bounds_for_decision(("CEM_EVAL", "CEM_RL"))
                preferred = "CEM_EVAL" if (step_k % 2 == 0) else "CEM_RL"
                other = "CEM_RL" if preferred == "CEM_EVAL" else "CEM_EVAL"
                m_sel = (
                    preferred if (g_map[preferred] + snap_ov_ms) <= b_rem_ms
                    else (other if (g_map[other] + snap_ov_ms) <= b_rem_ms else None)
                )
                g_dt = (self.clock.now_ns() - t_g0) / 1_000_000.0
                guard_ms += g_dt
                self.guard.update_overhead(g_dt)
                if m_sel is None:
                    if step_k == 0:
                        if self.guard.should_allow_bounded_probe():
                            m_sel = min(("CEM_EVAL", "CEM_RL"), key=lambda m: g_map[m])
                            self.guard.record_probe_dispatch()
                        else:
                            idle_reason = regimes.get(preferred, "guard_bound_exceeds_budget")
                            break
                    else:
                        idle_reason = "remaining_budget_exhausted"
                        break

                t_s0 = self.clock.now_ns()
                if first_dispatch_ns == 0:
                    first_dispatch_ns = t_s0

                sample = self.policy.clip_params(self.mu + self.std * self.rng.standard_normal(self.mu.shape))
                if m_sel == "CEM_RL":
                    self.rl.theta = sample.copy()
                    rl_seeds = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_k, self.rl.k_episodes, self.cfg.env_id, "CEM-RL-WallClock-ACI")
                    rl_out = self.rl.atomic_step(self.policy, rl_seeds, self.normalizer, interval_idx=tau)
                    self.ledger.charge_atomic(rl_out.rollouts_charged, rl_out.transitions_charged)
                    if len(rl_out.obs_samples) > 0:
                        obs_buf.append(rl_out.obs_samples)
                    sample = self.rl.theta.copy()
                    opt_updates += 1

                cand_snap = PolicySnapshot.create(
                    theta=sample, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                    normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                    policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                    eval_bank_id=f"cem_t{tau}", encoder_version=self.encoder_version,
                )
                res = self.evaluator.evaluate_snapshot(self.policy, cand_snap, crn_seeds, deterministic=True, collect_obs=True, interval_idx=tau, eval_bank_id=f"cem_t{tau}")
                self.ledger.charge_atomic(res.rollouts_used, res.transitions_used)
                cands.append(sample); fits.append(res.mean_return)
                if len(res.obs_samples) > 0:
                    obs_buf.append(res.obs_samples)

                finish_ns = self.clock.now_ns()
                last_finish_ns = finish_ns
                obs_dur_ms = (finish_ns - t_s0) / 1_000_000.0
                self.guard.observe_step(m_sel, obs_dur_ms)
                step_k += 1

                if finish_ns <= deadline_ns:
                    completed += 1
                    if res.mean_return > best_ret or self.served_snapshot.interval_idx == 0:
                        pub = prepare_and_publish_ontime(
                            holder=self, cand_snap=cand_snap, deadline_ns=deadline_ns,
                            tau=tau, regime_id=regime_id, clock=self.clock,
                            pre_commit_hook=self.pre_commit_hook, post_swap_hook=self.post_swap_hook,
                        )
                        snap_ms += pub.prep_ms
                        snap_ov_ms = 0.8 * snap_ov_ms + 0.2 * max(pub.prep_ms, 0.01)
                        last_selected_id = pub.selected_id
                        last_prep_start_ns = pub.prep_start_ns
                        last_prep_done_ns = pub.prep_done_ns
                        last_pub_pre_ns = pub.publish_pre_ns
                        last_pub_post_ns = pub.publish_post_ns
                        last_pub_unc_ns = pub.publish_uncertainty_ns
                        last_pub_status = pub.status
                        if pub.committed:
                            best_ret = res.mean_return
                            committed_id = self.served_snapshot.policy_id
                        elif pub.was_late:
                            discarded += 1
                            late_rejected += 1
                            break
                else:
                    discarded += 1
                    late_rejected += 1
                    last_pub_status = "rejected_step_overran_deadline"
                    break

            if len(cands) >= 2:
                n_elite = max(1, len(cands) // 2)
                order = np.argsort(fits)[::-1][:n_elite]
                elites = np.asarray([cands[i] for i in order], dtype=np.float64)
                self.mu = np.mean(elites, axis=0)
                self.std = np.clip(np.std(elites, axis=0) + 0.02, 0.02, 0.5)

            t_n0 = self.clock.now_ns()
            if obs_buf:
                self.normalizer.update_batch(np.vstack(obs_buf))
            norm_ms = (self.clock.now_ns() - t_n0) / 1_000_000.0

            end_ns = self.clock.now_ns()
            used_ns = end_ns - start_ns
            used_ms = used_ns / 1_000_000.0
            budget_ns = deadline_ns - start_ns
            overrun_ms = max(0.0, (used_ns - budget_ns) / 1_000_000.0)
            overrun_flag = self.guard.observe_interval(used_ms, self.cfg.budget_loop_ms, completed_steps=completed)
            cumulative_debt_ms += overrun_ms
            if self.served_publish_post_ns > deadline_ns or self.served_snapshot.publish_ns > deadline_ns:
                raise RuntimeError(f"CEM-RL-WC DEADLINE VIOLATION tau={tau}")

            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))

            self.ledger.interval_records.append({
                "run_id": run_id,
                "local_run_id": local_run_id,
                "env_id": self.cfg.env_id,
                "method": "CEM-RL-WallClock-ACI",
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
                "publish_uncertainty_ns": last_pub_unc_ns,
                "clock_resolution_ns": clk_res_ns,
                "selected_id": last_selected_id,
                "prev_served_id": prev_served_id,
                "committed_id": committed_id,
                "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "publish_status": last_pub_status,
                "late_candidates_rejected": late_rejected,
                "used_ms": round(used_ms, 6),
                "utilization_clipped": round(min(used_ms, self.cfg.budget_loop_ms) / max(self.cfg.budget_loop_ms, 1e-6), 6),
                "utilization_raw": round(used_ms / max(self.cfg.budget_loop_ms, 1e-6), 6),
                "overrun_flag": int(overrun_flag),
                "overrun_ms": round(overrun_ms, 6),
                "cumulative_overrun_debt_ms": round(cumulative_debt_ms, 6),
                "completed": completed,
                "discarded": discarded,
                "deferred": 0,
                "useful_steps": completed,
                "idle_reason": idle_reason,
                "alpha_t": round(self.guard.alpha_t, 8),
                "aci_z_t": round(self.guard.last_z_t, 8),
                "aci_rho_signed": round(self.guard.last_rho_signed, 10),
                "aci_rho_abs": round(self.guard.last_rho_abs, 10),
                "cum_rho_signed": round(self.guard.cum_rho_signed, 10),
                "cum_rho_abs": round(self.guard.cum_rho_abs, 10),
                "k_gt_n_queries": int(self.guard.k_gt_n_queries),
                "decisions_with_iqr_fallback": int(self.guard.decisions_with_iqr_fallback),
                "interval_rollouts": self.ledger._interval_rollout_history[-1],
                "total_rollouts": self.ledger.total_rollouts,
                "transitions": self.ledger.interval_transitions,
                "total_transitions": self.ledger.total_transitions,
                "steps_total": step_k,
                "scheduler_ms": 0.0,
                "guard_ms": round(guard_ms, 6),
                "handoff_ms": 0.0,
                "normalization_ms": round(norm_ms, 6),
                "snapshot_ms": round(snap_ms, 6),
                "test_ms": 0.0,
            })

        train_wall_seconds = time.perf_counter() - t_run_start
        env_resets = sum(e.reset_count for e in self._counting_envs)
        env_steps = sum(e.step_count_total for e in self._counting_envs)
        inv_ok = self.ledger.verify_invariant(env_reset_count=env_resets, env_step_count=env_steps)
        if not inv_ok:
            raise RuntimeError("CEM-RL-WallClock-ACI ledger/env mismatch!")

        eval_out = (
            evaluate_served_trajectory_offline(
                self.raw_env_builder, self.policy, served_snapshots, self.test_seeds,
                self.win_threshold, self.cfg.env_id, self.architecture, self.ledger.test_ledger,
                initial_snapshot=self.initial_snapshot,
            )
            if self.cfg.run_offline_test
            else {"n_evaluated_intervals": 0, "unique_policy_regime_evals": 0, "initial_t0_eval_return": None, "interval1_eval_return": 0.0, "initial_eval_return": 0.0, "final_eval_return": 0.0, "anytime_auc": 0.0, "final_win_rate": 0.0, "per_interval": []}
        )
        for rec, ev_row in zip(self.ledger.interval_records, eval_out["per_interval"]):
            rec["incumbent_eval_return"] = ev_row["eval_return"]
            rec["incumbent_win_rate"] = ev_row["win_rate"]
            rec["test_ms"] = ev_row["test_ms"]

        return {
            "run_id": run_id,
            "local_run_id": local_run_id,
            "env_id": self.cfg.env_id,
            "method": "CEM-RL-WallClock-ACI",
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
            "total_rollouts": self.ledger.total_rollouts,
            "total_transitions": self.ledger.total_transitions,
            "env_resets_counted": env_resets,
            "env_steps_counted": env_steps,
            "optimizer_updates_total": opt_updates,
            "policy_changes_total": sum(r["policy_changed"] for r in self.ledger.interval_records),
            "wc_regime_score_resets": regime_resets,
            "train_wall_seconds": round(train_wall_seconds, 4),
            "test_wall_seconds": round(self.ledger.test_ledger.total_test_ms / 1000.0, 4),
            "total_idle_intervals": self.guard.total_idle_intervals,
            "max_consecutive_idle_intervals": self.guard.max_consecutive_idle_intervals,
            "invariant_ok": inv_ok,
            "interval_records": self.ledger.interval_records,
            "served_snapshots": served_snapshots,
        }


class ERLRe2DiscreteRunner:
    """Simplified discrete-action shared-trunk adaptation inspired by ERL-Re2 (Li et al., ICLR 2023) (v1.4.0).

    Explicitly documented as a simplified discrete adaptation (omits original off-policy TD3/SAC replay,
    PeVFA value-generalization surrogate, and continuous-action behavior crossover).
    Supports standard same-cap (`fill_remaining_with_rl=False`), near-matched (`fill_remaining_with_rl=True`),
    and natural quantum=2 exact-equal-spend (`ea_k_eval=2, exact_spend_quantum_fill=True`).
    """

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        sync_every: int = 2,
        rl_lr_actor: float = 3e-3,
        fill_remaining_with_rl: bool = True,
        seed_manager: Optional[SeedManager] = None,
        test_seeds: Optional[List[int]] = None,
    ):
        self.cfg = cfg
        self.raw_env_builder = env_builder
        self.sync_every = int(sync_every)
        self.fill_remaining_with_rl = bool(fill_remaining_with_rl)
        self.seed_manager = seed_manager if seed_manager is not None else SeedManager(protocol_version=cfg.protocol_version)

        self._counting_envs: List[CountingEnvWrapper] = []

        def counted_env_builder():
            w = CountingEnvWrapper(env_builder())
            self._counting_envs.append(w)
            return w

        self.env_builder = counted_env_builder
        probe = env_builder()
        self.obs_dim = int(probe.obs_dim)
        self.act_dim = int(probe.act_dim)
        self.win_threshold = float(probe.win_threshold)
        self.action_map_id = str(getattr(probe, "action_map_id", f"act{self.act_dim}"))
        self.encoder_version = str(getattr(probe, "encoder_version", "v1.4.0"))
        self.architecture = f"mlp_h{max(cfg.hidden_dim, 16)}"

        self.rng = np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "erlre2", cfg.env_id))
        self.policy = CompactMLPActor(self.obs_dim, self.act_dim, hidden_dim=max(cfg.hidden_dim, 16), c_max=cfg.c_max, rng=self.rng)
        self.normalizer = RunningObsNormalizer(self.obs_dim)
        self.evaluator = CRNEvaluator(self.env_builder, self.win_threshold, self.act_dim, env_id=cfg.env_id, architecture=self.architecture)
        self.ledger = BudgetLedger(mode="rollout", budget_rollouts_per_interval=cfg.budget_rollouts)
        self.rl = RLA2CLayer(
            self.policy, self.env_builder, hidden_dim=max(cfg.hidden_dim, 16), k_episodes=cfg.k_rl,
            lr_actor=float(rl_lr_actor), total_intervals=cfg.n_intervals, env_id=cfg.env_id,
            architecture=self.architecture,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "erlre2_rl", cfg.env_id)),
        )
        self.trunk_dim = self.obs_dim * self.policy.hidden_dim + self.policy.hidden_dim
        self.head_dim = self.policy.param_dim - self.trunk_dim
        self.pop_size = 12
        base_head = self.rl.theta[self.trunk_dim:].copy()
        self.heads = [self.policy.clip_params(base_head + 0.15 * self.rng.standard_normal(self.head_dim)) for _ in range(self.pop_size)]
        self.head_fits = np.full(self.pop_size, -1e9, dtype=np.float64)
        self.head_trunk_hashes: List[str] = [""] * self.pop_size

        k_sel_eff = min(cfg.k_select, max(1, cfg.budget_rollouts // 6))
        self.select_seeds = self.seed_manager.derive_select_bank(cfg.seed, k_sel_eff, cfg.env_id)
        self.selector = CommonIncumbentSelector(self.select_seeds, bank_id=f"sel_{cfg.env_id}_p{cfg.seed}")
        self.initial_snapshot = _make_init_snap(
            self.policy, self.normalizer, cfg.env_id, self.architecture, self.action_map_id, self.encoder_version, 0
        )
        self.served_snapshot = self.initial_snapshot
        self.test_seeds = (
            [int(s) for s in test_seeds]
            if test_seeds is not None
            else self.seed_manager.derive_holdout_test_bank(cfg.env_id, k_test=cfg.k_test, split=cfg.test_split)
        )

    def _total_env_counts(self) -> Tuple[int, int]:
        return (
            sum(e.reset_count for e in self._counting_envs),
            sum(e.step_count_total for e in self._counting_envs),
        )

    def _trunk_hash(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.rl.theta[:self.trunk_dim], dtype=np.float64).tobytes()).hexdigest()[:16]

    def _assemble(self, head: np.ndarray) -> np.ndarray:
        return np.concatenate([self.rl.theta[:self.trunk_dim], head]).astype(np.float64)

    def run(self) -> Dict[str, Any]:
        method_tag = self.cfg.method_name or ("ERL-Re2-Discrete-NearMatched" if self.fill_remaining_with_rl else "ERL-Re2-Discrete")
        local_run_id = f"{self.cfg.env_id}__{method_tag}__s{self.cfg.seed}"
        run_id = str(self.cfg.run_id) if self.cfg.run_id else local_run_id
        t_run_start = time.perf_counter()
        served_snapshots: List[Tuple[int, int, PolicySnapshot]] = []
        opt_updates = 0

        for tau in range(1, self.cfg.n_intervals + 1):
            self.evaluator.set_interval(tau)
            regime_id = self.evaluator.current_regime_id(tau)
            self.ledger.start_interval(interval_idx=tau)
            if tau == 1:
                self.selector.initialize(
                    self.policy, self.evaluator, self.ledger, self.initial_snapshot,
                    interval_idx=tau, env_counter_fn=self._total_env_counts,
                )
                self.served_snapshot = self.selector.incumbent_snapshot

            prev_served_id = self.served_snapshot.policy_id
            crn_seeds = self.seed_manager.derive_crn_slice(self.cfg.seed, tau, self.cfg.k_eval, self.cfg.env_id)
            obs_buf = []
            need_inc = self.selector.incumbent_record is None or self.selector.incumbent_record.regime_id != regime_id
            sel_reserve = self.selector.cost_rollouts() * (2 if need_inc else 1)
            step_k = 0
            best_ea_snap: Optional[PolicySnapshot] = None
            best_ea_ret = -1e18

            while True:
                rem = self.ledger.remaining_rollouts() - sel_reserve
                rl_cost = self.rl.k_episodes
                ea_cost = self.cfg.k_eval
                want_rl = (step_k % 2 == 0)
                if self.fill_remaining_with_rl:
                    if rem == 2 * rl_cost and rem != ea_cost:
                        do_rl = True
                    elif rem == 2 * ea_cost and not want_rl:
                        do_rl = False
                    elif want_rl and rem >= rl_cost and (rem - rl_cost) != 1:
                        do_rl = True
                    elif (not want_rl) and rem >= ea_cost and (rem - ea_cost) != 1:
                        do_rl = False
                    elif rem >= rl_cost and (rem - rl_cost) != 1:
                        do_rl = True
                    elif rem >= ea_cost:
                        do_rl = False
                    elif rem >= rl_cost:
                        do_rl = True
                    else:
                        break
                else:
                    if want_rl and rem >= rl_cost:
                        do_rl = True
                    elif (not want_rl) and rem >= ea_cost:
                        do_rl = False
                    elif rem >= ea_cost:
                        do_rl = False
                    else:
                        break

                if do_rl:
                    rl_seeds = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_k, rl_cost, self.cfg.env_id, method_tag)
                    tok = self.ledger.reserve(rl_cost, category="atomic")
                    rb, sb = self._total_env_counts()
                    try:
                        out = self.rl.atomic_step(self.policy, rl_seeds, self.normalizer, interval_idx=tau)
                        self.ledger.commit(tok, out.rollouts_charged, out.transitions_charged, category="atomic")
                    except Exception:
                        ra, sa = self._total_env_counts()
                        self.ledger.release(tok, max(0, ra - rb), max(0, sa - sb))
                        raise
                    opt_updates += 1
                    if len(out.obs_samples) > 0:
                        obs_buf.append(out.obs_samples)
                else:
                    cur_th = self._trunk_hash()
                    idx_a, idx_b = self.rng.choice(self.pop_size, size=2, replace=False)
                    if self.head_trunk_hashes[idx_a] == cur_th and self.head_trunk_hashes[idx_b] == cur_th:
                        p1 = self.heads[idx_a] if self.head_fits[idx_a] >= self.head_fits[idx_b] else self.heads[idx_b]
                    else:
                        p1 = self.heads[idx_a]
                    idx_c = int(self.rng.integers(0, self.pop_size))
                    p2 = self.heads[idx_c]
                    child = self.policy.clip_params(0.5 * (p1 + p2) + 0.12 * self.rng.standard_normal(self.head_dim))
                    full_theta = self._assemble(child)
                    cand_snap = PolicySnapshot.create(
                        theta=full_theta, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                        normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                        policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                        eval_bank_id=f"erlre2_t{tau}", encoder_version=self.encoder_version, shared_trunk_hash=cur_th,
                    )
                    tok = self.ledger.reserve(ea_cost, category="atomic")
                    rb, sb = self._total_env_counts()
                    try:
                        res = self.evaluator.evaluate_snapshot(self.policy, cand_snap, crn_seeds, deterministic=True, collect_obs=True, interval_idx=tau, eval_bank_id=f"erlre2_t{tau}")
                        self.ledger.commit(tok, res.rollouts_used, res.transitions_used, category="atomic")
                    except Exception:
                        ra, sa = self._total_env_counts()
                        self.ledger.release(tok, max(0, ra - rb), max(0, sa - sb))
                        raise
                    if len(res.obs_samples) > 0:
                        obs_buf.append(res.obs_samples)
                    stale_idxs = [i for i in range(self.pop_size) if self.head_trunk_hashes[i] != cur_th]
                    worst = stale_idxs[0] if stale_idxs else int(np.argmin(self.head_fits))
                    if stale_idxs or res.mean_return >= self.head_fits[worst]:
                        self.heads[worst] = child
                        self.head_fits[worst] = res.mean_return
                        self.head_trunk_hashes[worst] = cur_th
                    if res.mean_return > best_ea_ret:
                        best_ea_ret = res.mean_return
                        best_ea_snap = cand_snap
                step_k += 1

            if tau % self.sync_every == 0:
                worst = int(np.argmin(self.head_fits))
                self.heads[worst] = self.rl.theta[self.trunk_dim:].copy()
                self.head_fits[worst] = -1e9
                self.head_trunk_hashes[worst] = ""

            rl_cand = PolicySnapshot.create(
                theta=self.rl.theta, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                eval_bank_id="erlre2_rl_cand", encoder_version=self.encoder_version, shared_trunk_hash=self._trunk_hash(),
            )
            chosen_cand = best_ea_snap if best_ea_snap is not None else rl_cand
            inc_snap, _ = self.selector.consider(
                self.policy, self.evaluator, self.ledger, chosen_cand,
                interval_idx=tau, env_counter_fn=self._total_env_counts,
            )
            self.served_snapshot = inc_snap

            # Natural quantum fill strictly for E8_EXACT_SPEND if selection was skipped on identical id
            if self.cfg.exact_spend_quantum_fill:
                while self.ledger.remaining_rollouts() >= self.rl.k_episodes:
                    rl_seeds = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_k, self.rl.k_episodes, self.cfg.env_id, method_tag)
                    tok = self.ledger.reserve(self.rl.k_episodes, category="atomic")
                    rb, sb = self._total_env_counts()
                    try:
                        out = self.rl.atomic_step(self.policy, rl_seeds, self.normalizer, interval_idx=tau)
                        self.ledger.commit(tok, out.rollouts_charged, out.transitions_charged, category="atomic")
                    except Exception:
                        ra, sa = self._total_env_counts()
                        self.ledger.release(tok, max(0, ra - rb), max(0, sa - sb))
                        raise
                    opt_updates += 1
                    step_k += 1
                    if len(out.obs_samples) > 0:
                        obs_buf.append(out.obs_samples)

            if obs_buf:
                self.normalizer.update_batch(np.vstack(obs_buf))

            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))
            iv_r = self.ledger._interval_rollout_history[-1]
            self.ledger.interval_records.append({
                "run_id": run_id,
                "local_run_id": local_run_id,
                "env_id": self.cfg.env_id,
                "method": method_tag,
                "seed": self.cfg.seed,
                "interval_idx": tau,
                "regime_id": regime_id,
                "prev_served_id": prev_served_id,
                "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "interval_rollouts": iv_r,
                "leftover_rollouts": max(0, self.cfg.budget_rollouts - iv_r),
                "sel_used_rollouts": self.selector.last_interval_rollouts_used,
                "steps_total": step_k,
                "total_rollouts": self.ledger.total_rollouts,
                "total_transitions": self.ledger.total_transitions,
            })

        train_wall_seconds = time.perf_counter() - t_run_start
        env_resets, env_steps = self._total_env_counts()
        inv_ok = self.ledger.verify_invariant(env_reset_count=env_resets, env_step_count=env_steps)
        if not inv_ok:
            raise RuntimeError(f"{method_tag} ledger/env mismatch!")

        eval_out = (
            evaluate_served_trajectory_offline(
                self.raw_env_builder, self.policy, served_snapshots, self.test_seeds,
                self.win_threshold, self.cfg.env_id, self.architecture, self.ledger.test_ledger,
                initial_snapshot=self.initial_snapshot,
            )
            if self.cfg.run_offline_test
            else {"n_evaluated_intervals": 0, "unique_policy_regime_evals": 0, "initial_t0_eval_return": None, "interval1_eval_return": 0.0, "initial_eval_return": 0.0, "final_eval_return": 0.0, "anytime_auc": 0.0, "final_win_rate": 0.0, "per_interval": []}
        )
        for rec, ev_row in zip(self.ledger.interval_records, eval_out["per_interval"]):
            rec["incumbent_eval_return"] = ev_row["eval_return"]
            rec["incumbent_win_rate"] = ev_row["win_rate"]

        return {
            "run_id": run_id,
            "local_run_id": local_run_id,
            "env_id": self.cfg.env_id,
            "method": method_tag,
            "seed": self.cfg.seed,
            "protocol_version": self.cfg.protocol_version,
            "initial_t0_eval_return": eval_out["initial_t0_eval_return"],
            "interval1_eval_return": eval_out["interval1_eval_return"],
            "initial_eval_return": eval_out["initial_eval_return"],
            "final_eval_return": eval_out["final_eval_return"],
            "anytime_auc": eval_out["anytime_auc"],
            "final_win_rate": eval_out["final_win_rate"],
            "n_evaluated_intervals": eval_out["n_evaluated_intervals"],
            "offered_rollouts_cap": self.cfg.n_intervals * self.cfg.budget_rollouts,
            "total_rollouts": self.ledger.total_rollouts,
            "rollout_leftover": max(0, self.cfg.n_intervals * self.cfg.budget_rollouts - self.ledger.total_rollouts),
            "total_transitions": self.ledger.total_transitions,
            "env_resets_counted": env_resets,
            "env_steps_counted": env_steps,
            "optimizer_updates_total": opt_updates,
            "policy_changes_total": sum(r["policy_changed"] for r in self.ledger.interval_records),
            "train_wall_seconds": round(train_wall_seconds, 4),
            "invariant_ok": inv_ok,
            "interval_records": self.ledger.interval_records,
            "served_snapshots": served_snapshots,
        }

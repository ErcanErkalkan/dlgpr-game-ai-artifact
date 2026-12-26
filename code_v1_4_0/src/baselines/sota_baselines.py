"""Account A SOTA and single-paradigm baselines with canonical run_id, exception-safe accounting, and t=0/t=1 separation (v1.4.0)."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from ..policies.mlp import CompactMLPActor, NumpyAdam, PrivateMLPCritic
from ..policies.normalizer import RunningObsNormalizer
from ..policies.identity import PolicySnapshot
from ..accounting.budget_ledger import BudgetLedger
from ..accounting.common_selector import CommonIncumbentSelector
from ..accounting.crn_evaluator import CRNEvaluator
from ..accounting.offline_eval import evaluate_served_trajectory_offline
from ..accounting.seed_manager import SeedManager
from ..envs.factory import CountingEnvWrapper
from ..operators.ga_step import GALayer
from ..operators.pso_step import PSOLayer
from ..operators.rl_a2c_step import RLA2CLayer
from ..schedulers.rb_dlgpr import RBDLGPRConfig


class _BaseAccountARunner:
    def _init_common(
        self,
        method_name: str,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        seed_manager: Optional[SeedManager],
        test_seeds: Optional[List[int]],
    ):
        self.method_name = method_name
        self.cfg = cfg
        self.raw_env_builder = env_builder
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

        self.rng = np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, method_name, cfg.env_id))
        self.policy = CompactMLPActor(self.obs_dim, self.act_dim, hidden_dim=max(cfg.hidden_dim, 16), c_max=cfg.c_max, rng=self.rng)
        self.normalizer = RunningObsNormalizer(self.obs_dim)
        self.evaluator = CRNEvaluator(self.env_builder, self.win_threshold, self.act_dim, env_id=cfg.env_id, architecture=self.architecture)
        self.ledger = BudgetLedger(mode="rollout", budget_rollouts_per_interval=cfg.budget_rollouts)

        k_sel_eff = min(cfg.k_select, max(1, cfg.budget_rollouts // 6))
        self.select_seeds = self.seed_manager.derive_select_bank(cfg.seed, k_sel_eff, cfg.env_id)
        self.selector = CommonIncumbentSelector(self.select_seeds, bank_id=f"sel_{cfg.env_id}_p{cfg.seed}")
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
            encoder_version=self.encoder_version,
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

    def _resolve_run_ids(self) -> Tuple[str, str]:
        local_id = f"{self.cfg.env_id}__{self.method_name}__s{self.cfg.seed}"
        canon_id = str(self.cfg.run_id) if self.cfg.run_id else local_id
        return canon_id, local_id

    def _finalize(
        self,
        run_id: str,
        local_run_id: str,
        served_snapshots,
        opt_updates: int,
        t_start: float,
        first_valid_cand_interval: int = 0,
        empty_interval_count: int = 0,
    ) -> Dict[str, Any]:
        train_wall = time.perf_counter() - t_start
        env_resets, env_steps = self._total_env_counts()
        inv_ok = self.ledger.verify_invariant(env_reset_count=env_resets, env_step_count=env_steps)
        if not inv_ok:
            raise RuntimeError(
                f"{self.method_name} ledger/env mismatch: ledger=({self.ledger.total_rollouts},{self.ledger.total_transitions}) "
                f"env=({env_resets},{env_steps})"
            )

        eval_out = (
            evaluate_served_trajectory_offline(
                self.raw_env_builder, self.policy, served_snapshots, self.test_seeds,
                self.win_threshold, self.cfg.env_id, self.architecture, self.ledger.test_ledger,
                initial_snapshot=self.initial_snapshot,
            )
            if self.cfg.run_offline_test
            else {"n_evaluated_intervals": 0, "unique_policy_regime_evals": 0, "initial_t0_eval_return": None, "interval1_eval_return": 0.0, "initial_eval_return": 0.0, "final_eval_return": 0.0, "anytime_auc": 0.0, "final_win_rate": 0.0, "mean_pickup_rate": 0.0, "mean_unlock_rate": 0.0, "mean_reach_rate": 0.0, "mean_timeout_rate": 0.0, "final_pickup_rate": 0.0, "final_unlock_rate": 0.0, "final_reach_rate": 0.0, "final_timeout_rate": 0.0, "per_interval": []}
        )
        for rec, ev_row in zip(self.ledger.interval_records, eval_out["per_interval"]):
            rec["incumbent_eval_return"] = ev_row["eval_return"]
            rec["incumbent_win_rate"] = ev_row["win_rate"]
            rec["pickup_rate"] = ev_row["pickup_rate"]
            rec["unlock_rate"] = ev_row["unlock_rate"]
            rec["reach_rate"] = ev_row["reach_rate"]
            rec["timeout_rate"] = ev_row["timeout_rate"]

        return {
            "run_id": run_id,
            "local_run_id": local_run_id,
            "env_id": self.cfg.env_id,
            "method": self.method_name,
            "seed": self.cfg.seed,
            "protocol_version": self.cfg.protocol_version,
            "initial_t0_eval_return": eval_out["initial_t0_eval_return"],
            "interval1_eval_return": eval_out["interval1_eval_return"],
            "initial_eval_return": eval_out["initial_eval_return"],
            "final_eval_return": eval_out["final_eval_return"],
            "anytime_auc": eval_out["anytime_auc"],
            "final_win_rate": eval_out["final_win_rate"],
            "mean_pickup_rate": eval_out.get("mean_pickup_rate", 0.0),
            "mean_unlock_rate": eval_out.get("mean_unlock_rate", 0.0),
            "mean_reach_rate": eval_out.get("mean_reach_rate", 0.0),
            "mean_timeout_rate": eval_out.get("mean_timeout_rate", 0.0),
            "final_pickup_rate": eval_out.get("final_pickup_rate", 0.0),
            "final_unlock_rate": eval_out.get("final_unlock_rate", 0.0),
            "final_reach_rate": eval_out.get("final_reach_rate", 0.0),
            "final_timeout_rate": eval_out.get("final_timeout_rate", 0.0),
            "n_evaluated_intervals": eval_out["n_evaluated_intervals"],
            "offered_rollouts_cap": self.cfg.n_intervals * self.cfg.budget_rollouts,
            "total_rollouts": self.ledger.total_rollouts,
            "rollout_leftover": max(0, self.cfg.n_intervals * self.cfg.budget_rollouts - self.ledger.total_rollouts),
            "total_transitions": self.ledger.total_transitions,
            "env_resets_counted": env_resets,
            "env_steps_counted": env_steps,
            "optimizer_updates_total": opt_updates,
            "first_valid_cand_interval": first_valid_cand_interval,
            "empty_interval_count": empty_interval_count,
            "policy_changes_total": sum(int(r.get("policy_changed", 0)) for r in self.ledger.interval_records),
            "selection_rollouts_used_total": self.ledger.selection_rollouts_sum,
            "train_wall_seconds": round(train_wall, 4),
            "invariant_ok": inv_ok,
            "interval_records": self.ledger.interval_records,
            "served_snapshots": served_snapshots,
        }


class SingleParadigmRunner(_BaseAccountARunner):
    """GA-Only, PSO-Only, or RL-A2C-Only under strict R4 identity, ledger, and common-selector contracts."""

    def __init__(
        self,
        mode: str,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        ga_sigma_0: float = None,
        ga_p_c: float = None,
        pso_chi: float = None,
        pso_v_max: float = None,
        rl_lr_actor: float = None,
        rl_ent_start: float = None,
        seed_manager: Optional[SeedManager] = None,
        test_seeds: Optional[List[int]] = None,
    ):
        if mode not in ("GA-Only", "PSO-Only", "RL-A2C-Only"):
            raise ValueError(f"Unsupported SingleParadigmRunner mode: {mode}")
        self.mode = mode
        self._init_common(mode, cfg, env_builder, seed_manager, test_seeds)
        self.ga = GALayer(
            self.policy.param_dim, c_max=cfg.c_max, k_offspring=cfg.k_ga,
            sigma_0=cfg.ga_sigma_0 if ga_sigma_0 is None else float(ga_sigma_0),
            p_c=cfg.ga_p_c if ga_p_c is None else float(ga_p_c),
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "sp_ga", cfg.env_id)),
        )
        self.pso = PSOLayer(
            self.policy.param_dim, c_max=cfg.c_max, k_particles=cfg.k_pso,
            chi=cfg.pso_chi if pso_chi is None else float(pso_chi),
            v_max=cfg.pso_v_max if pso_v_max is None else float(pso_v_max),
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "sp_pso", cfg.env_id)),
        )
        self.rl = RLA2CLayer(
            self.policy, self.env_builder, hidden_dim=max(cfg.hidden_dim, 16), k_episodes=cfg.k_rl,
            lr_actor=cfg.rl_lr_actor if rl_lr_actor is None else float(rl_lr_actor),
            ent_start=cfg.rl_ent_start if rl_ent_start is None else float(rl_ent_start),
            total_intervals=cfg.n_intervals, env_id=cfg.env_id, architecture=self.architecture,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "sp_rl", cfg.env_id)),
        )

    def run(self) -> Dict[str, Any]:
        run_id, local_run_id = self._resolve_run_ids()
        t0 = time.perf_counter()
        served_snapshots = []
        opt_updates = 0
        first_valid_cand = 0
        empty_ivs = 0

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
            if sel_reserve >= self.cfg.budget_rollouts:
                sel_reserve = 0
            step_idx = 0
            best_cand: Optional[PolicySnapshot] = None

            while True:
                cost = (self.ga.k_offspring * self.cfg.k_eval) if self.mode == "GA-Only" else (
                    (self.pso.k_particles * self.cfg.k_eval) if self.mode == "PSO-Only" else self.rl.k_episodes
                )
                if (self.ledger.remaining_rollouts() - sel_reserve) < cost:
                    break
                tok = self.ledger.reserve(cost, category="atomic")
                rb, sb = self._total_env_counts()
                try:
                    if self.mode == "GA-Only":
                        out = self.ga.atomic_step(self.policy, self.evaluator, crn_seeds, self.normalizer, interval_idx=tau)
                        best_cand = out.best_snapshot
                    elif self.mode == "PSO-Only":
                        out = self.pso.atomic_step(self.policy, self.evaluator, crn_seeds, self.normalizer, interval_idx=tau)
                        best_cand = out.best_snapshot
                    else:
                        rl_seeds = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_idx, self.rl.k_episodes, self.cfg.env_id, self.mode)
                        out = self.rl.atomic_step(self.policy, rl_seeds, self.normalizer, interval_idx=tau)
                        best_cand = PolicySnapshot.create(
                            theta=self.rl.theta, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                            normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                            policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                            eval_bank_id="rl_post_cand", encoder_version=self.encoder_version,
                        )
                        opt_updates += 1
                    self.ledger.commit(tok, out.rollouts_charged, out.transitions_charged, category="atomic")
                except Exception:
                    ra, sa = self._total_env_counts()
                    self.ledger.release(tok, max(0, ra - rb), max(0, sa - sb))
                    raise
                if len(out.obs_samples) > 0:
                    obs_buf.append(out.obs_samples)
                step_idx += 1

            if step_idx == 0:
                empty_ivs += 1
            if best_cand is not None and first_valid_cand == 0:
                first_valid_cand = tau

            inc_snap, _ = self.selector.consider(
                self.policy, self.evaluator, self.ledger, best_cand,
                interval_idx=tau, env_counter_fn=self._total_env_counts,
            )
            self.served_snapshot = inc_snap
            if obs_buf:
                self.normalizer.update_batch(np.vstack(obs_buf))
            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))
            iv_r = self.ledger._interval_rollout_history[-1]
            self.ledger.interval_records.append({
                "run_id": run_id, "local_run_id": local_run_id, "env_id": self.cfg.env_id, "method": self.mode, "seed": self.cfg.seed,
                "interval_idx": tau, "regime_id": regime_id, "prev_served_id": prev_served_id, "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "interval_rollouts": iv_r, "leftover_rollouts": max(0, self.cfg.budget_rollouts - iv_r),
                "sel_used_rollouts": self.selector.last_interval_rollouts_used, "steps_total": step_idx,
                "total_rollouts": self.ledger.total_rollouts, "total_transitions": self.ledger.total_transitions,
            })

        return self._finalize(run_id, local_run_id, served_snapshots, opt_updates, t0, first_valid_cand, empty_ivs)


class PPOMatchedRunner(_BaseAccountARunner):
    """Account A clipped-surrogate PPO with strict pre/post identity and common deterministic selection (v1.4.0)."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        lr: float = 3e-3,
        clip_eps: float = 0.2,
        epochs: int = 4,
        seed_manager: Optional[SeedManager] = None,
        test_seeds: Optional[List[int]] = None,
    ):
        self._init_common("PPO-Matched", cfg, env_builder, seed_manager, test_seeds)
        self.clip_eps = float(clip_eps)
        self.epochs = int(epochs)
        self.critic = PrivateMLPCritic(self.obs_dim, hidden_dim=max(cfg.hidden_dim, 16), lr=lr * 1.5, rng=self.rng)
        self.actor_opt = NumpyAdam(self.policy.param_dim, lr=lr)

    def run(self) -> Dict[str, Any]:
        run_id, local_run_id = self._resolve_run_ids()
        t0 = time.perf_counter()
        env = self.env_builder()
        theta = self.policy.get_flat_params().copy()
        served_snapshots = []
        opt_updates = 0
        first_valid_cand = 0
        empty_ivs = 0

        for tau in range(1, self.cfg.n_intervals + 1):
            self.evaluator.set_interval(tau)
            if hasattr(env, "set_interval"):
                env.set_interval(tau)
            regime_id = int(getattr(env, "opponent_regime", 0))
            self.ledger.start_interval(interval_idx=tau)
            if tau == 1:
                self.selector.initialize(
                    self.policy, self.evaluator, self.ledger, self.initial_snapshot,
                    interval_idx=tau, env_counter_fn=self._total_env_counts,
                )
                self.served_snapshot = self.selector.incumbent_snapshot

            prev_served_id = self.served_snapshot.policy_id
            need_inc = self.selector.incumbent_record is None or self.selector.incumbent_record.regime_id != regime_id
            sel_reserve = self.selector.cost_rollouts() * (2 if need_inc else 1)
            if sel_reserve >= self.cfg.budget_rollouts:
                sel_reserve = 0

            batch_obs_n, batch_obs_raw, batch_acts, batch_adv, batch_vt, batch_old_lp = [], [], [], [], [], []
            ep_rets = []
            n_eps = min(max(2, self.cfg.budget_rollouts - sel_reserve), 6)
            step_ep = 0

            while (self.ledger.remaining_rollouts() - sel_reserve) >= 2:
                norm_snap = self.normalizer.snapshot()
                self.policy.set_flat_params(theta)
                k_take = min(2, self.ledger.remaining_rollouts() - sel_reserve)
                for _ in range(k_take):
                    s = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_ep, 1, self.cfg.env_id, "PPO-Matched")[0]
                    step_ep += 1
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
                            batch_obs_raw.append(raw_o)
                        x = norm_snap.normalize(raw_o)
                        p = self.policy.probs(x)
                        a = int(ep_rng.choice(self.act_dim, p=p))
                        v_s = float(self.critic.predict(x))
                        obs, r, term, trunc, _ = env.step(a)
                        eo.append(x); ea.append(a); er.append(float(r)); ev.append(v_s); elp.append(float(np.log(max(p[a], 1e-12))))
                        ep_ret += float(r); trans += 1; done = bool(term or trunc)
                    self.ledger.charge_atomic(1, trans)
                    ep_rets.append(ep_ret)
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
                    batch_obs_n.extend(eo); batch_acts.extend(ea); batch_adv.extend(adv.tolist()); batch_vt.extend(vt.tolist()); batch_old_lp.extend(elp)

                if len(ep_rets) >= n_eps or (self.ledger.remaining_rollouts() - sel_reserve) < 2:
                    obs_b = np.asarray(batch_obs_n, dtype=np.float32)
                    act_b = np.asarray(batch_acts, dtype=np.int64)
                    adv_b = np.asarray(batch_adv, dtype=np.float64)
                    adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                    vt_b = np.asarray(batch_vt, dtype=np.float64)
                    olp_b = np.asarray(batch_old_lp, dtype=np.float64)
                    for _ in range(self.epochs):
                        self.policy.set_flat_params(theta)
                        grad, _ = self.policy.ppo_clipped_grad_and_loss(obs_b, act_b, adv_b, olp_b, clip_eps=self.clip_eps, ent_coef=0.01)
                        theta = self.policy.clip_params(theta - self.actor_opt.compute_step(grad, grad_clip=1.0))
                    self.critic.update(obs_b, vt_b, n_steps=3, grad_clip=1.0)
                    opt_updates += 1
                    batch_obs_n.clear(); batch_acts.clear(); batch_adv.clear(); batch_vt.clear(); batch_old_lp.clear(); ep_rets.clear()

            if step_ep == 0:
                empty_ivs += 1
            else:
                if first_valid_cand == 0:
                    first_valid_cand = tau

            cand_snap = PolicySnapshot.create(
                theta=theta, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                eval_bank_id="ppo_post_cand", encoder_version=self.encoder_version,
            )
            inc_snap, _ = self.selector.consider(
                self.policy, self.evaluator, self.ledger, cand_snap,
                interval_idx=tau, env_counter_fn=self._total_env_counts,
            )
            self.served_snapshot = inc_snap

            if batch_obs_raw:
                self.normalizer.update_batch(np.asarray(batch_obs_raw, dtype=np.float32))
            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))
            iv_r = self.ledger._interval_rollout_history[-1]
            self.ledger.interval_records.append({
                "run_id": run_id, "local_run_id": local_run_id, "env_id": self.cfg.env_id, "method": "PPO-Matched", "seed": self.cfg.seed,
                "interval_idx": tau, "regime_id": regime_id, "prev_served_id": prev_served_id, "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "interval_rollouts": iv_r, "leftover_rollouts": max(0, self.cfg.budget_rollouts - iv_r),
                "sel_used_rollouts": self.selector.last_interval_rollouts_used, "steps_total": step_ep,
                "total_rollouts": self.ledger.total_rollouts, "total_transitions": self.ledger.total_transitions,
            })

        return self._finalize(run_id, local_run_id, served_snapshots, opt_updates, t0, first_valid_cand, empty_ivs)


class ERLBaselineRunner(_BaseAccountARunner):
    """Account A ERL baseline with strict identity & common selection (v1.4.0)."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        sync_every: int = 2,
        rl_lr_actor: float = 3e-3,
        seed_manager: Optional[SeedManager] = None,
        test_seeds: Optional[List[int]] = None,
    ):
        self._init_common("ERL", cfg, env_builder, seed_manager, test_seeds)
        self.sync_every = int(sync_every)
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

    def run(self) -> Dict[str, Any]:
        run_id, local_run_id = self._resolve_run_ids()
        t0 = time.perf_counter()
        served_snapshots = []
        opt_updates = 0
        first_valid_cand = 0
        empty_ivs = 0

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
            if sel_reserve >= self.cfg.budget_rollouts:
                sel_reserve = 0
            toggle = 0
            best_ga_snap: Optional[PolicySnapshot] = None

            while True:
                rem = self.ledger.remaining_rollouts() - sel_reserve
                ga_cost = self.ga.k_offspring * self.cfg.k_eval
                rl_cost = self.rl.k_episodes
                if toggle % 2 == 0 and rem >= ga_cost:
                    tok = self.ledger.reserve(ga_cost, category="atomic")
                    rb, sb = self._total_env_counts()
                    try:
                        out = self.ga.atomic_step(self.policy, self.evaluator, crn_seeds, self.normalizer, interval_idx=tau)
                        self.ledger.commit(tok, out.rollouts_charged, out.transitions_charged, category="atomic")
                    except Exception:
                        ra, sa = self._total_env_counts()
                        self.ledger.release(tok, max(0, ra - rb), max(0, sa - sb))
                        raise
                    best_ga_snap = out.best_snapshot
                    if len(out.obs_samples) > 0:
                        obs_buf.append(out.obs_samples)
                elif rem >= rl_cost:
                    rl_seeds = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, toggle, rl_cost, self.cfg.env_id, "ERL")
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
                    break
                toggle += 1

            if toggle == 0:
                empty_ivs += 1
            elif first_valid_cand == 0:
                first_valid_cand = tau

            if tau % self.sync_every == 0 and self.ga.initialized and self.rl.last_measured_snapshot is not None and self.rl.last_measured_record is not None:
                w_idx = self.ga.worst_non_elite_index()
                self.ga.set_slot(w_idx, self.rl.last_measured_snapshot, self.rl.last_measured_record)

            cand = best_ga_snap if best_ga_snap is not None else PolicySnapshot.create(
                theta=self.rl.theta, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                eval_bank_id="erl_rl_cand", encoder_version=self.encoder_version,
            )
            inc_snap, _ = self.selector.consider(
                self.policy, self.evaluator, self.ledger, cand,
                interval_idx=tau, env_counter_fn=self._total_env_counts,
            )
            self.served_snapshot = inc_snap

            if obs_buf:
                self.normalizer.update_batch(np.vstack(obs_buf))
            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))
            iv_r = self.ledger._interval_rollout_history[-1]
            self.ledger.interval_records.append({
                "run_id": run_id, "local_run_id": local_run_id, "env_id": self.cfg.env_id, "method": "ERL", "seed": self.cfg.seed,
                "interval_idx": tau, "regime_id": regime_id, "prev_served_id": prev_served_id, "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "interval_rollouts": iv_r, "leftover_rollouts": max(0, self.cfg.budget_rollouts - iv_r),
                "sel_used_rollouts": self.selector.last_interval_rollouts_used, "steps_total": toggle,
                "total_rollouts": self.ledger.total_rollouts, "total_transitions": self.ledger.total_transitions,
            })

        return self._finalize(run_id, local_run_id, served_snapshots, opt_updates, t0, first_valid_cand, empty_ivs)


class CEMRLBaselineRunner(_BaseAccountARunner):
    """Account A CEM-RL baseline with strict identity & common selection (v1.4.0)."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        sigma_init: float = 0.2,
        rl_lr_actor: float = 3e-3,
        seed_manager: Optional[SeedManager] = None,
        test_seeds: Optional[List[int]] = None,
    ):
        self._init_common("CEM-RL", cfg, env_builder, seed_manager, test_seeds)
        self.mu = self.policy.get_flat_params().copy()
        self.std = np.full_like(self.mu, float(sigma_init), dtype=np.float64)
        self.rl = RLA2CLayer(
            self.policy, self.env_builder, hidden_dim=max(cfg.hidden_dim, 16), k_episodes=cfg.k_rl,
            lr_actor=float(rl_lr_actor), total_intervals=cfg.n_intervals, env_id=cfg.env_id,
            architecture=self.architecture,
            rng=np.random.default_rng(self.seed_manager.derive_init_seed(cfg.seed, "cemrl_rl", cfg.env_id)),
        )

    def run(self) -> Dict[str, Any]:
        run_id, local_run_id = self._resolve_run_ids()
        t0 = time.perf_counter()
        served_snapshots = []
        opt_updates = 0
        first_valid_cand = 0
        empty_ivs = 0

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
            need_inc = self.selector.incumbent_record is None or self.selector.incumbent_record.regime_id != regime_id
            sel_reserve = self.selector.cost_rollouts() * (2 if need_inc else 1)
            if sel_reserve >= self.cfg.budget_rollouts:
                sel_reserve = 0

            cands, fits, obs_buf = [], [], []
            best_snap: Optional[PolicySnapshot] = None
            best_fit = -1e18
            step_k = 0
            while (self.ledger.remaining_rollouts() - sel_reserve) >= self.cfg.k_eval:
                sample = self.policy.clip_params(self.mu + self.std * self.rng.standard_normal(self.mu.shape))
                if step_k % 2 == 1 and (self.ledger.remaining_rollouts() - sel_reserve) >= (self.cfg.k_eval + self.rl.k_episodes):
                    self.rl.theta = sample.copy()
                    rl_seeds = self.seed_manager.derive_rl_slice(self.cfg.seed, tau, step_k, self.rl.k_episodes, self.cfg.env_id, "CEM-RL")
                    tok_r = self.ledger.reserve(self.rl.k_episodes, category="atomic")
                    rb, sb = self._total_env_counts()
                    try:
                        rl_out = self.rl.atomic_step(self.policy, rl_seeds, self.normalizer, interval_idx=tau)
                        self.ledger.commit(tok_r, rl_out.rollouts_charged, rl_out.transitions_charged, category="atomic")
                    except Exception:
                        ra, sa = self._total_env_counts()
                        self.ledger.release(tok_r, max(0, ra - rb), max(0, sa - sb))
                        raise
                    sample = self.rl.theta.copy()
                    opt_updates += 1
                    if len(rl_out.obs_samples) > 0:
                        obs_buf.append(rl_out.obs_samples)
                cand_snap = PolicySnapshot.create(
                    theta=sample, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                    normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                    policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                    eval_bank_id=f"cem_t{tau}", encoder_version=self.encoder_version,
                )
                tok_e = self.ledger.reserve(self.cfg.k_eval, category="atomic")
                rb, sb = self._total_env_counts()
                try:
                    res = self.evaluator.evaluate_snapshot(self.policy, cand_snap, crn_seeds, deterministic=True, collect_obs=True, interval_idx=tau, eval_bank_id=f"cem_t{tau}")
                    self.ledger.commit(tok_e, res.rollouts_used, res.transitions_used, category="atomic")
                except Exception:
                    ra, sa = self._total_env_counts()
                    self.ledger.release(tok_e, max(0, ra - rb), max(0, sa - sb))
                    raise
                cands.append(sample); fits.append(res.mean_return)
                if len(res.obs_samples) > 0:
                    obs_buf.append(res.obs_samples)
                if res.mean_return > best_fit:
                    best_fit = res.mean_return
                    best_snap = cand_snap
                step_k += 1

            if step_k == 0:
                empty_ivs += 1
            elif first_valid_cand == 0:
                first_valid_cand = tau

            if len(cands) >= 2:
                n_elite = max(1, len(cands) // 2)
                order = np.argsort(fits)[::-1][:n_elite]
                elites = np.asarray([cands[i] for i in order], dtype=np.float64)
                self.mu = np.mean(elites, axis=0)
                self.std = np.clip(np.std(elites, axis=0) + 0.02, 0.02, 0.5)

            inc_snap, _ = self.selector.consider(
                self.policy, self.evaluator, self.ledger, best_snap,
                interval_idx=tau, env_counter_fn=self._total_env_counts,
            )
            self.served_snapshot = inc_snap
            if obs_buf:
                self.normalizer.update_batch(np.vstack(obs_buf))
            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))
            iv_r = self.ledger._interval_rollout_history[-1]
            self.ledger.interval_records.append({
                "run_id": run_id, "local_run_id": local_run_id, "env_id": self.cfg.env_id, "method": "CEM-RL", "seed": self.cfg.seed,
                "interval_idx": tau, "regime_id": regime_id, "prev_served_id": prev_served_id, "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "interval_rollouts": iv_r, "leftover_rollouts": max(0, self.cfg.budget_rollouts - iv_r),
                "sel_used_rollouts": self.selector.last_interval_rollouts_used, "steps_total": step_k,
                "total_rollouts": self.ledger.total_rollouts, "total_transitions": self.ledger.total_transitions,
            })

        return self._finalize(run_id, local_run_id, served_snapshots, opt_updates, t0, first_valid_cand, empty_ivs)


class OpenAIESRunner(_BaseAccountARunner):
    """Account A OpenAI-ES with strict identity & common selection (v1.4.0)."""

    def __init__(
        self,
        cfg: RBDLGPRConfig,
        env_builder: Callable[[], object],
        sigma: float = 0.1,
        lr: float = 0.03,
        seed_manager: Optional[SeedManager] = None,
        test_seeds: Optional[List[int]] = None,
    ):
        self._init_common("OpenAI-ES", cfg, env_builder, seed_manager, test_seeds)
        self.sigma = float(sigma)
        self.opt = NumpyAdam(self.policy.param_dim, lr=lr)
        self.theta = self.policy.get_flat_params().copy()

    def run(self) -> Dict[str, Any]:
        run_id, local_run_id = self._resolve_run_ids()
        t0 = time.perf_counter()
        served_snapshots = []
        opt_updates = 0
        first_valid_cand = 0
        empty_ivs = 0
        pair_cost = 2 * self.cfg.k_eval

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
            need_inc = self.selector.incumbent_record is None or self.selector.incumbent_record.regime_id != regime_id
            sel_reserve = self.selector.cost_rollouts() * (2 if need_inc else 1)
            if sel_reserve >= self.cfg.budget_rollouts:
                sel_reserve = 0

            eps_list, f_list, obs_buf = [], [], []
            best_snap: Optional[PolicySnapshot] = None
            best_fit = -1e18
            pairs_done = 0

            while (self.ledger.remaining_rollouts() - sel_reserve) >= pair_cost:
                eps = self.rng.standard_normal(self.theta.shape)
                for sign in (1.0, -1.0):
                    cand = self.policy.clip_params(self.theta + sign * self.sigma * eps)
                    cand_snap = PolicySnapshot.create(
                        theta=cand, architecture=self.architecture, obs_dim=self.obs_dim, act_dim=self.act_dim,
                        normalizer=self.normalizer.snapshot(), action_map_id=self.action_map_id,
                        policy_mode="deterministic", env_id=self.cfg.env_id, interval_idx=tau, regime_id=regime_id,
                        eval_bank_id=f"es_t{tau}", encoder_version=self.encoder_version,
                    )
                    tok = self.ledger.reserve(self.cfg.k_eval, category="atomic")
                    rb, sb = self._total_env_counts()
                    try:
                        res = self.evaluator.evaluate_snapshot(self.policy, cand_snap, crn_seeds, deterministic=True, collect_obs=True, interval_idx=tau, eval_bank_id=f"es_t{tau}")
                        self.ledger.commit(tok, res.rollouts_used, res.transitions_used, category="atomic")
                    except Exception:
                        ra, sa = self._total_env_counts()
                        self.ledger.release(tok, max(0, ra - rb), max(0, sa - sb))
                        raise
                    eps_list.append(sign * eps); f_list.append(res.mean_return)
                    if len(res.obs_samples) > 0:
                        obs_buf.append(res.obs_samples)
                    if res.mean_return > best_fit:
                        best_fit = res.mean_return
                        best_snap = cand_snap
                pairs_done += 1

            if pairs_done == 0:
                empty_ivs += 1
            elif first_valid_cand == 0:
                first_valid_cand = tau

            if len(f_list) >= 2:
                ranks = np.argsort(np.argsort(f_list)).astype(np.float64)
                shaped = (ranks / (len(f_list) - 1.0)) - 0.5
                grad = -np.mean([s * e for s, e in zip(shaped, eps_list)], axis=0) / self.sigma
                self.theta = self.policy.clip_params(self.theta - self.opt.compute_step(grad, grad_clip=2.0))
                opt_updates += 1

            inc_snap, _ = self.selector.consider(
                self.policy, self.evaluator, self.ledger, best_snap,
                interval_idx=tau, env_counter_fn=self._total_env_counts,
            )
            self.served_snapshot = inc_snap
            if obs_buf:
                self.normalizer.update_batch(np.vstack(obs_buf))
            self.ledger.end_interval()
            served_snapshots.append((tau, regime_id, self.served_snapshot))
            iv_r = self.ledger._interval_rollout_history[-1]
            self.ledger.interval_records.append({
                "run_id": run_id, "local_run_id": local_run_id, "env_id": self.cfg.env_id, "method": "OpenAI-ES", "seed": self.cfg.seed,
                "interval_idx": tau, "regime_id": regime_id, "prev_served_id": prev_served_id, "served_id": self.served_snapshot.policy_id,
                "policy_changed": int(self.served_snapshot.policy_id != prev_served_id),
                "interval_rollouts": iv_r, "leftover_rollouts": max(0, self.cfg.budget_rollouts - iv_r),
                "sel_used_rollouts": self.selector.last_interval_rollouts_used, "steps_total": pairs_done,
                "total_rollouts": self.ledger.total_rollouts, "total_transitions": self.ledger.total_transitions,
            })

        return self._finalize(run_id, local_run_id, served_snapshots, opt_updates, t0, first_valid_cand, empty_ivs)

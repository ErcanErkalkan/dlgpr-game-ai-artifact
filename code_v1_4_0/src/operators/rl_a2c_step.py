"""RL-A2C-KL layer with strict pre-update snapshot identity binding (v1.4.0).

Fixes R3-03: pre-update rollout return `cur_mean` is NEVER attached to post-update `theta_new`.
`best_theta_tracked` and `best_snapshot_tracked` strictly bind to the exact `pre_snap`
that generated `ep_returns`, ensuring L2(best_theta - generating_theta) == 0.0 and
measured_policy_id == stored_policy_id at all times.
"""
from __future__ import annotations

from typing import Callable, List, Optional
import numpy as np

from ..policies.base import PolicyInterface
from ..policies.identity import EvalRecord, PolicySnapshot, assert_identity_binding
from ..policies.mlp import NumpyAdam, PrivateMLPCritic
from ..policies.normalizer import RunningObsNormalizer
from .ga_step import StepOutcome


class RLA2CLayer:
    """Variance-reduced Advantage-Normalized A2C layer with GAE, entropy annealing, KL safeguard, and exact snapshot binding."""

    def __init__(
        self,
        policy_template: PolicyInterface,
        env_builder: Callable[[], object],
        hidden_dim: int = 24,
        k_episodes: int = 2,
        gamma: float = 0.99,
        lam_gae: float = 0.95,
        lr_actor: float = 3e-3,
        lr_critic: float = 5e-3,
        ent_start: float = 0.02,
        ent_end: float = 0.002,
        delta_kl: float = 0.05,
        use_critic_and_kl: bool = True,
        total_intervals: int = 40,
        env_id: str = "",
        architecture: str = "mlp_h24",
        rng: np.random.Generator = None,
    ):
        self.env_builder = env_builder
        self.k_episodes = int(k_episodes)
        self.gamma = float(gamma)
        self.lam_gae = float(lam_gae)
        self.ent_start = float(ent_start)
        self.ent_end = float(ent_end)
        self.delta_kl = float(delta_kl)
        self.use_critic_and_kl = bool(use_critic_and_kl)
        self.total_intervals = max(int(total_intervals), 1)
        self.env_id = str(env_id)
        self.architecture = str(architecture)
        self.rng = rng if rng is not None else np.random.default_rng(2)

        self.theta = policy_template.get_flat_params().copy()
        self.actor_opt = NumpyAdam(policy_template.param_dim, lr=lr_actor)
        self.critic = PrivateMLPCritic(policy_template.obs_dim, hidden_dim=max(hidden_dim, 16), lr=lr_critic, rng=self.rng)

        self.best_theta_tracked = self.theta.copy()
        self.best_return_tracked = -1e9
        self.best_snapshot_tracked: Optional[PolicySnapshot] = None
        self.best_record_tracked: Optional[EvalRecord] = None
        self.current_eval_record: Optional[EvalRecord] = None  # None whenever theta is unevaluated (e.g. after update/blend)
        self.last_measured_snapshot: Optional[PolicySnapshot] = None
        self.last_measured_record: Optional[EvalRecord] = None
        self.last_mean_return = 0.0
        self.last_b_desc: Optional[np.ndarray] = None
        self.initialized = False
        self._env = None

    def reset_actor_momentum(self) -> None:
        self.actor_opt.reset()

    def set_theta_from_handoff(self, new_theta: np.ndarray, verified_record: Optional[EvalRecord] = None, verified_snap: Optional[PolicySnapshot] = None) -> None:
        """Apply handoff parameters. Blended/unmeasured policies MUST pass verified_record=None."""
        self.theta = np.array(new_theta, dtype=np.float64, copy=True)
        self.reset_actor_momentum()
        if verified_record is not None and verified_snap is not None:
            assert_identity_binding(verified_snap, verified_record, context="RL.set_theta_from_handoff")
            if not np.array_equal(self.theta, verified_snap.theta):
                raise AssertionError("Verified snapshot theta does not match handoff theta.")
            self.current_eval_record = verified_record
            self.last_measured_snapshot = verified_snap
            self.last_measured_record = verified_record
        else:
            # Blended or unmeasured policy: explicitly mark unevaluated!
            self.current_eval_record = None

    def atomic_step(
        self,
        policy: PolicyInterface,
        episode_seeds: List[int],
        normalizer: RunningObsNormalizer,
        interval_idx: int = 1,
    ) -> StepOutcome:
        if self._env is None:
            self._env = self.env_builder()
        env = self._env
        if hasattr(env, "set_interval"):
            env.set_interval(int(interval_idx))
        regime_id = int(getattr(env, "opponent_regime", 0))
        action_map_id = str(getattr(env, "action_map_id", f"act{policy.act_dim}"))
        encoder_version = str(getattr(env, "encoder_version", "v1.4.0"))
        max_steps = getattr(env, "max_steps", 200)

        # Capture exact immutable pre-update snapshot BEFORE rollouts and gradient update!
        norm_snap = normalizer.snapshot()
        pre_theta = self.theta.copy()
        pre_snap = PolicySnapshot.create(
            theta=pre_theta,
            architecture=self.architecture,
            obs_dim=policy.obs_dim,
            act_dim=policy.act_dim,
            normalizer=norm_snap,
            action_map_id=action_map_id,
            policy_mode="stochastic",
            env_id=self.env_id,
            interval_idx=interval_idx,
            regime_id=regime_id,
            eval_bank_id=f"rl_train_t{interval_idx}",
            encoder_version=encoder_version,
        )
        policy.set_flat_params(pre_snap.theta)

        all_obs_norm = []
        all_obs_raw = []
        all_acts = []
        all_adv = []
        all_v_targets = []
        ep_returns = []
        wins = []
        act_counts = np.zeros(policy.act_dim, dtype=np.float64)
        ep_lens = []
        total_trans = 0
        seeds_used = [int(s) for s in episode_seeds[:self.k_episodes]]

        for s in seeds_used:
            obs, _ = env.reset(seed=s)
            ep_rng = np.random.default_rng(s + 300007)
            ep_obs_n, ep_acts, ep_rews, ep_vals = [], [], [], []
            done = False
            ep_ret = 0.0
            steps = 0
            term = False
            info = {}
            while not done:
                raw_o = np.asarray(obs, dtype=np.float32)
                if steps % 4 == 0:
                    all_obs_raw.append(raw_o)
                x = norm_snap.normalize(raw_o)
                a = policy.act(x, ep_rng, deterministic=False)
                act_counts[a] += 1.0
                v_s = self.critic.predict(x) if self.use_critic_and_kl else 0.0
                obs, r, term, trunc, info = env.step(a)
                ep_obs_n.append(x)
                ep_acts.append(a)
                ep_rews.append(float(r))
                ep_vals.append(float(v_s))
                ep_ret += float(r)
                steps += 1
                total_trans += 1
                done = bool(term or trunc)

            ep_returns.append(ep_ret)
            if isinstance(info, dict) and "win" in info:
                wins.append(1.0 if info["win"] else 0.0)
            else:
                wins.append(1.0 if ep_ret >= float(getattr(env, "win_threshold", 0.0)) else 0.0)
            ep_lens.append(steps / max(float(max_steps), 1.0))

            T = len(ep_rews)
            adv = np.zeros(T, dtype=np.float64)
            v_targ = np.zeros(T, dtype=np.float64)
            if self.use_critic_and_kl:
                next_v = 0.0 if term else float(self.critic.predict(norm_snap.normalize(obs)))
                gae = 0.0
                for t in range(T - 1, -1, -1):
                    v_next_t = next_v if t == T - 1 else ep_vals[t + 1]
                    delta = ep_rews[t] + self.gamma * v_next_t - ep_vals[t]
                    gae = delta + self.gamma * self.lam_gae * gae
                    adv[t] = gae
                    v_targ[t] = gae + ep_vals[t]
            else:
                G = 0.0
                for t in range(T - 1, -1, -1):
                    G = ep_rews[t] + self.gamma * G
                    adv[t] = G
                    v_targ[t] = G

            all_obs_norm.extend(ep_obs_n)
            all_acts.extend(ep_acts)
            all_adv.extend(adv.tolist())
            all_v_targets.extend(v_targ.tolist())

        ret_arr = np.asarray(ep_returns, dtype=np.float64)
        cur_mean = float(np.mean(ret_arr))
        se_ret = float(np.std(ret_arr, ddof=1) / np.sqrt(len(ret_arr))) if len(ret_arr) > 1 else None
        prev_policy_id = self.last_measured_snapshot.policy_id if self.last_measured_snapshot is not None else pre_snap.policy_id
        pre_ret = self.last_mean_return if self.initialized else cur_mean

        act_hist = act_counts / max(float(np.sum(act_counts)), 1.0)
        b_desc = np.concatenate([act_hist, [float(np.mean(ep_lens))]]).astype(np.float32)

        pre_record = EvalRecord(
            measured_policy_id=pre_snap.policy_id,
            seed_tuple=tuple(seeds_used),
            episode_returns=tuple(float(v) for v in ret_arr.tolist()),
            mean_return=cur_mean,
            se_return=se_ret,
            win_rate=float(np.mean(wins)) if wins else 0.0,
            behavioral_desc=tuple(float(v) for v in b_desc.tolist()),
            eval_bank_id=f"rl_train_t{interval_idx}",
            regime_id=regime_id,
            normalizer_hash=norm_snap.sha256,
            policy_mode="stochastic",
            rollouts_used=len(seeds_used),
            transitions_used=total_trans,
            action_map_id=action_map_id,
        )
        assert_identity_binding(pre_snap, pre_record, context="RL.atomic_step.pre_measure")

        # Bind measured return strictly to pre_snap (the policy that ACTUALLY generated ep_returns!)
        self.last_mean_return = cur_mean
        self.last_b_desc = b_desc
        self.last_measured_snapshot = pre_snap
        self.last_measured_record = pre_record
        self.initialized = True

        if cur_mean > self.best_return_tracked:
            self.best_return_tracked = cur_mean
            self.best_theta_tracked = pre_snap.theta_copy()
            self.best_snapshot_tracked = pre_snap
            self.best_record_tracked = pre_record

        # Now perform gradient update to produce post-update theta_new (explicitly UNEVALUATED until measured!)
        obs_b = np.asarray(all_obs_norm, dtype=np.float32)
        act_b = np.asarray(all_acts, dtype=np.int64)
        adv_b = np.asarray(all_adv, dtype=np.float64)
        vt_b = np.asarray(all_v_targets, dtype=np.float64)
        if self.use_critic_and_kl:
            adv_b = (adv_b - np.mean(adv_b)) / (np.std(adv_b) + 1e-8)

        frac = min(1.0, float(interval_idx) / float(self.total_intervals))
        ent_coef = self.ent_start + frac * (self.ent_end - self.ent_start)

        grad, _, _, p_old = policy.policy_grad_and_stats(obs_b, act_b, adv_b, ent_coef=ent_coef)
        step_vec = self.actor_opt.compute_step(grad, grad_clip=1.0)

        kl_div = 0.0
        backtracks = 0
        accepted = False
        if self.use_critic_and_kl:
            scale = 1.0
            for _ in range(4):
                cand = policy.clip_params(self.theta - scale * step_vec)
                policy.set_flat_params(cand)
                p_new = policy.probs(obs_b)
                kl = float(np.mean(np.sum(p_old * np.log(np.clip(p_old, 1e-10, 1.0) / np.clip(p_new, 1e-10, 1.0)), axis=1)))
                kl_div = kl
                if kl <= self.delta_kl:
                    self.theta = cand
                    accepted = True
                    break
                scale *= 0.5
                backtracks += 1
            if not accepted:
                policy.set_flat_params(self.theta)
            self.critic.update(obs_b, vt_b, n_steps=2, grad_clip=1.0)
        else:
            self.theta = policy.clip_params(self.theta - step_vec)
            accepted = True

        # Post-update theta is unevaluated unless step was rejected (in which case theta == pre_theta)
        if accepted and not np.array_equal(self.theta, pre_theta):
            self.current_eval_record = None
            post_snap = PolicySnapshot.create(
                theta=self.theta,
                architecture=self.architecture,
                obs_dim=policy.obs_dim,
                act_dim=policy.act_dim,
                normalizer=norm_snap,
                action_map_id=action_map_id,
                policy_mode="deterministic",
                env_id=self.env_id,
                interval_idx=interval_idx,
                regime_id=regime_id,
                eval_bank_id="unevaluated",
                encoder_version=encoder_version,
            )
        else:
            self.current_eval_record = pre_record
            post_snap = pre_snap

        productive = bool(accepted and (cur_mean >= pre_ret - 1e-6) and (backtracks < 3))
        obs_raw_arr = np.asarray(all_obs_raw, dtype=np.float32) if all_obs_raw else np.empty((0, policy.obs_dim), dtype=np.float32)
        return StepOutcome(
            pre_return=pre_ret,
            post_return=cur_mean,
            rollouts_charged=len(seeds_used),
            transitions_charged=total_trans,
            obs_samples=obs_raw_arr,
            kl_div=kl_div,
            kl_backtracks=backtracks,
            rl_productive=productive,
            pre_policy_id=prev_policy_id,
            post_policy_id=pre_snap.policy_id,  # cur_mean belongs to pre_snap!
            best_snapshot=self.best_snapshot_tracked,
            best_eval_record=self.best_record_tracked,
            proposed_snapshot=post_snap,
        )

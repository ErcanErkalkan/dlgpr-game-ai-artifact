"""PSO swarm exploitation layer with strict PolicySnapshot and EvalRecord identity binding (v1.4.0)."""
from __future__ import annotations

from typing import List, Optional
import numpy as np

from ..policies.base import PolicyInterface
from ..policies.identity import EvalRecord, PolicySnapshot, assert_identity_binding
from ..policies.normalizer import RunningObsNormalizer
from ..accounting.crn_evaluator import CRNEvaluator
from .ga_step import StepOutcome


class PSOLayer:
    """Swarm exploitation layer: Clerc-Kennedy constriction + velocity clamp + Cauchy stagnation escape."""

    def __init__(
        self,
        param_dim: int,
        c_max: float = 5.0,
        swarm_size: int = 12,
        k_particles: int = 2,
        chi: float = 0.7298,
        c1: float = 2.05,
        c2: float = 2.05,
        v_max: float = 0.5,
        l_stag: int = 6,
        rng: np.random.Generator = None,
    ):
        self.param_dim = int(param_dim)
        self.c_max = float(c_max)
        self.swarm_size = int(swarm_size)
        self.k_particles = int(k_particles)
        self.chi = float(chi)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.v_max = float(v_max)
        self.l_stag = int(l_stag)
        self.rng = rng if rng is not None else np.random.default_rng(1)

        scale = min(0.35, np.sqrt(2.0 / max(self.param_dim, 1)) * 2.0)
        self.pos = np.clip(
            self.rng.normal(0.0, scale, size=(self.swarm_size, self.param_dim)),
            -self.c_max, self.c_max
        ).astype(np.float64)
        self.vel = self.rng.uniform(-0.1, 0.1, size=(self.swarm_size, self.param_dim)).astype(np.float64)
        self.pbest_pos = self.pos.copy()
        self.pbest_fit = np.full(self.swarm_size, -1e9, dtype=np.float64)
        self.pbest_se: List[Optional[float]] = [None] * self.swarm_size
        self.pbest_snapshots: List[Optional[PolicySnapshot]] = [None] * self.swarm_size
        self.pbest_records: List[Optional[EvalRecord]] = [None] * self.swarm_size
        self.b_descs: List[Optional[np.ndarray]] = [None] * self.swarm_size
        self.stag_counts = np.zeros(self.swarm_size, dtype=np.int32)
        self.gbest_idx = 0
        self.cursor = 0
        self.initialized = False

    def best_theta(self) -> np.ndarray:
        return self.pbest_pos[self.gbest_idx].copy()

    def best_fitness(self) -> float:
        return float(self.pbest_fit[self.gbest_idx])

    def best_snapshot(self) -> Optional[PolicySnapshot]:
        return self.pbest_snapshots[self.gbest_idx]

    def best_eval_record(self) -> Optional[EvalRecord]:
        return self.pbest_records[self.gbest_idx]

    def most_stagnant_non_best_index(self) -> int:
        idxs = [i for i in range(self.swarm_size) if i != self.gbest_idx]
        return int(max(idxs, key=lambda i: (int(self.stag_counts[i]), -float(self.pbest_fit[i]))))

    def set_pbest(self, idx: int, snap: PolicySnapshot, rec: EvalRecord, reset_pos_and_vel: bool = False) -> None:
        assert_identity_binding(snap, rec, context=f"PSO.set_pbest[{idx}]")
        theta_c = snap.theta_copy()
        if reset_pos_and_vel:
            self.pos[idx] = theta_c.copy()
            self.vel[idx] = np.zeros_like(self.vel[idx])
        self.pbest_pos[idx] = theta_c
        self.pbest_fit[idx] = rec.mean_return
        self.pbest_se[idx] = rec.se_return
        self.pbest_snapshots[idx] = snap
        self.pbest_records[idx] = rec
        self.b_descs[idx] = rec.b_desc_array()
        self.stag_counts[idx] = 0
        if rec.mean_return > self.pbest_fit[self.gbest_idx]:
            self.gbest_idx = idx

    def verify_identities(self) -> bool:
        for i in range(self.swarm_size):
            snap = self.pbest_snapshots[i]
            rec = self.pbest_records[i]
            if snap is None and rec is None:
                continue
            if snap is None or rec is None:
                return False
            if rec.measured_policy_id != snap.policy_id:
                return False
            if not np.array_equal(self.pbest_pos[i], snap.theta):
                return False
        return True

    def _make_snap(self, theta: np.ndarray, policy: PolicyInterface, evaluator: CRNEvaluator, normalizer: RunningObsNormalizer, interval_idx: int) -> PolicySnapshot:
        env = evaluator._get_env()
        return PolicySnapshot.create(
            theta=theta,
            architecture=evaluator.architecture,
            obs_dim=policy.obs_dim,
            act_dim=policy.act_dim,
            normalizer=normalizer.snapshot(),
            action_map_id=str(getattr(env, "action_map_id", f"act{policy.act_dim}")),
            policy_mode="deterministic",
            env_id=evaluator.env_id,
            interval_idx=interval_idx,
            regime_id=evaluator.current_regime_id(interval_idx),
            eval_bank_id=f"crn_t{interval_idx}",
            encoder_version=str(getattr(env, "encoder_version", "v1.4.0")),
        )

    def atomic_step(
        self,
        policy: PolicyInterface,
        evaluator: CRNEvaluator,
        crn_seeds: List[int],
        normalizer: RunningObsNormalizer,
        interval_idx: int = 1,
    ) -> StepOutcome:
        pre_ret = self.best_fitness() if self.initialized else 0.0
        pre_pid = self.best_snapshot().policy_id if (self.initialized and self.best_snapshot() is not None) else ""
        obs_chunks = []
        tot_rollouts = 0
        tot_trans = 0
        best_cand_snap = None
        best_cand_ret = -1e18

        for _ in range(self.k_particles):
            idx = self.cursor % self.swarm_size
            self.cursor += 1
            if self.pbest_fit[idx] > -1e8:
                r1 = self.rng.random(self.param_dim)
                r2 = self.rng.random(self.param_dim)
                gbest = self.pbest_pos[self.gbest_idx]
                v_new = self.chi * (
                    self.vel[idx]
                    + self.c1 * r1 * (self.pbest_pos[idx] - self.pos[idx])
                    + self.c2 * r2 * (gbest - self.pos[idx])
                )
                self.vel[idx] = np.clip(v_new, -self.v_max, self.v_max)
                self.pos[idx] = np.clip(self.pos[idx] + self.vel[idx], -self.c_max, self.c_max)
                if self.stag_counts[idx] >= self.l_stag:
                    cauchy_step = np.clip(self.rng.standard_cauchy(self.param_dim) * 0.05, -0.5, 0.5)
                    self.pos[idx] = np.clip(gbest + cauchy_step, -self.c_max, self.c_max)
                    self.vel[idx] *= 0.2
                    self.stag_counts[idx] = 0

            snap = self._make_snap(self.pos[idx], policy, evaluator, normalizer, interval_idx)
            res = evaluator.evaluate_snapshot(
                policy, snap, crn_seeds, deterministic=True, collect_obs=True,
                interval_idx=interval_idx, eval_bank_id=f"crn_t{interval_idx}"
            )
            tot_rollouts += res.rollouts_used
            tot_trans += res.transitions_used
            if len(res.obs_samples) > 0:
                obs_chunks.append(res.obs_samples)
            if res.mean_return > best_cand_ret:
                best_cand_ret = res.mean_return
                best_cand_snap = snap

            if res.mean_return > self.pbest_fit[idx]:
                self.set_pbest(idx, snap, res.record, reset_pos_and_vel=False)
            else:
                self.stag_counts[idx] += 1

        if not self.initialized:
            self.initialized = True
            pre_ret = float(np.min(self.pbest_fit[self.pbest_fit > -1e8]))
        post_ret = self.best_fitness()
        obs_all = np.vstack(obs_chunks) if obs_chunks else np.empty((0, policy.obs_dim), dtype=np.float32)
        return StepOutcome(
            pre_return=pre_ret,
            post_return=post_ret,
            rollouts_charged=tot_rollouts,
            transitions_charged=tot_trans,
            obs_samples=obs_all,
            pre_policy_id=pre_pid,
            post_policy_id=self.best_snapshot().policy_id if self.best_snapshot() else "",
            best_snapshot=self.best_snapshot(),
            best_eval_record=self.best_eval_record(),
            proposed_snapshot=best_cand_snap,
        )

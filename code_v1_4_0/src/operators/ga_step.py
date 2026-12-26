"""GA exploration layer with strict PolicySnapshot and EvalRecord identity binding (v1.4.0)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from ..policies.base import PolicyInterface
from ..policies.identity import EvalRecord, PolicySnapshot, assert_identity_binding
from ..policies.normalizer import RunningObsNormalizer
from ..accounting.crn_evaluator import CRNEvaluator


@dataclass
class StepOutcome:
    pre_return: float
    post_return: float
    rollouts_charged: int
    transitions_charged: int
    obs_samples: np.ndarray
    kl_div: float = 0.0
    kl_backtracks: int = 0
    rl_productive: bool = False
    pre_policy_id: str = ""
    post_policy_id: str = ""
    best_snapshot: Optional[PolicySnapshot] = None
    best_eval_record: Optional[EvalRecord] = None
    proposed_snapshot: Optional[PolicySnapshot] = None


class GALayer:
    """Exploration layer: Tournament (k_t=3) + SBX (eta_c=10) + adaptive Gaussian mutation with identity binding."""

    def __init__(
        self,
        param_dim: int,
        c_max: float = 5.0,
        pop_size: int = 16,
        k_offspring: int = 2,
        k_tournament: int = 3,
        eta_c: float = 10.0,
        p_c: float = 0.85,
        sigma_0: float = 0.15,
        sigma_min: float = 0.02,
        sigma_decay: float = 0.985,
        rng: np.random.Generator = None,
    ):
        self.param_dim = int(param_dim)
        self.c_max = float(c_max)
        self.pop_size = int(pop_size)
        self.k_offspring = int(k_offspring)
        self.k_tournament = int(k_tournament)
        self.eta_c = float(eta_c)
        self.p_c = float(p_c)
        self.sigma_0 = float(sigma_0)
        self.sigma_min = float(sigma_min)
        self.sigma_decay = float(sigma_decay)
        self.sigma = float(sigma_0)
        self.rng = rng if rng is not None else np.random.default_rng(0)

        scale = min(0.35, np.sqrt(2.0 / max(self.param_dim, 1)) * 2.0)
        self.pop = np.clip(
            self.rng.normal(0.0, scale, size=(self.pop_size, self.param_dim)),
            -self.c_max, self.c_max
        ).astype(np.float64)
        self.fitness = np.full(self.pop_size, -1e9, dtype=np.float64)
        self.se: List[Optional[float]] = [None] * self.pop_size
        self.b_descs: List[Optional[np.ndarray]] = [None] * self.pop_size
        self.snapshots: List[Optional[PolicySnapshot]] = [None] * self.pop_size
        self.eval_records: List[Optional[EvalRecord]] = [None] * self.pop_size
        self.initialized = False

    def best_index(self) -> int:
        return int(np.argmax(self.fitness))

    def best_theta(self) -> np.ndarray:
        return self.pop[self.best_index()].copy()

    def best_fitness(self) -> float:
        return float(self.fitness[self.best_index()])

    def best_snapshot(self) -> Optional[PolicySnapshot]:
        return self.snapshots[self.best_index()]

    def best_eval_record(self) -> Optional[EvalRecord]:
        return self.eval_records[self.best_index()]

    def worst_non_elite_index(self) -> int:
        best_i = self.best_index()
        idxs = [i for i in range(self.pop_size) if i != best_i]
        return int(min(idxs, key=lambda i: self.fitness[i]))

    def set_slot(self, idx: int, snap: PolicySnapshot, rec: EvalRecord) -> None:
        assert_identity_binding(snap, rec, context=f"GA.set_slot[{idx}]")
        self.pop[idx] = snap.theta_copy()
        self.fitness[idx] = rec.mean_return
        self.se[idx] = rec.se_return
        self.b_descs[idx] = rec.b_desc_array()
        self.snapshots[idx] = snap
        self.eval_records[idx] = rec

    def verify_identities(self) -> bool:
        for i in range(self.pop_size):
            snap = self.snapshots[i]
            rec = self.eval_records[i]
            if snap is None and rec is None:
                continue
            if snap is None or rec is None:
                return False
            if rec.measured_policy_id != snap.policy_id:
                return False
            if not np.array_equal(self.pop[i], snap.theta):
                return False
        return True

    def boost_mutation_on_stagnation(self) -> None:
        self.sigma = min(self.sigma_0, self.sigma * 1.5)

    def _tournament_select(self) -> int:
        cand = self.rng.choice(self.pop_size, size=min(self.k_tournament, self.pop_size), replace=False)
        return int(cand[int(np.argmax(self.fitness[cand]))])

    def _sbx(self, p1: np.ndarray, p2: np.ndarray):
        if self.rng.random() > self.p_c:
            return p1.copy(), p2.copy()
        u = self.rng.random(self.param_dim)
        beta = np.where(
            u <= 0.5,
            (2.0 * u) ** (1.0 / (self.eta_c + 1.0)),
            (1.0 / np.maximum(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (self.eta_c + 1.0)),
        )
        c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
        c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
        return c1.astype(np.float64), c2.astype(np.float64)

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
        best_child_snap = None
        best_child_ret = -1e18

        if not self.initialized:
            for idx in range(self.k_offspring):
                snap = self._make_snap(self.pop[idx], policy, evaluator, normalizer, interval_idx)
                res = evaluator.evaluate_snapshot(
                    policy, snap, crn_seeds, deterministic=True, collect_obs=True,
                    interval_idx=interval_idx, eval_bank_id=f"crn_t{interval_idx}"
                )
                self.set_slot(idx, snap, res.record)
                tot_rollouts += res.rollouts_used
                tot_trans += res.transitions_used
                if len(res.obs_samples) > 0:
                    obs_chunks.append(res.obs_samples)
                if res.mean_return > best_child_ret:
                    best_child_ret = res.mean_return
                    best_child_snap = snap
            self.initialized = True
            pre_ret = float(np.min(self.fitness[:self.k_offspring]))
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
                proposed_snapshot=best_child_snap,
            )

        i1 = self._tournament_select()
        i2 = self._tournament_select()
        c1, c2 = self._sbx(self.pop[i1], self.pop[i2])
        children = [
            np.clip(c1 + self.rng.normal(0.0, self.sigma, size=self.param_dim), -self.c_max, self.c_max).astype(np.float64),
            np.clip(c2 + self.rng.normal(0.0, self.sigma, size=self.param_dim), -self.c_max, self.c_max).astype(np.float64),
        ][:self.k_offspring]

        for ch in children:
            snap = self._make_snap(ch, policy, evaluator, normalizer, interval_idx)
            res = evaluator.evaluate_snapshot(
                policy, snap, crn_seeds, deterministic=True, collect_obs=True,
                interval_idx=interval_idx, eval_bank_id=f"crn_t{interval_idx}"
            )
            tot_rollouts += res.rollouts_used
            tot_trans += res.transitions_used
            if len(res.obs_samples) > 0:
                obs_chunks.append(res.obs_samples)
            if res.mean_return > best_child_ret:
                best_child_ret = res.mean_return
                best_child_snap = snap
            w_idx = self.worst_non_elite_index()
            if res.mean_return >= self.fitness[w_idx]:
                self.set_slot(w_idx, snap, res.record)

        self.sigma = max(self.sigma_min, self.sigma * self.sigma_decay)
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
            proposed_snapshot=best_child_snap,
        )

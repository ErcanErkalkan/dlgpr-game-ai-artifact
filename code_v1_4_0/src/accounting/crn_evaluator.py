"""Common-Random-Number evaluator with strict PolicySnapshot identity binding and DoorKey milestone logging (v1.4.0)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import numpy as np

from ..policies.base import PolicyInterface
from ..policies.identity import EvalRecord, NormalizerSnapshot, PolicySnapshot
from ..policies.normalizer import RunningObsNormalizer


@dataclass
class EvalResult:
    mean_return: float
    se_return: Optional[float]  # None when K < 2
    win_rate: float
    behavioral_desc: np.ndarray
    rollouts_used: int
    transitions_used: int
    obs_samples: np.ndarray
    episode_returns: np.ndarray
    record: EvalRecord
    pickup_rate: float = 0.0
    unlock_rate: float = 0.0
    reach_rate: float = 0.0
    timeout_rate: float = 0.0


class CRNEvaluator:
    """Common-Random-Number paired evaluator binding every measurement to PolicySnapshot.policy_id."""

    def __init__(
        self,
        env_builder: Callable[[], object],
        win_threshold: float,
        act_dim: int,
        env_id: str = "",
        architecture: str = "mlp_h24",
    ):
        self.env_builder = env_builder
        self.win_threshold = float(win_threshold)
        self.act_dim = int(act_dim)
        self.env_id = str(env_id)
        self.architecture = str(architecture)
        self.current_interval: int = 1
        self._env = None

    def set_interval(self, interval_idx: int) -> None:
        self.current_interval = int(interval_idx)
        if self._env is not None and hasattr(self._env, "set_interval"):
            self._env.set_interval(self.current_interval)

    def _get_env(self):
        if self._env is None:
            self._env = self.env_builder()
        return self._env

    def current_regime_id(self, interval_idx: Optional[int] = None) -> int:
        env = self._get_env()
        tau_eff = self.current_interval if interval_idx is None else int(interval_idx)
        if hasattr(env, "set_interval"):
            env.set_interval(tau_eff)
        return int(getattr(env, "opponent_regime", 0))

    def evaluate_snapshot(
        self,
        policy: PolicyInterface,
        snapshot: PolicySnapshot,
        seeds: List[int],
        deterministic: bool = True,
        collect_obs: bool = False,
        interval_idx: Optional[int] = None,
        eval_bank_id: str = "crn",
    ) -> EvalResult:
        return self.evaluate(
            policy=policy,
            theta=snapshot.theta,
            seeds=seeds,
            normalizer=snapshot.normalizer,
            deterministic=deterministic,
            collect_obs=collect_obs,
            interval_idx=interval_idx,
            eval_bank_id=eval_bank_id,
            snapshot=snapshot,
        )

    def evaluate(
        self,
        policy: PolicyInterface,
        theta: np.ndarray,
        seeds: List[int],
        normalizer: Optional[RunningObsNormalizer | NormalizerSnapshot] = None,
        deterministic: bool = True,
        collect_obs: bool = False,
        interval_idx: Optional[int] = None,
        eval_bank_id: str = "crn",
        snapshot: Optional[PolicySnapshot] = None,
    ) -> EvalResult:
        env = self._get_env()
        action_map_id = str(getattr(env, "action_map_id", f"act{self.act_dim}"))
        encoder_version = str(getattr(env, "encoder_version", "v1.4.0"))
        tau_eff = self.current_interval if interval_idx is None else int(interval_idx)
        if hasattr(env, "set_interval"):
            env.set_interval(tau_eff)
        regime_id = int(getattr(env, "opponent_regime", 0))
        policy_mode = "deterministic" if deterministic else "stochastic"

        if isinstance(normalizer, NormalizerSnapshot):
            norm_snap = normalizer
        elif isinstance(normalizer, RunningObsNormalizer):
            norm_snap = normalizer.snapshot()
        else:
            norm_snap = RunningObsNormalizer(policy.obs_dim).snapshot()

        if snapshot is not None:
            if snapshot.action_map_id and action_map_id and snapshot.action_map_id != action_map_id:
                raise ValueError(
                    f"Action map mismatch: snapshot has {snapshot.action_map_id}, env has {action_map_id}"
                )
            snap_eff = snapshot
        else:
            snap_eff = PolicySnapshot.create(
                theta=theta,
                architecture=self.architecture,
                obs_dim=policy.obs_dim,
                act_dim=policy.act_dim,
                normalizer=norm_snap,
                action_map_id=action_map_id,
                policy_mode=policy_mode,
                env_id=self.env_id,
                interval_idx=tau_eff,
                regime_id=regime_id,
                eval_bank_id=eval_bank_id,
                encoder_version=encoder_version,
            )

        policy.set_flat_params(snap_eff.theta)
        returns = []
        wins = []
        pickups = []
        unlocks = []
        reaches = []
        timeouts = []
        act_counts = np.zeros(self.act_dim, dtype=np.float64)
        ep_lens = []
        obs_list = []
        total_trans = 0
        max_steps = getattr(env, "max_steps", 200)

        for s in seeds:
            obs, _ = env.reset(seed=int(s))
            ep_rng = np.random.default_rng(int(s) + 100003)
            done = False
            ep_ret = 0.0
            steps = 0
            info = {}
            while not done:
                if collect_obs and (steps % 4 == 0):
                    obs_list.append(np.asarray(obs, dtype=np.float32))
                x = norm_snap.normalize(obs) if normalizer is not None else np.asarray(obs, dtype=np.float32)
                a = policy.act(x, ep_rng, deterministic=deterministic)
                act_counts[a] += 1.0
                obs, r, terminated, truncated, info = env.step(a)
                ep_ret += float(r)
                steps += 1
                total_trans += 1
                done = bool(terminated or truncated)
            returns.append(ep_ret)
            if isinstance(info, dict) and "win" in info:
                wins.append(1.0 if info["win"] else 0.0)
            else:
                wins.append(1.0 if ep_ret >= self.win_threshold else 0.0)
            if isinstance(info, dict):
                pickups.append(1.0 if info.get("picked_key", False) else 0.0)
                unlocks.append(1.0 if info.get("unlocked_door", False) else 0.0)
                reaches.append(1.0 if info.get("reached_goal", False) else 0.0)
                timeouts.append(1.0 if info.get("timeout", False) else 0.0)
            else:
                pickups.append(0.0); unlocks.append(0.0); reaches.append(0.0); timeouts.append(0.0)
            ep_lens.append(steps / max(float(max_steps), 1.0))

        ret_arr = np.asarray(returns, dtype=np.float64)
        mean_ret = float(np.mean(ret_arr)) if len(ret_arr) > 0 else 0.0
        se_ret: Optional[float] = (
            float(np.std(ret_arr, ddof=1) / np.sqrt(len(ret_arr))) if len(ret_arr) > 1 else None
        )
        win_rate = float(np.mean(wins)) if wins else 0.0
        act_hist = act_counts / max(float(np.sum(act_counts)), 1.0)
        b_desc = np.concatenate([act_hist, [float(np.mean(ep_lens)) if ep_lens else 0.0]]).astype(np.float32)
        obs_arr = np.asarray(obs_list, dtype=np.float32) if obs_list else np.empty((0, policy.obs_dim), dtype=np.float32)

        record = EvalRecord(
            measured_policy_id=snap_eff.policy_id,
            seed_tuple=tuple(int(s) for s in seeds),
            episode_returns=tuple(float(v) for v in ret_arr.tolist()),
            mean_return=mean_ret,
            se_return=se_ret,
            win_rate=win_rate,
            behavioral_desc=tuple(float(v) for v in b_desc.tolist()),
            eval_bank_id=str(eval_bank_id),
            regime_id=regime_id,
            normalizer_hash=norm_snap.sha256,
            policy_mode=policy_mode,
            rollouts_used=len(seeds),
            transitions_used=total_trans,
            action_map_id=action_map_id,
            shared_trunk_hash=snap_eff.shared_trunk_hash,
        )

        return EvalResult(
            mean_return=mean_ret,
            se_return=se_ret,
            win_rate=win_rate,
            behavioral_desc=b_desc,
            rollouts_used=len(seeds),
            transitions_used=total_trans,
            obs_samples=obs_arr,
            episode_returns=ret_arr,
            record=record,
            pickup_rate=float(np.mean(pickups)) if pickups else 0.0,
            unlock_rate=float(np.mean(unlocks)) if unlocks else 0.0,
            reach_rate=float(np.mean(reaches)) if reaches else 0.0,
            timeout_rate=float(np.mean(timeouts)) if timeouts else 0.0,
        )

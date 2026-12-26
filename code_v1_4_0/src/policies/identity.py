"""First-class immutable policy identity and evaluation binding for RB-DLGPR v1.4.0.

Guarantees that every stored score is cryptographically bound to the exact
(theta, architecture, normalizer_state, action_map_id, policy_mode) that
produced it, eliminating policy-score mismatch and stale-context ranking.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class NormalizerSnapshot:
    obs_dim: int
    clip_val: float
    eps: float
    count: int
    version: int
    mean: bytes
    m2: bytes
    sha256: str

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if self.count < 2:
            return np.clip(x, -self.clip_val, self.clip_val)
        mean_arr = np.frombuffer(self.mean, dtype=np.float64)
        m2_arr = np.frombuffer(self.m2, dtype=np.float64)
        var = np.maximum(m2_arr / max(self.count, 1), self.eps)
        inv_std = (1.0 / np.sqrt(var)).astype(np.float32)
        out = (x - mean_arr.astype(np.float32)) * inv_std
        return np.clip(out, -self.clip_val, self.clip_val)

    def mean_array(self) -> np.ndarray:
        return np.frombuffer(self.mean, dtype=np.float64).copy()

    def m2_array(self) -> np.ndarray:
        return np.frombuffer(self.m2, dtype=np.float64).copy()


def compute_policy_id(
    theta: np.ndarray,
    architecture: str,
    obs_dim: int,
    act_dim: int,
    normalizer_hash: str,
    action_map_id: str,
    policy_mode: str,
    encoder_version: str = "v1.4.0",
) -> str:
    arr = np.ascontiguousarray(theta, dtype=np.float64)
    h = hashlib.sha256()
    h.update(arr.tobytes())
    h.update(f"|{architecture}|{obs_dim}|{act_dim}|{normalizer_hash}|{action_map_id}|{policy_mode}|{encoder_version}".encode("utf-8"))
    return h.hexdigest()[:32]


@dataclass(frozen=True)
class PolicySnapshot:
    theta: np.ndarray
    architecture: str
    obs_dim: int
    act_dim: int
    normalizer: NormalizerSnapshot
    action_map_id: str
    policy_mode: str
    env_id: str
    interval_idx: int
    regime_id: int
    eval_bank_id: str
    policy_id: str
    publish_ns: int = 0
    encoder_version: str = "v1.4.0"
    shared_trunk_hash: str = ""

    @staticmethod
    def create(
        theta: np.ndarray,
        architecture: str,
        obs_dim: int,
        act_dim: int,
        normalizer: NormalizerSnapshot,
        action_map_id: str,
        policy_mode: str,
        env_id: str,
        interval_idx: int,
        regime_id: int,
        eval_bank_id: str = "unassigned",
        publish_ns: int = 0,
        encoder_version: str = "v1.4.0",
        shared_trunk_hash: str = "",
    ) -> "PolicySnapshot":
        t_copy = np.ascontiguousarray(theta, dtype=np.float64).copy()
        t_copy.setflags(write=False)
        pid = compute_policy_id(
            theta=t_copy,
            architecture=architecture,
            obs_dim=obs_dim,
            act_dim=act_dim,
            normalizer_hash=normalizer.sha256,
            action_map_id=action_map_id,
            policy_mode=policy_mode,
            encoder_version=encoder_version,
        )
        return PolicySnapshot(
            theta=t_copy,
            architecture=architecture,
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            normalizer=normalizer,
            action_map_id=str(action_map_id),
            policy_mode=str(policy_mode),
            env_id=str(env_id),
            interval_idx=int(interval_idx),
            regime_id=int(regime_id),
            eval_bank_id=str(eval_bank_id),
            policy_id=pid,
            publish_ns=int(publish_ns),
            encoder_version=str(encoder_version),
            shared_trunk_hash=str(shared_trunk_hash),
        )

    def with_publish_ns(self, publish_ns: int, interval_idx: Optional[int] = None, regime_id: Optional[int] = None) -> "PolicySnapshot":
        return PolicySnapshot(
            theta=self.theta,
            architecture=self.architecture,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            normalizer=self.normalizer,
            action_map_id=self.action_map_id,
            policy_mode=self.policy_mode,
            env_id=self.env_id,
            interval_idx=self.interval_idx if interval_idx is None else int(interval_idx),
            regime_id=self.regime_id if regime_id is None else int(regime_id),
            eval_bank_id=self.eval_bank_id,
            policy_id=self.policy_id,
            publish_ns=int(publish_ns),
            encoder_version=self.encoder_version,
            shared_trunk_hash=self.shared_trunk_hash,
        )

    def theta_copy(self) -> np.ndarray:
        return np.array(self.theta, dtype=np.float64, copy=True)


@dataclass(frozen=True)
class EvalRecord:
    measured_policy_id: str
    seed_tuple: Tuple[int, ...]
    episode_returns: Tuple[float, ...]
    mean_return: float
    se_return: Optional[float]  # None when K < 2 (no undefined SE!)
    win_rate: float
    behavioral_desc: Tuple[float, ...]
    eval_bank_id: str
    regime_id: int
    normalizer_hash: str
    policy_mode: str
    rollouts_used: int
    transitions_used: int
    action_map_id: str = ""
    shared_trunk_hash: str = ""

    def matches_snapshot(self, snap: PolicySnapshot) -> bool:
        return self.measured_policy_id == snap.policy_id

    def comparable_to(self, other: "EvalRecord") -> bool:
        return (
            self.seed_tuple == other.seed_tuple
            and self.eval_bank_id == other.eval_bank_id
            and self.regime_id == other.regime_id
            and self.policy_mode == other.policy_mode
            and self.action_map_id == other.action_map_id
        )

    def b_desc_array(self) -> np.ndarray:
        return np.asarray(self.behavioral_desc, dtype=np.float32)

    def returns_array(self) -> np.ndarray:
        return np.asarray(self.episode_returns, dtype=np.float64)


def assert_identity_binding(snap: PolicySnapshot, rec: EvalRecord, context: str = "") -> None:
    """Enforced unconditionally (even under `python -O`)."""
    if rec.measured_policy_id != snap.policy_id:
        raise RuntimeError(
            f"Policy identity mismatch ({context}): measured_policy_id={rec.measured_policy_id} "
            f"!= stored_policy_id={snap.policy_id}"
        )

import hashlib
import numpy as np
from .identity import NormalizerSnapshot


class RunningObsNormalizer:
    """Synchronized running mean/variance normalizer with version tracking & immutable snapshots (v1.4.0)."""

    def __init__(self, obs_dim: int, clip_val: float = 5.0, eps: float = 1e-6):
        self.obs_dim = int(obs_dim)
        self.clip_val = float(clip_val)
        self.eps = float(eps)
        self.count = 0
        self.version = 0
        self.mean = np.zeros(self.obs_dim, dtype=np.float64)
        self.m2 = np.ones(self.obs_dim, dtype=np.float64)
        self._mean_f32 = np.zeros(self.obs_dim, dtype=np.float32)
        self._inv_std_f32 = np.ones(self.obs_dim, dtype=np.float32)
        self._cached_snap: NormalizerSnapshot | None = None

    def _refresh_cache(self) -> None:
        var = np.maximum(self.m2 / max(self.count, 1), self.eps)
        self._mean_f32 = self.mean.astype(np.float32)
        self._inv_std_f32 = (1.0 / np.sqrt(var)).astype(np.float32)
        self._cached_snap = None

    def update_batch(self, obs_batch: np.ndarray) -> None:
        if obs_batch is None or len(obs_batch) == 0:
            return
        x = np.asarray(obs_batch, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        n_b = x.shape[0]
        mean_b = x.mean(axis=0)
        var_b = x.var(axis=0)
        if self.count == 0:
            self.mean = mean_b
            self.m2 = var_b * n_b + self.eps
            self.count = n_b
        else:
            delta = mean_b - self.mean
            tot = self.count + n_b
            self.mean = self.mean + delta * (n_b / tot)
            self.m2 = self.m2 + var_b * n_b + (delta ** 2) * (self.count * n_b / tot)
            self.count = tot
        self.version += 1
        self._refresh_cache()

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        x = obs if (isinstance(obs, np.ndarray) and obs.dtype == np.float32) else np.asarray(obs, dtype=np.float32)
        if self.count < 2:
            return np.clip(x, -self.clip_val, self.clip_val)
        out = (x - self._mean_f32) * self._inv_std_f32
        return np.clip(out, -self.clip_val, self.clip_val)

    def snapshot(self) -> NormalizerSnapshot:
        if self._cached_snap is not None:
            return self._cached_snap
        m_bytes = np.ascontiguousarray(self.mean, dtype=np.float64).tobytes()
        m2_bytes = np.ascontiguousarray(self.m2, dtype=np.float64).tobytes()
        h = hashlib.sha256()
        h.update(m_bytes)
        h.update(m2_bytes)
        h.update(f"|{self.obs_dim}|{self.count}|{self.clip_val}|{self.eps}".encode("utf-8"))
        snap = NormalizerSnapshot(
            obs_dim=self.obs_dim,
            clip_val=self.clip_val,
            eps=self.eps,
            count=self.count,
            version=self.version,
            mean=m_bytes,
            m2=m2_bytes,
            sha256=h.hexdigest()[:24],
        )
        self._cached_snap = snap
        return snap

    @classmethod
    def from_snapshot(cls, snap: NormalizerSnapshot) -> "RunningObsNormalizer":
        n = cls(snap.obs_dim, snap.clip_val, snap.eps)
        n.count = snap.count
        n.version = snap.version
        n.mean = snap.mean_array()
        n.m2 = snap.m2_array()
        n._refresh_cache()
        return n

    def copy(self) -> "RunningObsNormalizer":
        c = RunningObsNormalizer(self.obs_dim, self.clip_val, self.eps)
        c.count = self.count
        c.version = self.version
        c.mean = self.mean.copy()
        c.m2 = self.m2.copy()
        c._mean_f32 = self._mean_f32.copy()
        c._inv_std_f32 = self._inv_std_f32.copy()
        c._cached_snap = self._cached_snap
        return c

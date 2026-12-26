import numpy as np
from .base import PolicyInterface

class LinearSoftmaxPolicy(PolicyInterface):
    """Linear softmax actor retained for JARNAS provenance & representation ablation (H=0)."""
    def __init__(self, obs_dim: int, act_dim: int, c_max: float = 5.0, rng: np.random.Generator = None):
        super().__init__(obs_dim, act_dim, c_max)
        self.W = np.zeros((obs_dim, act_dim), dtype=np.float64)
        self.b = np.zeros(act_dim, dtype=np.float64)
        if rng is not None:
            scale = np.sqrt(1.0 / max(obs_dim, 1))
            self.W = rng.normal(0.0, scale, size=(obs_dim, act_dim)).astype(np.float64)

    @property
    def param_dim(self) -> int:
        return self.obs_dim * self.act_dim + self.act_dim

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b.ravel()]).astype(np.float64)

    def set_flat_params(self, theta: np.ndarray) -> None:
        t = self.clip_params(theta)
        n_w = self.obs_dim * self.act_dim
        self.W = t[:n_w].reshape(self.obs_dim, self.act_dim).copy()
        self.b = t[n_w:].reshape(self.act_dim).copy()

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        return x @ self.W + self.b

    def policy_grad_and_stats(self, obs_batch, act_batch, adv_batch, ent_coef: float):
        X = np.asarray(obs_batch, dtype=np.float64)
        A = np.asarray(act_batch, dtype=np.int64)
        Adv = np.asarray(adv_batch, dtype=np.float64)
        N = X.shape[0]
        Z = X @ self.W.astype(np.float64) + self.b.astype(np.float64)
        Z = Z - np.max(Z, axis=1, keepdims=True)
        expZ = np.exp(Z)
        P = expZ / np.sum(expZ, axis=1, keepdims=True)
        logP = np.log(np.clip(P, 1e-12, 1.0))

        # Loss = -mean(logP[i, A[i]] * Adv[i]) - ent_coef * mean(H_i)
        pg_loss = -np.mean(logP[np.arange(N), A] * Adv)
        H = -np.sum(P * logP, axis=1)
        mean_ent = float(np.mean(H))
        total_loss = float(pg_loss - ent_coef * mean_ent)

        # d(pg_loss)/dZ_ik = (P_ik - I[k==A_i]) * Adv_i / N
        dZ = P * Adv[:, None]
        dZ[np.arange(N), A] -= Adv
        dZ /= N

        # d(-ent_coef * mean(H))/dZ_ik = ent_coef * P_ik * (logP_ik + H_i) / N
        if ent_coef != 0.0:
            dZ += (ent_coef / N) * P * (logP + H[:, None])

        dW = X.T @ dZ
        db = np.sum(dZ, axis=0)
        grad = np.concatenate([dW.ravel(), db.ravel()]).astype(np.float64)
        return grad, total_loss, mean_ent, P.astype(np.float64)

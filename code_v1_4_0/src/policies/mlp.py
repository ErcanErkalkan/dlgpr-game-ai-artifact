import numpy as np
from .base import PolicyInterface

class NumpyAdam:
    """Lightweight float32 Adam optimizer with moment reset for gated handoff."""
    def __init__(self, dim: int, lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.dim = int(dim)
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.reset()

    def reset(self) -> None:
        self.m = np.zeros(self.dim, dtype=np.float64)
        self.v = np.zeros(self.dim, dtype=np.float64)
        self.t = 0

    def compute_step(self, grad: np.ndarray, grad_clip: float = 1.0) -> np.ndarray:
        g = np.asarray(grad, dtype=np.float64)
        gnorm = float(np.linalg.norm(g))
        if gnorm > grad_clip and gnorm > 0.0:
            g = g * (grad_clip / gnorm)
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        return (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(np.float64)


class CompactMLPActor(PolicyInterface):
    """Compact 2-layer tanh MLP actor with analytical pure-NumPy forward/backward pass."""
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 24,
        c_max: float = 5.0,
        rng: np.random.Generator = None,
    ):
        super().__init__(obs_dim, act_dim, c_max)
        self.hidden_dim = int(hidden_dim)
        if rng is None:
            rng = np.random.default_rng(0)
        s1 = np.sqrt(2.0 / max(obs_dim + hidden_dim, 1))
        s2 = np.sqrt(2.0 / max(hidden_dim + act_dim, 1)) * 0.5
        self.W1 = rng.normal(0.0, s1, size=(obs_dim, hidden_dim)).astype(np.float64)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, s2, size=(hidden_dim, act_dim)).astype(np.float64)
        self.b2 = np.zeros(act_dim, dtype=np.float64)

    @property
    def param_dim(self) -> int:
        return (self.obs_dim + 1) * self.hidden_dim + (self.hidden_dim + 1) * self.act_dim

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([
            self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()
        ]).astype(np.float64)

    def set_flat_params(self, theta: np.ndarray) -> None:
        t = self.clip_params(theta)
        idx = 0
        n1 = self.obs_dim * self.hidden_dim
        self.W1 = t[idx:idx + n1].reshape(self.obs_dim, self.hidden_dim).copy(); idx += n1
        self.b1 = t[idx:idx + self.hidden_dim].copy(); idx += self.hidden_dim
        n2 = self.hidden_dim * self.act_dim
        self.W2 = t[idx:idx + n2].reshape(self.hidden_dim, self.act_dim).copy(); idx += n2
        self.b2 = t[idx:idx + self.act_dim].copy()

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        h = np.tanh(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def policy_grad_and_stats(self, obs_batch, act_batch, adv_batch, ent_coef: float):
        X = np.asarray(obs_batch, dtype=np.float64)
        A = np.asarray(act_batch, dtype=np.int64)
        Adv = np.asarray(adv_batch, dtype=np.float64)
        N = X.shape[0]
        W1, b1 = self.W1.astype(np.float64), self.b1.astype(np.float64)
        W2, b2 = self.W2.astype(np.float64), self.b2.astype(np.float64)

        pre_h = X @ W1 + b1
        H_act = np.tanh(pre_h)
        Z = H_act @ W2 + b2
        Z_shift = Z - np.max(Z, axis=1, keepdims=True)
        expZ = np.exp(Z_shift)
        P = expZ / np.sum(expZ, axis=1, keepdims=True)
        logP = np.log(np.clip(P, 1e-12, 1.0))

        pg_loss = -np.mean(logP[np.arange(N), A] * Adv)
        Ent = -np.sum(P * logP, axis=1)
        mean_ent = float(np.mean(Ent))
        total_loss = float(pg_loss - ent_coef * mean_ent)

        dZ = P * Adv[:, None]
        dZ[np.arange(N), A] -= Adv
        dZ /= N
        if ent_coef != 0.0:
            dZ += (ent_coef / N) * P * (logP + Ent[:, None])

        dW2 = H_act.T @ dZ
        db2 = np.sum(dZ, axis=0)
        dH = dZ @ W2.T
        dpre_h = dH * (1.0 - H_act * H_act)
        dW1 = X.T @ dpre_h
        db1 = np.sum(dpre_h, axis=0)

        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()]).astype(np.float64)
        return grad, total_loss, mean_ent, P.astype(np.float64)

    def ppo_clipped_grad_and_loss(
        self,
        obs_batch,
        act_batch,
        adv_batch,
        old_logp_batch,
        clip_eps: float = 0.2,
        ent_coef: float = 0.01,
    ):
        X = np.asarray(obs_batch, dtype=np.float64)
        A = np.asarray(act_batch, dtype=np.int64)
        Adv = np.asarray(adv_batch, dtype=np.float64)
        old_lp = np.asarray(old_logp_batch, dtype=np.float64)
        N = X.shape[0]
        W1, b1 = self.W1.astype(np.float64), self.b1.astype(np.float64)
        W2, b2 = self.W2.astype(np.float64), self.b2.astype(np.float64)

        H_act = np.tanh(X @ W1 + b1)
        Z = H_act @ W2 + b2
        Z_shift = Z - np.max(Z, axis=1, keepdims=True)
        expZ = np.exp(Z_shift)
        P = expZ / np.sum(expZ, axis=1, keepdims=True)
        logP = np.log(np.clip(P, 1e-12, 1.0))

        lp_a = logP[np.arange(N), A]
        ratio = np.exp(np.clip(lp_a - old_lp, -10.0, 10.0))
        clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        surr1 = ratio * Adv
        surr2 = clipped * Adv
        use_unclipped = (surr1 <= surr2).astype(np.float64)
        loss_surr = -np.mean(np.minimum(surr1, surr2))
        Ent = -np.sum(P * logP, axis=1)
        total_loss = float(loss_surr - ent_coef * np.mean(Ent))

        eff_w = use_unclipped * ratio * Adv
        dZ = P * eff_w[:, None]
        dZ[np.arange(N), A] -= eff_w
        dZ /= N
        if ent_coef != 0.0:
            dZ += (ent_coef / N) * P * (logP + Ent[:, None])

        dW2 = H_act.T @ dZ
        db2 = np.sum(dZ, axis=0)
        dH = dZ @ W2.T
        dpre_h = dH * (1.0 - H_act * H_act)
        dW1 = X.T @ dpre_h
        db1 = np.sum(dpre_h, axis=0)
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()]).astype(np.float64)
        return grad, total_loss


class PrivateMLPCritic:
    """Decoupled RL value network V_phi(s), strictly excluded from shared theta."""
    def __init__(self, obs_dim: int, hidden_dim: int = 24, lr: float = 5e-3, rng: np.random.Generator = None):
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        if rng is None:
            rng = np.random.default_rng(1)
        s1 = np.sqrt(2.0 / max(obs_dim + hidden_dim, 1))
        s2 = np.sqrt(1.0 / max(hidden_dim, 1)) * 0.5
        self.W1 = rng.normal(0.0, s1, size=(obs_dim, hidden_dim)).astype(np.float64)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, s2, size=(hidden_dim, 1)).astype(np.float64)
        self.b2 = np.zeros(1, dtype=np.float64)
        self.opt = NumpyAdam(self.param_dim, lr=lr)

    @property
    def param_dim(self) -> int:
        return (self.obs_dim + 1) * self.hidden_dim + self.hidden_dim + 1

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([
            self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()
        ]).astype(np.float64)

    def set_flat_params(self, phi: np.ndarray) -> None:
        t = np.asarray(phi, dtype=np.float64)
        idx = 0
        n1 = self.obs_dim * self.hidden_dim
        self.W1 = t[idx:idx + n1].reshape(self.obs_dim, self.hidden_dim).copy(); idx += n1
        self.b1 = t[idx:idx + self.hidden_dim].copy(); idx += self.hidden_dim
        self.W2 = t[idx:idx + self.hidden_dim].reshape(self.hidden_dim, 1).copy(); idx += self.hidden_dim
        self.b2 = t[idx:idx + 1].copy()

    def predict(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        single = (x.ndim == 1)
        if single:
            x = x[None, :]
        h = np.tanh(x @ self.W1 + self.b1)
        v = (h @ self.W2 + self.b2).ravel()
        return float(v[0]) if single else v

    def huber_grad_and_loss(self, obs_batch: np.ndarray, targets: np.ndarray, delta: float = 1.0):
        X = np.asarray(obs_batch, dtype=np.float64)
        Y = np.asarray(targets, dtype=np.float64).reshape(-1, 1)
        N = X.shape[0]
        W1, b1 = self.W1.astype(np.float64), self.b1.astype(np.float64)
        W2, b2 = self.W2.astype(np.float64), self.b2.astype(np.float64)

        H_act = np.tanh(X @ W1 + b1)
        V = H_act @ W2 + b2
        err = V - Y
        abs_err = np.abs(err)
        quad = abs_err <= delta
        loss = float(np.mean(np.where(quad, 0.5 * err * err, delta * (abs_err - 0.5 * delta))))
        dV = np.where(quad, err, delta * np.sign(err)) / N

        dW2 = H_act.T @ dV
        db2 = np.sum(dV, axis=0)
        dH = dV @ W2.T
        dpre_h = dH * (1.0 - H_act * H_act)
        dW1 = X.T @ dpre_h
        db1 = np.sum(dpre_h, axis=0)
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()]).astype(np.float64)
        return grad, loss

    def update(self, obs_batch: np.ndarray, targets: np.ndarray, n_steps: int = 2, grad_clip: float = 1.0) -> float:
        last_loss = 0.0
        for _ in range(n_steps):
            grad, last_loss = self.huber_grad_and_loss(obs_batch, targets)
            step = self.opt.compute_step(grad, grad_clip=grad_clip)
            self.set_flat_params(self.get_flat_params() - step)
        return last_loss

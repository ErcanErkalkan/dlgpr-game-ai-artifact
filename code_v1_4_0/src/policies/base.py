from abc import ABC, abstractmethod
import numpy as np

class PolicyInterface(ABC):
    def __init__(self, obs_dim: int, act_dim: int, c_max: float = 5.0):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.c_max = float(c_max)

    @property
    @abstractmethod
    def param_dim(self) -> int:
        pass

    @abstractmethod
    def get_flat_params(self) -> np.ndarray:
        pass

    @abstractmethod
    def set_flat_params(self, theta: np.ndarray) -> None:
        pass

    @abstractmethod
    def logits(self, obs: np.ndarray) -> np.ndarray:
        pass

    def probs(self, obs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        z = self.logits(obs) / max(float(temperature), 1e-6)
        z = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    def act(self, obs: np.ndarray, rng: np.random.Generator, deterministic: bool = False) -> int:
        if deterministic:
            z = self.logits(obs)
            return int(np.argmax(z))
        p = self.probs(obs)
        if p.ndim == 2:
            p = p[0]
        return int(rng.choice(self.act_dim, p=p))

    @abstractmethod
    def policy_grad_and_stats(
        self,
        obs_batch: np.ndarray,
        act_batch: np.ndarray,
        adv_batch: np.ndarray,
        ent_coef: float,
    ):
        """Returns (grad_theta, loss_val, mean_entropy, old_probs)."""
        pass

    def clip_params(self, theta: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(theta, dtype=np.float64), -self.c_max, self.c_max)


class PolicyCodec:
    """Bijective flat-parameter codec ensuring GA, PSO, and RL share exact float32 geometry."""
    @staticmethod
    def flatten(policy: PolicyInterface) -> np.ndarray:
        return policy.get_flat_params().astype(np.float64, copy=True)

    @staticmethod
    def unflatten(policy: PolicyInterface, theta: np.ndarray) -> None:
        policy.set_flat_params(policy.clip_params(theta))

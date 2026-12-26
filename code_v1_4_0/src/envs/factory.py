"""Native environment factory with explicit versioned MiniGrid action maps and independent rollout/step counters (v1.4.0)."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np

from .tactical_envs import (
    TacticalGridTreasureV2,
    TacticalResourceDefenseV2,
    TacticalPursuitEvasionV2,
    MiniGridEmpty5x5Lite,
)


# Farama MiniGrid Actions enum canonical IDs:
# 0=left, 1=right, 2=forward, 3=pickup, 4=drop, 5=toggle, 6=done
MINIGRID_NAV_ACTION_NAMES: Tuple[str, ...] = ("left", "right", "forward")
MINIGRID_DOORKEY_ACTION_NAMES: Tuple[str, ...] = ("left", "right", "forward", "pickup", "toggle")


def resolve_minigrid_action_map(gym_env, is_doorkey: bool) -> Tuple[Tuple[int, ...], str]:
    """Inspect the installed MiniGrid env's native Actions enum and build an explicit versioned action map."""
    unwrapped = gym_env.unwrapped
    actions_enum = getattr(unwrapped, "actions", None)
    names = MINIGRID_DOORKEY_ACTION_NAMES if is_doorkey else MINIGRID_NAV_ACTION_NAMES
    if actions_enum is not None:
        mapped = tuple(int(getattr(actions_enum, name)) for name in names)
    else:
        # Fallback only for unit test receivers that expose no enum: canonical Farama IDs
        canonical = {"left": 0, "right": 1, "forward": 2, "pickup": 3, "drop": 4, "toggle": 5, "done": 6}
        mapped = tuple(canonical[name] for name in names)
    version_tag = "v1.4.0-doorkey-5act:" + ",".join(map(str, mapped)) if is_doorkey else "v1.4.0-nav-3act:" + ",".join(map(str, mapped))
    return mapped, version_tag


class CountingEnvWrapper:
    """Independent counter wrapping any environment to reconcile actual env.reset() / env.step() calls with BudgetLedger."""

    def __init__(self, inner_env):
        self._inner = inner_env
        self.reset_count = 0
        self.step_count_total = 0
        self.early_terminations = 0
        self.truncations = 0

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def set_interval(self, interval_idx: int) -> None:
        if hasattr(self._inner, "set_interval"):
            self._inner.set_interval(interval_idx)

    def reset(self, seed: int = 0):
        self.reset_count += 1
        return self._inner.reset(seed=int(seed))

    def step(self, action: int):
        self.step_count_total += 1
        obs, r, term, trunc, info = self._inner.step(action)
        if term:
            self.early_terminations += 1
        if trunc:
            self.truncations += 1
        return obs, r, term, trunc, info


class MiniGridEgocentricWrapper:
    """Wraps native Gymnasium MiniGrid envs with explicit action mapping and strictly observable egocentric encoding (v1.4.0).

    Strictly uses ONLY obs['image'] (shape 7x7x3: ch0=object_id, ch1=color, ch2=state),
    obs['direction'], and step_count/max_steps. Zero hidden global grid state is ever exposed to the policy.
    """

    def __init__(
        self,
        gym_env,
        action_map: Optional[Sequence[int]] = None,
        action_map_id: Optional[str] = None,
        is_doorkey: bool = False,
        win_threshold: float = 0.65,
    ):
        self.env = gym_env
        self._unwrapped = gym_env.unwrapped
        self.is_doorkey = bool(is_doorkey)
        if action_map is None:
            mapped, tag = resolve_minigrid_action_map(gym_env, is_doorkey=self.is_doorkey)
            self.action_map = mapped
            self.action_map_id = tag
        else:
            self.action_map = tuple(int(a) for a in action_map)
            self.action_map_id = action_map_id or f"v1.4.0-custom:{','.join(map(str, self.action_map))}"

        self.act_dim = len(self.action_map)
        self.obs_dim = 36 if self.is_doorkey else 28
        self.encoder_version = "v1.4.0-doorkey-obs36" if self.is_doorkey else "v1.4.0-nav-obs28"
        self.win_threshold = float(win_threshold)
        self.max_steps = getattr(self._unwrapped, "max_steps", 100)
        self._inv_max_steps = 1.0 / max(float(self.max_steps), 1.0)
        self.is_fallback_mirror = False

        # Episode milestone diagnostics (strictly for logging in info, NEVER fed into policy observation)
        self._ep_picked_key = False
        self._ep_unlocked_door = False
        self._ep_reached_goal = False
        self._prev_door_locked = True

    def _encode(self, obs_dict) -> np.ndarray:
        img = obs_dict["image"]  # (7, 7, 3): ch0=object_id, ch1=color, ch2=state (door: 0=open, 1=closed, 2=locked)
        obj_map = img[:, :, 0]
        state_map = img[:, :, 2]
        direction = int(obs_dict.get("direction", 0))
        patch = obj_map[2:5, 4:7].ravel()  # 9 cells around & ahead of agent (agent at (3,6), front cell at (3,5))

        out = np.zeros(self.obs_dim, dtype=np.float32)
        out[0:18:2] = ((patch == 2) | (patch == 6) | (patch == 9)).astype(np.float32)
        out[1:18:2] = (patch == 8).astype(np.float32)
        if 0 <= direction < 4:
            out[18 + direction] = 1.0
        out[22] = 1.0 if (obj_map == 8).any() else 0.0
        out[23] = 1.0 if (obj_map == 9).any() else 0.0
        out[24] = 1.0 if (obj_map == 6).any() else 0.0
        out[25] = 1.0 if (obj_map == 5).any() else 0.0
        out[26] = 1.0 if (obj_map == 4).any() else 0.0
        out[27] = float(getattr(self._unwrapped, "step_count", 0)) * self._inv_max_steps

        if self.is_doorkey:
            # Strictly observable egocentric features from obs['image'] ONLY:
            # Front cell in MiniGrid 7x7 egocentric view is (3, 5); agent's own cell (carried item) is (3, 6).
            front_obj = int(obj_map[3, 5])
            front_state = int(state_map[3, 5])
            agent_cell_obj = int(obj_map[3, 6])

            # 28: carrying key (visible at agent's cell (3,6) in MiniGrid obs['image'])
            out[28] = 1.0 if agent_cell_obj == 5 else 0.0
            # 29: key directly in front cell (3,5)
            out[29] = 1.0 if front_obj == 5 else 0.0
            # 30: door directly in front cell (3,5) and locked (state==2)
            out[30] = 1.0 if (front_obj == 4 and front_state == 2) else 0.0
            # 31: door directly in front cell (3,5) and closed/unlocked (state==1)
            out[31] = 1.0 if (front_obj == 4 and front_state == 1) else 0.0
            # 32: door directly in front cell (3,5) and open (state==0)
            out[32] = 1.0 if (front_obj == 4 and front_state == 0) else 0.0
            # 33: any visible locked door anywhere in 7x7 view
            door_mask = obj_map == 4
            out[33] = 1.0 if (door_mask & (state_map == 2)).any() else 0.0
            # 34: relative egocentric x-direction to visible key (mean col - 3)/3 (excluding carried cell (3,6))
            key_mask = obj_map == 5
            key_mask[3, 6] = False
            if key_mask.any():
                kx, ky = np.where(key_mask)
                out[34] = float(np.mean(kx) - 3.0) / 3.0
                out[35] = float(6.0 - np.mean(ky)) / 6.0
            elif door_mask.any():
                dx, dy = np.where(door_mask)
                out[34] = float(np.mean(dx) - 3.0) / 3.0
                out[35] = float(6.0 - np.mean(dy)) / 6.0

        return out

    def _update_milestones(self, obs_dict, r: float, term: bool) -> None:
        if not self.is_doorkey:
            return
        # Check carried key from obs_dict (or unwrapped carrying for diagnostics)
        carrying = getattr(self._unwrapped, "carrying", None)
        if carrying is not None and getattr(carrying, "type", "") == "key":
            self._ep_picked_key = True
        elif int(obs_dict["image"][3, 6, 0]) == 5:
            self._ep_picked_key = True

        grid = getattr(self._unwrapped, "grid", None)
        if grid is not None and hasattr(grid, "grid"):
            for cell in grid.grid:
                if cell is not None and getattr(cell, "type", "") == "door":
                    if not getattr(cell, "is_locked", True) or getattr(cell, "is_open", False):
                        self._ep_unlocked_door = True
        if term and r > 0.0:
            self._ep_reached_goal = True

    def reset(self, seed: int = 0):
        obs, info = self.env.reset(seed=int(seed))
        self._ep_picked_key = False
        self._ep_unlocked_door = False
        self._ep_reached_goal = False
        self._last_raw_obs = obs
        return self._encode(obs), dict(info) if isinstance(info, dict) else {}

    def step(self, action: int):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Action must be an integer index in [0, {self.act_dim - 1}], got {action!r}")
        a_idx = int(action)
        if a_idx < 0 or a_idx >= self.act_dim:
            raise ValueError(f"Invalid action index {a_idx} for act_dim={self.act_dim} ({self.action_map_id})")
        native_action = self.action_map[a_idx]
        obs, r, term, trunc, info = self.env.step(int(native_action))
        self._last_raw_obs = obs
        self._update_milestones(obs, float(r), bool(term))
        out_info = dict(info) if isinstance(info, dict) else {}
        if self.is_doorkey:
            out_info["picked_key"] = bool(self._ep_picked_key)
            out_info["unlocked_door"] = bool(self._ep_unlocked_door)
            out_info["reached_goal"] = bool(self._ep_reached_goal)
            out_info["timeout"] = bool(trunc and not term)
        return self._encode(obs), float(r), bool(term), bool(trunc), out_info


class GymnasiumControlWrapper:
    def __init__(self, gym_env, win_threshold: float, env_id: str = ""):
        self.env = gym_env
        self.obs_dim = int(gym_env.observation_space.shape[0])
        self.act_dim = int(gym_env.action_space.n)
        self.action_map = tuple(range(self.act_dim))
        self.action_map_id = f"v1.4.0-gym:{env_id}:{self.act_dim}"
        self.encoder_version = "v1.4.0-gym-raw"
        self.win_threshold = float(win_threshold)
        self.max_steps = getattr(gym_env.spec, "max_episode_steps", 500) or 500
        self.is_fallback_mirror = False

    def reset(self, seed: int = 0):
        obs, info = self.env.reset(seed=int(seed))
        return np.asarray(obs, dtype=np.float32), dict(info) if isinstance(info, dict) else {}

    def step(self, action: int):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Action must be integer in [0, {self.act_dim - 1}], got {action!r}")
        a = int(action)
        if a < 0 or a >= self.act_dim:
            raise ValueError(f"Invalid action {a} for act_dim={self.act_dim}")
        obs, r, term, trunc, info = self.env.step(a)
        return np.asarray(obs, dtype=np.float32), float(r), bool(term), bool(trunc), dict(info) if isinstance(info, dict) else {}


ENV_THRESHOLDS = {
    "MiniGrid-Empty-5x5-v0": 0.70,
    "MiniGrid-LavaGapS5-v0": 0.65,
    "MiniGrid-Dynamic-Obstacles-5x5-v0": 0.60,
    "MiniGrid-DoorKey-5x5-v0": 0.50,
    "CartPole-v1": 450.0,
    "Acrobot-v1": -110.0,
    "LunarLander-v3": 150.0,
    "MountainCar-v0": -150.0,
    "Tactical-Grid-Treasure-v2": 0.65,
    "Tactical-Resource-Defense-v2": 0.50,
    "Tactical-Pursuit-Evasion-v2": 0.60,
    "Tactical-Pursuit-Evasion-v2-Stationary": 0.60,
    "MiniGrid-Empty-5x5-Lite": 0.70,
}


def make_env(env_id: str, allow_lite_fallback: bool = False, counting: bool = False):
    """Build native benchmark environment. Silent Lite/fallback is strictly disallowed unless explicitly requested."""
    if allow_lite_fallback:
        raise RuntimeError(
            "Silent Lite/fallback environments are forbidden in v1.4.0 experiments. "
            "Install native gymnasium[box2d] and minigrid."
        )

    env = None
    if env_id == "Tactical-Grid-Treasure-v2":
        env = TacticalGridTreasureV2()
    elif env_id == "Tactical-Resource-Defense-v2":
        env = TacticalResourceDefenseV2()
    elif env_id == "Tactical-Pursuit-Evasion-v2":
        env = TacticalPursuitEvasionV2(stationary_opponent=False)
    elif env_id == "Tactical-Pursuit-Evasion-v2-Stationary":
        env = TacticalPursuitEvasionV2(stationary_opponent=True)
    elif env_id == "MiniGrid-Empty-5x5-Lite":
        raise RuntimeError("MiniGrid-Empty-5x5-Lite is disabled in v1.4.0; use native MiniGrid-Empty-5x5-v0.")
    elif env_id.startswith("MiniGrid-"):
        try:
            import gymnasium as gym
            import minigrid  # noqa: F401
            raw = gym.make(env_id, disable_env_checker=True)
            is_dk = "DoorKey" in env_id
            env = MiniGridEgocentricWrapper(
                raw,
                is_doorkey=is_dk,
                win_threshold=ENV_THRESHOLDS.get(env_id, 0.6),
            )
        except Exception as exc:
            raise RuntimeError(
                f"Native MiniGrid/Gymnasium required for {env_id}. Install locked dependencies."
            ) from exc
    else:
        try:
            import gymnasium as gym
            raw = gym.make(env_id, disable_env_checker=True)
            env = GymnasiumControlWrapper(raw, win_threshold=ENV_THRESHOLDS.get(env_id, 0.0), env_id=env_id)
        except Exception as exc:
            raise RuntimeError(
                f"Native Gymnasium/Box2D required for {env_id}. Install locked dependencies."
            ) from exc

    return CountingEnvWrapper(env) if counting else env

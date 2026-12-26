"""Tactical Tier-C benchmark environments (v1.4.0: exact 10-interval regime schedule (tau-1)//10 % 2)."""
import math
import numpy as np


class TacticalGridTreasureV2:
    """Tier C-7: Multi-target grid collection under moving patroller pressure (d_s=12, |A|=5)."""
    def __init__(self, grid_size: int = 7, max_steps: int = 120):
        self.grid_size = int(grid_size)
        self.max_steps = int(max_steps)
        self.obs_dim = 12
        self.act_dim = 5  # stay, up, down, left, right
        self.action_map = (0, 1, 2, 3, 4)
        self.action_map_id = "v1.4.0-tactical-treasure-5act"
        self.encoder_version = "v1.4.0-tactical"
        self.win_threshold = 0.65
        self.opponent_regime = 0
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int = 0):
        self.rng = np.random.default_rng(int(seed))
        self.steps = 0
        self.agent = np.array([0, 0], dtype=np.int32)
        self.patrol = np.array([self.grid_size - 1, self.grid_size - 1], dtype=np.int32)
        self.treasures = []
        while len(self.treasures) < 3:
            p = self.rng.integers(1, self.grid_size, size=2)
            if not any(np.array_equal(p, t) for t in self.treasures):
                self.treasures.append(p.astype(np.int32))
        self.collected = 0
        self.prev_dist = self._nearest_treasure_dist()
        return self._obs(), {}

    def _nearest_treasure_dist(self) -> float:
        if not self.treasures:
            return 0.0
        return float(min(np.sum(np.abs(self.agent - t)) for t in self.treasures))

    def _obs(self) -> np.ndarray:
        g = float(self.grid_size - 1)
        if self.treasures:
            dists = [np.sum(np.abs(self.agent - t)) for t in self.treasures]
            nearest = self.treasures[int(np.argmin(dists))]
            dx_t = (nearest[0] - self.agent[0]) / g
            dy_t = (nearest[1] - self.agent[1]) / g
            d_t = min(dists) / (2.0 * g)
        else:
            dx_t, dy_t, d_t = 0.0, 0.0, 0.0
        dx_p = (self.patrol[0] - self.agent[0]) / g
        dy_p = (self.patrol[1] - self.agent[1]) / g
        d_p = float(np.sum(np.abs(self.patrol - self.agent))) / (2.0 * g)
        return np.array([
            self.agent[0] / g, self.agent[1] / g,
            dx_t, dy_t, d_t,
            dx_p, dy_p, d_p,
            self.collected / 3.0,
            self.steps / float(self.max_steps),
            1.0 if d_p < 0.25 else 0.0,
            float(len(self.treasures)) / 3.0,
        ], dtype=np.float32)

    def step(self, action: int):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Invalid action type: {action!r}")
        a = int(action)
        if a < 0 or a >= self.act_dim:
            raise ValueError(f"Invalid action {a} for act_dim={self.act_dim}")
        moves = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        dx, dy = moves[a]
        self.agent[0] = int(np.clip(self.agent[0] + dx, 0, self.grid_size - 1))
        self.agent[1] = int(np.clip(self.agent[1] + dy, 0, self.grid_size - 1))
        self.steps += 1

        if self.rng.random() < 0.55:
            diff = self.agent - self.patrol
            if abs(diff[0]) >= abs(diff[1]) and diff[0] != 0:
                self.patrol[0] += int(np.sign(diff[0]))
            elif diff[1] != 0:
                self.patrol[1] += int(np.sign(diff[1]))
        else:
            pm = moves[int(self.rng.integers(1, 5))]
            self.patrol[0] = int(np.clip(self.patrol[0] + pm[0], 0, self.grid_size - 1))
            self.patrol[1] = int(np.clip(self.patrol[1] + pm[1], 0, self.grid_size - 1))

        reward = -0.004
        terminated = False
        caught = False

        remaining = []
        picked = False
        for t in self.treasures:
            if np.array_equal(self.agent, t):
                picked = True
                self.collected += 1
                reward += 0.35
            else:
                remaining.append(t)
        self.treasures = remaining

        if not picked:
            cur_d = self._nearest_treasure_dist()
            reward += 0.015 * (self.prev_dist - cur_d)
            self.prev_dist = cur_d
        else:
            self.prev_dist = self._nearest_treasure_dist()

        if np.array_equal(self.agent, self.patrol):
            reward -= 0.45
            terminated = True
            caught = True
        elif len(self.treasures) == 0:
            reward += 0.25
            terminated = True

        truncated = (self.steps >= self.max_steps) and not terminated
        win = (self.collected >= 2) and (not caught)
        return self._obs(), float(reward), terminated, truncated, {"win": win, "collected": self.collected}


class TacticalResourceDefenseV2:
    """Tier C-8: Calibrated multi-lane wave defense (d_s=14, |A|=4)."""
    def __init__(self, max_steps: int = 150):
        self.max_steps = int(max_steps)
        self.obs_dim = 14
        self.act_dim = 4
        self.action_map = (0, 1, 2, 3)
        self.action_map_id = "v1.4.0-tactical-defense-4act"
        self.encoder_version = "v1.4.0-tactical"
        self.win_threshold = 0.50
        self.opponent_regime = 0
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int = 0):
        self.rng = np.random.default_rng(int(seed))
        self.steps = 0
        self.base_hp = 100.0
        self.energy = 30.0
        self.threats = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.shields = np.array([2.0, 2.0, 2.0], dtype=np.float32)
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        max_lane = np.zeros(3, dtype=np.float32)
        max_lane[int(np.argmax(self.threats - self.shields))] = 1.0
        return np.array([
            self.base_hp / 100.0,
            self.energy / 50.0,
            self.threats[0] / 12.0, self.threats[1] / 12.0, self.threats[2] / 12.0,
            self.shields[0] / 12.0, self.shields[1] / 12.0, self.shields[2] / 12.0,
            (self.threats[0] - self.shields[0]) / 12.0,
            (self.threats[1] - self.shields[1]) / 12.0,
            (self.threats[2] - self.shields[2]) / 12.0,
            max_lane[0], max_lane[1], max_lane[2],
        ], dtype=np.float32)

    def step(self, action: int):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Invalid action type: {action!r}")
        a = int(action)
        if a < 0 or a >= self.act_dim:
            raise ValueError(f"Invalid action {a} for act_dim={self.act_dim}")
        self.steps += 1
        reward = 0.0
        if a < 3:
            if self.energy >= 4.0:
                self.energy -= 4.0
                self.shields[a] = min(12.0, self.shields[a] + 3.4)
                suppressed = min(self.threats[a], 2.2)
                self.threats[a] -= suppressed
                reward += 0.008 * suppressed
        else:
            self.energy = min(50.0, self.energy + 10.0)
            self.base_hp = min(100.0, self.base_hp + 2.5)
            reward += 0.003

        self.energy = min(50.0, self.energy + 2.2)
        self.shields = np.maximum(0.0, self.shields - 0.45)

        wave_scale = 1.0 + 0.55 * (self.steps / float(self.max_steps))
        spawn_lane = int(self.rng.integers(0, 3))
        self.threats[spawn_lane] += float(self.rng.uniform(0.9, 1.8) * wave_scale)

        breach = np.maximum(0.0, self.threats - self.shields)
        dmg = float(np.sum(breach) * 0.42)
        self.base_hp = max(0.0, self.base_hp - dmg)
        reward += 0.005 - 0.012 * dmg

        terminated = (self.base_hp <= 0.0)
        truncated = (self.steps >= self.max_steps) and not terminated
        if truncated and self.base_hp > 0.0:
            reward += 0.50 * (self.base_hp / 100.0)
        win = bool(truncated and self.base_hp > 0.0)
        return self._obs(), float(reward), terminated, truncated, {"win": win, "base_hp": self.base_hp}


def pursuit_regime_for_interval(interval_idx: int, stationary_opponent: bool = False) -> int:
    """Versioned v1.4.0 1-based regime schedule: 1..10 -> 0, 11..20 -> 1, 21..30 -> 0, ..."""
    if stationary_opponent:
        return 0
    tau = max(1, int(interval_idx))
    return ((tau - 1) // 10) % 2


class TacticalPursuitEvasionV2:
    """Tier C-9: Pursuit-evasion with exact 10-interval opponent regime switching ((tau-1)//10 % 2, v1.4.0)."""
    def __init__(self, arena: float = 10.0, max_steps: int = 120, stationary_opponent: bool = False):
        self.arena = float(arena)
        self.max_steps = int(max_steps)
        self.obs_dim = 10
        self.act_dim = 5
        self.action_map = (0, 1, 2, 3, 4)
        self.action_map_id = "v1.4.0-tactical-pursuit-5act"
        self.encoder_version = "v1.4.0-tactical"
        self.regime_schedule_version = "v1.4.0-exact10"
        self.win_threshold = 0.60
        self.stationary_opponent = bool(stationary_opponent)
        self.opponent_regime = 0  # 0: direct chase, 1: flanking intercept
        self.rng = np.random.default_rng(0)

    def set_interval(self, interval_idx: int) -> None:
        self.opponent_regime = pursuit_regime_for_interval(interval_idx, self.stationary_opponent)

    def reset(self, seed: int = 0):
        self.rng = np.random.default_rng(int(seed))
        self.steps = 0
        self.pos = np.array([2.0, 2.0], dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.enemy = np.array([8.0, 8.0], dtype=np.float32)
        self.goal = self.rng.uniform(1.0, self.arena - 1.0, size=2).astype(np.float32)
        self.score_hits = 0
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        inv_a = 1.0 / self.arena
        dg0 = (float(self.goal[0]) - float(self.pos[0])) * inv_a
        dg1 = (float(self.goal[1]) - float(self.pos[1])) * inv_a
        de0 = (float(self.enemy[0]) - float(self.pos[0])) * inv_a
        de1 = (float(self.enemy[1]) - float(self.pos[1])) * inv_a
        return np.array([
            float(self.pos[0]) * inv_a, float(self.pos[1]) * inv_a,
            dg0, dg1, math.hypot(dg0, dg1),
            de0, de1, math.hypot(de0, de1),
            float(self.opponent_regime),
            self.steps / float(self.max_steps),
        ], dtype=np.float32)

    def step(self, action: int):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Invalid action type: {action!r}")
        a_idx = int(action)
        if a_idx < 0 or a_idx >= self.act_dim:
            raise ValueError(f"Invalid action {a_idx} for act_dim={self.act_dim}")
        dirs = ((0.0, 0.0), (0.0, 0.75), (0.0, -0.75), (-0.75, 0.0), (0.75, 0.0))
        mx, my = dirs[a_idx]
        vx = 0.3 * float(self.vel[0]) + 0.7 * mx
        vy = 0.3 * float(self.vel[1]) + 0.7 * my
        self.vel[0] = vx
        self.vel[1] = vy
        px = float(self.pos[0]) + vx
        py = float(self.pos[1]) + vy
        a = self.arena
        px = 0.0 if px < 0.0 else (a if px > a else px)
        py = 0.0 if py < 0.0 else (a if py > a else py)
        self.pos[0] = px
        self.pos[1] = py
        self.steps += 1

        ex, ey = float(self.enemy[0]), float(self.enemy[1])
        gx, gy = float(self.goal[0]), float(self.goal[1])
        if self.opponent_regime == 0:
            vecx, vecy = px - ex, py - ey
        else:
            vecx = 0.6 * px + 0.4 * gx - ex
            vecy = 0.6 * py + 0.4 * gy - ey
        nrm = math.hypot(vecx, vecy) + 1e-6
        ex = ex + (vecx / nrm) * 0.48
        ey = ey + (vecy / nrm) * 0.48
        ex = 0.0 if ex < 0.0 else (a if ex > a else ex)
        ey = 0.0 if ey < 0.0 else (a if ey > a else ey)
        self.enemy[0] = ex
        self.enemy[1] = ey

        dist_g = math.hypot(gx - px, gy - py)
        dist_e = math.hypot(ex - px, ey - py)
        reward = 0.004 * (1.0 - dist_g / a) - 0.002

        terminated = False
        caught = False
        if dist_g < 1.0:
            reward += 0.35
            self.score_hits += 1
            self.goal = self.rng.uniform(1.0, a - 1.0, size=2).astype(np.float32)
        if dist_e < 0.75:
            reward -= 0.45
            terminated = True
            caught = True

        truncated = (self.steps >= self.max_steps) and not terminated
        win = (self.score_hits >= 2) and (not caught)
        return self._obs(), float(reward), terminated, truncated, {"win": win, "hits": self.score_hits}


class MiniGridEmpty5x5Lite:
    """Retained ONLY for historical reference; disabled in make_env for v1.4.0."""
    def __init__(self, max_steps: int = 100):
        self.size = 5
        self.max_steps = int(max_steps)
        self.obs_dim = 28
        self.act_dim = 3
        self.win_threshold = 0.70
        self.is_fallback_mirror = True

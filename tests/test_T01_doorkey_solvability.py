"""T01: Native MiniGrid-DoorKey-5x5-v0 solvability, action mapping, obs-only encoder, and negative R2 check."""
from collections import deque
import pathlib
import sys
import numpy as np
import pytest

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "code_v1_4_0"
sys.path.insert(0, str(CODE_ROOT))

from src.envs.factory import make_env, MiniGridEgocentricWrapper


def _bfs_solve_doorkey_via_wrapper(wrapper: MiniGridEgocentricWrapper, seed: int):
    """Test-only BFS planner that executes EVERY step strictly through wrapper.step(a) for a in {0..4}.
    Used ONLY as a positive environment solvability control (never in training, baselines, or observations).
    """
    obs, _ = wrapper.reset(seed=seed)
    u = wrapper._unwrapped
    w, h = u.width, u.height

    # Locate key, door, goal from test oracle grid (test-only positive control)
    key_pos = door_pos = goal_pos = None
    for x in range(w):
        for y in range(h):
            c = u.grid.get(x, y)
            if c is None:
                continue
            if c.type == "key":
                key_pos = (x, y)
            elif c.type == "door":
                door_pos = (x, y)
            elif c.type == "goal":
                goal_pos = (x, y)
    assert key_pos and door_pos and goal_pos

    # BFS on state (x, y, dir, has_key, door_open) using ONLY wrapper action indices 0..4
    # 0=left, 1=right, 2=forward, 3=pickup, 4=toggle
    dir_vec = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    walls = set()
    for x in range(w):
        for y in range(h):
            c = u.grid.get(x, y)
            if c is not None and c.type == "wall":
                walls.add((x, y))

    start = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir), False, False)
    q = deque([(start, [])])
    visited = {start}
    plan = None

    while q:
        (x, y, d, has_key, door_open), path = q.popleft()
        if (x, y) == goal_pos:
            plan = path
            break
        fx, fy = x + dir_vec[d][0], y + dir_vec[d][1]

        # 0: left, 1: right
        for a, nd in ((0, (d - 1) % 4), (1, (d + 1) % 4)):
            st = (x, y, nd, has_key, door_open)
            if st not in visited:
                visited.add(st)
                q.append((st, path + [a]))
        # 2: forward
        if (fx, fy) not in walls:
            blocked_by_door = ((fx, fy) == door_pos) and (not door_open)
            blocked_by_key = ((fx, fy) == key_pos) and (not has_key)
            if not blocked_by_door and not blocked_by_key:
                st = (fx, fy, d, has_key, door_open)
                if st not in visited:
                    visited.add(st)
                    q.append((st, path + [2]))
        # 3: pickup
        if (fx, fy) == key_pos and not has_key:
            st = (x, y, d, True, door_open)
            if st not in visited:
                visited.add(st)
                q.append((st, path + [3]))
        # 4: toggle (opens locked door when carrying key)
        if (fx, fy) == door_pos and has_key and not door_open:
            st = (x, y, d, has_key, True)
            if st not in visited:
                visited.add(st)
                q.append((st, path + [4]))

    assert plan is not None, f"No valid BFS plan found on DoorKey seed={seed}"

    total_r = 0.0
    term = trunc = False
    last_info = {}
    for a in plan:
        obs, r, term, trunc, last_info = wrapper.step(a)
        total_r += r
        if term or trunc:
            break
    return total_r, term, trunc, last_info, len(plan)


def test_t01_native_doorkey_positive_control_10_maps():
    env = make_env("MiniGrid-DoorKey-5x5-v0")
    assert env.action_map == (0, 1, 2, 3, 5)
    assert env.act_dim == 5
    for seed in range(10):
        ret, term, trunc, info, steps = _bfs_solve_doorkey_via_wrapper(env, seed=seed)
        assert ret > 0.0, f"Seed {seed}: expected positive reward, got {ret}"
        assert term is True and trunc is False, f"Seed {seed}: expected terminated=True, truncated=False"
        assert info["picked_key"] is True
        assert info["unlocked_door"] is True
        assert info["reached_goal"] is True
        assert info["timeout"] is False


def test_t01_negative_r2_passthrough_cannot_unlock():
    import gymnasium as gym
    import minigrid  # noqa: F401

    raw = gym.make("MiniGrid-DoorKey-5x5-v0", disable_env_checker=True)
    # Historical R2 broken mapping: 0..4 omits toggle=5!
    broken_wrapper = MiniGridEgocentricWrapper(raw, action_map=(0, 1, 2, 3, 4), is_doorkey=True)
    assert 5 not in broken_wrapper.action_map
    # Execute the exact plan that solves seed=0 on the broken wrapper: toggle (idx 4) maps to drop (4)!
    good_env = make_env("MiniGrid-DoorKey-5x5-v0")
    ret_good, term_good, _, info_good, _ = _bfs_solve_doorkey_via_wrapper(good_env, seed=0)
    assert ret_good > 0.0 and term_good and info_good["unlocked_door"]

    ret_bad, term_bad, _, info_bad, _ = _bfs_solve_doorkey_via_wrapper(broken_wrapper, seed=0)
    assert ret_bad == 0.0 and not term_bad and not info_bad["unlocked_door"]


def test_t01_invalid_action_rejected_and_other_minigrid_sets():
    dk = make_env("MiniGrid-DoorKey-5x5-v0")
    dk.reset(seed=0)
    for bad in (-1, 5, 6, True, 1.5, "2"):
        with pytest.raises(ValueError):
            dk.step(bad)

    for eid in ("MiniGrid-Empty-5x5-v0", "MiniGrid-LavaGapS5-v0", "MiniGrid-Dynamic-Obstacles-5x5-v0"):
        e = make_env(eid)
        assert e.action_map == (0, 1, 2)
        assert e.act_dim == 3
        obs, _ = e.reset(seed=0)
        assert obs.shape == (28,)
        with pytest.raises(ValueError):
            e.step(3)


def test_t01_encoder_strictly_obs_only_no_hidden_state_and_no_lite_fallback():
    dk = make_env("MiniGrid-DoorKey-5x5-v0")
    obs_vec1, _ = dk.reset(seed=3)
    raw_obs = dk._last_raw_obs
    # Encoder must depend ONLY on obs['image'], obs['direction'], and step_count
    enc_direct = dk._encode(raw_obs)
    np.testing.assert_array_equal(obs_vec1, enc_direct)
    # Mutating hidden unwrapped grid objects without changing raw_obs must NOT change _encode(raw_obs)
    u = dk._unwrapped
    orig_carrying = u.carrying
    u.carrying = None
    enc_after = dk._encode(raw_obs)
    u.carrying = orig_carrying
    np.testing.assert_array_equal(enc_direct, enc_after)

    # Silent Lite fallback must be forbidden
    with pytest.raises(RuntimeError):
        make_env("MiniGrid-Empty-5x5-v0", allow_lite_fallback=True)
    with pytest.raises(RuntimeError):
        make_env("MiniGrid-Empty-5x5-Lite")

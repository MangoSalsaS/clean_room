from __future__ import annotations

import os

import numpy as np
import pytest

from clean_room_env.env import AsyncCleanRoomEnv

URL = os.environ.get("SIM_URL", "http://localhost:5173")

BLOCKED = (
    {(x, z) for x in range(1, 5) for z in range(0, 3)}
    | {(x, z) for x in range(2, 7) for z in range(7, 9)}
    | {(x, z) for x in range(10, 12) for z in range(1, 5)}
)
ACCESS = {(9, z) for z in range(1, 5)}
MAPPING = {
    "headwear": "top_left",
    "innerwear": "top_right",
    "tops": "middle",
    "bottoms": "bottom",
}


DELTAS = [((0, -1), "north"), ((1, 0), "east"), ((0, 1), "south"), ((-1, 0), "west")]
HEADING_DELTA = {name: delta for delta, name in DELTAS}
ORDER = ("north", "east", "south", "west")
DRESSER_FOOTPRINT = {(x, z) for x in range(10, 12) for z in range(1, 5)}
SLOT_CELL = {
    "bed_south_b": {"x": 2, "z": 2},
    "bed_east_b": {"x": 4, "z": 1},
    "couch_a": {"x": 3, "z": 7},
    "couch_c": {"x": 5, "z": 7},
}


def _walkable(cell: tuple[int, int]) -> bool:
    x, z = cell
    return 0 <= x < 12 and 0 <= z < 10 and cell not in BLOCKED


def _path_length(start: tuple[int, int], goal: tuple[int, int]) -> int | None:
    if start == goal:
        return 0
    if not _walkable(goal):
        return None
    queue = [start]
    dist = {start: 0}
    while queue:
        cur = queue.pop(0)
        if cur == goal:
            return dist[cur]
        x, z = cur
        for (dx, dz), _name in DELTAS:
            nxt = (x + dx, z + dz)
            if nxt in dist or not _walkable(nxt):
                continue
            dist[nxt] = dist[cur] + 1
            queue.append(nxt)
    return None


def _first_move(src: dict, dest: dict) -> dict | None:
    start = (src["x"], src["z"])
    goal = (dest["x"], dest["z"])
    if start == goal:
        return None
    queue = [start]
    came: dict[tuple[int, int], tuple[tuple[int, int], str] | None] = {start: None}
    while queue:
        cur = queue.pop(0)
        if cur == goal:
            break
        for (dx, dz), name in DELTAS:
            nxt = (cur[0] + dx, cur[1] + dz)
            if nxt in came or not _walkable(nxt):
                continue
            came[nxt] = (cur, name)
            queue.append(nxt)
    if goal not in came:
        raise RuntimeError(f"no path {start} -> {goal}")
    cursor = goal
    last = came[cursor]
    while last is not None and last[0] != start:
        cursor = last[0]
        last = came[cursor]
    assert last is not None
    return {"type": "move", "direction": last[1]}


def _heading_from_to(origin: dict, dest: dict) -> str | None:
    dx = dest["x"] - origin["x"]
    dz = dest["z"] - origin["z"]
    for name, (hx, hz) in HEADING_DELTA.items():
        if (hx, hz) == (dx, dz):
            return name
    return None


def _turn_toward(current: str, desired: str) -> dict:
    ci = ORDER.index(current)
    di = ORDER.index(desired)
    right = (di - ci) % 4
    if right in (1, 2):
        return {"type": "turn", "direction": "right"}
    return {"type": "turn", "direction": "left"}


def _approach(robot: dict, stand: dict, heading: str) -> dict:
    cell = robot["cell"]
    if cell["x"] != stand["x"] or cell["z"] != stand["z"]:
        return _first_move(cell, stand)
    if robot["heading"] != heading:
        return _turn_toward(robot["heading"], heading)
    return {"type": "pickup"}


def _floor_pose(from_cell: dict, garment: dict) -> tuple[dict, str] | None:
    origin = (from_cell["x"], from_cell["z"])
    best: tuple[int, dict, str] | None = None
    for (dx, dz), _name in DELTAS:
        neighbor = {"x": garment["x"] + dx, "z": garment["z"] + dz}
        dist = _path_length(origin, (neighbor["x"], neighbor["z"]))
        if dist is None:
            continue
        heading = _heading_from_to(neighbor, garment)
        if heading is None:
            continue
        if best is None or dist < best[0]:
            best = (dist, neighbor, heading)
    if best is None:
        return None
    return best[1], best[2]


def _next_oracle(state: dict) -> dict | None:
    robot = state["robot"]
    garments = state["garments"]
    drawers = state["drawers"]
    open_id = next((d["id"] for d in drawers.values() if d["open"]), None)
    cell = robot["cell"]
    at_access = (cell["x"], cell["z"]) in ACCESS
    nearest_access = min(({"x": x, "z": z} for x, z in ACCESS), key=lambda c: abs(c["x"] - cell["x"]) + abs(c["z"] - cell["z"]))

    held = robot["heldItemId"]
    if held:
        needed = MAPPING[garments[held]["category"]]
        if not at_access:
            return _first_move(cell, nearest_access)
        if open_id == needed:
            return {"type": "drop"}
        if open_id:
            return {"type": "close_drawer"}
        return {"type": "open_drawer", "drawer": needed}

    remaining = []
    for g in garments.values():
        loc = g["location"]
        correct = loc["kind"] == "drawer" and loc.get("drawer") == MAPPING[g["category"]]
        if not correct:
            remaining.append(g)
    remaining.sort(key=lambda g: g["id"])
    if not remaining:
        if open_id:
            if not at_access:
                return _first_move(cell, nearest_access)
            return {"type": "close_drawer"}
        return None

    target = remaining[0]
    loc = target["location"]
    if loc["kind"] == "drawer":
        if not at_access:
            return _first_move(cell, nearest_access)
        if open_id == loc["drawer"]:
            ahead = HEADING_DELTA[robot["heading"]]
            front = (cell["x"] + ahead[0], cell["z"] + ahead[1])
            if front not in DRESSER_FOOTPRINT:
                for name, delta in HEADING_DELTA.items():
                    if (cell["x"] + delta[0], cell["z"] + delta[1]) in DRESSER_FOOTPRINT:
                        return _turn_toward(robot["heading"], name)
            return {"type": "pickup"}
        if open_id:
            return {"type": "close_drawer"}
        return {"type": "open_drawer", "drawer": loc["drawer"]}
    if loc["kind"] == "floor":
        pose = _floor_pose(cell, loc["cell"])
        if pose is None:
            return None
        stand, heading = pose
        return _approach(robot, stand, heading)
    slot_cell = SLOT_CELL[loc["slot"]]
    heading = _heading_from_to(loc["pickupCell"], slot_cell)
    assert heading is not None
    return _approach(robot, loc["pickupCell"], heading)


@pytest.mark.skipif(os.environ.get("CLEAN_ROOM_INTEGRATION") != "1", reason="set CLEAN_ROOM_INTEGRATION=1 with npm run dev")
def test_oracle_episode_and_contract():
    import asyncio

    async def run() -> None:
        env = AsyncCleanRoomEnv(url=URL, observation_mode="state", camera="robot")
        try:
            await env.start()
        except Exception as exc:  # noqa: BLE001
            await env.close()
            pytest.skip(f"sim page not reachable at {URL}: {exc}")
        try:
            obs, info = await env.reset(seed=3)
            terminated = False
            truncated = False
            last_reward = 0.0
            for _ in range(400):
                action = _next_oracle(obs)
                if action is None:
                    break
                obs, last_reward, terminated, truncated, info = await env.step(action)
                if terminated or truncated:
                    break
            assert terminated is True
            assert truncated is False
            assert info["progress"]["complete"] is True
            assert last_reward == 1.0
        finally:
            await env.close()

        rgb_env = AsyncCleanRoomEnv(url=URL, observation_mode="rgb", camera="robot")
        await rgb_env.start()
        try:
            rgb_obs, rgb_info = await rgb_env.reset(seed=3)
            assert isinstance(rgb_obs, np.ndarray)
            assert rgb_obs.ndim == 3 and rgb_obs.shape[2] == 3
            assert "state" not in rgb_info
            digest_before = rgb_info["digest"]
            other = await rgb_env.capture_overview()
            digest_after = await rgb_env._session.evaluate("() => window.sim.digest()")
            assert digest_after == digest_before
            assert other.ndim == 3
        finally:
            await rgb_env.close()

    asyncio.run(run())

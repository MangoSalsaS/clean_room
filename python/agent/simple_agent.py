from __future__ import annotations

import argparse
import asyncio
import random
from collections import deque
from typing import Iterable

from clean_room_env.actions import ActionLike, DRAWERS
from clean_room_env.env import AsyncCleanRoomEnv

from .basic_agent import BasicAgent, Info, Observation

Cell = tuple[int, int]

GRID_WIDTH = 12
GRID_DEPTH = 10
CABINET_CELL: Cell = (9, 2)

# Inclusive rectangles matching src/layout/default.ts
BLOCKED_RECTS = (
    (1, 4, 0, 2),  # bed
    (2, 6, 7, 8),  # couch
    (10, 11, 1, 4),  # dresser
)

MOVE_DELTA: dict[str, Cell] = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}

TURN_RIGHT: dict[str, str] = {
    "north": "east",
    "east": "south",
    "south": "west",
    "west": "north",
}


def rect_cells(x0: int, x1: int, z0: int, z1: int) -> set[Cell]:
    return {(x, z) for z in range(z0, z1 + 1) for x in range(x0, x1 + 1)}


def blocked_cells(rects: Iterable[tuple[int, int, int, int]] = BLOCKED_RECTS) -> set[Cell]:
    cells: set[Cell] = set()
    for rect in rects:
        cells |= rect_cells(*rect)
    return cells


def walkable_cells(
    width: int = GRID_WIDTH,
    depth: int = GRID_DEPTH,
    blocked: set[Cell] | None = None,
) -> list[Cell]:
    occupied = blocked if blocked is not None else blocked_cells()
    return [
        (x, z)
        for z in range(depth)
        for x in range(width)
        if (x, z) not in occupied
    ]


def shortest_path(start: Cell, goal: Cell, walkable: set[Cell]) -> list[Cell] | None:
    if start == goal:
        return [start]
    if start not in walkable or goal not in walkable:
        return None
    pending: deque[Cell] = deque([start])
    came_from: dict[Cell, Cell | None] = {start: None}
    while pending:
        current = pending.popleft()
        if current == goal:
            break
        x, z = current
        for dx, dz in MOVE_DELTA.values():
            neighbor = (x + dx, z + dz)
            if neighbor in walkable and neighbor not in came_from:
                came_from[neighbor] = current
                pending.append(neighbor)
    if goal not in came_from:
        return None
    path = [goal]
    cursor: Cell | None = goal
    while cursor != start:
        cursor = came_from[cursor]
        assert cursor is not None
        path.append(cursor)
    path.reverse()
    return path


def direction_between(origin: Cell, dest: Cell) -> str | None:
    dx = dest[0] - origin[0]
    dz = dest[1] - origin[1]
    for name, delta in MOVE_DELTA.items():
        if delta == (dx, dz):
            return name
    return None


class SimpleAgent(BasicAgent):
    """Patrol walkable tiles, scan headings, pick up whatever is ahead, stash in a random drawer."""

    def __init__(self, *, cabinet_cell: Cell = CABINET_CELL, rng: random.Random | None = None) -> None:
        self.cabinet_cell = cabinet_cell
        self.rng = rng or random.Random()
        self.walkable = walkable_cells()
        self.walkable_set = set(self.walkable)
        self.patrol = list(self.walkable)
        self.cell: Cell = (0, 0)
        self.heading = "north"
        self.holding = False
        self.patrol_index = 0
        self._stash_phase: str | None = None
        self._chosen_drawer = DRAWERS[0]
        self._scan_phase = "pickup"
        self._scans_done = 0

    def is_carrying(self) -> bool:
        return self.holding or self._stash_phase is not None

    def _reset_scan(self) -> None:
        self._scan_phase = "pickup"
        self._scans_done = 0

    async def on_reset(self, env: AsyncCleanRoomEnv, observation: Observation, info: Info) -> None:
        robot = observation["robot"] if isinstance(observation, dict) and "robot" in observation else None
        if robot is None:
            robot = (await env.state())["robot"]
        self.cell = (int(robot["cell"]["x"]), int(robot["cell"]["z"]))
        self.heading = str(robot.get("heading", "north"))
        self.holding = robot.get("heldItemId") is not None
        self.patrol_index = 0
        self._stash_phase = "goto" if self.holding else None
        self._chosen_drawer = self.rng.choice(DRAWERS)
        self._reset_scan()

    def explore_action(self, observation: Observation, info: Info) -> ActionLike | None:
        if not self.patrol:
            return None
        target = self.patrol[self.patrol_index]
        move = self._move_toward(target)
        if move is not None:
            return move
        if self._scan_phase == "turn":
            return {"type": "turn", "direction": "right"}
        return {"type": "pickup"}

    def store_action(self, observation: Observation, info: Info) -> ActionLike | None:
        move = self._move_toward(self.cabinet_cell)
        if move is not None:
            return move
        if self._stash_phase in (None, "goto", "open"):
            return {"type": "open_drawer", "drawer": self._chosen_drawer}
        if self._stash_phase == "drop":
            return {"type": "drop"}
        if self._stash_phase in ("close", "close_then_open"):
            return {"type": "close_drawer"}
        return {"type": "open_drawer", "drawer": self._chosen_drawer}

    def on_step(
        self,
        observation: Observation,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Info,
    ) -> None:
        outcome = info.get("outcome") or {}
        action = outcome.get("action") or {}
        accepted = outcome.get("status") == "accepted"
        kind = action.get("type")
        if accepted:
            self._on_accepted(kind, action)
            return
        self._on_rejected(kind, outcome.get("reason"))

    def _on_accepted(self, kind: str | None, action: dict) -> None:
        if kind == "move":
            delta = MOVE_DELTA[action["direction"]]
            self.cell = (self.cell[0] + delta[0], self.cell[1] + delta[1])
            self._reset_scan()
            return
        if kind == "turn":
            if action.get("direction") == "left":
                self.heading = TURN_RIGHT[TURN_RIGHT[TURN_RIGHT[self.heading]]]
            else:
                self.heading = TURN_RIGHT[self.heading]
            self._scan_phase = "pickup"
            return
        if kind == "pickup":
            self.holding = True
            self._stash_phase = "goto"
            self._chosen_drawer = self.rng.choice(DRAWERS)
            self._reset_scan()
            return
        if kind == "open_drawer":
            self._stash_phase = "drop"
            return
        if kind == "drop":
            self.holding = False
            self._stash_phase = "close"
            self._reset_scan()
            return
        if kind == "close_drawer":
            self._stash_phase = "open" if self.holding else None
            if self._stash_phase is None:
                self._reset_scan()

    def _on_rejected(self, kind: str | None, reason: str | None) -> None:
        if kind == "pickup":
            if reason == "already_carrying":
                return
            self._scans_done += 1
            if self._scans_done >= 4:
                self._advance_patrol()
                self._reset_scan()
            else:
                self._scan_phase = "turn"
            return
        if kind == "open_drawer":
            if reason == "another_drawer_open":
                self._stash_phase = "close_then_open"
            elif reason == "drawer_already_open":
                self._stash_phase = "drop"
            return
        if kind == "close_drawer" and reason == "no_drawer_open":
            self._stash_phase = "open" if self.holding else None

    def _advance_patrol(self) -> None:
        if not self.patrol:
            return
        self.patrol_index = (self.patrol_index + 1) % len(self.patrol)

    def _move_toward(self, goal: Cell) -> ActionLike | None:
        if self.cell == goal:
            return None
        path = shortest_path(self.cell, goal, self.walkable_set)
        if path is None or len(path) < 2:
            return None
        direction = direction_between(self.cell, path[1])
        if direction is None:
            return None
        return {"type": "move", "direction": direction}


async def _amain(args: argparse.Namespace) -> None:
    agent = SimpleAgent()
    async with AsyncCleanRoomEnv(
        url=args.url,
        headless=args.headless,
        observation_mode="state",
        camera="overview",
        max_steps=args.max_steps,
    ) as env:
        result = await agent.run_episode(env, seed=args.seed, step_delay=args.delay)
    progress = result["info"].get("progress", {})
    print(
        "done",
        {
            "terminated": result["terminated"],
            "truncated": result["truncated"],
            "step": result["info"].get("step"),
            "progress": progress,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Naive clean-room patrol agent")
    parser.add_argument("--url", default="http://localhost:5173")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--delay", type=float, default=0.08, help="seconds between steps (watchability)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="hide the Playwright window (default is a visible Chromium window)",
    )
    args = parser.parse_args()
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()

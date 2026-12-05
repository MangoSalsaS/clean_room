from __future__ import annotations

import random

from agent.simple_agent import (
    CABINET_CELL,
    SimpleAgent,
    blocked_cells,
    shortest_path,
    walkable_cells,
)


def test_cabinet_is_walkable_and_furniture_is_not():
    blocked = blocked_cells()
    walkable = set(walkable_cells())
    assert CABINET_CELL in walkable
    assert (10, 2) in blocked  # dresser footprint
    assert (2, 1) in blocked  # bed
    assert (4, 8) in blocked  # couch
    assert (6, 5) in walkable


def test_path_from_default_start_to_cabinet():
    walkable = set(walkable_cells())
    path = shortest_path((6, 5), CABINET_CELL, walkable)
    assert path is not None
    assert path[0] == (6, 5)
    assert path[-1] == CABINET_CELL
    assert all(cell in walkable for cell in path)


def test_patrol_is_row_major_walkable_cells():
    agent = SimpleAgent()
    assert agent.patrol[0][1] <= agent.patrol[-1][1]
    zs = [z for _, z in agent.patrol]
    assert zs == sorted(zs)


def test_rejected_pickup_turns_before_advancing():
    agent = SimpleAgent()
    agent.cell = agent.patrol[0]
    agent.heading = "north"
    assert agent.explore_action(None, {}) == {"type": "pickup"}
    agent.on_step(
        None,
        0.0,
        False,
        False,
        {
            "outcome": {
                "status": "rejected",
                "reason": "nothing_to_pick_up",
                "action": {"type": "pickup"},
            }
        },
    )
    assert agent.patrol_index == 0
    assert not agent.holding
    assert agent.explore_action(None, {}) == {"type": "turn", "direction": "right"}


def test_four_heading_scan_then_advances_patrol():
    agent = SimpleAgent()
    agent.cell = agent.patrol[0]
    agent.heading = "north"
    for i in range(4):
        assert agent.explore_action(None, {}) == {"type": "pickup"}
        agent.on_step(
            None,
            0.0,
            False,
            False,
            {
                "outcome": {
                    "status": "rejected",
                    "reason": "nothing_to_pick_up",
                    "action": {"type": "pickup"},
                }
            },
        )
        if i < 3:
            assert agent.explore_action(None, {}) == {"type": "turn", "direction": "right"}
            agent.on_step(
                None,
                0.0,
                False,
                False,
                {
                    "outcome": {
                        "status": "accepted",
                        "action": {"type": "turn", "direction": "right"},
                    }
                },
            )
    assert agent.patrol_index == 1
    assert agent.heading == "west"
    assert agent.explore_action(None, {})["type"] == "move"


def test_accepted_pickup_starts_stash():
    agent = SimpleAgent(rng=random.Random(0))
    agent.on_step(
        None,
        0.0,
        False,
        False,
        {"outcome": {"status": "accepted", "action": {"type": "pickup"}}},
    )
    assert agent.holding
    assert agent.is_carrying()
    assert agent._stash_phase == "goto"
    assert agent._scan_phase == "pickup"
    assert agent._scans_done == 0

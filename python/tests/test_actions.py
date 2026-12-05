from __future__ import annotations

import pytest

from clean_room_env.actions import ActionValidationError, action_from_int, action_to_int, validate_action


def test_int_and_dict_actions_match():
    for i in range(13):
        action = action_from_int(i)
        assert action_to_int(action) == i
        assert validate_action(action) == action
    assert validate_action({"type": "turn", "direction": "left"}) == {
        "type": "turn",
        "direction": "left",
    }


def test_malformed_actions_fail_before_browser():
    with pytest.raises(ActionValidationError):
        validate_action({"type": "explode"})
    with pytest.raises(ActionValidationError):
        validate_action({"type": "move", "direction": "north", "extra": 1})
    with pytest.raises(ActionValidationError):
        validate_action({"type": "open_drawer"})
    with pytest.raises(ActionValidationError):
        validate_action({"type": "turn", "direction": "north"})
    with pytest.raises(ActionValidationError):
        validate_action("() => window.sim.reset()")

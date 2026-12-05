from __future__ import annotations

from typing import Any, Mapping

DIRECTIONS = ("north", "east", "south", "west")
TURN_DIRECTIONS = ("left", "right")
DRAWERS = ("top_left", "top_right", "middle", "bottom")

DISCRETE_ACTIONS: list[dict[str, Any]] = [
    {"type": "move", "direction": "north"},
    {"type": "move", "direction": "east"},
    {"type": "move", "direction": "south"},
    {"type": "move", "direction": "west"},
    {"type": "turn", "direction": "left"},
    {"type": "turn", "direction": "right"},
    {"type": "pickup"},
    {"type": "drop"},
    {"type": "open_drawer", "drawer": "top_left"},
    {"type": "open_drawer", "drawer": "top_right"},
    {"type": "open_drawer", "drawer": "middle"},
    {"type": "open_drawer", "drawer": "bottom"},
    {"type": "close_drawer"},
]

ActionLike = int | Mapping[str, Any]


class ActionValidationError(ValueError):
    pass


def action_from_int(index: int) -> dict[str, Any]:
    if not isinstance(index, int) or index < 0 or index >= len(DISCRETE_ACTIONS):
        raise ActionValidationError(f"action index out of range: {index!r}")
    return dict(DISCRETE_ACTIONS[index])


def action_to_int(action: Mapping[str, Any]) -> int:
    normalized = validate_action(action)
    for i, candidate in enumerate(DISCRETE_ACTIONS):
        if candidate == normalized:
            return i
    raise ActionValidationError(f"unmapped action: {action!r}")


def validate_action(action: ActionLike) -> dict[str, Any]:
    if isinstance(action, int) and not isinstance(action, bool):
        return action_from_int(action)
    if not isinstance(action, Mapping):
        raise ActionValidationError("action must be an int or a mapping")

    extra = set(action.keys())
    type_ = action.get("type")
    if type_ == "move":
        extra -= {"type", "direction"}
        if extra:
            raise ActionValidationError(f"unexpected keys: {sorted(extra)}")
        direction = action.get("direction")
        if direction not in DIRECTIONS:
            raise ActionValidationError(f"invalid direction: {direction!r}")
        return {"type": "move", "direction": direction}
    if type_ == "turn":
        extra -= {"type", "direction"}
        if extra:
            raise ActionValidationError(f"unexpected keys: {sorted(extra)}")
        direction = action.get("direction")
        if direction not in TURN_DIRECTIONS:
            raise ActionValidationError(f"invalid turn direction: {direction!r}")
        return {"type": "turn", "direction": direction}
    if type_ == "pickup":
        extra -= {"type"}
        if extra:
            raise ActionValidationError(f"unexpected keys: {sorted(extra)}")
        return {"type": "pickup"}
    if type_ == "drop":
        extra -= {"type"}
        if extra:
            raise ActionValidationError(f"unexpected keys: {sorted(extra)}")
        return {"type": "drop"}
    if type_ == "open_drawer":
        extra -= {"type", "drawer"}
        if extra:
            raise ActionValidationError(f"unexpected keys: {sorted(extra)}")
        drawer = action.get("drawer")
        if drawer not in DRAWERS:
            raise ActionValidationError(f"invalid drawer: {drawer!r}")
        return {"type": "open_drawer", "drawer": drawer}
    if type_ == "close_drawer":
        extra -= {"type"}
        if extra:
            raise ActionValidationError(f"unexpected keys: {sorted(extra)}")
        return {"type": "close_drawer"}
    raise ActionValidationError(f"unknown action type: {type_!r}")

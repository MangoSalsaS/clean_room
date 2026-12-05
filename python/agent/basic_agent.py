from __future__ import annotations

import asyncio
from typing import Any

from clean_room_env.actions import ActionLike
from clean_room_env.env import AsyncCleanRoomEnv

Observation = Any
Info = dict[str, Any]


class BasicAgent:
    """Template for a CleanRoomEnv policy.

    Subclasses should override ``explore_action`` and ``store_action``.
    ``run_episode`` is the only place that should call ``env.reset`` / ``env.step``.
    """

    def is_carrying(self) -> bool:
        return False

    async def on_reset(self, env: AsyncCleanRoomEnv, observation: Observation, info: Info) -> None:
        return None

    def select_action(self, observation: Observation, info: Info) -> ActionLike | None:
        if self.is_carrying():
            return self.store_action(observation, info)
        return self.explore_action(observation, info)

    def explore_action(self, observation: Observation, info: Info) -> ActionLike | None:
        return None

    def store_action(self, observation: Observation, info: Info) -> ActionLike | None:
        return None

    def on_step(
        self,
        observation: Observation,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Info,
    ) -> None:
        return None

    async def run_episode(
        self,
        env: AsyncCleanRoomEnv,
        *,
        seed: int = 0,
        step_delay: float = 0.0,
    ) -> dict[str, Any]:
        observation, info = await env.reset(seed=seed)
        await self.on_reset(env, observation, info)
        terminated = False
        truncated = False
        reward = 0.0
        while True:
            action = self.select_action(observation, info)
            if action is None:
                break
            observation, reward, terminated, truncated, info = await env.step(action)
            self.on_step(observation, reward, terminated, truncated, info)
            if step_delay > 0:
                await asyncio.sleep(step_delay)
            if terminated or truncated:
                break
        return {
            "terminated": terminated,
            "truncated": truncated,
            "reward": reward,
            "info": info,
        }

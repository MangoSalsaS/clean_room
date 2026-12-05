from __future__ import annotations

import asyncio
from typing import Any, Literal

import numpy as np

from .actions import ActionLike, validate_action
from .browser import BrowserSession, decode_data_url

CameraId = Literal["robot", "overview"]
ObservationMode = Literal["rgb", "state", "rgb_state"]


class AsyncCleanRoomEnv:
    def __init__(
        self,
        url: str = "http://localhost:5173",
        *,
        headless: bool = True,
        observation_mode: ObservationMode = "rgb",
        camera: CameraId = "robot",
        max_steps: int = 300,
        max_dim: int | None = None,
    ) -> None:
        self.url = url
        self.observation_mode = observation_mode
        self.camera = camera
        self.max_steps = max_steps
        self.max_dim = max_dim
        self._session = BrowserSession(url, headless=headless)
        self._started = False
        self._seed = 0
        self._was_complete = False

    async def __aenter__(self) -> "AsyncCleanRoomEnv":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def start(self) -> None:
        if self._started:
            return
        await self._session.start()
        self._started = True

    async def close(self) -> None:
        await self._session.close()
        self._started = False

    async def reset(self, *, seed: int = 0) -> tuple[Any, dict[str, Any]]:
        await self.start()
        self._seed = seed
        await self._session.evaluate("(seed) => window.sim.reset(seed)", seed)
        self._was_complete = False
        observation, info = await self._observation_bundle()
        return observation, info

    async def step(self, action: ActionLike) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        payload = validate_action(action)
        outcome = await self._session.evaluate("(action) => window.sim.act(action)", payload)
        progress = await self.progress()
        complete = bool(progress["complete"])
        reward = 1.0 if complete and not self._was_complete else 0.0
        self._was_complete = complete
        step = int(await self._session.evaluate("() => window.sim.debugState().step"))
        terminated = complete
        truncated = (not complete) and step >= self.max_steps
        observation, info = await self._observation_bundle(outcome)
        return observation, reward, terminated, truncated, info

    async def render(self, camera: str | None = None) -> np.ndarray:
        chosen: CameraId = camera if camera in ("robot", "overview") else self.camera
        data_url = await self._session.evaluate(
            "(camera) => window.sim.captureFrame(camera)", chosen
        )
        return decode_data_url(data_url, self.max_dim)

    async def capture_robot(self) -> np.ndarray:
        data_url = await self._session.evaluate("() => window.sim.captureRobotFrame()")
        return decode_data_url(data_url, self.max_dim)

    async def capture_overview(self) -> np.ndarray:
        data_url = await self._session.evaluate("() => window.sim.captureOverviewFrame()")
        return decode_data_url(data_url, self.max_dim)

    async def state(self) -> dict[str, Any]:
        return await self._session.evaluate("() => window.sim.debugState()")

    async def progress(self) -> dict[str, Any]:
        return await self._session.evaluate("() => window.sim.task()")

    async def move(self, direction: str):
        return await self.step({"type": "move", "direction": direction})

    async def turn(self, direction: str):
        return await self.step({"type": "turn", "direction": direction})

    async def pickup(self):
        return await self.step({"type": "pickup"})

    async def drop(self):
        return await self.step({"type": "drop"})

    async def open_drawer(self, drawer: str):
        return await self.step({"type": "open_drawer", "drawer": drawer})

    async def close_drawer(self):
        return await self.step({"type": "close_drawer"})

    async def _observation_bundle(self, outcome: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        progress = await self.progress()
        step = int(await self._session.evaluate("() => window.sim.debugState().step"))
        digest = await self._session.evaluate("() => window.sim.digest()")
        info: dict[str, Any] = {
            "seed": self._seed,
            "camera": self.camera,
            "step": step,
            "digest": digest,
            "progress": progress,
        }
        if outcome is not None:
            info["outcome"] = {
                "status": outcome.get("status"),
                "reason": outcome.get("reason"),
                "action": outcome.get("action"),
            }

        if self.observation_mode == "state":
            state = await self.state()
            return state, info

        image = await self.render(self.camera)
        if self.observation_mode == "rgb_state":
            return {"rgb": image, "state": await self.state()}, info
        return image, info


class CleanRoomEnv:
    def __init__(self, **kwargs: Any) -> None:
        self._async = AsyncCleanRoomEnv(**kwargs)
        self._loop = asyncio.new_event_loop()

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    def start(self) -> None:
        self._run(self._async.start())

    def reset(self, *, seed: int = 0):
        return self._run(self._async.reset(seed=seed))

    def step(self, action: ActionLike):
        return self._run(self._async.step(action))

    def render(self, camera: str | None = None):
        return self._run(self._async.render(camera))

    def capture_robot(self):
        return self._run(self._async.capture_robot())

    def capture_overview(self):
        return self._run(self._async.capture_overview())

    def state(self):
        return self._run(self._async.state())

    def progress(self):
        return self._run(self._async.progress())

    def close(self) -> None:
        self._run(self._async.close())
        self._loop.close()

    def move(self, direction: str):
        return self._run(self._async.move(direction))

    def turn(self, direction: str):
        return self._run(self._async.turn(direction))

    def pickup(self):
        return self._run(self._async.pickup())

    def drop(self):
        return self._run(self._async.drop())

    def open_drawer(self, drawer: str):
        return self._run(self._async.open_drawer(drawer))

    def close_drawer(self):
        return self._run(self._async.close_drawer())

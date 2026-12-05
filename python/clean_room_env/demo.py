from __future__ import annotations

import asyncio
from pathlib import Path

from PIL import Image

from .env import AsyncCleanRoomEnv


async def main() -> None:
    async with AsyncCleanRoomEnv(observation_mode="rgb", camera="robot") as env:
        observation, info = await env.reset(seed=0)
        print("reset", info["digest"], info["progress"])
        await env.move("north")
        await env.move("west")
        await env.pickup()
        frame = await env.capture_robot()
        out = Path("demo_robot.jpg")
        Image.fromarray(frame).save(out)
        print("wrote", out.resolve(), "shape", frame.shape)
        overview = await env.capture_overview()
        Image.fromarray(overview).save("demo_overview.jpg")
        print("overview", overview.shape, "step still", (await env.progress()))


if __name__ == "__main__":
    asyncio.run(main())

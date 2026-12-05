"""Live camera observations; environment GT is used only for rewards and scoring."""
from __future__ import annotations

import asyncio
import random

import numpy as np
from PIL import Image

from clean_room_env.actions import DISCRETE_ACTIONS
from clean_room_env.browser import BrowserSession, decode_data_url
from .data import FrameHistory, stitch
from .ppo_progress import StageTracker
from .task import garment_count


REWARDS = dict(completion=1.0, step=-0.001, rejected=-0.01)


def reward_and_end(progress, outcome, steps, max_steps):
    """Success wins over the time limit, including on the last allowed action."""
    terminated = bool(progress['complete'])
    truncated = not terminated and steps >= max_steps
    reward = (REWARDS['completion'] if terminated else 0.) + REWARDS['step']
    if outcome['status'] == 'rejected':
        reward += REWARDS['rejected']
    return reward, terminated, truncated


class Room:
    def __init__(self, url, max_steps, seeds, rng_seed, garments=1, min_garments=None):
        self.garments, self.min_garments = garments, min_garments
        self.session = BrowserSession(url + '/?batch=1')
        self.max_steps = max_steps
        self.seeds = seeds
        self.rng = random.Random(rng_seed)
        self.history = FrameHistory()
        self.steps = 0
        self.rejected = 0
        self.episode_return = 0.
        self.seed = None
        self.rgb = None
        self.stages = StageTracker()

    def image(self, data_url):
        self.rgb = decode_data_url(data_url)
        self.history.frames.append(Image.fromarray(self.rgb))
        grid = stitch(list(self.history.frames))
        return np.asarray(grid).transpose(2, 0, 1).copy()

    async def start(self):
        await self.session.start()
        assert not await self.session.evaluate("() => 'expertAction' in window.sim")

    async def reset(self, seed=None):
        self.seed = self.rng.choice(self.seeds) if seed is None else seed
        self.history.reset()
        self.steps = self.rejected = 0
        self.episode_return = 0.
        self.stages = StageTracker()
        data_url = await self.session.evaluate('''(p) => {
            window.sim.reset(p.seed, p.count);
            return window.sim.captureRobotFrame();
        }''', dict(seed=self.seed, count=garment_count(self.seed, self.garments, self.min_garments)))
        return self.image(data_url)

    async def step(self, action, *, autoreset=True):
        result = await self.session.evaluate('''(action) => {
            const held_before = Boolean(window.sim.debugState().robot.heldItemId);
            const outcome = window.sim.act(action);
            const state = window.sim.debugState();
            return {outcome, progress: window.sim.task(), frame: window.sim.captureRobotFrame(),
                    gt: {held_before, held_after: Boolean(state.robot.heldItemId),
                         drawers_closed: Object.values(state.drawers).every(d => !d.open)}};
        }''', DISCRETE_ACTIONS[int(action)])
        self.steps += 1
        self.rejected += result['outcome']['status'] == 'rejected'
        reward, terminated, truncated = reward_and_end(result['progress'], result['outcome'], self.steps, self.max_steps)
        self.episode_return += reward
        self.stages.observe(DISCRETE_ACTIONS[int(action)], result['outcome'], result['progress'], result['gt'], self.steps)
        stage_snapshot = self.stages.summary()
        terminal_image = self.image(result.pop('frame'))
        summary = None
        if terminated or truncated:
            summary = dict(seed=self.seed, success=terminated, terminated=terminated, truncated=truncated,
                           steps=self.steps, rejected=self.rejected, episode_return=self.episode_return,
                           correct=result['progress']['correct'], total=result['progress']['total'], **stage_snapshot)
        next_image = await self.reset() if summary is not None and autoreset else terminal_image
        return dict(image=next_image, terminal_image=terminal_image, reward=reward,
                    terminated=terminated, truncated=truncated, episode=summary, stages=stage_snapshot, **result)

    async def close(self):
        await self.session.close()


class Rooms:
    def __init__(self, count, url, max_steps, seeds, seed, garments=1, min_garments=None):
        self.envs = [Room(url, max_steps, seeds, seed+i*997, garments, min_garments) for i in range(count)]

    async def start(self):
        await asyncio.gather(*(env.start() for env in self.envs))

    async def reset(self):
        return np.stack(await asyncio.gather(*(env.reset() for env in self.envs)))

    async def step(self, actions):
        return await asyncio.gather(*(env.step(action) for env, action in zip(self.envs, actions)))

    async def close(self):
        await asyncio.gather(*(env.close() for env in self.envs))

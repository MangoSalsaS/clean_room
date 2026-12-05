from __future__ import annotations

import base64
import io
import os
import shlex
from typing import Any

import numpy as np
from PIL import Image
from playwright.async_api import Page, async_playwright


def decode_data_url(data_url: str, max_dim: int | None = None) -> np.ndarray:
    if "," not in data_url:
        raise ValueError("expected a data URL")
    _, payload = data_url.split(",", 1)
    image = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    if max_dim is not None:
        image.thumbnail((max_dim, max_dim))
    return np.asarray(image, dtype=np.uint8)


class BrowserSession:
    def __init__(self, url: str, headless: bool = True) -> None:
        self.url = url
        self.headless = headless
        self._playwright = None
        self._browser = None
        self._page: Page | None = None

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("browser session is not started")
        return self._page

    async def start(self) -> None:
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
            args=shlex.split(os.environ.get('CLEAN_ROOM_BROWSER_ARGS', '')),
        )
        self._page = await self._browser.new_page()
        await self._page.goto(self.url, wait_until="domcontentloaded")
        await self._page.wait_for_function("() => Boolean(window.sim)")
        await self._page.evaluate("() => window.sim.input.dispose()")

    async def evaluate(self, expression: str, arg: Any = None) -> Any:
        if arg is None:
            return await self.page.evaluate(expression)
        return await self.page.evaluate(expression, arg)

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()
        self._browser = None
        self._playwright = None
        self._page = None

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import monotonic, time

import cv2
import numpy as np
from playwright.async_api import Page, async_playwright

from dashbot.game import VIEWPORT, Frame, ObservationUnavailable
from dashbot.vision import menu_visible

DEMO_URL = "https://www.geometrydash.com/game/"


class WebGame:
    def __init__(self, page: Page, *, browser_version: str | None = None) -> None:
        self._page = page
        self.browser_version = browser_version
        self._frames: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=1)
        self._jump_held = False

    def receive_frame(self, frame: dict) -> None:
        if self._frames.full():
            self._frames.get_nowait()
        self._frames.put_nowait((frame["data"], frame["timestamp"]))

    async def reset(self) -> None:
        await self.set_jump(False)
        if not self._frames.empty():
            self._frames.get_nowait()
        response = await self._page.goto(DEMO_URL, wait_until="domcontentloaded")
        if response is None or not response.ok:
            status = response.status if response is not None else "no response"
            raise RuntimeError(f"Could not load the Geometry Dash demo ({status}).")
        canvas = self._page.locator("canvas").first
        await canvas.wait_for(state="visible")
        box = await canvas.bounding_box()
        if box is None:
            raise RuntimeError("The demo canvas is not visible.")

        deadline = monotonic() + 15
        while (remaining := deadline - monotonic()) > 0:
            if menu_visible((await self.observe(timeout=remaining)).pixels):
                await self._page.mouse.click(
                    box["x"] + box["width"] / 2,
                    box["y"] + box["height"] / 2,
                )
                return
        raise RuntimeError("The Geometry Dash play button did not appear.")

    async def observe(self, timeout: float = 3.0) -> Frame:
        try:
            data, presented_ms = await asyncio.wait_for(self._frames.get(), timeout=timeout)
        except TimeoutError as error:
            raise ObservationUnavailable("The browser stopped delivering game frames.") from error
        pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ObservationUnavailable("Could not decode a browser frame.")
        return Frame(pixels, presented_ms)

    async def set_jump(self, held: bool) -> None:
        if held == self._jump_held:
            return
        if held:
            await self._page.keyboard.down("Space")
        else:
            await self._page.keyboard.up("Space")
        self._jump_held = held

    def now_ms(self) -> float:
        return time() * 1000


@asynccontextmanager
async def open_web_game(
    *, channel: str | None = None, headed: bool = False
) -> AsyncIterator[WebGame]:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel=channel, headless=not headed)
        try:
            page = await browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
            game = WebGame(page, browser_version=browser.version)
            await page.screencast.start(on_frame=game.receive_frame, quality=82)
            yield game
        finally:
            await browser.close()

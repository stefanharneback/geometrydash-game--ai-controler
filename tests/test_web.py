import unittest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np

from dashbot.envs.web import DEMO_URL, WebGame, open_web_game
from dashbot.game import ObservationUnavailable


def _encode_png(pixels: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    return encoded.tobytes()


def _menu_frame_bytes() -> bytes:
    pixels = np.zeros((360, 640, 3), dtype=np.uint8)
    pixels[137:180, 262:378] = (0, 230, 230)
    pixels[180:223, 262:378] = (0, 200, 0)
    return _encode_png(pixels)


class WebGameTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.page = Mock()
        self.page.goto = AsyncMock()
        self.page.keyboard = Mock()
        self.page.keyboard.down = AsyncMock()
        self.page.keyboard.up = AsyncMock()
        self.page.mouse = Mock()
        self.page.mouse.click = AsyncMock()
        self.canvas = Mock()
        self.canvas.wait_for = AsyncMock()
        self.canvas.bounding_box = AsyncMock(
            return_value={"x": 10.0, "y": 20.0, "width": 640.0, "height": 360.0}
        )
        locator = Mock()
        locator.first = self.canvas
        self.page.locator.return_value = locator
        self.game = WebGame(self.page, browser_version="136.0.7103.49")

    async def test_receive_frame_keeps_only_the_latest_frame(self) -> None:
        first = np.full((360, 640, 3), (10, 20, 30), dtype=np.uint8)
        second = np.full((360, 640, 3), (40, 50, 60), dtype=np.uint8)
        self.game.receive_frame({"data": _encode_png(first), "timestamp": 100.0})
        self.game.receive_frame({"data": _encode_png(second), "timestamp": 250.5})

        frame = await self.game.observe()

        self.assertEqual(frame.presented_ms, 250.5)
        np.testing.assert_array_equal(frame.pixels[0, 0], [40, 50, 60])

    async def test_observe_raises_on_timeout(self) -> None:
        with self.assertRaisesRegex(ObservationUnavailable, "stopped delivering"):
            await self.game.observe(timeout=0.01)

    async def test_observe_raises_on_undecodable_bytes(self) -> None:
        self.game.receive_frame({"data": b"not-an-image", "timestamp": 100.0})
        with self.assertRaisesRegex(ObservationUnavailable, "Could not decode"):
            await self.game.observe()

    async def test_set_jump_deduplicates_space_key_events(self) -> None:
        await self.game.set_jump(True)
        await self.game.set_jump(True)
        await self.game.set_jump(False)
        await self.game.set_jump(False)

        self.page.keyboard.down.assert_awaited_once_with("Space")
        self.page.keyboard.up.assert_awaited_once_with("Space")

    async def test_reset_releases_space_flushes_stale_frame_and_clicks_canvas_center(self) -> None:
        await self.game.set_jump(True)
        stale = np.zeros((360, 640, 3), dtype=np.uint8)
        self.game.receive_frame({"data": _encode_png(stale), "timestamp": 50.0})
        menu_bytes = _menu_frame_bytes()

        async def fake_goto(_url: str, *, wait_until: str) -> Mock:
            self.assertEqual(wait_until, "domcontentloaded")
            self.page.keyboard.up.assert_awaited_once_with("Space")
            self.game.receive_frame({"data": menu_bytes, "timestamp": 150.0})
            return Mock(ok=True, status=200)

        self.page.goto.side_effect = fake_goto

        await self.game.reset()

        self.page.goto.assert_awaited_once_with(DEMO_URL, wait_until="domcontentloaded")
        self.canvas.wait_for.assert_awaited_once_with(state="visible")
        self.page.mouse.click.assert_awaited_once_with(330.0, 200.0)

    async def test_reset_raises_when_demo_page_fails_to_load(self) -> None:
        for response in (Mock(ok=False, status=503), None):
            with self.subTest(response=response):
                self.page.goto.return_value = response
                with self.assertRaisesRegex(RuntimeError, "Could not load"):
                    await self.game.reset()

    def test_now_ms_uses_wall_clock_milliseconds(self) -> None:
        with patch("dashbot.envs.web.time", return_value=12.5):
            self.assertEqual(self.game.now_ms(), 12500.0)

    async def test_open_web_game_exposes_browser_version_and_closes_browser(self) -> None:
        page = Mock()
        page.screencast = Mock()
        page.screencast.start = AsyncMock()
        browser = Mock()
        browser.version = "136.0.7103.49"
        browser.new_page = AsyncMock(return_value=page)
        browser.close = AsyncMock()
        playwright = Mock()
        playwright.chromium = Mock()
        playwright.chromium.launch = AsyncMock(return_value=browser)

        @asynccontextmanager
        async def fake_async_playwright():
            yield playwright

        with patch("dashbot.envs.web.async_playwright", fake_async_playwright):
            async with open_web_game(channel="msedge", headed=True) as game:
                self.assertEqual(game.browser_version, "136.0.7103.49")
                page.screencast.start.assert_awaited_once_with(
                    on_frame=game.receive_frame, quality=82
                )

        playwright.chromium.launch.assert_awaited_once_with(channel="msedge", headless=False)
        browser.close.assert_awaited_once()

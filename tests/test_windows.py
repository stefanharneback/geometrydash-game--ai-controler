import unittest
from unittest.mock import AsyncMock, Mock, call, patch

import numpy as np

from dashbot.envs.windows import RESTART, SPACE, WindowsDesktop, WindowsGame
from dashbot.game import Frame, ObservationUnavailable


class WindowsGameTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.desktop = Mock(spec=WindowsDesktop)
        self.desktop.focused.return_value = True
        self.desktop.client_in_capture.return_value = (1, 31, 321, 211)
        self.raw = np.zeros((212, 322, 4), dtype=np.uint8)
        self.raw[31:211, 1:321] = (30, 60, 90, 255)
        self.receive = AsyncMock(return_value=Frame(self.raw, 1000))
        self.game = WindowsGame(self.desktop, 123, self.receive)

    async def test_captures_the_client_region_in_the_shared_viewport(self) -> None:
        frame = await self.game.observe()

        self.desktop.client_in_capture.assert_called_once_with(123)
        self.receive.assert_awaited_once()
        self.assertEqual(frame.pixels.shape, (360, 640, 3))
        np.testing.assert_array_equal(frame.pixels[0, 0], [30, 60, 90])
        self.assertEqual(frame.presented_ms, 1000)

    async def test_restart_releases_space_and_sends_a_restart_tap(self) -> None:
        await self.game.set_jump(True)
        await self.game.set_jump(True)
        await self.game.reset()

        self.assertEqual(self.desktop.key_event.call_args_list, [
            call(SPACE, True), call(SPACE, False), call(RESTART, True), call(RESTART, False),
        ])

    async def test_focus_loss_blocks_capture_and_further_input_but_releases_space(self) -> None:
        await self.game.set_jump(True)
        self.desktop.focused.return_value = False

        with self.assertRaises(ObservationUnavailable):
            await self.game.observe()
        self.receive.assert_not_awaited()
        await self.game.set_jump(False)
        with self.assertRaises(ObservationUnavailable):
            await self.game.set_jump(True)
        self.assertEqual(self.desktop.key_event.call_args_list, [call(SPACE, True), call(SPACE, False)])

    async def test_restart_discards_frames_queued_before_the_key_release(self) -> None:
        self.receive.side_effect = [Frame(self.raw, 900), Frame(self.raw, 1100)]
        with patch("dashbot.envs.windows.time", return_value=1):
            await self.game.reset()

        frame = await self.game.observe()

        self.assertEqual(frame.presented_ms, 1100)
        self.assertEqual(self.receive.await_count, 2)

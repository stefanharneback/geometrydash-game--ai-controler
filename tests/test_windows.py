import unittest
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, call, patch

import numpy as np

from dashbot.envs.windows import (
    ABOVE_NORMAL_PRIORITY_CLASS, GEODE_READY, GEODE_START_LEVEL_KEY, NORMAL_PRIORITY_CLASS, RESTART,
    SPACE, GeodeKeyboard, WindowsDesktop, WindowsGame, client_view, open_window_game,
)
from dashbot.game import ObservationUnavailable


class ProcessPriorityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.desktop = Mock()
        self.kernel = self.desktop.kernel

    def test_raises_a_normal_priority_until_the_game_closes(self) -> None:
        self.kernel.GetPriorityClass.return_value = NORMAL_PRIORITY_CLASS
        with WindowsDesktop.prioritized(self.desktop):
            self.kernel.SetPriorityClass.assert_called_once_with(ANY, ABOVE_NORMAL_PRIORITY_CLASS)

        self.assertEqual(self.kernel.SetPriorityClass.call_args, call(ANY, NORMAL_PRIORITY_CLASS))

    def test_keeps_a_priority_chosen_at_startup(self) -> None:
        self.kernel.GetPriorityClass.return_value = 0x0080
        with WindowsDesktop.prioritized(self.desktop):
            pass

        self.kernel.SetPriorityClass.assert_not_called()


class WindowsCaptureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.desktop = MagicMock(spec=WindowsDesktop)
        self.desktop.focused.return_value = True
        self.desktop.client_in_capture.return_value = (1, 31, 321, 211)
        self.raw = np.zeros((212, 322, 4), dtype=np.uint8)
        self.raw[31:211, 1:321] = (30, 60, 90, 255)
        self.captures = []

    def capture_library(self, *, custom_interval: bool = True):
        captures = self.captures

        class WindowsCapture:
            def __init__(self, **options) -> None:
                self.options = options
                self.handlers = {}
                captures.append(self)

            def event(self, handler) -> None:
                self.handlers[handler.__name__] = handler

            def start_free_threaded(self) -> Mock:
                if self.options["minimum_update_interval"] is not None and not custom_interval:
                    raise Exception("Setting a minimum update interval is not supported.")
                return Mock()

        return patch.dict("sys.modules", windows_capture=SimpleNamespace(WindowsCapture=WindowsCapture))

    def deliver(self) -> None:
        self.captures[-1].handlers["on_frame_arrived"](SimpleNamespace(frame_buffer=self.raw), None)

    def test_crops_the_client_region_to_the_shared_viewport(self) -> None:
        view = client_view(self.desktop, 123, self.raw)

        self.desktop.client_in_capture.assert_called_once_with(123)
        self.assertEqual(view.shape, (360, 640, 3))
        self.assertTrue((view == (30, 60, 90)).all())

    async def test_delivers_a_converted_view_with_its_receipt_time(self) -> None:
        with self.capture_library(), patch("dashbot.envs.windows.perf_counter", return_value=2.5):
            async with open_window_game(self.desktop, 123) as game:
                self.deliver()
                self.raw[:] = 0
                frame = await game.observe()

        self.assertEqual(frame.presented_ms, 2500)
        self.assertEqual(frame.pixels.shape, (360, 640, 3))
        self.assertTrue((frame.pixels == (30, 60, 90)).all())

    async def test_reports_a_client_region_outside_the_captured_window(self) -> None:
        self.desktop.client_in_capture.return_value = (1, 31, 641, 391)
        with self.capture_library():
            async with open_window_game(self.desktop, 123) as game:
                self.deliver()
                with self.assertRaisesRegex(ObservationUnavailable, "does not match"):
                    await game.observe()

    async def test_uses_the_default_interval_when_a_shorter_one_is_unsupported(self) -> None:
        with self.capture_library(custom_interval=False):
            async with open_window_game(self.desktop, 123) as game:
                self.deliver()
                await game.observe()

        self.assertEqual(
            [capture.options["minimum_update_interval"] for capture in self.captures], [1, None],
        )


class WindowsGameTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.desktop = Mock(spec=WindowsDesktop)
        self.desktop.focused.return_value = True
        self.view = np.zeros((360, 640, 3), dtype=np.uint8)
        self.receive = AsyncMock(return_value=(self.view, 1000))
        self.game = WindowsGame(self.desktop, 123, self.receive)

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

    async def test_restart_discards_captures_queued_before_the_key_release(self) -> None:
        self.receive.side_effect = [
            (self.view, 900), (ObservationUnavailable("Resizing"), 950), (self.view, 1100),
        ]
        with patch("dashbot.envs.windows.perf_counter", return_value=1.0):
            await self.game.reset()

        frame = await self.game.observe()

        self.assertEqual(frame.presented_ms, 1100)
        self.assertEqual(self.receive.await_count, 3)

    def test_now_ms_uses_the_high_resolution_clock(self) -> None:
        with patch("dashbot.envs.windows.perf_counter", return_value=12.5):
            self.assertEqual(self.game.now_ms(), 12500.0)

    async def test_background_attempt_uses_only_the_geode_keyboard(self) -> None:
        keyboard = Mock(spec=GeodeKeyboard)
        keyboard.available.return_value = True
        keyboard.start_requested_level.return_value = False
        self.desktop.focused.return_value = False
        game = WindowsGame(self.desktop, 123, self.receive, keyboard)
        await game.observe()
        await game.reset()
        await game.set_jump(True)
        keyboard.available.return_value = False
        with self.assertRaises(ObservationUnavailable):
            await game.observe()
        await game.set_jump(False)

        self.desktop.focused.assert_not_called()
        self.desktop.key_event.assert_not_called()
        self.assertEqual(keyboard.key_event.call_args_list, [
            call(RESTART, True), call(RESTART, False), call(SPACE, True), call(SPACE, False),
        ])

    async def test_background_level_selection_reopens_the_level_on_each_reset(self) -> None:
        keyboard = Mock(spec=GeodeKeyboard)
        keyboard.available.return_value = True
        keyboard.start_requested_level.return_value = True
        game = WindowsGame(self.desktop, 123, self.receive, keyboard)
        await game.reset()
        await game.reset()

        self.assertEqual(keyboard.start_requested_level.call_count, 2)
        keyboard.key_event.assert_not_called()

    async def test_background_jump_can_be_released_after_a_lost_acknowledgement(self) -> None:
        keyboard = Mock(spec=GeodeKeyboard)
        keyboard.available.return_value = True
        keyboard.key_event.side_effect = [RuntimeError("Timeout"), None]
        game = WindowsGame(self.desktop, 123, self.receive, keyboard)
        with self.assertRaisesRegex(RuntimeError, "Timeout"):
            await game.set_jump(True)
        await game.set_jump(False)

        self.assertEqual(keyboard.key_event.call_args_list, [call(SPACE, True), call(SPACE, False)])


class GeodeKeyboardTests(unittest.TestCase):
    def test_selects_only_a_receiver_owned_by_the_game_process(self) -> None:
        desktop = Mock()
        desktop.window_pid.side_effect = {123: 1, 456: 2, 789: 1}.get
        desktop.user.FindWindowExW.side_effect = [456, 789]
        with patch.object(GeodeKeyboard, "_send", return_value=GEODE_READY) as send:
            keyboard = GeodeKeyboard(desktop, 123, False)

        self.assertEqual(keyboard.receiver, 789)
        send.assert_called_once_with(0, 0)

    def test_missing_mod_does_not_send_keyboard_input(self) -> None:
        desktop = Mock()
        desktop.window_pid.return_value = 1
        desktop.user.FindWindowExW.return_value = None
        with self.assertRaisesRegex(RuntimeError, "Geode mod is missing"):
            GeodeKeyboard(desktop, 123, False)

        desktop.user.SendMessageTimeoutW.assert_not_called()
        desktop.key_event.assert_not_called()

    def test_starts_stereo_madness_with_legacy_message_and_other_levels_by_id(self) -> None:
        desktop = Mock()
        desktop.window_pid.return_value = 1
        desktop.user.FindWindowExW.return_value = 789
        with patch.object(GeodeKeyboard, "_send", side_effect=[GEODE_READY, 3]) as send:
            keyboard = GeodeKeyboard(desktop, 123, 1)
            self.assertTrue(keyboard.start_requested_level())
        self.assertEqual(send.call_args_list, [call(0, 0), call(0, -3, 6500)])

        with patch.object(GeodeKeyboard, "_send", side_effect=[GEODE_READY, 3]) as send:
            keyboard = GeodeKeyboard(desktop, 123, 2)
            self.assertTrue(keyboard.start_requested_level())
        self.assertEqual(
            send.call_args_list, [call(0, 0), call(GEODE_START_LEVEL_KEY, 2, 6500)],
        )

        with patch.object(GeodeKeyboard, "_send", side_effect=[GEODE_READY, -1]):
            keyboard = GeodeKeyboard(desktop, 123, 3)
            with self.assertRaisesRegex(RuntimeError, "Rebuild and reinstall"):
                keyboard.start_requested_level()

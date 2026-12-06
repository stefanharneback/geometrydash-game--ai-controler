import unittest
from time import time
from unittest.mock import AsyncMock, call, patch

import numpy as np

from dashbot.agents.reactive import ReactivePlayer
from dashbot.evaluation import run_attempt
from dashbot.game import Frame, Game, ObservationUnavailable
from dashbot.vision import Box, Scene


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_a_failed_attempt_when_reset_loses_the_window(self) -> None:
        game = AsyncMock(spec=Game)
        game.reset.side_effect = ObservationUnavailable("game window lost focus")

        result = await run_attempt(game, ReactivePlayer(), seconds=10)

        self.assertEqual(result["outcome"], "observation_failure")
        self.assertEqual(result["observation_error"], "game window lost focus")
        game.observe.assert_not_awaited()
        game.set_jump.assert_awaited_once_with(False)

    async def test_returns_a_truncation_when_the_adapter_stops_delivering_frames(self) -> None:
        game = AsyncMock(spec=Game)
        game.observe.side_effect = ObservationUnavailable("frame stream closed")

        result = await run_attempt(game, ReactivePlayer(), seconds=10)

        self.assertEqual(result["outcome"], "observation_failure")
        self.assertEqual(result["observation_error"], "frame stream closed")
        game.set_jump.assert_awaited_once_with(False)

    async def test_ignores_start_menu_during_transition_to_play(self) -> None:
        game = AsyncMock(spec=Game)
        frame = Frame(np.zeros((360, 640, 3), dtype=np.uint8), time() * 1000)
        game.observe.side_effect = [frame, frame, RuntimeError("frame stream closed")]
        scene = Scene(Box(112, 236, 32, 32), 268, ())

        with (
            patch("dashbot.evaluation.menu_visible", side_effect=[True, False]),
            patch("dashbot.evaluation.analyze", return_value=scene) as analyze,
            self.assertRaisesRegex(RuntimeError, "frame stream closed"),
        ):
            await run_attempt(game, ReactivePlayer(), seconds=10)

        analyze.assert_called_once()

    async def test_releases_jump_when_capture_fails(self) -> None:
        game = AsyncMock(spec=Game)
        game.observe.side_effect = [
            Frame(np.zeros((360, 640, 3), dtype=np.uint8), time() * 1000),
            RuntimeError("frame stream closed"),
        ]
        scene = Scene(Box(112, 236, 32, 32), 268, (Box(171, 242, 28, 26),))

        with patch("dashbot.evaluation.analyze", return_value=scene):
            with self.assertRaisesRegex(RuntimeError, "frame stream closed"):
                await run_attempt(game, ReactivePlayer(), seconds=10)

        game.reset.assert_awaited_once()
        self.assertEqual(game.set_jump.await_args_list, [call(True), call(False)])

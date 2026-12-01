import unittest

from dashbot.agents.reactive import ReactivePlayer
from dashbot.vision import Box, Scene


def scene_with_gap(gap: int, *, airborne: bool = False) -> Scene:
    player = Box(112, 200 if airborne else 236, 32, 32)
    obstacle = Box(player.right + gap, 242, 28, 26)
    return Scene(player, 268, (obstacle,))


class ReactivePlayerTests(unittest.TestCase):
    def test_jumps_at_near_obstacle_and_releases_in_the_air(self) -> None:
        player = ReactivePlayer()
        self.assertFalse(player.choose_jump(scene_with_gap(90), 0, 0))
        self.assertTrue(player.choose_jump(scene_with_gap(28), 100, 0))
        self.assertFalse(player.choose_jump(scene_with_gap(17, airborne=True), 133, 0))

    def test_compensates_for_time_since_frame_presentation(self) -> None:
        fresh = ReactivePlayer()
        delayed = ReactivePlayer()
        for player in (fresh, delayed):
            self.assertFalse(player.choose_jump(scene_with_gap(72), 0, 0))
        self.assertFalse(fresh.choose_jump(scene_with_gap(49), 50, 0))
        self.assertTrue(delayed.choose_jump(scene_with_gap(49), 50, 25))

    def test_releases_when_player_tracking_is_lost(self) -> None:
        player = ReactivePlayer()
        self.assertTrue(player.choose_jump(scene_with_gap(15), 0, 0))
        self.assertFalse(player.choose_jump(Scene(None, 268, ()), 33, 0))

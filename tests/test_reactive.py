import unittest

from dashbot.agents.reactive import ReactivePlayer
from dashbot.vision import Box, Scene, Surface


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

    def test_waits_until_near_the_edge_of_a_platform(self) -> None:
        cube = Box(112, 200, 32, 32)
        player = ReactivePlayer()
        runway = Scene(cube, 268, (), (Surface(50, 340, 232),))
        edge = Scene(cube, 268, (), (Surface(50, 155, 232),))

        self.assertFalse(player.choose_jump(runway, 0, 0))
        self.assertTrue(player.choose_jump(edge, 100, 0))

    def test_discards_an_occluded_platform_after_its_last_real_observation(self) -> None:
        cube = Box(112, 200, 32, 32)
        player = ReactivePlayer()
        visible = Scene(cube, None, (), (Surface(80, 178, 232),))
        occluded = Scene(cube, None, ())

        self.assertFalse(player.choose_jump(visible, 0, 0))
        self.assertTrue(player.choose_jump(occluded, 35, 0))
        self.assertTrue(player.choose_jump(occluded, 70, 0))
        self.assertFalse(player.choose_jump(occluded, 105, 0))

    def test_keeps_floor_obstacle_when_floor_outline_is_also_a_surface(self) -> None:
        cube = Box(112, 236, 32, 32)
        floor_line = Surface(30, 390, 266)
        obstacle = Box(174, 231, 82, 35)
        scene = Scene(cube, 268, (obstacle,), (floor_line,))

        self.assertTrue(ReactivePlayer().choose_jump(scene, 0, 0))

    def test_jumps_later_for_a_wide_spike_group(self) -> None:
        cube = Box(112, 236, 32, 32)
        far = Scene(cube, 268, (Box(185, 241, 88, 27),))
        close = Scene(cube, 268, (Box(168, 241, 88, 27),))
        player = ReactivePlayer()

        self.assertFalse(player.choose_jump(far, 0, 0))
        self.assertTrue(player.choose_jump(close, 33, 0))

    def test_jumps_over_a_low_platform_when_floor_tracking_is_unavailable(self) -> None:
        cube = Box(112, 236, 32, 32)
        surfaces = (Surface(30, 390, 268), Surface(174, 260, 236))

        self.assertTrue(ReactivePlayer().choose_jump(Scene(cube, None, (), surfaces), 0, 0))

    def test_waits_longer_for_a_raised_landing_surface(self) -> None:
        cube = Box(112, 200, 32, 32)
        player = ReactivePlayer()
        far = Scene(cube, None, (), (Surface(50, 162, 232), Surface(260, 294, 200)))
        close = Scene(cube, None, (), (Surface(38, 150, 232), Surface(248, 282, 200)))

        self.assertFalse(player.choose_jump(far, 0, 0))
        self.assertTrue(player.choose_jump(close, 33, 0))

    def test_steps_off_edge_to_a_reachable_lower_platform(self) -> None:
        cube = Box(112, 200, 32, 32)
        edge = Surface(50, 155, 232)
        lower = Surface(187, 300, 249)
        scene = Scene(cube, None, (), (edge, lower))

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0, 0))

    def test_jumps_over_a_hazard_below_a_platform_edge(self) -> None:
        cube = Box(112, 200, 32, 32)
        edge = Surface(50, 155, 232)
        floor = Surface(0, 600, 268)
        clear = Scene(cube, 268, (), (edge,), floor_span=floor)
        hazardous = Scene(
            cube, 268, (), (edge,), floor_span=floor,
            floor_hazards=(Surface(160, 220, 268),),
        )

        self.assertFalse(ReactivePlayer().choose_jump(clear, 0, 0))
        self.assertTrue(ReactivePlayer().choose_jump(hazardous, 0, 0))

    def test_drops_to_a_clear_lower_runway_below_raised_spikes(self) -> None:
        cube = Box(112, 200, 32, 32)
        edge = Surface(50, 155, 232)
        lower = Surface(187, 420, 303)
        spikes = (Box(221, 175, 30, 30),)
        scene = Scene(cube, None, (), (edge, lower), raised_obstacles=spikes)

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0, 0))

    def test_holds_jump_before_landing_near_a_spike(self) -> None:
        player = ReactivePlayer()
        floor_y = 268
        spike = (Box(162, 240, 32, 28),)
        high = Scene(Box(112, 131, 32, 32), floor_y, spike)
        low = Scene(Box(112, 197, 32, 32), floor_y, spike)

        self.assertFalse(player.choose_jump(high, 0, 0))
        self.assertTrue(player.choose_jump(low, 33, 0))

    def test_ship_controls_height_and_keeps_input_through_one_missed_frame(self) -> None:
        player = ReactivePlayer()
        low = Scene(Box(215, 198, 40, 24), None, (), flying=True)
        high = Scene(Box(215, 151, 40, 24), None, (), flying=True)
        lost = Scene(None, None, ())

        self.assertTrue(player.choose_jump(low, 0, 0))
        self.assertTrue(player.choose_jump(lost, 32, 0))
        self.assertFalse(player.choose_jump(high, 64, 0))
        self.assertFalse(player.choose_jump(lost, 170, 0))

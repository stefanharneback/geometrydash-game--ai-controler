import unittest

import cv2
import numpy as np

from dashbot.agents.reactive import ReactivePlayer
from dashbot.game import Frame
from dashbot.vision import Box, Portal, Scene, Surface, analyze


def scene_with_gap(gap: int, *, airborne: bool = False) -> Scene:
    player = Box(112, 200 if airborne else 236, 32, 32)
    obstacle = Box(player.right + gap, 242, 28, 26)
    return Scene(player, 268, (obstacle,))


def falling_cube(elapsed_ms: float, *orbs: tuple[int, int], platforms: tuple[Surface, ...] = ()) -> Scene:
    """Drop a cube at 0.4 px/ms from center (235, 116) while orbs given by center scroll past."""
    width = 33.28
    top = 100 + 0.4 * elapsed_ms + width * 0.84 * 0.0105**2 * elapsed_ms**2 / 2
    shift = width * 0.0105 * elapsed_ms
    return Scene(
        Box(219, round(top), 33, 33), None, (), platforms, width,
        jump_orbs=tuple(Box(round(x - shift) - 8, y - 8, 16, 16) for x, y in orbs),
    )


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

    def test_jumps_for_a_wide_spike_group_when_frames_arrive_further_apart(self) -> None:
        cube = Box(112, 236, 31, 32)
        far = Scene(cube, 268, (Box(cube.right + 41, 241, 90, 27),), cube_width=33.28)
        close = Scene(cube, 268, (Box(cube.right + 26, 241, 90, 27),), cube_width=33.28)
        player = ReactivePlayer()

        self.assertFalse(player.choose_jump(far, 0, 12))
        self.assertTrue(player.choose_jump(close, 50, 0))

    def test_jumps_before_a_late_next_frame_for_a_wide_spike_group(self) -> None:
        cube = Box(112, 236, 31, 32)
        far = Scene(cube, 268, (Box(cube.right + 50, 241, 90, 27),), cube_width=33.28)
        close = Scene(cube, 268, (Box(cube.right + 36, 241, 90, 27),), cube_width=33.28)
        player = ReactivePlayer()

        self.assertFalse(player.choose_jump(far, 0, 2))
        self.assertTrue(player.choose_jump(close, 33.3, 4))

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

    def test_jumps_early_to_reach_a_platform_near_the_apex(self) -> None:
        cube = Box(112, 200, 32, 32)
        player = ReactivePlayer()
        far = Scene(cube, None, (), (Surface(92, 193, 232), Surface(227, 260, 167)))
        close = Scene(cube, None, (), (Surface(81, 182, 232), Surface(216, 249, 167)))

        self.assertFalse(player.choose_jump(far, 0, 0))
        self.assertTrue(player.choose_jump(close, 33, 0))

    def test_jumps_near_the_edge_to_reach_a_level_surface_beyond_a_spike(self) -> None:
        cube = Box(112, 160, 32, 32)
        player = ReactivePlayer()
        far = Scene(
            cube, None, (), (Surface(38, 173, 192), Surface(308, 342, 192)),
            raised_obstacles=(Box(225, 159, 29, 28),),
        )
        close = Scene(
            cube, None, (), (Surface(7, 142, 192), Surface(277, 311, 192)),
            raised_obstacles=(Box(194, 159, 29, 28),),
        )

        self.assertFalse(player.choose_jump(far, 0, 0))
        self.assertTrue(player.choose_jump(close, 66, 0))

    def test_steps_off_edge_to_a_reachable_lower_platform(self) -> None:
        cube = Box(112, 200, 32, 32)
        edge = Surface(50, 155, 232)
        lower = Surface(187, 300, 249)
        scene = Scene(cube, None, (), (edge, lower))

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0, 0))

    def test_holds_jump_when_the_lower_platform_is_in_a_spike_gap(self) -> None:
        cube = Box(219, 193, 32, 32)
        upper = Surface(144, 245, 225)
        lower = Surface(249, 391, 257)
        safe = Scene(cube, 258, (), (upper, lower))
        hazardous = Scene(
            cube, 258, (), (upper, lower), floor_hazards=(Surface(280, 310, 257),),
        )

        self.assertFalse(ReactivePlayer().choose_jump(safe, 100, 12))
        self.assertTrue(ReactivePlayer().choose_jump(hazardous, 100, 12))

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

    def test_ignores_a_ship_detection_when_the_cube_is_still_on_a_platform(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        platform = (Surface(183, 318, 226),)
        grounded = Scene(Box(213, 193, 38, 32), 292, (), platforms=platform, cube_width=33.28, flying=True)
        player = ReactivePlayer()

        self.assertTrue(grounded.grounded)
        self.assertFalse(player.act(Frame(pixels, 0), grounded, 16, False))

    def test_ignores_a_ship_detection_when_a_trail_raises_the_box_of_a_cube_on_the_floor(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        spikes = (Box(372, 235, 29, 28), Box(405, 235, 29, 28))
        merged = Scene(Box(213, 219, 38, 44), 263, spikes, cube_width=33.28, flying=True)
        player = ReactivePlayer()

        self.assertFalse(merged.grounded)
        self.assertFalse(player.act(Frame(pixels, 0), merged, 16, False))

    def test_waits_a_frame_before_flying_a_cube_that_stood_on_a_platform_below_a_ceiling(self) -> None:
        platform = (Surface(100, 500, 240),)
        cube = Scene(Box(220, 207, 33, 33), 340, (), platforms=platform, cube_width=33.28)
        merged = Scene(
            Box(213, 207, 38, 32), 340, (), platforms=platform, cube_width=33.28, flying=True,
            ceiling_y=37,
        )
        player = ReactivePlayer()

        self.assertFalse(player.choose_jump(cube, 0.0, 16))
        self.assertFalse(player.choose_jump(merged, 30.0, 16))
        self.assertTrue(player.choose_jump(merged, 60.0, 16))

    def test_ship_avoids_mid_height_ceiling_and_floor_obstacles(self) -> None:
        ship = Box(215, 170, 40, 20)
        ceiling_hazard = Scene(
            ship, 318, (), flying=True, cube_width=33.28, ceiling_y=42,
            flight_obstacles=(Box(340, 42, 45, 153),),
        )
        floor_hazard = Scene(
            ship, 318, (), flying=True, cube_width=33.28, ceiling_y=42,
            flight_obstacles=(Box(340, 165, 45, 153),),
        )
        mid_block_high_ship = Scene(
            Box(215, 155, 40, 20), 318, (), flying=True, cube_width=33.28, ceiling_y=42,
            flight_obstacles=(Box(340, 150, 45, 60),),
        )
        mid_block_low_ship = Scene(
            Box(215, 185, 40, 20), 318, (), flying=True, cube_width=33.28, ceiling_y=42,
            flight_obstacles=(Box(340, 150, 45, 60),),
        )

        self.assertFalse(ReactivePlayer().choose_jump(ceiling_hazard, 0, 0))
        self.assertTrue(ReactivePlayer().choose_jump(floor_hazard, 0, 0))
        self.assertTrue(ReactivePlayer().choose_jump(mid_block_high_ship, 0, 0))
        self.assertFalse(ReactivePlayer().choose_jump(mid_block_low_ship, 0, 0))

    def test_ship_aims_between_staggered_obstacles_when_close_to_the_gap(self) -> None:
        for top in (97, 142):
            with self.subTest(top=top):
                scene = Scene(
                    Box(220, top, 39, 35), 348, (),
                    flying=True, cube_width=33.28, ceiling_y=11,
                    flight_obstacles=(Box(238, 14, 68, 65), Box(373, 146, 186, 68)),
                )

                target = ReactivePlayer._fly_target_y(scene)
                self.assertGreater(target, 100)
                self.assertLess(target, 125)

    def test_triggers_jump_when_airborne_cube_reaches_a_jump_orb(self) -> None:
        cube = Box(112, 150, 32, 32)
        far_orb = Scene(cube, 268, (), jump_orbs=(Box(320, 148, 28, 28),))
        near_orb = Scene(cube, 268, (), jump_orbs=(Box(160, 148, 28, 28),))
        passed_orb = Scene(cube, 268, (), jump_orbs=(Box(60, 148, 28, 28),))

        self.assertFalse(ReactivePlayer().choose_jump(far_orb, 0, 0))
        self.assertTrue(ReactivePlayer().choose_jump(near_orb, 0, 0))
        self.assertFalse(ReactivePlayer().choose_jump(passed_orb, 0, 0))

    def test_defers_jump_when_rolling_onto_a_jump_pad_before_a_spike(self) -> None:
        cube = Box(112, 236, 32, 32)
        pad_first = Scene(
            cube, 268, (Box(185, 242, 28, 26),), jump_pads=(Box(162, 256, 30, 12),),
        )
        spike_first = Scene(
            cube, 268, (Box(162, 242, 28, 26),), jump_pads=(Box(210, 256, 30, 12),),
        )

        self.assertFalse(ReactivePlayer().choose_jump(pad_first, 0, 0))
        self.assertTrue(ReactivePlayer().choose_jump(spike_first, 0, 0))

    @staticmethod
    def _ceiling_cube_frame(*, with_spike: bool) -> np.ndarray:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 92), (639, 92), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 94), (251, 123), (0, 245, 0), -1)
        if with_spike:
            triangle = np.array([(276, 93), (290, 119), (304, 93)])
            cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)
        return pixels

    @staticmethod
    def _floor_cube_frame(*, with_spike: bool) -> np.ndarray:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (251, 266), (0, 245, 0), -1)
        if with_spike:
            triangle = np.array([(276, 267), (290, 241), (304, 267)])
            cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)
        return pixels

    def test_flips_gravity_on_portal_and_jumps_over_hanging_ceiling_spike(self) -> None:
        player = ReactivePlayer()
        portal_scene = Scene(
            Box(220, 200, 32, 32), 268, (),
            gravity_portals=(Portal(Box(220, 150, 28, 85), "gravity_up"),),
        )
        player.act(Frame(np.zeros((360, 640, 3), dtype=np.uint8), 0.0), portal_scene, 0.0, False)
        self.assertTrue(player._inverted)

        ceiling = self._ceiling_cube_frame(with_spike=True)
        self.assertTrue(player.act(Frame(ceiling, 50.0), analyze(ceiling), 0.0, False))

    def test_self_corrects_inverted_gravity_from_ceiling_grounding_and_back_to_floor(self) -> None:
        player = ReactivePlayer()
        ceiling = self._ceiling_cube_frame(with_spike=True)
        player.act(Frame(ceiling, 0.0), analyze(ceiling), 0.0, False)
        self.assertFalse(player._inverted)

        jumped = player.act(Frame(ceiling, 40.0), analyze(ceiling), 0.0, False)
        self.assertTrue(player._inverted)
        self.assertTrue(jumped)

        floor = self._floor_cube_frame(with_spike=True)
        player.act(Frame(floor, 80.0), analyze(floor), 0.0, False)
        self.assertTrue(player._inverted)

        jumped_floor = player.act(Frame(floor, 120.0), analyze(floor), 0.0, False)
        self.assertFalse(player._inverted)
        self.assertTrue(jumped_floor)

    def test_self_corrects_inverted_ship_thrust(self) -> None:
        player = ReactivePlayer()
        for ms, top in ((0.0, 142), (75.0, 154), (150.0, 177)):
            pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
            cv2.line(pixels, (0, 42), (639, 42), (245, 245, 245), 1)
            cv2.line(pixels, (0, 318), (639, 318), (245, 245, 245), 1)
            cv2.rectangle(pixels, (218, top), (252, top + 16), (0, 245, 0), -1)
            player.act(Frame(pixels, ms), analyze(pixels), 0.0, True)

        self.assertTrue(player._inverted)

    def test_ship_upward_inertia_after_release_does_not_flip_gravity(self) -> None:
        player = ReactivePlayer()
        for ms, top in ((0.0, 192), (75.0, 155), (150.0, 138)):
            pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
            cv2.line(pixels, (0, 42), (639, 42), (245, 245, 245), 1)
            cv2.line(pixels, (0, 318), (639, 318), (245, 245, 245), 1)
            cv2.rectangle(pixels, (218, top), (252, top + 16), (0, 245, 0), -1)
            player.act(Frame(pixels, ms), analyze(pixels), 0.0, False)

        self.assertFalse(player._inverted)

    def test_walks_off_pillar_even_when_pillar_itself_is_in_obstacles_and_floor_hazards(self) -> None:
        cube = Box(215, 158, 33, 33)
        pillar_top = Surface(215, 248, 191)
        floor = Surface(158, 482, 258)
        scene = Scene(
            cube,
            258,
            obstacles=(Box(215, 191, 33, 64),),
            platforms=(pillar_top,),
            cube_width=33.28,
            floor_span=floor,
            floor_hazards=(Surface(217, 225, 258), Surface(239, 246, 258)),
        )

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_steps_down_four_blocks_onto_wide_runway_and_trailing_edge_platform(self) -> None:
        tall_scene = Scene(
            Box(220, 112, 33, 33),
            345,
            (),
            platforms=(Surface(215, 286, 145), Surface(240, 560, 275)),
            cube_width=33.28,
        )
        trailing_scene = Scene(
            Box(219, 184, 33, 33),
            318,
            (),
            platforms=(Surface(208, 309, 217), Surface(376, 410, 251)),
            cube_width=33.28,
        )

        self.assertFalse(ReactivePlayer().choose_jump(tall_scene, 0.0, 0.0))
        self.assertFalse(ReactivePlayer().choose_jump(trailing_scene, 0.0, 0.0))

    def test_releases_jump_early_when_landing_toward_floor_or_pillar_jump_pad(self) -> None:
        player = ReactivePlayer()
        spike = Box(265, 240, 28, 28)
        pad = Box(210, 264, 24, 4)
        first = Scene(
            Box(155, 177, 33, 33), 268, (spike,), cube_width=33.28, jump_pads=(pad,),
        )
        second = Scene(
            Box(175, 202, 33, 33), 268, (spike,), cube_width=33.28, jump_pads=(),
        )
        self.assertFalse(player.choose_jump(first, 0.0, 0.0))
        self.assertFalse(player.choose_jump(second, 30.0, 0.0))

        airborne_pillar = Scene(
            Box(219, 152, 33, 33),
            289,
            (Box(256, 209, 34, 77),),
            platforms=(Surface(256, 290, 189),),
            cube_width=33.28,
            jump_pads=(Box(262, 184, 22, 5),),
        )
        self.assertFalse(ReactivePlayer().choose_jump(airborne_pillar, 0.0, 0.0))

    def test_does_not_prejump_over_flat_landable_block_when_descending_onto_it(self) -> None:
        player = ReactivePlayer()
        block = Box(268, 228, 34, 29)
        top = Surface(268, 302, 228)
        high = Scene(Box(190, 90, 33, 33), 260, (block,), platforms=(top,), cube_width=33.28)
        descending = Scene(Box(219, 154, 33, 33), 260, (block,), platforms=(top,), cube_width=33.28)

        self.assertFalse(player.choose_jump(high, 0.0, 0.0))
        self.assertFalse(player.choose_jump(descending, 33.0, 0.0))

    def test_applies_triple_spike_timing_to_split_adjacent_spike_contours(self) -> None:
        cube = Box(220, 188, 36, 36)
        platform = Surface(138, 576, 223)
        spikes = (
            Box(307, 193, 32, 30),
            Box(340, 192, 33, 31),
            Box(374, 192, 32, 31),
        )
        far_scene = Scene(cube, 226, spikes, platforms=(platform,), cube_width=33.28)
        near_spikes = (
            Box(281, 193, 32, 30),
            Box(314, 192, 33, 31),
            Box(348, 192, 32, 31),
        )
        near_scene = Scene(cube, 226, near_spikes, platforms=(platform,), cube_width=33.28)

        self.assertFalse(ReactivePlayer().choose_jump(far_scene, 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(near_scene, 0.0, 0.0))

    def test_jumps_earlier_for_two_block_tall_pillar_on_platform(self) -> None:
        cube = Box(220, 209, 33, 33)
        platform = Surface(76, 549, 242)
        tall_pillar = Scene(
            cube,
            275,
            (),
            platforms=(platform,),
            raised_obstacles=(Box(315, 174, 33, 65),),
            cube_width=33.28,
        )
        short_spike = Scene(
            cube,
            275,
            (),
            platforms=(platform,),
            raised_obstacles=(Box(315, 210, 33, 30),),
            cube_width=33.28,
        )

        self.assertTrue(ReactivePlayer().choose_jump(tall_pillar, 0.0, 0.0))
        self.assertFalse(ReactivePlayer().choose_jump(short_spike, 0.0, 0.0))

    def test_walks_off_three_block_tall_pillar_onto_clear_floor(self) -> None:
        cube = Box(220, 134, 33, 33)
        pillar = Surface(215, 250, 167)
        floor = Surface(120, 560, 267)
        scene = Scene(cube, 267, (), platforms=(pillar,), cube_width=33.28, floor_span=floor)

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_jumps_to_a_higher_column_that_blocks_the_fall_from_a_narrow_pillar(self) -> None:
        cube = Box(220, 141, 33, 33)
        pillar = Surface(230, 264, 174, 242)
        floor = Surface(62, 568, 275)

        def scene(*ahead: Surface) -> Scene:
            return Scene(cube, 275, (), platforms=(*ahead, pillar), cube_width=33.28, floor_span=floor)

        self.assertFalse(ReactivePlayer().choose_jump(scene(), 0.0, 0.0))
        # A floating block ends at the cube's level, so the falling cube passes under it.
        self.assertFalse(ReactivePlayer().choose_jump(scene(Surface(332, 366, 107, 174)), 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(scene(Surface(332, 366, 107, 242)), 0.0, 0.0))

    def test_hits_downward_orb_and_remembers_brief_occlusion_behind_passed_orb(self) -> None:
        player = ReactivePlayer()
        passed = Box(75, 228, 16, 16)
        upcoming = Box(250, 246, 16, 16)
        visible = Scene(Box(215, 195, 38, 38), 345, (), cube_width=33.28, jump_orbs=(passed, upcoming))
        occluded = Scene(Box(218, 225, 36, 36), 345, (), cube_width=33.28, jump_orbs=(passed,))

        self.assertTrue(player.choose_jump(visible, 0.0, 0.0))
        self.assertTrue(player.choose_jump(occluded, 20.0, 0.0))

    def test_suppresses_floor_prejump_when_descending_onto_three_block_pillar(self) -> None:
        player = ReactivePlayer()
        pillar = Surface(268, 302, 158)
        clipped = Box(268, 178, 34, 77)
        high = Scene(Box(190, 60, 33, 33), 258, (clipped,), platforms=(pillar,), cube_width=33.28)
        descending = Scene(Box(219, 105, 33, 33), 258, (clipped,), platforms=(pillar,), cube_width=33.28)

        self.assertFalse(player.choose_jump(high, 0.0, 0.0))
        self.assertFalse(player.choose_jump(descending, 32.0, 0.0))

    def test_ignores_tall_early_lead_for_clipped_block_and_merged_triple_cluster(self) -> None:
        cube = Box(220, 225, 30, 30)
        spiked_block = Scene(cube, 258, (Box(316, 209, 34, 49),), cube_width=33.28)
        self.assertFalse(ReactivePlayer().choose_jump(spiked_block, 0.0, 0.0))

        merged_far = Scene(
            cube, 258, (Box(300, 192, 191, 63),),
            platforms=(Surface(390, 490, 223),), cube_width=33.28,
        )
        merged_close = Scene(
            cube, 258, (Box(280, 192, 191, 63),),
            platforms=(Surface(370, 470, 223),), cube_width=33.28,
        )
        bot = ReactivePlayer()
        self.assertFalse(bot.choose_jump(merged_far, 0.0, 0.0))
        self.assertTrue(bot.choose_jump(merged_close, 33.0, 0.0))

    def test_delays_edge_jump_under_hanging_spikes_and_leads_spike_before_hanging(self) -> None:
        cube = Box(221, 168, 30, 30)
        under_spikes = Scene(
            cube, 266, (),
            platforms=(Surface(97, 299, 200), Surface(164, 266, 98)), cube_width=33.28,
        )
        clear_of_spikes = Scene(
            cube, 266, (),
            platforms=(Surface(63, 265, 200), Surface(130, 232, 98)), cube_width=33.28,
        )
        self.assertFalse(ReactivePlayer().choose_jump(under_spikes, 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(clear_of_spikes, 0.0, 0.0))

        floor_cube = Box(220, 227, 30, 30)
        spike = Box(305, 226, 30, 29)
        plain_spike = Scene(floor_cube, 258, (spike,), cube_width=33.28)
        before_hanging = Scene(
            floor_cube, 258, (spike,), platforms=(Surface(425, 460, 158),), cube_width=33.28,
        )
        self.assertFalse(ReactivePlayer().choose_jump(plain_spike, 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(before_hanging, 0.0, 0.0))

    def test_ship_pulls_over_overlapping_runway_instead_of_diving_across_wall(self) -> None:
        ship = Box(213, 122, 41, 30)
        scene = Scene(
            ship,
            348,
            (),
            flying=True,
            cube_width=33.28,
            ceiling_y=11,
            flight_obstacles=(Box(213, 146, 189, 68),),
        )

        self.assertTrue(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_waits_for_center_when_descending_onto_lower_orb(self) -> None:
        cube = Box(218, 146, 36, 37)
        early = Scene(cube, 278, (), cube_width=33.28, jump_orbs=(Box(268, 195, 28, 28),))
        centered = Scene(cube, 278, (), cube_width=33.28, jump_orbs=(Box(256, 195, 28, 28),))

        self.assertFalse(ReactivePlayer().choose_jump(early, 0.0, 16.0))
        self.assertTrue(ReactivePlayer().choose_jump(centered, 0.0, 16.0))

    def test_presses_in_time_for_an_orb_below_a_fast_fall(self) -> None:
        # The cube touches the orb after 85 ms and has passed it after 131 ms.
        player = ReactivePlayer()
        pressed_ms = next(
            ms for ms in range(0, 160, 16)
            if player.choose_jump(falling_cube(ms, (248, 195)), ms, 47)
        )
        self.assertLessEqual(pressed_ms + 35 + 47, 131)

        distant = ReactivePlayer()
        for ms in (0, 16, 32):
            self.assertFalse(distant.choose_jump(falling_cube(ms, (248, 300)), ms, 47))

    def test_releases_a_spent_press_before_pressing_for_an_orb(self) -> None:
        player = ReactivePlayer()
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        decisions = [
            player.act(Frame(pixels, ms), falling_cube(ms, (248, 195)), 16, held)
            for ms, held in ((0, True), (16, True), (33, False), (50, True))
        ]
        self.assertEqual(decisions, [False, False, True, True])

    def test_keeps_an_orb_covered_by_the_cube_while_later_orbs_are_visible(self) -> None:
        player = ReactivePlayer()
        later = ((390, 160), (525, 195))
        self.assertFalse(player.choose_jump(falling_cube(0, (272, 195), *later), 0, 16))
        self.assertTrue(player.choose_jump(falling_cube(33, (272, 195), *later), 33, 16))
        self.assertTrue(player.choose_jump(falling_cube(66, *later), 66, 16))

    def test_ignores_an_orb_shape_in_the_trail_behind_a_grounded_cube(self) -> None:
        cube, platform = Box(219, 210, 33, 33), Surface(179, 400, 243)
        ahead, trail = (
            Scene(cube, None, (), (platform,), 33.28, jump_orbs=(Box(left, 211, 16, 18),))
            for left in (262, 203)
        )

        self.assertTrue(ReactivePlayer().choose_jump(ahead, 0, 16))
        self.assertFalse(ReactivePlayer().choose_jump(trail, 0, 16))

    def test_waits_to_leave_the_floor_for_an_orb_above_a_wide_spike_row(self) -> None:
        def approach(
            player: ReactivePlayer, ms: int, orb_x: int, top: int, orb: bool = True, spikes: int = 6,
        ) -> bool:
            size = 33 if top == 232 else 41
            row = tuple(Box(orb_x - 78 + 34 * i, 253, 21, 9) for i in range(spikes))
            orbs = (Box(orb_x - 8, 208, 16, 16),) if orb else ()
            cube = Box(235 - size // 2, top, size, size)
            return player.choose_jump(Scene(cube, 265, row, (), 33.28, jump_orbs=orbs), ms, 16)

        landing = ((0, 416, 177), (17, 410, 184), (34, 404, 191), (85, 386, 232))
        player = ReactivePlayer()
        self.assertEqual([approach(player, *step) for step in landing], [False] * 4)
        self.assertTrue(approach(player, 119, 374, 232))

        # Without an orb, or before a row that one jump clears, the usual distance applies.
        for change in ({"orb": False}, {"spikes": 3}):
            with self.subTest(change):
                player = ReactivePlayer()
                self.assertTrue([approach(player, *step, **change) for step in landing][1])

    def test_leaves_the_floor_earlier_for_a_wide_two_block_step(self) -> None:
        def step(gap: int, height: int) -> Scene:
            cube = Box(221, 233, 30, 30)
            block = Box(cube.right + gap, 263 - height, 169, height - 3)
            surface = Surface(block.left, block.right, block.top)
            return Scene(cube, 263, (block,), (surface,), 33.28)

        self.assertFalse(ReactivePlayer().choose_jump(step(80, 66), 0, 16))
        self.assertTrue(ReactivePlayer().choose_jump(step(62, 66), 0, 16))
        self.assertFalse(ReactivePlayer().choose_jump(step(62, 33), 0, 16))

    def test_lands_on_the_floor_before_a_surface_below_it(self) -> None:
        def scene(floor_right: int) -> Scene:
            return Scene(
                Box(218, 173, 36, 36), 225, (), (Surface(246, 391, 257),), 33.28,
                raised_obstacles=(Box(246, 225, 99, 29),), floor_span=Surface(42, floor_right, 225),
            )

        self.assertIsNone(scene(345).landing_platform)
        self.assertFalse(ReactivePlayer().choose_jump(scene(345), 0, 16))
        # Past the end of the upper surface, the lower one is the landing.
        self.assertEqual(scene(200).landing_platform.y, 257)

    def test_lands_before_using_an_orb_beyond_a_platform_edge(self) -> None:
        platform = Surface(100, 500, 160)
        blocked, falling = ReactivePlayer(), ReactivePlayer()
        times = (0, 16, 32, 48)
        self.assertFalse(any(
            blocked.choose_jump(falling_cube(ms, (295, 140), platforms=(platform,)), ms, 16)
            for ms in times
        ))
        self.assertTrue(any(falling.choose_jump(falling_cube(ms, (295, 140)), ms, 16) for ms in times))

    def test_walks_off_raised_platform_toward_lower_parabolic_orb(self) -> None:
        cube = Box(221, 148, 30, 30)
        slab = Surface(186, 250, 178)
        drop_orb = Scene(
            cube, None, (), platforms=(slab,), cube_width=33.28, jump_orbs=(Box(315, 227, 16, 16),),
        )
        high_orb = Scene(
            cube, None, (), platforms=(slab,), cube_width=33.28, jump_orbs=(Box(315, 110, 16, 16),),
        )

        self.assertFalse(ReactivePlayer().choose_jump(drop_orb, 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(high_orb, 0.0, 0.0))

    def test_steps_down_five_block_pillar_to_wide_runway(self) -> None:
        cube = Box(218, 67, 35, 33)
        scene = Scene(
            cube,
            302,
            (),
            platforms=(Surface(246, 280, 101), Surface(381, 448, 270)),
            cube_width=33.28,
        )

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_flips_gravity_when_approaching_portal_becomes_occluded_on_entry(self) -> None:
        player = ReactivePlayer()
        player._inverted = True
        cube = Box(220, 120, 30, 30)
        pixels = np.full((360, 640, 3), (80, 110, 10), dtype=np.uint8)
        approaching = Scene(
            cube, 258, (), cube_width=33.28,
            gravity_portals=(Portal(Box(265, 115, 45, 78), "gravity_down"),),
        )
        occluded = Scene(cube, 258, (), cube_width=33.28)

        player.act(Frame(pixels, 0.0), approaching, 0.0, False)
        self.assertTrue(player._inverted)
        player.act(Frame(pixels, 90.0), occluded, 0.0, False)
        self.assertFalse(player._inverted)

    def test_does_not_step_down_through_overhead_coin_pillar(self) -> None:
        cube = Box(218, 141, 33, 33)
        scene = Scene(
            cube,
            309,
            (),
            platforms=(
                Surface(198, 232, 174),
                Surface(315, 349, 276),
                Surface(315, 349, 141),
            ),
            cube_width=33.28,
        )

        self.assertTrue(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_steps_down_under_a_high_ledge_with_a_spike_on_top(self) -> None:
        scene = Scene(
            Box(215, 179, 42, 42),
            298,
            (Box(282, 232, 135, 63),),
            platforms=(Surface(215, 249, 232), Surface(282, 316, 162), Surface(282, 417, 263)),
            cube_width=33.28,
            raised_obstacles=(Box(285, 131, 29, 28), Box(386, 232, 29, 28)),
            floor_hazards=(Surface(250, 281, 298),),
        )

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 16.0))

    def test_jumps_when_the_lower_platform_is_a_narrow_block_with_a_block_above(self) -> None:
        scene = Scene(
            Box(221, 111, 30, 30),
            311,
            (),
            platforms=(Surface(161, 262, 144), Surface(296, 330, 76), Surface(296, 330, 177)),
            cube_width=33.28,
        )

        self.assertTrue(ReactivePlayer().choose_jump(scene, 0.0, 16.0))

    def test_flips_inverted_ship_when_pinned_on_wrong_boundary(self) -> None:
        player = ReactivePlayer()
        player._inverted = True
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 11), (639, 11), (245, 245, 245), 1)
        cv2.line(pixels, (0, 348), (639, 348), (245, 245, 245), 1)
        cv2.rectangle(pixels, (218, 319), (252, 334), (0, 245, 0), -1)
        scene = analyze(pixels)

        for ms in (0.0, 75.0, 150.0):
            player.act(Frame(pixels, ms), scene, 0.0, False)

        self.assertFalse(player._inverted)

    def test_ship_navigates_diagonal_staircase_using_near_horizon(self) -> None:
        ship = Box(213, 80, 44, 24)
        upper_stairs = (
            Box(280, 14, 34, 65),
            Box(314, 48, 34, 65),
            Box(348, 82, 34, 65),
            Box(382, 116, 34, 65),
            Box(416, 150, 34, 65),
        )
        lower_stairs = (
            Box(245, 248, 34, 97),
            Box(279, 281, 34, 64),
            Box(313, 313, 34, 32),
        )
        scene = Scene(
            ship,
            348,
            (),
            flying=True,
            cube_width=33.28,
            ceiling_y=11,
            flight_obstacles=(*upper_stairs, *lower_stairs),
        )

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_delays_raised_spike_jump_under_hanging_spike_and_walks_off_under_low_ceiling(self) -> None:
        for ceiling_y in (77, 60):
            with self.subTest(ceiling_y=ceiling_y):
                hanging = Scene(
                    Box(220, 165, 30, 30),
                    268,
                    (),
                    platforms=(Surface(150, 340, 195), Surface(215, 260, ceiling_y)),
                    raised_obstacles=(Box(282, 165, 28, 28),),
                    cube_width=33.28,
                )
                self.assertFalse(ReactivePlayer().choose_jump(hanging, 0.0, 0.0))

        low_ceiling_edge = Scene(
            Box(220, 172, 30, 30),
            304,
            (),
            platforms=(Surface(180, 248, 204), Surface(232, 390, 101)),
            cube_width=33.28,
        )
        self.assertFalse(ReactivePlayer().choose_jump(low_ceiling_edge, 0.0, 0.0))

    def test_waits_for_center_orb_hit_before_far_higher_floating_slab(self) -> None:
        cube = Box(218, 145, 34, 34)
        early = Scene(
            cube,
            280,
            (),
            platforms=(Surface(394, 460, 145),),
            cube_width=33.28,
            jump_orbs=(Box(265, 170, 18, 18),),
        )
        centered = Scene(
            cube,
            280,
            (),
            platforms=(Surface(364, 430, 145),),
            cube_width=33.28,
            jump_orbs=(Box(235, 170, 18, 18),),
        )

        self.assertFalse(ReactivePlayer().choose_jump(early, 0.0, 16.0))
        self.assertTrue(ReactivePlayer().choose_jump(centered, 0.0, 16.0))

    def test_does_not_early_prejump_triple_spike_while_landing_on_floor(self) -> None:
        player = ReactivePlayer()
        high = Scene(
            Box(218, 134, 34, 34),
            268,
            (Box(358, 238, 32, 30), Box(391, 238, 32, 30), Box(424, 238, 32, 30)),
            cube_width=33.28,
        )
        low = Scene(
            Box(218, 195, 34, 34),
            268,
            (Box(325, 238, 32, 30), Box(358, 238, 32, 30), Box(391, 238, 32, 30)),
            cube_width=33.28,
        )

        self.assertFalse(player.choose_jump(high, 0.0, 0.0))
        self.assertFalse(player.choose_jump(low, 32.0, 0.0))

    def test_does_not_delay_raised_spike_or_triple_spike_under_wide_corridor_roof(self) -> None:
        corridor_scene = Scene(
            Box(218, 155, 34, 34),
            268,
            (),
            platforms=(Surface(140, 440, 189), Surface(169, 506, 88)),
            raised_obstacles=(Box(279, 159, 29, 29),),
            cube_width=33.28,
        )
        triple_under_hanging = Scene(
            Box(218, 155, 34, 34),
            268,
            (),
            platforms=(Surface(140, 440, 189), Surface(215, 260, 77)),
            raised_obstacles=(
                Box(282, 160, 29, 29),
                Box(316, 160, 29, 29),
                Box(350, 160, 29, 29),
            ),
            cube_width=33.28,
        )

        self.assertTrue(ReactivePlayer().choose_jump(corridor_scene, 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(triple_under_hanging, 0.0, 0.0))

    def test_recognizes_triple_spike_adjacent_to_flat_landable_block(self) -> None:
        unmerged = Scene(
            Box(190, 223, 34, 34),
            257,
            (
                Box(271, 228, 29, 29),
                Box(305, 228, 29, 29),
                Box(339, 229, 29, 28),
                Box(370, 228, 34, 29),
            ),
            platforms=(Surface(370, 404, 228),),
            cube_width=33.28,
        )
        merged = Scene(
            Box(190, 223, 34, 34),
            257,
            (
                Box(271, 228, 29, 29),
                Box(305, 228, 29, 29),
                Box(339, 228, 65, 29),
            ),
            platforms=(Surface(370, 404, 228),),
            cube_width=33.28,
        )

        for scene in (unmerged, merged):
            cluster = ReactivePlayer._spike_cluster_width(scene, 47, 33.28)
            self.assertIsNotNone(cluster)
            self.assertGreaterEqual(cluster, 33.28 * 2.35)
            self.assertLessEqual(cluster, 33.28 * 3.55)
            self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_suppresses_floor_prejump_when_descending_onto_pillar_past_floor_spike(self) -> None:
        player = ReactivePlayer()
        high = Scene(
            Box(218, 126, 34, 34),
            262,
            (Box(280, 234, 29, 28),),
            platforms=(Surface(310, 344, 199),),
            cube_width=33.28,
        )
        low = Scene(
            Box(218, 163, 34, 34),
            262,
            (Box(249, 234, 29, 28),),
            platforms=(Surface(280, 314, 199),),
            cube_width=33.28,
        )

        self.assertFalse(player.choose_jump(high, 0.0, 0.0))
        self.assertFalse(player.choose_jump(low, 32.0, 0.0))

    def test_walks_off_narrow_pillar_under_hanging_spike_and_steps_down_to_lower_pillar(self) -> None:
        cube = Box(221, 127, 30, 30)
        with_lower = Scene(
            cube,
            259,
            (),
            platforms=(
                Surface(207, 241, 159),
                Surface(207, 241, 58),
                Surface(342, 376, 227),
            ),
            cube_width=33.28,
        )
        without_lower = Scene(
            cube,
            259,
            (),
            platforms=(
                Surface(207, 241, 159),
                Surface(207, 241, 58),
            ),
            cube_width=33.28,
        )

        self.assertFalse(ReactivePlayer().choose_jump(with_lower, 0.0, 0.0))
        self.assertFalse(ReactivePlayer().choose_jump(without_lower, 0.0, 0.0))

    def test_platform_takeoff_allows_downstream_spikes_past_safe_landing_zone(self) -> None:
        scene = Scene(
            Box(190, 213, 33, 33),
            347,
            (),
            platforms=(Surface(118, 219, 246), Surface(286, 489, 211)),
            raised_obstacles=(Box(357, 180, 29, 28), Box(390, 180, 29, 28)),
            cube_width=33.28,
        )

        takeoff = ReactivePlayer()._platform_takeoff(scene, 219, 246)
        self.assertIsNotNone(takeoff)
        self.assertLessEqual(takeoff, 219)

    def test_prejumps_merged_triple_spike_block_when_landing_after_portal(self) -> None:
        player = ReactivePlayer()
        high = Scene(
            Box(217, 155, 37, 37),
            258,
            (Box(290, 192, 156, 63),),
            platforms=(Surface(378, 445, 223),),
            cube_width=33.28,
        )
        low = Scene(
            Box(217, 201, 37, 37),
            258,
            (Box(264, 192, 156, 63),),
            platforms=(Surface(352, 419, 223),),
            cube_width=33.28,
        )

        self.assertFalse(player.choose_jump(high, 0.0, 0.0))
        self.assertTrue(player.choose_jump(low, 32.0, 0.0))

    def test_treats_double_floor_spike_before_two_block_pillar_as_triple_spike_window(self) -> None:
        scene = Scene(
            Box(190, 242, 33, 33),
            275,
            (Box(270, 243, 30, 29), Box(304, 243, 31, 29)),
            platforms=(Surface(336, 369, 209),),
            cube_width=33.28,
        )

        cluster = ReactivePlayer._spike_cluster_width(scene, 47, 33.28)
        self.assertIsNotNone(cluster)
        self.assertGreaterEqual(cluster, 33.28 * 2.35)
        self.assertLessEqual(cluster, 33.28 * 3.55)
        self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_waits_to_land_on_bottom_edge_platform_before_edge_jumping(self) -> None:
        scene = Scene(
            Box(219, 275, 34, 35),
            None,
            (),
            platforms=(Surface(138, 273, 339), Surface(476, 510, 340)),
            cube_width=33.28,
            frame_height=360,
        )

        self.assertFalse(ReactivePlayer().choose_jump(scene, 0.0, 0.0))

    def test_ship_releases_early_on_fast_climb_to_avoid_ceiling_overshoot(self) -> None:
        player = ReactivePlayer()
        saw = (Box(313, 181, 132, 133),)
        s0 = Scene(
            Box(216, 238, 42, 30), 348, (), flying=True,
            cube_width=33.28, ceiling_y=11, flight_obstacles=saw,
        )
        s1 = Scene(
            Box(216, 203, 42, 30), 348, (), flying=True,
            cube_width=33.28, ceiling_y=11, flight_obstacles=saw,
        )
        s2 = Scene(
            Box(220, 148, 39, 44), 348, (), flying=True,
            cube_width=33.28, ceiling_y=11, flight_obstacles=saw,
        )

        self.assertTrue(player.choose_jump(s0, 0.0, 16.0))
        self.assertTrue(player.choose_jump(s1, 150.0, 16.0))
        self.assertFalse(player.choose_jump(s2, 290.0, 16.0))

    def test_flips_gravity_when_player_is_occluded_inside_portal(self) -> None:
        player = ReactivePlayer()
        pixels = np.full((360, 640, 3), (80, 110, 10), dtype=np.uint8)
        approaching = Scene(
            Box(216, 113, 40, 40), 258, (), cube_width=33.28,
            gravity_portals=(Portal(Box(261, 136, 46, 78), "gravity_up"),),
        )
        occluded = Scene(
            None, 258, (), cube_width=33.28,
            gravity_portals=(Portal(Box(524, 136, 44, 78), "gravity_down"),),
        )
        past = Scene(
            Box(217, 124, 35, 34), 258, (), cube_width=33.28,
            gravity_portals=(Portal(Box(466, 136, 44, 78), "gravity_down"),),
        )

        player.act(Frame(pixels, 0.0), approaching, 16.0, False)
        self.assertFalse(player._inverted)
        player.act(Frame(pixels, 150.0), occluded, 16.0, False)
        self.assertFalse(player._inverted)
        player.act(Frame(pixels, 300.0), past, 16.0, False)
        self.assertTrue(player._inverted)

    def test_times_platform_jump_toward_upcoming_orb_and_waits_for_center_on_orb_chain(self) -> None:
        plat = Surface(48, 284, 247)
        orb = Box(386, 197, 33, 32)
        early_plat = Scene(
            Box(221, 217, 30, 30), 281, (),
            platforms=(plat,), jump_orbs=(orb,), cube_width=33.28,
        )
        ready_plat = Scene(
            Box(243, 217, 30, 30), 281, (),
            platforms=(plat,), jump_orbs=(orb,), cube_width=33.28,
        )
        self.assertFalse(ReactivePlayer().choose_jump(early_plat, 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(ready_plat, 0.0, 0.0))

        cube = Box(218, 175, 34, 34)
        early_chain = Scene(
            cube, 280, (), cube_width=33.28,
            jump_orbs=(Box(256, 200, 28, 28), Box(396, 155, 28, 28)),
        )
        centered_chain = Scene(
            cube, 280, (), cube_width=33.28,
            jump_orbs=(Box(224, 200, 28, 28), Box(364, 155, 28, 28)),
        )
        self.assertFalse(ReactivePlayer._should_hit_orb(early_chain, 16.0))
        self.assertTrue(ReactivePlayer._should_hit_orb(centered_chain, 16.0))

    def test_walks_off_supported_bottom_edge_blackout_step_when_no_platform_is_reachable(self) -> None:
        distant = Scene(
            Box(215, 288, 33, 33),
            None,
            (),
            platforms=(Surface(165, 232, 320), Surface(435, 469, 301)),
            cube_width=33.28,
            frame_height=360,
        )
        reachable = Scene(
            Box(215, 288, 33, 33),
            None,
            (),
            platforms=(Surface(165, 232, 320), Surface(330, 364, 301)),
            cube_width=33.28,
            frame_height=360,
        )

        self.assertFalse(ReactivePlayer().choose_jump(distant, 0.0, 0.0))
        self.assertTrue(ReactivePlayer().choose_jump(reachable, 0.0, 0.0))

    def test_does_not_drop_below_spikes_onto_hazardous_floor(self) -> None:
        cube = Box(221, 202, 30, 30)
        pillar = Surface(189, 223, 234)
        overhead_spike = (Box(329, 183, 20, 17),)
        hazardous = Scene(
            cube, 266, (),
            platforms=(pillar,),
            raised_obstacles=overhead_spike,
            floor_hazards=(Surface(250, 300, 266),),
            cube_width=33.28,
        )
        clear = Scene(
            cube, 266, (),
            platforms=(pillar,),
            raised_obstacles=overhead_spike,
            floor_hazards=(),
            cube_width=33.28,
        )

        self.assertTrue(ReactivePlayer().choose_jump(hazardous, 0.0, 0.0))
        self.assertFalse(ReactivePlayer().choose_jump(clear, 0.0, 0.0))

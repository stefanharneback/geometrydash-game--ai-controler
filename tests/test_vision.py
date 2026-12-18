import unittest

import cv2
import numpy as np

from dashbot.vision import (
    analyze, attempt_banner_visible, level_complete_visible, menu_visible, new_best_visible,
)


class VisionTests(unittest.TestCase):
    def test_finds_small_spike_in_front_of_the_player(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.circle(pixels, (119, 257), 3, (0, 245, 0), -1)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        for left in (64, 194, 240):
            triangle = np.array([(left, 267), (left + 14, 255), (left + 28, 267)])
            cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)

        scene = analyze(pixels)

        self.assertTrue(scene.grounded)
        self.assertEqual(scene.floor_y, 268)
        self.assertEqual(len(scene.obstacles), 3)
        self.assertAlmostEqual(scene.obstacle_gap, 34, delta=4)
        self.assertFalse(menu_visible(pixels))

    def test_blank_scene_has_no_tracking(self) -> None:
        scene = analyze(np.zeros((360, 640, 3), dtype=np.uint8))
        self.assertIsNone(scene.player)
        self.assertIsNone(scene.floor_y)
        self.assertIsNone(scene.obstacle_gap)
        self.assertFalse(scene.grounded)

    def test_tracks_a_lime_cube_with_a_blue_center(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 258), (639, 258), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 227), (250, 256), (0, 255, 128), -1)
        cv2.rectangle(pixels, (230, 237), (241, 247), (215, 60, 35), -1)

        scene = analyze(pixels)

        self.assertTrue(scene.grounded)
        self.assertAlmostEqual(scene.player.center_x, 235.5, delta=1)

    def test_tracks_a_cube_on_a_floating_platform_without_a_floor(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.rectangle(pixels, (144, 180), (177, 191), (44, 32, 30), -1)
        cv2.rectangle(pixels, (144, 180), (177, 191), (245, 245, 245), 1)
        cv2.rectangle(pixels, (132, 148), (163, 178), (0, 245, 0), -1)

        scene = analyze(pixels)

        self.assertIsNone(scene.floor_y)
        self.assertEqual(scene.support.y, 180)
        self.assertTrue(scene.grounded)

    def test_platform_top_does_not_replace_the_visible_floor(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.rectangle(pixels, (30, 230), (600, 264), (44, 32, 30), -1)
        cv2.line(pixels, (30, 230), (600, 230), (245, 245, 245), 1)
        cv2.line(pixels, (120, 264), (510, 264), (240, 240, 240), 1)
        cv2.rectangle(pixels, (132, 199), (163, 230), (0, 245, 0), -1)

        scene = analyze(pixels)

        self.assertEqual(scene.floor_y, 264)
        self.assertEqual(scene.support.right, 601)

    def test_bright_green_particles_do_not_join_stepped_platforms(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.circle(pixels, (254, 270), 21, (198, 255, 146), -1)
        for left, top, right in ((170, 256, 250), (270, 274, 365)):
            cv2.rectangle(pixels, (left, top), (right, 359), (44, 32, 30), -1)
            cv2.rectangle(pixels, (left, top), (right, 359), (255, 214, 255), 1)
        cv2.rectangle(pixels, (220, 223), (250, 254), (0, 245, 0), -1)

        scene = analyze(pixels)

        self.assertEqual(scene.support.y, 256)
        self.assertTrue(any(surface.left == 270 and surface.y == 274 for surface in scene.platforms))

    def test_keeps_a_green_tinted_platform_outline(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.rectangle(pixels, (270, 180), (303, 212), (44, 32, 30), -1)
        cv2.rectangle(pixels, (270, 180), (303, 212), (194, 240, 222), 1)

        scene = analyze(pixels)

        self.assertTrue(any(surface.left == 270 and surface.y == 180 for surface in scene.platforms))

    def test_detects_a_tinted_floor_line(self) -> None:
        pixels = np.full((360, 640, 3), (35, 7, 180), dtype=np.uint8)
        cv2.line(pixels, (0, 259), (639, 259), (136, 112, 250), 1)
        cv2.rectangle(pixels, (220, 226), (250, 257), (0, 245, 0), -1)

        scene = analyze(pixels)

        self.assertEqual(scene.floor_y, 259)
        self.assertTrue(scene.grounded)

    def test_retry_banner_requires_both_words_and_a_percentage(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.rectangle(pixels, (145, 118), (275, 147), (0, 210, 250), -1)
        cv2.rectangle(pixels, (324, 118), (479, 147), (0, 210, 250), -1)
        self.assertFalse(new_best_visible(pixels))

        cv2.rectangle(pixels, (285, 179), (351, 208), (245, 245, 245), -1)
        self.assertTrue(new_best_visible(pixels))
        self.assertFalse(level_complete_visible(pixels))

    def test_attempt_banner_requires_a_separate_number(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        for index in range(7):
            left = 230 + index * 22
            cv2.rectangle(pixels, (left, 78), (left + 17, 95), (245, 245, 245), -1)

        self.assertFalse(attempt_banner_visible(pixels))

        cv2.rectangle(pixels, (402, 74), (420, 95), (245, 245, 245), -1)
        self.assertTrue(attempt_banner_visible(pixels))

    def test_completion_detector_requires_panel_and_title(self) -> None:
        for offset in (0, -22):
            with self.subTest(offset=offset):
                pixels = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.rectangle(pixels, (137, 30 + offset), (503, 56 + offset), (40, 225, 175), -1)
                cv2.rectangle(pixels, (100, 30 + offset), (128, 56 + offset), (230, 222, 20), -1)
                cv2.rectangle(pixels, (510, 30 + offset), (539, 56 + offset), (230, 222, 20), -1)
                self.assertFalse(level_complete_visible(pixels))

                cv2.rectangle(pixels, (175, 90 + offset), (463, 111 + offset), (40, 225, 175), -1)
                self.assertTrue(level_complete_visible(pixels))
                self.assertFalse(new_best_visible(pixels))

    def test_completion_banner_requires_two_aligned_words(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        color = (10, 230, 160)
        for index in range(5):
            left = 95 + index * 29
            cv2.rectangle(pixels, (left, 121), (left + 25, 151), color, -1)
        for index in range(8):
            left = 262 + index * 32
            cv2.rectangle(pixels, (left, 121), (left + 27, 154), color, -1)

        self.assertFalse(level_complete_visible(pixels))

        cv2.rectangle(pixels, (521, 121), (537, 148), color, -1)
        self.assertTrue(level_complete_visible(pixels))

    def test_raised_spike_has_a_dark_core_unlike_a_glowing_marker(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 285), (639, 285), (240, 240, 240), 1)
        cv2.line(pixels, (100, 230), (500, 230), (245, 245, 245), 1)
        triangle = np.array([(335, 229), (350, 201), (366, 229)])
        cv2.fillConvexPoly(pixels, triangle, (24, 24, 24))
        cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)
        cv2.circle(pixels, (425, 213), 16, (179, 250, 167), -1)

        obstacles = analyze(pixels).raised_obstacles

        self.assertEqual(len(obstacles), 1)
        self.assertLess(obstacles[0].left, 350)
        self.assertGreater(obstacles[0].right, 350)

    def test_prefers_the_cube_over_a_larger_colored_marker(self) -> None:
        pixels = np.full((360, 640, 3), (30, 50, 140), dtype=np.uint8)
        cv2.line(pixels, (0, 259), (639, 259), (240, 240, 240), 1)
        cv2.circle(pixels, (166, 160), 24, (21, 244, 115), -1)
        cv2.rectangle(pixels, (220, 226), (250, 257), (0, 245, 0), -1)

        scene = analyze(pixels)

        self.assertAlmostEqual(scene.player.center_x, 235, delta=1)
        self.assertFalse(scene.flying)

    def test_detects_ceiling_and_flight_obstacles_while_flying(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 42), (639, 42), (245, 245, 245), 1)
        cv2.line(pixels, (0, 318), (639, 318), (245, 245, 245), 1)
        cv2.rectangle(pixels, (218, 170), (252, 187), (0, 245, 0), -1)
        for left, top, right, bottom in ((340, 46, 385, 165), (440, 145, 490, 205)):
            cv2.rectangle(pixels, (left, top), (right, bottom), (32, 24, 24), -1)
            cv2.rectangle(pixels, (left, top), (right, bottom), (245, 245, 245), 1)

        scene = analyze(pixels)

        self.assertTrue(scene.flying)
        self.assertEqual(scene.ceiling_y, 42)
        self.assertEqual(scene.floor_y, 318)
        self.assertEqual(len(scene.flight_obstacles), 2)
        self.assertEqual(scene.flight_obstacles[0].left, 340)
        self.assertEqual(scene.flight_obstacles[1].left, 440)

    def test_detects_yellow_jump_pad_and_excludes_it_from_floor_obstacles(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (200, 255), (232, 267), (0, 230, 255), -1)
        cv2.rectangle(pixels, (204, 258), (228, 265), (245, 245, 245), 1)
        triangle = np.array([(290, 267), (304, 240), (318, 267)])
        cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_pads), 1)
        self.assertEqual(scene.jump_orbs, ())
        self.assertEqual(len(scene.obstacles), 1)
        self.assertGreaterEqual(scene.obstacles[0].left, 285)

    def test_detects_floating_yellow_jump_orb(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.circle(pixels, (310, 185), 14, (0, 230, 255), -1)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_orbs), 1)
        self.assertEqual(scene.jump_pads, ())
        self.assertAlmostEqual(scene.jump_orbs[0].center_x, 310, delta=2)

    def test_detects_strongly_tinted_cyan_floor_line(self) -> None:
        pixels = np.full((360, 640, 3), (90, 20, 70), dtype=np.uint8)
        cv2.line(pixels, (0, 260), (639, 260), (250, 230, 20), 1)
        cv2.rectangle(pixels, (220, 229), (250, 258), (0, 245, 0), -1)

        scene = analyze(pixels)

        self.assertEqual(scene.floor_y, 260)
        self.assertTrue(scene.grounded)

    def test_detects_pink_and_cyan_jump_pads_and_orbs(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (200, 256), (232, 267), (220, 40, 255), -1)
        cv2.rectangle(pixels, (280, 256), (312, 267), (255, 230, 20), -1)
        cv2.circle(pixels, (380, 180), 14, (220, 40, 255), -1)
        cv2.circle(pixels, (460, 175), 14, (255, 230, 20), -1)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_pads), 2)
        self.assertEqual(len(scene.jump_orbs), 2)
        self.assertEqual(scene.obstacles, ())

    def test_detects_yellow_and_blue_gravity_portals(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (300, 155), (328, 240), (0, 230, 255), -1)
        cv2.rectangle(pixels, (420, 155), (448, 240), (255, 160, 20), -1)

        scene = analyze(pixels)

        self.assertEqual(
            [(portal.kind, portal.box.left) for portal in scene.gravity_portals],
            [("gravity_up", 300), ("gravity_down", 420)],
        )
        self.assertEqual(scene.jump_pads, ())
        self.assertEqual(scene.jump_orbs, ())

    def test_canonicalizes_mirrored_scene_when_avatar_is_on_the_right(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (389, 237), (419, 266), (0, 245, 0), -1)
        triangle = np.array([(330, 267), (344, 240), (358, 267)])
        cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)

        scene = analyze(pixels)

        self.assertTrue(scene.mirrored)
        self.assertTrue(scene.grounded)
        self.assertAlmostEqual(scene.player.center_x, 235.5, delta=2)
        self.assertIsNotNone(scene.obstacle_gap)
        self.assertGreaterEqual(scene.obstacle_gap, 25)
        self.assertLessEqual(scene.obstacle_gap, 40)

    def test_completion_detector_rejects_solid_teal_green_background(self) -> None:
        pixels = np.full((360, 640, 3), (95, 190, 0), dtype=np.uint8)

        self.assertFalse(level_complete_visible(pixels))

    def test_tracks_lime_cube_on_bright_green_polargeist_background(self) -> None:
        pixels = np.full((360, 640, 3), (0, 175, 0), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (250, 266), (21, 245, 115), -1)

        scene = analyze(pixels)

        self.assertIsNotNone(scene.player)
        self.assertTrue(scene.grounded)
        self.assertAlmostEqual(scene.player.center_x, 235, delta=2)

    def test_tracks_a_cube_that_merges_with_a_decoration_and_a_background_line(self) -> None:
        pixels = np.full((360, 640, 3), (40, 190, 0), dtype=np.uint8)
        cv2.rectangle(pixels, (0, 176), (639, 184), (45, 240, 0), -1)
        cv2.circle(pixels, (236, 149), 8, (0, 255, 128), -1)
        # This shape passes for a cube when the view is mirrored.
        cv2.rectangle(pixels, (386, 223), (422, 255), (45, 240, 0), -1)
        cv2.line(pixels, (0, 258), (639, 258), (245, 245, 245), 1)
        cv2.rectangle(pixels, (219, 158), (251, 190), (0, 255, 128), -1)
        cv2.rectangle(pixels, (228, 167), (242, 181), (0, 0, 0), 2)
        cv2.rectangle(pixels, (232, 171), (238, 177), (255, 255, 0), -1)

        scene = analyze(pixels)

        self.assertFalse(scene.mirrored)
        self.assertFalse(scene.flying)
        self.assertAlmostEqual(scene.player.center_x, 235.5, delta=2)
        self.assertAlmostEqual(scene.player.center_y, 174.5, delta=2)

        # A lime bush far from the player's column has no core.
        bush = pixels.copy()
        cv2.rectangle(bush, (40, 226), (80, 256), (0, 255, 128), -1)
        self.assertAlmostEqual(analyze(bush).player.center_x, 235.5, delta=2)

        # After a crash, a piece with the core keeps lime on one side only.
        cv2.rectangle(pixels, (219, 158), (251, 190), (40, 190, 0), -1)
        cv2.rectangle(pixels, (219, 158), (229, 190), (0, 255, 128), -1)
        cv2.rectangle(pixels, (228, 167), (242, 181), (0, 0, 0), 2)
        cv2.rectangle(pixels, (232, 171), (238, 177), (255, 255, 0), -1)
        cv2.rectangle(pixels, (386, 223), (422, 255), (40, 190, 0), -1)

        self.assertIsNone(analyze(pixels).player)

    def test_detects_glowing_low_saturation_pad_and_hollow_gravity_portal(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (250, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (290, 259), (316, 267), (140, 245, 255), -1)
        cv2.rectangle(pixels, (360, 130), (428, 218), (0, 230, 255), 4)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_pads), 1)
        self.assertAlmostEqual(scene.jump_pads[0].center_x, 303, delta=2)
        self.assertEqual(len(scene.gravity_portals), 1)
        self.assertEqual(scene.gravity_portals[0].kind, "gravity_up")

    def test_rejects_a_one_sided_glow_across_a_platform_as_a_gravity_portal(self) -> None:
        pixels = np.full((360, 640, 3), (30, 165, 115), dtype=np.uint8)
        cv2.rectangle(pixels, (298, 122), (334, 157), (15, 15, 15), -1)
        cv2.rectangle(pixels, (298, 156), (334, 194), (15, 15, 15), -1)
        cv2.line(pixels, (298, 156), (334, 156), (245, 245, 245), 2)
        cv2.line(pixels, (333, 116), (333, 193), (0, 230, 255), 3)
        cv2.line(pixels, (299, 192), (333, 192), (0, 230, 255), 4)

        scene = analyze(pixels)

        self.assertTrue(any(abs(surface.y - 156) <= 2 for surface in scene.platforms))
        self.assertEqual(scene.gravity_portals, ())

    def test_keeps_lower_floating_platform_under_overhead_hanging_block(self) -> None:
        pixels = np.full((360, 640, 3), (160, 0, 160), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (250, 266), (0, 245, 0), -1)
        for top, bottom in ((41, 75), (178, 195)):
            cv2.rectangle(pixels, (360, top), (428, bottom), (20, 10, 20), -1)
            cv2.rectangle(pixels, (360, top), (428, bottom), (245, 245, 245), 1)

        scene = analyze(pixels)

        self.assertTrue(any(surface.y == 41 for surface in scene.platforms))
        self.assertTrue(any(surface.y == 178 for surface in scene.platforms))

    def test_detects_compact_bright_core_jump_orb_and_rejects_hollow_ring(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (250, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (320, 156), (338, 172), (100, 255, 255), -1)
        cv2.rectangle(pixels, (317, 153), (341, 175), (255, 255, 255), 2)
        cv2.rectangle(pixels, (420, 156), (438, 172), (40, 20, 20), -1)
        cv2.rectangle(pixels, (420, 156), (438, 172), (0, 230, 255), 2)
        cv2.rectangle(pixels, (500, 156), (517, 173), (0, 230, 255), -1)
        cv2.rectangle(pixels, (508, 175), (509, 200), (10, 10, 10), -1)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_orbs), 1)
        self.assertAlmostEqual(scene.jump_orbs[0].center_x, 329, delta=2)

    def test_treats_jump_pad_under_hanging_spikes_as_obstacle_not_helper(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (290, 263), (316, 267), (0, 230, 255), -1)
        cv2.rectangle(pixels, (280, 95), (365, 170), (10, 5, 10), -1)

        scene = analyze(pixels)

        self.assertEqual(scene.jump_pads, ())
        self.assertTrue(any(abs(box.left - 290) <= 2 for box in scene.obstacles))

    def test_detects_raised_triple_spike_and_single_digit_new_best_banner(self) -> None:
        pixels = np.full((360, 640, 3), (100, 20, 40), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (280, 225), (420, 245), (20, 10, 15), -1)
        cv2.rectangle(pixels, (280, 225), (420, 245), (245, 245, 245), 1)
        for offset in (290, 322, 354):
            triangle = np.array([(offset, 222), (offset + 18, 198), (offset + 36, 222)])
            cv2.fillPoly(pixels, [triangle], (15, 10, 15))
            cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)

        scene = analyze(pixels)
        self.assertTrue(
            any(box.width >= 95 and box.left >= 285 for box in scene.raised_obstacles),
            scene.raised_obstacles,
        )

        banner = np.full((360, 640, 3), (80, 40, 20), dtype=np.uint8)
        cv2.rectangle(banner, (140, 105), (280, 158), (0, 220, 255), -1)
        cv2.rectangle(banner, (320, 105), (500, 158), (0, 220, 255), -1)
        cv2.rectangle(banner, (310, 173), (322, 208), (245, 245, 245), -1)
        self.assertTrue(new_best_visible(banner))

    def test_rejects_purple_outline_glint_as_pink_pad_and_pale_mirror_as_gravity_portal(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (240, 265), (262, 267), (160, 58, 192), -1)
        cv2.rectangle(pixels, (360, 130), (406, 207), (130, 255, 255), 5)
        cv2.rectangle(pixels, (450, 130), (496, 207), (55, 255, 255), 5)

        scene = analyze(pixels)

        self.assertEqual(scene.jump_pads, ())
        self.assertEqual(
            [(portal.kind, portal.box.left) for portal in scene.gravity_portals],
            [("gravity_up", 447)],
        )

    def test_detects_two_block_tall_pillar_on_raised_platform(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (260, 242), (460, 260), (20, 10, 15), -1)
        cv2.rectangle(pixels, (260, 242), (460, 260), (245, 245, 245), 1)
        cv2.rectangle(pixels, (330, 175), (363, 241), (20, 10, 15), -1)
        cv2.rectangle(pixels, (330, 175), (363, 241), (245, 245, 245), 1)

        scene = analyze(pixels)

        self.assertTrue(
            any(325 <= box.left <= 335 and box.height >= 60 for box in scene.raised_obstacles),
            scene.raised_obstacles,
        )

    def test_measures_where_a_column_ends_and_where_a_floating_block_ends(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 300), (639, 300), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        for left, top, bottom in ((330, 120, 268), (430, 150, 184)):
            cv2.rectangle(pixels, (left, top), (left + 33, bottom), (20, 10, 15), -1)
            cv2.rectangle(pixels, (left, top), (left + 33, bottom), (245, 245, 245), 1)
            cv2.line(pixels, (left, top + 33), (left + 33, top + 33), (245, 245, 245), 1)

        scene = analyze(pixels)

        bottoms = {surface.left: surface.bottom for surface in scene.platforms}
        self.assertAlmostEqual(bottoms[330], 268, delta=2)
        self.assertAlmostEqual(bottoms[430], 184, delta=2)

    def test_rejects_background_matched_pad_and_unringed_floor_decorations(self) -> None:
        pixels = np.full((360, 640, 3), (160, 25, 230), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (128, 237), (159, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (260, 225), (360, 245), (20, 10, 20), -1)
        cv2.rectangle(pixels, (260, 225), (360, 245), (245, 245, 245), 1)
        cv2.rectangle(pixels, (290, 222), (318, 224), (160, 25, 245), -1)
        triangle = np.array([(420, 265), (432, 240), (444, 265)])
        cv2.fillPoly(pixels, [triangle], (40, 240, 255))

        scene = analyze(pixels)

        self.assertEqual(scene.jump_pads, ())
        self.assertEqual(scene.jump_orbs, ())

    def test_excludes_multi_pixel_floor_edge_from_platforms(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 267), (639, 267), (245, 245, 245), 1)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 236), (250, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (350, 200), (450, 220), (20, 10, 20), -1)
        cv2.rectangle(pixels, (350, 200), (450, 220), (245, 245, 245), 1)

        scene = analyze(pixels)

        self.assertEqual(scene.floor_y, 268)
        self.assertTrue(all(surface.y < 260 for surface in scene.platforms), scene.platforms)
        self.assertTrue(any(surface.y == 200 for surface in scene.platforms))

    def test_keeps_arched_pad_with_dark_corners_and_flags_thin_trap_pad(self) -> None:
        pixels = np.full((360, 640, 3), (80, 10, 40), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (250, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (280, 265), (298, 267), (0, 240, 255), -1)
        cv2.rectangle(pixels, (286, 261), (292, 265), (0, 240, 255), -1)
        cv2.rectangle(pixels, (380, 265), (398, 267), (0, 240, 255), -1)
        cv2.rectangle(pixels, (370, 95), (455, 175), (10, 5, 10), -1)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_pads), 1)
        self.assertAlmostEqual(scene.jump_pads[0].center_x, 289, delta=2)
        self.assertTrue(any(abs(box.left - 380) <= 2 for box in scene.obstacles))

    def test_detects_particle_inflated_orb_and_skips_trap_orb_before_hanging_spikes(self) -> None:
        pixels = np.full((360, 640, 3), (80, 110, 10), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 150), (250, 180), (0, 245, 0), -1)
        cv2.circle(pixels, (340, 170), 9, (92, 253, 255), -1)
        cv2.circle(pixels, (340, 170), 12, (255, 255, 255), 2)
        cv2.circle(pixels, (340, 151), 5, (0, 235, 255), -1)
        cv2.circle(pixels, (340, 188), 5, (0, 235, 255), -1)
        cv2.rectangle(pixels, (440, 141), (458, 159), (92, 253, 255), -1)
        cv2.rectangle(pixels, (437, 138), (461, 162), (255, 255, 255), 2)
        cv2.rectangle(pixels, (495, 50), (530, 120), (15, 10, 15), -1)
        cv2.rectangle(pixels, (495, 50), (530, 120), (245, 245, 245), 2)
        cv2.rectangle(pixels, (560, 145), (578, 163), (20, 20, 20), -1)
        cv2.rectangle(pixels, (560, 145), (578, 163), (0, 235, 255), 2)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_orbs), 1)
        self.assertAlmostEqual(scene.jump_orbs[0].center_x, 340, delta=4)

    def test_detects_blackout_trap_pad_under_white_outlined_ceiling_and_keeps_open_pad(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.rectangle(pixels, (220, 150), (250, 180), (0, 245, 0), -1)
        cv2.rectangle(pixels, (270, 260), (370, 275), (245, 245, 245), 1)
        cv2.rectangle(pixels, (340, 252), (365, 259), (0, 240, 255), -1)
        cv2.rectangle(pixels, (280, 95), (430, 130), (245, 245, 245), 2)
        for offset in (290, 325, 360, 395):
            triangle = np.array([(offset, 131), (offset + 15, 165), (offset + 30, 131)])
            cv2.polylines(pixels, [triangle], True, (245, 245, 245), 2)
        cv2.rectangle(pixels, (450, 260), (540, 275), (245, 245, 245), 1)
        cv2.rectangle(pixels, (510, 252), (535, 259), (0, 240, 255), -1)

        scene = analyze(pixels)

        self.assertEqual(len(scene.jump_pads), 1)
        self.assertAlmostEqual(scene.jump_pads[0].center_x, 522, delta=3)
        self.assertTrue(any(abs(box.left - 340) <= 4 for box in scene.raised_obstacles))

    def test_detects_lower_saturation_thin_cyan_blue_gravity_down_portal(self) -> None:
        pixels = np.full((360, 640, 3), (80, 110, 10), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (250, 266), (0, 245, 0), -1)
        cv2.rectangle(pixels, (350, 135), (394, 212), (255, 200, 130), 2)

        scene = analyze(pixels)

        self.assertIn("gravity_down", [portal.kind for portal in scene.gravity_portals])

    def test_tracks_lime_ship_on_bright_pulsed_emerald_green_background(self) -> None:
        pixels = np.full((360, 640, 3), (0, 215, 0), dtype=np.uint8)
        cv2.line(pixels, (0, 11), (639, 11), (245, 245, 245), 1)
        cv2.line(pixels, (0, 348), (639, 348), (245, 245, 245), 1)
        cv2.rectangle(pixels, (214, 175), (257, 191), (20, 245, 115), -1)

        scene = analyze(pixels)

        self.assertIsNotNone(scene.player)
        self.assertTrue(scene.flying)
        self.assertAlmostEqual(scene.player.center_x, 235.5, delta=4)

    def test_slices_wide_tall_diagonal_flight_staircase_into_stepped_columns(self) -> None:
        pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
        cv2.line(pixels, (0, 12), (639, 12), (245, 245, 245), 1)
        cv2.line(pixels, (0, 348), (639, 348), (245, 245, 245), 1)
        cv2.rectangle(pixels, (214, 150), (256, 166), (0, 245, 0), -1)
        for index in range(5):
            left = 280 + index * 32
            top = 16 + index * 32
            cv2.rectangle(pixels, (left, top), (left + 34, top + 34), (15, 10, 15), -1)
            cv2.rectangle(pixels, (left, top), (left + 34, top + 34), (245, 245, 245), 2)

        scene = analyze(pixels)

        self.assertTrue(scene.flying)
        self.assertGreaterEqual(len(scene.flight_obstacles), 3)
        self.assertLess(max(box.height for box in scene.flight_obstacles), 115)
        self.assertTrue(
            all(box.width <= scene.cube_width * 1.1 + 2 for box in scene.flight_obstacles),
            scene.flight_obstacles,
        )

    def test_ship_prefers_cyan_cockpit_over_larger_green_ceiling_spikes(self) -> None:
        pixels = np.full((360, 640, 3), (0, 215, 0), dtype=np.uint8)
        cv2.line(pixels, (0, 11), (639, 11), (245, 245, 245), 1)
        cv2.line(pixels, (0, 348), (639, 348), (245, 245, 245), 1)
        cv2.rectangle(pixels, (180, 12), (300, 54), (20, 245, 115), -1)
        cv2.rectangle(pixels, (214, 164), (256, 178), (20, 245, 115), -1)
        cv2.rectangle(pixels, (226, 148), (242, 159), (20, 245, 115), -1)
        cv2.rectangle(pixels, (224, 160), (246, 164), (255, 245, 0), -1)
        cv2.rectangle(pixels, (231, 151), (237, 156), (255, 245, 0), -1)

        scene = analyze(pixels)

        self.assertTrue(scene.flying)
        self.assertIsNotNone(scene.player)
        self.assertAlmostEqual(scene.player.center_y, 163, delta=10)

    def test_tracks_ship_by_cyan_cockpit_when_yellow_green_background_floods_lime_mask(self) -> None:
        pixels = np.full((360, 640, 3), (15, 225, 130), dtype=np.uint8)
        cv2.line(pixels, (0, 11), (639, 11), (245, 245, 245), 1)
        cv2.line(pixels, (0, 348), (639, 348), (245, 245, 245), 1)
        cv2.rectangle(pixels, (180, 12), (300, 50), (15, 240, 145), -1)
        cv2.rectangle(pixels, (216, 218), (254, 233), (0, 0, 0), 2)
        cv2.rectangle(pixels, (226, 204), (242, 215), (0, 0, 0), 2)
        cv2.rectangle(pixels, (222, 215), (246, 221), (255, 245, 0), -1)

        scene = analyze(pixels)

        self.assertTrue(scene.flying)
        self.assertIsNotNone(scene.player)
        self.assertAlmostEqual(scene.player.center_y, 218, delta=15)

    def test_does_not_classify_blue_gravity_portal_as_jump_orb(self) -> None:
        pixels = np.full((360, 640, 3), (80, 110, 10), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 236), (250, 266), (0, 245, 0), -1)
        cv2.ellipse(pixels, (123, 191), (22, 25), 0, 0, 360, (255, 225, 0), 4)
        cv2.ellipse(pixels, (123, 191), (20, 23), 0, 0, 360, (245, 245, 245), 2)

        scene = analyze(pixels)

        self.assertEqual(scene.jump_orbs, ())

    def test_ignores_platform_topped_blackout_step_as_raised_obstacle(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.rectangle(pixels, (138, 339), (273, 355), (245, 245, 245), 2)
        cv2.rectangle(pixels, (138, 305), (206, 339), (10, 10, 10), -1)
        cv2.rectangle(pixels, (138, 305), (206, 339), (245, 245, 245), 2)

        scene = analyze(pixels)

        self.assertTrue(any(abs(surface.y - 305) <= 2 for surface in scene.platforms))
        self.assertTrue(any(abs(surface.y - 339) <= 2 for surface in scene.platforms))
        self.assertEqual(scene.raised_obstacles, ())

    def test_merges_platform_split_by_chain_base_and_bridges_cube_near_lamp_base(self) -> None:
        pixels = np.full((360, 640, 3), (120, 0, 180), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        # 4-block platform with player cube + 6px black lamp base breaking the top edge
        cv2.rectangle(pixels, (160, 232), (294, 248), (15, 10, 15), -1)
        cv2.rectangle(pixels, (160, 232), (294, 248), (245, 245, 245), 1)
        cv2.rectangle(pixels, (218, 201), (248, 231), (0, 245, 0), -1)
        cv2.rectangle(pixels, (249, 230), (255, 233), (10, 10, 10), -1)
        # 3-slab platform split by a 12px golden chain base in the middle
        cv2.rectangle(pixels, (380, 180), (482, 194), (15, 10, 15), -1)
        cv2.rectangle(pixels, (380, 180), (482, 194), (245, 245, 245), 1)
        cv2.rectangle(pixels, (425, 178), (437, 182), (40, 210, 255), -1)

        scene = analyze(pixels)

        low_plats = [s for s in scene.platforms if abs(s.y - 232) <= 2]
        high_plats = [s for s in scene.platforms if abs(s.y - 180) <= 2]
        self.assertTrue(any(s.right - s.left >= 95 for s in low_plats), low_plats)
        self.assertTrue(any(s.right - s.left >= 95 for s in high_plats), high_plats)

    def test_detects_flipped_gradient_pillar_with_bright_edge_glow(self) -> None:
        pixels = np.full((360, 640, 3), (0, 170, 0), dtype=np.uint8)
        cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 237), (250, 266), (0, 245, 0), -1)
        # 1-block wide pillar with enclosed white borders, bright fade (+1..+13), and black back half
        cv2.rectangle(pixels, (300, 212), (333, 245), (10, 10, 10), -1)
        cv2.rectangle(pixels, (301, 213), (332, 225), (200, 220, 200), -1)
        cv2.rectangle(pixels, (300, 212), (333, 245), (245, 245, 245), 1)
        # Floating 1-block white bar over uniform green sky must remain rejected
        cv2.line(pixels, (420, 150), (453, 150), (245, 245, 245), 1)

        scene = analyze(pixels)

        self.assertTrue(any(abs(surface.y - 212) <= 2 for surface in scene.platforms), scene.platforms)
        self.assertFalse(any(abs(surface.y - 150) <= 2 for surface in scene.platforms), scene.platforms)

    def test_detects_dark_floor_spike_base_behind_bright_background_spikes(self) -> None:
        pixels = np.full((360, 640, 3), (65, 18, 60), dtype=np.uint8)
        cv2.line(pixels, (0, 266), (639, 266), (245, 245, 245), 1)
        cv2.rectangle(pixels, (220, 236), (250, 265), (0, 245, 0), -1)
        for offset in (250, 275, 300):
            tri = np.array([(offset, 265), (offset + 12, 240), (offset + 24, 265)])
            cv2.fillPoly(pixels, [tri], (20, 220, 120))
        cv2.rectangle(pixels, (250, 258), (330, 265), (0, 0, 0), -1)

        scene = analyze(pixels)

        self.assertTrue(
            any(h.left <= 255 and h.right >= 325 and h.y == 266 for h in scene.floor_hazards),
            scene.floor_hazards,
        )
        self.assertFalse(any(h.left >= 360 for h in scene.floor_hazards), scene.floor_hazards)

    def test_ignores_blackout_sky_in_find_dark_hazards(self) -> None:
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.rectangle(pixels, (160, 333), (330, 355), (245, 245, 245), 1)

        scene = analyze(pixels)

        self.assertEqual(scene.floor_hazards, ())

import unittest

import cv2
import numpy as np

from dashbot.vision import analyze, menu_visible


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

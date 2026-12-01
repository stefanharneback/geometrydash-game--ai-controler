from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Box:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def center_x(self) -> float:
        return self.left + self.width / 2


@dataclass(frozen=True, slots=True)
class Scene:
    player: Box | None
    floor_y: int | None
    obstacles: tuple[Box, ...]

    @property
    def grounded(self) -> bool:
        return (
            self.player is not None
            and self.floor_y is not None
            and abs(self.player.bottom - self.floor_y) <= self.player.width * 0.14
        )

    @property
    def obstacle_gap(self) -> int | None:
        if self.player is None:
            return None
        for obstacle in self.obstacles:
            if obstacle.left >= self.player.center_x:
                return obstacle.left - self.player.right
        return None


def menu_visible(pixels: NDArray[np.uint8]) -> bool:
    height, width = pixels.shape[:2]
    center = pixels[
        round(height * 0.38) : round(height * 0.62),
        round(width * 0.41) : round(width * 0.59),
    ]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (16, 170, 150), (37, 255, 255))
    green = cv2.inRange(hsv, (38, 130, 110), (95, 255, 255))
    return (
        cv2.countNonZero(yellow) > yellow.size * 0.10
        and cv2.countNonZero(green) > green.size * 0.12
    )


def analyze(pixels: NDArray[np.uint8]) -> Scene:
    height, width = pixels.shape[:2]
    cube_width = width * 0.052
    white = cv2.inRange(pixels, (165, 155, 140), (255, 255, 255))
    top, bottom = round(height * 0.62), round(height * 0.87)
    floor_region = white[top:bottom, width // 8 : width * 7 // 8]
    row_scores = np.count_nonzero(floor_region, axis=1)
    floor_row = int(np.argmax(row_scores))
    if row_scores[floor_row] < width * 0.22:
        return Scene(None, None, ())
    floor_y = top + floor_row

    player_region = pixels[:floor_y, : round(width * 0.46)]
    player_hsv = cv2.cvtColor(player_region, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(player_hsv, (45, 150, 128), (85, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(green)
    largest_area = 0
    player = None
    for left, y, w, h, area in stats[1:].tolist():
        if (
            0.55 * cube_width <= w <= 1.65 * cube_width
            and 0.55 * cube_width <= h <= 1.65 * cube_width
            and area >= cube_width**2 * 0.32
            and area > largest_area
        ):
            player = Box(left, y, w, h)
            largest_area = area

    obstacle_top = max(0, floor_y - round(cube_width * 2.4))
    obstacle_bottom = floor_y - max(2, round(cube_width * 0.08))
    outline = white[obstacle_top:obstacle_bottom]
    contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obstacles = []
    for contour in contours:
        left, y, w, h = cv2.boundingRect(contour)
        if (
            w >= cube_width * 0.28
            and h >= cube_width * 0.24
            and obstacle_top + y + h >= floor_y - cube_width * 0.24
        ):
            obstacles.append(Box(left, obstacle_top + y, w, h))

    return Scene(player, floor_y, tuple(sorted(obstacles, key=lambda box: box.left)))

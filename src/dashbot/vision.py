from dataclasses import dataclass, field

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

    @property
    def center_y(self) -> float:
        return self.top + self.height / 2


@dataclass(frozen=True, slots=True)
class Surface:
    left: int
    right: int
    y: int
    # Lowest row of the block's visible side outlines, so a column can be told from a floating block.
    bottom: int | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class Portal:
    box: Box
    kind: str


@dataclass(frozen=True, slots=True)
class Scene:
    player: Box | None
    floor_y: int | None
    obstacles: tuple[Box, ...]
    platforms: tuple[Surface, ...] = ()
    cube_width: float | None = None
    raised_obstacles: tuple[Box, ...] = ()
    flying: bool = False
    frame_height: int = 360
    floor_span: Surface | None = None
    floor_hazards: tuple[Surface, ...] = ()
    ceiling_y: int | None = None
    flight_obstacles: tuple[Box, ...] = ()
    jump_pads: tuple[Box, ...] = ()
    jump_orbs: tuple[Box, ...] = ()
    mirrored: bool = False
    gravity_portals: tuple[Portal, ...] = ()

    @property
    def feet_y(self) -> float | None:
        if self.player is None:
            return None
        if self.cube_width is None:
            return self.player.bottom
        return self.player.center_y + self.cube_width / 2

    @property
    def support(self) -> Surface | None:
        if self.player is None:
            return None
        return min(
            (
                surface for surface in self.platforms
                if surface.left < self.player.right
                and surface.right > self.player.left
                and abs(self.feet_y - surface.y) <= self.player.width * 0.17
            ),
            key=lambda surface: abs(self.feet_y - surface.y),
            default=None,
        )

    @property
    def landing_platform(self) -> Surface | None:
        if self.player is None:
            return None
        floor = self.floor_span
        floor_below = (
            floor is not None
            and floor.left < self.player.right
            and floor.right > self.player.left
            and self.feet_y <= floor.y
        )
        return min(
            (
                surface for surface in self.platforms
                if self.player.center_x < surface.right
                and self.player.right > surface.left
                and 0 <= surface.y - self.feet_y < self.player.width * 1.4
                # A wide platform can pass for the floor while the real floor shows below it.
                and not (floor_below and surface.y > floor.y)
            ),
            key=lambda surface: surface.y,
            default=None,
        )

    @property
    def grounded(self) -> bool:
        return (
            self.player is not None
            and self.floor_y is not None
            and abs(self.feet_y - self.floor_y) <= self.player.width * 0.14
        ) or self.support is not None

    @property
    def next_obstacle(self) -> Box | None:
        if self.player is None:
            return None
        return next(
            (obstacle for obstacle in self.obstacles if obstacle.left >= self.player.center_x),
            None,
        )

    @property
    def obstacle_gap(self) -> int | None:
        obstacle = self.next_obstacle
        if obstacle is None or self.player is None:
            return None
        return obstacle.left - self.player.right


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


def attempt_banner_visible(pixels: NDArray[np.uint8]) -> bool:
    height, width = pixels.shape[:2]
    strip = pixels[round(height * 0.19):round(height * 0.29), round(width * 0.16):]
    white = cv2.inRange(strip, (225, 225, 225), (255, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(white)
    glyphs = sorted(
        (
            Box(left, top, w, h)
            for left, top, w, h, area in stats[1:].tolist()
            if width * 0.015 <= w <= width * 0.045
            and height * 0.04 <= h <= height * 0.073
            and area >= w * h * 0.36
        ),
        key=lambda glyph: glyph.left,
    )
    # The opening title has seven aligned letters, a space and an attempt number.
    for index in range(len(glyphs) - 7):
        word = glyphs[index:index + 7]
        digit = glyphs[index + 7]
        baseline = [glyph.bottom for glyph in (*word, digit)]
        if (
            width * 0.20 <= word[-1].right - word[0].left <= width * 0.28
            and width * 0.02 <= digit.left - word[-1].right <= width * 0.045
            and max(baseline) - min(baseline) <= height * 0.012
            and all(
                -2 <= right.left - left.right <= width * 0.015
                for left, right in zip(word, word[1:])
            )
        ):
            return True
    return False


def new_best_visible(pixels: NDArray[np.uint8]) -> bool:
    height, width = pixels.shape[:2]
    center = pixels[round(height * 0.28):round(height * 0.46)]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (14, 155, 145), (39, 255, 255))
    left = yellow[:, round(width * 0.20):round(width * 0.46)]
    right = yellow[:, round(width * 0.485):round(width * 0.80)]
    gap = yellow[:, round(width * 0.465):round(width * 0.48)]
    percent = pixels[
        round(height * 0.48):round(height * 0.59),
        round(width * 0.415):round(width * 0.59),
    ]
    white = cv2.inRange(percent, (180, 180, 180), (255, 255, 255))
    # The retry banner pairs two yellow words with a white percentage below.
    return (
        cv2.countNonZero(left) > left.size * 0.18
        and cv2.countNonZero(right) > right.size * 0.18
        and cv2.countNonZero(gap) < gap.size * 0.08
        and cv2.countNonZero(white) > white.size * 0.06
    )


def level_complete_visible(pixels: NDArray[np.uint8]) -> bool:
    height, width = pixels.shape[:2]
    # The browser and Steam result panels use the same layout at different heights.
    for rail_top in (0.086, 0.025):
        header = pixels[round(height * rail_top):round(height * (rail_top + 0.071))]
        header_hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(header_hsv, (82, 135, 140), (105, 255, 255))
        corners = (
            cyan[:, round(width * start):round(width * end)]
            for start, end in ((0.159, 0.200), (0.800, 0.841))
        )
        if any(cv2.countNonZero(corner) < corner.size * 0.6 for corner in corners):
            continue
        rail = header_hsv[:, round(width * 0.216):round(width * 0.785)]
        green_rail = cv2.inRange(rail, (34, 95, 120), (80, 255, 255))
        if cv2.countNonZero(green_rail) < green_rail.size * 0.80:
            continue
        title = pixels[
            round(height * (rail_top + 0.146)):round(height * (rail_top + 0.242)),
            round(width * 0.232):round(width * 0.781),
        ]
        title_hsv = cv2.cvtColor(title, cv2.COLOR_BGR2HSV)
        green_title = cv2.inRange(title_hsv, (34, 95, 120), (80, 255, 255))
        if 0.23 < cv2.countNonZero(green_title) / green_title.size < 0.78:
            return True
    return _completion_banner_visible(pixels)


def _completion_banner_visible(pixels: NDArray[np.uint8]) -> bool:
    height, width = pixels.shape[:2]
    strip = pixels[round(height * 0.315):round(height * 0.465),
                   round(width * 0.125):round(width * 0.875)]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (33, 120, 125), (86, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(green)
    glyphs = sorted(
        (
            Box(left, top, w, h)
            for left, top, w, h, area in stats[1:].tolist()
            if width * 0.020 <= w <= width * 0.090
            and height * 0.065 <= h <= height * 0.130
            and area >= w * h * 0.35
        ),
        key=lambda glyph: glyph.left,
    )
    # "LEVEL COMPLETE!" appears before the panel and its replay button.
    if len(glyphs) != 14:
        return False
    gaps = [right.left - left.right for left, right in zip(glyphs, glyphs[1:])]
    tops = [glyph.top for glyph in glyphs]
    return (
        width * 0.17 <= glyphs[4].right - glyphs[0].left <= width * 0.25
        and width * 0.37 <= glyphs[-1].right - glyphs[5].left <= width * 0.49
        and width * 0.032 <= gaps[4] <= width * 0.10
        and max(tops) - min(tops) <= height * 0.013
        and all(-2 <= gap <= width * 0.018 for gap in gaps[:4] + gaps[5:])
    )


def _find_horizontal_boundary(
    region: NDArray[np.uint8],
    white_region: NDArray[np.uint8],
    span: NDArray[np.uint8],
    *,
    pick_last: bool,
) -> tuple[int | None, NDArray[np.uint8]]:
    lines = cv2.morphologyEx(white_region, cv2.MORPH_OPEN, span)
    rows = np.flatnonzero(lines.any(axis=1))
    if not rows.size:
        # The long floor/ceiling edge can take on the level's red or purple tint.
        outline = cv2.inRange(region, (96, 86, 83), (255, 255, 255))
        lines = cv2.morphologyEx(outline, cv2.MORPH_OPEN, span)
        rows = np.flatnonzero(lines.any(axis=1))
    if not rows.size:
        # Strongly saturated lines (cyan/magenta/yellow) fail BGR lower-bound checks.
        brightness = region.max(axis=2)
        ridge = cv2.morphologyEx(brightness, cv2.MORPH_TOPHAT, np.ones((5, 1), dtype=np.uint8))
        saturated = ((ridge >= 45) & (brightness >= 150)).astype(np.uint8) * 255
        lines = cv2.morphologyEx(saturated, cv2.MORPH_OPEN, span)
        rows = np.flatnonzero(lines.any(axis=1))
    if not rows.size:
        return None, lines
    return int(rows[-1] if pick_last else rows[0]), lines


def _has_player_cyan(
    player_hsv: NDArray[np.uint8] | None,
    left: int,
    top: int,
    width: int,
    height: int,
) -> bool:
    if player_hsv is None:
        return False
    patch = player_hsv[max(0, top - 4):top + height + 4, max(0, left):left + width]
    if patch.size == 0:
        return False
    return cv2.countNonZero(cv2.inRange(patch, (82, 160, 180), (100, 255, 255))) >= 6


def _find_player_by_cyan(
    player_hsv: NDArray[np.uint8],
    width: int,
    cube_width: float,
) -> tuple[Box | None, bool]:
    center = round(width * 0.368)
    left = max(0, center - round(cube_width * 0.68))
    right = min(player_hsv.shape[1], center + round(cube_width * 0.68))
    if right <= left:
        return None, False
    col = player_hsv[:, left:right]
    cyan = cv2.inRange(col, (82, 165, 185), (100, 255, 255))
    cyan_total = cv2.countNonZero(cyan)
    if not (12 <= cyan_total <= cube_width**2 * 1.4):
        return None, False
    join_gap = max(3, round(cube_width * 0.27))
    closed = cv2.morphologyEx(
        cyan, cv2.MORPH_CLOSE, np.ones((join_gap, join_gap), dtype=np.uint8),
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    best = None
    best_area = 0
    for cx, cy, cw, ch, area in stats[1:].tolist():
        if area < 12 or cw > cube_width * 1.35 or ch > cube_width * 1.35:
            continue
        y0 = max(0, cy - 8)
        y1 = min(player_hsv.shape[0], cy + ch + 8)
        x0 = max(0, left + cx - 10)
        x1 = min(player_hsv.shape[1], left + cx + cw + 10)
        outline = player_hsv[y0:y1, x0:x1]
        if outline.size == 0:
            continue
        dark_count = cv2.countNonZero(cv2.inRange(outline, (0, 0, 0), (180, 255, 55)))
        if dark_count >= 15 and area > best_area:
            best_area = area
            best = (cx, cy, cw, ch)
    if best is None:
        return None, False
    cx, cy, cw, ch = best
    flying = max(cw, ch) >= cube_width * 0.48
    box_w = round(cube_width * 1.25) if flying else round(cube_width)
    box_h = round(cube_width * 0.90) if flying else round(cube_width)
    box_left = max(0, round(left + cx + cw / 2 - box_w / 2))
    box_top = max(0, round(cy + ch / 2 - box_h / 2))
    return Box(box_left, box_top, box_w, box_h), flying


def _has_lime_on_every_side(player_hsv: NDArray[np.uint8], box: Box) -> bool:
    """Tell a whole avatar from the pieces that remain around its core after a crash."""
    patch = player_hsv[box.top : box.bottom, box.left : box.right]
    lime = cv2.inRange(patch, (35, 160, 175), (54, 255, 255)) > 0
    y, x = box.height // 2, box.width // 2
    corners = (lime[:y, :x], lime[:y, x:], lime[y:, :x], lime[y:, x:])
    return all(corner.size > 0 and corner.mean() >= 0.2 for corner in corners)


def _match_player_mask(
    green: NDArray[np.uint8],
    width: int,
    cube_width: float,
    player_hsv: NDArray[np.uint8] | None = None,
) -> tuple[Box | None, bool]:
    _, _, stats, _ = cv2.connectedComponentsWithStats(green)
    best_candidate = (False, False, 0)
    player = None
    for left, y, w, h, area in stats[1:].tolist():
        centered = abs(left + w / 2 - width * 0.368) <= cube_width * 0.34
        has_cyan = _has_player_cyan(player_hsv, left, y, w, h)
        score = (centered, has_cyan, area)
        if (
            0.55 * cube_width <= w <= 1.65 * cube_width
            and 0.55 * cube_width <= h <= 1.65 * cube_width
            and left + w / 2 <= width * 0.389
            and area >= cube_width**2 * 0.32
            and score > best_candidate
        ):
            player = Box(left, y, w, h)
            best_candidate = score
    player_has_cyan = best_candidate[1]
    if (
        player is None
        or abs(player.center_x - width * 0.368) > cube_width * 0.30
        or not player_has_cyan
    ):
        ship = find_ship(green, width, cube_width, player_hsv)
        if ship is not None and (
            player is None
            or abs(player.center_x - width * 0.368) > cube_width * 0.30
            or _has_player_cyan(player_hsv, ship.left, ship.top, ship.width, ship.height)
        ):
            return ship, True
    return player, False


def _find_player(
    player_hsv: NDArray[np.uint8],
    width: int,
    cube_width: float,
    *,
    strict_center: bool = False,
) -> tuple[Box | None, bool]:
    def _prefer_candidate(current: Box | None, candidate: Box | None) -> bool:
        if candidate is None:
            return False
        if current is None:
            return True
        return (
            _has_player_cyan(
                player_hsv, candidate.left, candidate.top, candidate.width, candidate.height,
            ),
            -abs(candidate.center_x - width * 0.368),
        ) > (
            _has_player_cyan(
                player_hsv, current.left, current.top, current.width, current.height,
            ),
            -abs(current.center_x - width * 0.368),
        )

    # Bright lime separates the avatar from bright-green level backgrounds; fall
    # back to dimmer shades only when the bright mask has not flooded.
    bright = cv2.inRange(player_hsv, (41, 170, 205), (67, 255, 255))
    bright_count = cv2.countNonZero(bright)
    player, flying = _match_player_mask(bright, width, cube_width, player_hsv)
    centered = player is not None and abs(player.center_x - width * 0.368) <= cube_width * 0.28
    player_has_cyan = player is not None and _has_player_cyan(
        player_hsv, player.left, player.top, player.width, player.height,
    )
    if (
        (not centered or not player_has_cyan)
        and bright_count >= player_hsv.shape[0] * player_hsv.shape[1] * 0.20
    ):
        lime = cv2.inRange(player_hsv, (35, 160, 175), (54, 255, 255))
        lime_player, lime_flying = _match_player_mask(lime, width, cube_width, player_hsv)
        if _prefer_candidate(player, lime_player):
            player, flying = lime_player, lime_flying
            centered = abs(player.center_x - width * 0.368) <= cube_width * 0.28
    player_has_cyan = player is not None and _has_player_cyan(
        player_hsv, player.left, player.top, player.width, player.height,
    )
    if (
        not player_has_cyan
        and bright_count >= player_hsv.shape[0] * player_hsv.shape[1] * 0.15
    ):
        cyan_player, cyan_flying = _find_player_by_cyan(player_hsv, width, cube_width)
        if cyan_player is not None:
            player, flying = cyan_player, cyan_flying
            centered = abs(player.center_x - width * 0.368) <= cube_width * 0.28
    if (
        not centered
        and bright_count < player_hsv.shape[0] * player_hsv.shape[1] * 0.25
    ):
        dim = cv2.inRange(player_hsv, (41, 170, 125), (67, 255, 255))
        dim_player, dim_flying = _match_player_mask(dim, width, cube_width, player_hsv)
        if _prefer_candidate(player, dim_player):
            player, flying = dim_player, dim_flying
    if not strict_center and (
        player is None
        or (
            abs(player.center_x - width * 0.368) > cube_width * 0.28
            and not _has_player_cyan(
                player_hsv, player.left, player.top, player.width, player.height,
            )
        )
    ):
        # A decoration or background line in the avatar's own color can join its outline.
        core_player, core_flying = _find_player_by_cyan(player_hsv, width, cube_width)
        if core_player is not None and _has_lime_on_every_side(player_hsv, core_player):
            player, flying = core_player, core_flying
    if strict_center and (
        player is None or abs(player.center_x - width * 0.368) > cube_width * 0.28
    ):
        return None, False
    return player, flying


def analyze(pixels: NDArray[np.uint8]) -> Scene:
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    scene = _analyze_canonical(pixels, hsv, mirrored=False)
    if scene.player is None:
        width = pixels.shape[1]
        # Skip the expensive horizontal flip unless bright green is present on the right.
        right_hsv = hsv[:, round(width * 0.54) :]
        if cv2.countNonZero(cv2.inRange(right_hsv, (41, 170, 170), (67, 255, 255))) >= 120:
            mirrored_player, _ = _find_player(
                cv2.flip(right_hsv, 1), width, width * 0.052, strict_center=True,
            )
            if mirrored_player is not None:
                return _analyze_canonical(cv2.flip(pixels, 1), cv2.flip(hsv, 1), mirrored=True)
    return scene


def _analyze_canonical(
    pixels: NDArray[np.uint8], hsv: NDArray[np.uint8], *, mirrored: bool,
) -> Scene:
    height, width = pixels.shape[:2]
    cube_width = width * 0.052
    white = cv2.inRange(pixels, (165, 155, 140), (255, 255, 255))
    # Bright blue-green particles can join the outlines of nearby platforms.
    blue, green_channel, red = cv2.split(pixels)
    green_excess = cv2.subtract(green_channel, cv2.max(blue, red))
    blue_excess = cv2.subtract(blue, red)
    white[(green_excess >= 16) & (blue_excess >= 28)] = 0
    floor_top = round(height * 0.62)
    span = np.ones((1, round(width * 0.43)), dtype=np.uint8)
    floor_offset, floor_lines = _find_horizontal_boundary(
        pixels[floor_top:], white[floor_top:], span, pick_last=True,
    )
    floor_y = floor_top + floor_offset if floor_offset is not None else None
    floor_span = None
    if floor_y is not None:
        spans = runs(floor_lines[floor_y - floor_top] != 0, floor_y)
        floor_span = max(spans, key=lambda span: span.right - span.left)

    player, flying = _find_player(hsv[:, : round(width * 0.46)], width, cube_width)

    obstacles = []
    if floor_y is not None:
        obstacle_top = max(0, floor_y - round(cube_width * 2.4))
        obstacle_bottom = floor_y - max(2, round(cube_width * 0.08))
        outline = white[obstacle_top:obstacle_bottom]
        contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            left, y, w, h = cv2.boundingRect(contour)
            if (
                w >= cube_width * 0.28
                and h >= cube_width * 0.24
                and obstacle_top + y + h >= floor_y - cube_width * 0.24
            ):
                obstacles.append(Box(left, obstacle_top + y, w, h))

    platforms = find_platforms(white, pixels, cube_width, player)
    floor_band = max(4, round(cube_width * 0.14))
    platforms = tuple(
        surface
        for surface in platforms
        if floor_y is None or abs(surface.y - floor_y) > floor_band
    )
    raised_obstacles = list(find_raised_obstacles(white, pixels, platforms, cube_width))
    jump_pads, trap_pads, jump_orbs, gravity_portals = find_interactive_objects(
        pixels, hsv, floor_y, platforms, cube_width, player,
    )
    obstacles = [box for box in obstacles if not _is_pad_artifact(box, jump_pads, cube_width)]
    raised_obstacles = [
        box for box in raised_obstacles if not _is_pad_artifact(box, jump_pads, cube_width)
    ]
    for pad in trap_pads:
        hazard_height = round(cube_width * 0.5)
        hazard = Box(pad.left, max(0, pad.bottom - hazard_height), pad.width, hazard_height)
        if floor_y is not None and abs(pad.bottom - floor_y) <= cube_width * 0.30:
            obstacles.append(hazard)
        else:
            raised_obstacles.append(hazard)
    raised_obstacles_tuple = tuple(sorted(raised_obstacles, key=lambda box: box.left))
    ceiling_y = find_ceiling_y(pixels, white) if flying and player is not None else None
    flight_obstacles = (
        find_flight_obstacles(white, pixels, cube_width, player, ceiling_y, floor_y)
        if flying and player is not None
        else ()
    )
    landing_surfaces = (*platforms, floor_span) if floor_span is not None else platforms
    floor_hazards = find_dark_hazards(pixels, landing_surfaces, cube_width)
    return Scene(
        player, floor_y, tuple(sorted(obstacles, key=lambda box: box.left)),
        platforms, cube_width, raised_obstacles_tuple, flying, height, floor_span, floor_hazards,
        ceiling_y, flight_obstacles, jump_pads, jump_orbs, mirrored, gravity_portals,
    )


def runs(mask: NDArray[np.bool_], y: int) -> tuple[Surface, ...]:
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).tolist()
    return tuple(Surface(left, right, y) for left, right in zip(bounds[::2], bounds[1::2]))


def find_dark_hazards(
    pixels: NDArray[np.uint8], surfaces: tuple[Surface, ...], cube_width: float
) -> tuple[Surface, ...]:
    hazards = []
    for surface in surfaces:
        if surface.right - surface.left < cube_width * 2.6 or surface.y < cube_width * 0.4:
            continue
        sky = pixels[
            max(0, surface.y - round(cube_width * 1.15)) : max(0, surface.y - round(cube_width * 0.45)),
            surface.left:surface.right,
        ]
        if sky.size and float(np.median(sky.max(axis=2))) < 30.0:
            continue
        band = pixels[
            surface.y - round(cube_width * 0.38):surface.y - 3,
            surface.left:surface.right,
        ]
        dark = (band.max(axis=2) < 60).mean(axis=0) > 0.34
        base = pixels[
            max(0, surface.y - round(cube_width * 0.24)) : max(0, surface.y - 1),
            surface.left:surface.right,
        ]
        if base.size:
            dark = dark | ((base.max(axis=2) < 28).mean(axis=0) > 0.45)
        hazards.extend(
            Surface(surface.left + span.left, surface.left + span.right, span.y)
            for span in runs(dark, surface.y) if span.right - span.left > cube_width * 0.12
        )
    return tuple(hazards)


def find_ship(
    green: NDArray[np.uint8],
    width: int,
    cube_width: float,
    player_hsv: NDArray[np.uint8] | None = None,
) -> Box | None:
    center = round(width * 0.368)
    left = center - round(cube_width * 0.68)
    right = center + round(cube_width * 0.68)
    region = green[:, left:right]
    join_gap = max(3, round(cube_width * 0.27))
    kernel = np.ones((join_gap, join_gap), dtype=np.uint8)
    connected = cv2.morphologyEx(region, cv2.MORPH_CLOSE, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(connected)
    best_score = (False, 0)
    best_ship = None
    for x, y, w, h, area in stats[1:].tolist():
        if (
            0.83 * cube_width <= w
            and 0.4 * cube_width <= h <= 1.4 * cube_width
            and area >= cube_width**2 * 0.19
            and x + w / 2 > (right - left) * 0.38
        ):
            score = (_has_player_cyan(player_hsv, left + x, y, w, h), area)
            if score > best_score:
                best_score = score
                best_ship = Box(left + x, y, w, h)
    return best_ship


def find_platforms(
    white: NDArray[np.uint8],
    pixels: NDArray[np.uint8],
    cube_width: float,
    player: Box | None,
) -> tuple[Surface, ...]:
    region = white
    if player is not None:
        # The cube can hide the middle of a continuous platform top.
        region = region.copy()
        left, right = player.left - 3, player.right + 3
        if 5 <= left < right < region.shape[1] - 5:
            reach = max(12, round(cube_width * 0.55))
            for y in range(max(0, player.top), min(region.shape[0], player.bottom + 5)):
                left_run = region[y, max(0, left - reach) : left]
                right_run = region[y, right : min(region.shape[1], right + reach)]
                if int((left_run > 0).sum()) >= 5 and int((right_run > 0).sum()) >= 5:
                    region[y, left:right] = 255
    kernel = np.ones((1, round(cube_width * 0.58)), dtype=np.uint8)
    horizontal = cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(horizontal)
    platforms: list[Surface] = []
    for left, y, width, height, _ in sorted(stats[1:].tolist(), key=lambda row: row[1]):
        right = left + width
        interior = pixels[y + height + 1 : y + height + 5, left + 4 : right - 4]
        interior_median = float(np.median(interior.max(axis=2))) if interior.size else 255.0
        if width < cube_width * 1.5 and (not interior.size or interior_median > 115):
            y_end = min(pixels.shape[0], y + round(cube_width * 0.88))
            y_mid = min(y_end, y + round(cube_width * 0.42))
            deeper = pixels[y_mid:y_end, left + 4 : right - 4]
            deeper_median = float(np.median(deeper.max(axis=2))) if deeper.size else 255.0
            left_wall = white[y + 2 : y_end, max(0, left - 2) : min(white.shape[1], left + 3)]
            right_wall = white[y + 2 : y_end, max(0, right - 3) : min(white.shape[1], right + 2)]
            enclosed = (
                left_wall.size > 0
                and right_wall.size > 0
                and float(left_wall.any(axis=1).mean()) >= 0.65
                and float(right_wall.any(axis=1).mean()) >= 0.65
            )
            if (
                not interior.size
                or not deeper.size
                or not enclosed
                or deeper_median > 75.0
                or interior_median - deeper_median < 35.0
            ):
                continue
            interior_median = deeper_median
        # A horizontal seam inside a solid column is covered by its top, unless sky separates them.
        covered = False
        for overlap in platforms:
            if (
                abs(overlap.left - left) <= 3
                and 0 < y - overlap.y < cube_width * 0.5
                and overlap.right - left > width * 0.5
            ):
                covered = True
                break
            if overlap.right > left + width * 0.7 and overlap.left < right - width * 0.7:
                if y - overlap.y < cube_width * 1.8:
                    covered = True
                    break
                above_top = max(overlap.y + 2, y - round(cube_width * 0.65))
                above_bottom = max(0, y - 2)
                above = pixels[
                    above_top:above_bottom,
                    max(left, overlap.left) + 4 : min(right, overlap.right) - 4,
                ]
                if not above.size:
                    covered = True
                    break
                above_median = float(np.median(above.max(axis=2)))
                if above_median <= 115.0 and above_median <= interior_median + 35.0:
                    # On blackout/near-blackout skies, open sky is also dark; require vertical
                    # white borders connecting down to y before suppressing an internal seam.
                    if above_median > 55.0:
                        covered = True
                        break
                    edges = (left, right, overlap.left, overlap.right)
                    connected = any(
                        (strip := white[above_top:above_bottom, max(0, edge - 3) : min(white.shape[1], edge + 3)]).size > 0
                        and float(strip.any(axis=1).mean()) >= 0.55
                        for edge in edges
                    )
                    if connected:
                        covered = True
                        break
        if covered:
            continue
        platforms.append(Surface(left, right, y))
    merged: list[Surface] = []
    max_seam = round(cube_width * 0.58)
    for surface in sorted(platforms, key=lambda item: (item.left, item.y)):
        match_idx = None
        for idx, existing in enumerate(merged):
            if abs(surface.y - existing.y) <= 2 and surface.left <= existing.right + max_seam:
                if surface.left > existing.right:
                    seam_y = min(existing.y, surface.y)
                    seam_interior = pixels[seam_y + 2 : seam_y + 7, existing.right : surface.left]
                    if seam_interior.size and float(np.median(seam_interior.max(axis=2))) > 115.0:
                        continue
                match_idx = idx
                break
        if match_idx is not None:
            existing = merged[match_idx]
            merged[match_idx] = Surface(
                min(existing.left, surface.left),
                max(existing.right, surface.right),
                min(existing.y, surface.y),
            )
        else:
            merged.append(surface)
    return tuple(
        Surface(surface.left, surface.right, surface.y, _column_bottom(white, surface, cube_width))
        for surface in sorted(merged, key=lambda surface: surface.right, reverse=True)
    )


def _column_bottom(white: NDArray[np.uint8], surface: Surface, cube_width: float) -> int | None:
    """Return the lowest row that both visible side outlines below a platform top reach."""
    frame_width = white.shape[1]
    max_gap = max(3, round(cube_width * 0.12))
    bottoms = []
    for x0, x1, visible in (
        (surface.left - 2, surface.left + 3, surface.left > 2),
        (surface.right - 3, surface.right + 2, surface.right < frame_width - 2),
    ):
        if not visible:
            continue
        rows = np.flatnonzero(white[surface.y + 1 :, x0:x1].any(axis=1))
        if rows.size == 0 or rows[0] > max_gap:
            bottoms.append(surface.y)
            continue
        breaks = np.flatnonzero(np.diff(rows) > max_gap + 1)
        last = rows[breaks[0]] if breaks.size else rows[-1]
        bottoms.append(surface.y + 1 + int(last))
    return min(bottoms) if bottoms else None


def find_raised_obstacles(
    white: NDArray[np.uint8],
    pixels: NDArray[np.uint8],
    platforms: tuple[Surface, ...],
    cube_width: float,
) -> tuple[Box, ...]:
    obstacles = []
    for surface in platforms:
        top = max(0, surface.y - round(cube_width * 2.4))
        end = surface.y - 3
        if end <= top:
            continue
        outlines = white[top:end, surface.left:surface.right]
        contours, _ = cv2.findContours(outlines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if (
                cube_width * 0.25 <= w <= cube_width * 3.6
                and cube_width * 0.24 <= h <= cube_width * 2.25
                and w >= h * 0.38
                and top + y + h >= surface.y - cube_width * 0.19
            ):
                left = surface.left + x
                box_top = top + y
                if h <= cube_width * 1.25 and any(
                    other.y != surface.y
                    and abs(other.y - box_top) <= 5
                    and other.left <= left + 6
                    and other.right >= left + w - 6
                    for other in platforms
                ):
                    continue
                core = pixels[top + y + h // 2:top + y + h, left:left + w]
                if (core.max(axis=2) < 100).mean() > 0.20:
                    obstacles.append(Box(left, box_top, w, h))
    return tuple(obstacles)


def _is_pad_artifact(box: Box, pads: tuple[Box, ...], cube_width: float) -> bool:
    return box.height <= cube_width * 0.75 and any(
        pad.left - 3 <= box.center_x <= pad.right + 3
        and pad.top - 3 <= box.center_y <= pad.bottom + 3
        for pad in pads
    )


def find_ceiling_y(pixels: NDArray[np.uint8], white: NDArray[np.uint8]) -> int | None:
    height, width = pixels.shape[:2]
    ceiling_bottom = round(height * 0.35)
    span = np.ones((1, round(width * 0.43)), dtype=np.uint8)
    row, _ = _find_horizontal_boundary(
        pixels[:ceiling_bottom], white[:ceiling_bottom], span, pick_last=False,
    )
    return row


def find_flight_obstacles(
    white: NDArray[np.uint8],
    pixels: NDArray[np.uint8],
    cube_width: float,
    player: Box,
    ceiling_y: int | None,
    floor_y: int | None,
) -> tuple[Box, ...]:
    height, width = pixels.shape[:2]
    top_bound = ceiling_y + 3 if ceiling_y is not None else 0
    bottom_bound = floor_y - 3 if floor_y is not None else height
    if bottom_bound - top_bound <= cube_width:
        return ()
    start_x = max(0, player.left)
    end_x = min(width, player.right + round(cube_width * 9.0))
    if end_x <= start_x:
        return ()
    band = white[top_bound:bottom_bound, start_x:end_x].copy()
    p_left = max(0, player.left - 3 - start_x)
    p_right = min(end_x - start_x, player.right + 3 - start_x)
    p_top = max(0, player.top - 3 - top_bound)
    p_bottom = min(bottom_bound - top_bound, player.bottom + 3 - top_bound)
    if p_right > p_left and p_bottom > p_top:
        band[p_top:p_bottom, p_left:p_right] = 0
    contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    band_height = bottom_bound - top_bound
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            w >= cube_width * 0.35
            and h >= cube_width * 0.35
            and w < width * 0.85
            and h < band_height * 0.92
        ):
            abs_left = start_x + x
            abs_top = top_bound + y
            if w > cube_width * 2.2 and h > cube_width * 2.2:
                local_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(
                    local_mask, [contour], -1, 255, thickness=-1, offset=(-x, -y),
                )
                step = max(8, round(cube_width))
                for cx0 in range(0, w, step):
                    cx1 = min(w, cx0 + step)
                    rows = np.flatnonzero(local_mask[:, cx0:cx1].any(axis=1))
                    if not rows.size:
                        continue
                    ry0 = int(rows[0])
                    ry1 = int(rows[-1]) + 1
                    ch = ry1 - ry0
                    if ch >= cube_width * 0.35:
                        core = pixels[abs_top + ry0 : abs_top + ry1, abs_left + cx0 : abs_left + cx1]
                        if (core.max(axis=2) < 120).mean() > 0.12:
                            boxes.append(Box(abs_left + cx0, abs_top + ry0, cx1 - cx0, ch))
            else:
                core = pixels[abs_top : abs_top + h, abs_left : abs_left + w]
                if (core.max(axis=2) < 120).mean() > 0.15:
                    boxes.append(Box(abs_left, abs_top, w, h))
    return tuple(sorted(boxes, key=lambda box: box.left))


def _pad_has_overhead_hazard(
    pixels: NDArray[np.uint8],
    pad: Box,
    cube_width: float,
    platforms: tuple[Surface, ...] = (),
) -> bool:
    width = pixels.shape[1]
    x_lo = max(0, round(pad.left - cube_width * 0.3))
    x_hi = min(width, round(pad.right + cube_width * 1.4))
    upper = pixels[
        max(0, round(pad.bottom - cube_width * 5.6)) : max(0, round(pad.bottom - cube_width * 2.6)),
        x_lo:x_hi,
    ]
    if upper.size == 0:
        return False
    lower = pixels[
        max(0, round(pad.bottom - cube_width * 2.1)) : max(0, round(pad.bottom - cube_width * 0.5)),
        x_lo:x_hi,
    ]
    upper_dark = float((upper.max(axis=2) < 55).mean())
    lower_dark = float((lower.max(axis=2) < 55).mean()) if lower.size else 0.0
    if upper_dark >= 0.10 and upper_dark - lower_dark >= 0.09:
        return True
    has_overhead_surface = any(
        surface.left <= pad.right + cube_width * 1.4
        and surface.right >= pad.left - cube_width * 0.3
        and cube_width * 2.6 <= pad.bottom - surface.y <= cube_width * 5.6
        for surface in platforms
    )
    if has_overhead_surface:
        upper_white = float((upper.min(axis=2) >= 205).mean())
        lower_white = float((lower.min(axis=2) >= 205).mean()) if lower.size else 0.0
        if upper_white >= 0.03 and lower_white <= 0.02:
            return True
    return False


def _pad_contrasts_background(
    hsv: NDArray[np.uint8], mask: NDArray[np.uint8], box: Box,
) -> bool:
    pad_mask = mask[box.top : box.bottom, box.left : box.right] > 0
    pad_pixels = hsv[box.top : box.bottom, box.left : box.right][pad_mask]
    if pad_pixels.size == 0 or float(pad_pixels[:, 2].mean()) < 220.0:
        return False
    bg_hsv = hsv[max(0, box.top - 16) : max(1, box.top - 6), box.left : box.right]
    if bg_hsv.size > 0:
        dh = abs(float(np.median(pad_pixels[:, 0])) - float(np.median(bg_hsv[:, :, 0])))
        if min(dh, 180.0 - dh) < 12.0:
            return False
    return True


def _is_real_jump_orb(
    pixels: NDArray[np.uint8],
    hsv: NDArray[np.uint8],
    box: Box,
    area: int,
    floor_y: int | None,
    cube_width: float,
) -> bool:
    if floor_y is not None and box.bottom >= floor_y - cube_width * 0.45:
        return False
    core = hsv[
        box.top + box.height // 3 : box.top + 2 * box.height // 3 + 1,
        box.left + box.width // 3 : box.left + 2 * box.width // 3 + 1,
    ]
    if core.size == 0 or float(core[:, :, 2].mean()) < 210.0:
        return False
    height, width = pixels.shape[:2]
    pole = pixels[
        min(height, box.bottom + 2) : min(height, box.bottom + 24),
        max(0, round(box.center_x) - 2) : min(width, round(box.center_x) + 3),
    ]
    if pole.size > 0 and float((pole.max(axis=2) < 55).mean()) >= 0.15:
        return False
    ring = pixels[
        max(0, box.top - 5) : min(height, box.bottom + 5),
        max(0, box.left - 5) : min(width, box.right + 5),
    ]
    inner = pixels[
        box.top + 2 : max(box.top + 3, box.bottom - 2),
        box.left + 2 : max(box.left + 3, box.right - 2),
    ]
    ring_area = max(1, ring.shape[0] * ring.shape[1] - inner.shape[0] * inner.shape[1])
    ring_white = (
        float(int((ring.min(axis=2) >= 205).sum()) - int((inner.min(axis=2) >= 205).sum()))
        / ring_area
    )
    cx, cy = round(box.center_x), round(box.center_y)
    radius = round(cube_width * 0.68)
    annulus = pixels[
        max(0, cy - radius) : min(height, cy + radius + 1),
        max(0, cx - radius) : min(width, cx + radius + 1),
    ]
    center_patch = pixels[
        max(0, cy - 3) : min(height, cy + 4),
        max(0, cx - 3) : min(width, cx + 4),
    ]
    annulus_white = (
        int((annulus.min(axis=2) >= 205).sum()) - int((center_patch.min(axis=2) >= 205).sum())
    )
    if ring_white >= 0.07 or annulus_white >= max(24, round(cube_width * 1.1)):
        return True
    return (
        box.width >= cube_width * 0.75
        and box.height >= cube_width * 0.75
        and 0.70 <= area / (box.width * box.height) <= 0.88
        and float(core[:, :, 2].mean()) >= 250.0
        and float(core[:, :, 1].mean()) >= 210.0
    )


def _orb_has_ahead_hazard(
    pixels: NDArray[np.uint8], orb: Box, cube_width: float,
) -> bool:
    height, width = pixels.shape[:2]
    x0 = min(width, round(orb.center_x + cube_width * 1.2))
    x1 = min(width, round(orb.center_x + cube_width * 4.5))
    y0 = max(0, round(orb.center_y - cube_width * 3.0))
    y1 = max(0, round(orb.center_y - cube_width * 0.1))
    if x1 <= x0 or y1 <= y0:
        return False
    upper = pixels[y0:y1, x0:x1]
    upper_dark = float((upper.max(axis=2) < 55).mean())
    if upper_dark < 0.075:
        return False
    upper_white = float((upper.min(axis=2) >= 205).mean())
    if upper_white < 0.015:
        return False
    ly0 = min(height, round(orb.center_y + cube_width * 0.3))
    ly1 = min(height, round(orb.center_y + cube_width * 2.2))
    lower = pixels[ly0:ly1, x0:x1]
    lower_dark = float((lower.max(axis=2) < 55).mean()) if lower.size else 0.0
    return upper_dark - lower_dark >= 0.05


def find_interactive_objects(
    pixels: NDArray[np.uint8],
    hsv: NDArray[np.uint8],
    floor_y: int | None,
    platforms: tuple[Surface, ...],
    cube_width: float,
    player: Box | None,
) -> tuple[tuple[Box, ...], tuple[Box, ...], tuple[Box, ...], tuple[Portal, ...]]:
    height, width = hsv.shape[:2]
    surfaces = [*platforms]
    if floor_y is not None:
        surfaces.append(Surface(0, width, floor_y))
    pads: list[Box] = []
    trap_pads: list[Box] = []
    orbs: list[Box] = []
    portals: list[Portal] = []
    kernel = np.ones((3, 3), dtype=np.uint8)
    color_specs: tuple[tuple[bool, str | None, tuple[int, int, int], tuple[int, int, int]], ...] = (
        (True, "gravity_up", (15, 75, 210), (36, 255, 255)),
        (True, None, (152, 175, 225), (172, 255, 255)),
        (True, None, (84, 155, 220), (104, 255, 255)),
        (False, "gravity_down", (92, 105, 180), (122, 255, 255)),
    )
    for allow_helper, portal_kind, lo, hi in color_specs:
        mask = cv2.inRange(hsv, lo, hi)
        if player is not None and lo[0] >= 80:
            half_eye = round(cube_width * 0.28)
            cx, cy = round(player.center_x), round(player.center_y)
            mask[
                max(0, cy - half_eye) : min(height, cy + half_eye),
                max(0, cx - half_eye) : min(width, cx + half_eye),
            ] = 0
        if cv2.countNonZero(mask) < 14:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for left, top, w, h, area in stats[1:].tolist():
            box = Box(left, top, w, h)
            min_fill = 0.08 if portal_kind == "gravity_down" else 0.12
            if (
                portal_kind is not None
                and h >= cube_width * 1.9
                and cube_width * 0.45 <= w <= cube_width * 2.4
                and h >= w * 1.15
                and area >= w * h * min_fill
            ):
                if portal_kind == "gravity_up":
                    portal_mask = mask[top : top + h, left : left + w] > 0
                    sat = hsv[top : top + h, left : left + w, 1][portal_mask]
                    if sat.size == 0 or float(np.median(sat)) < 155.0:
                        continue
                    # A tinted platform edge can form one side of a portal-like contour.
                    if any(
                        top + h * 0.25 <= surface.y <= top + h * 0.75
                        and min(box.right, surface.right) - max(left, surface.left) >= w * 0.8
                        for surface in platforms
                    ):
                        middle = portal_mask[h // 4 : h - h // 4]
                        side = w // 3
                        paired_sides = middle[:, :side].any(axis=1) & middle[:, -side:].any(axis=1)
                        if paired_sides.mean() < 0.30:
                            continue
                elif portal_kind == "gravity_down":
                    sat = hsv[top : top + h, left : left + w, 1][
                        mask[top : top + h, left : left + w] > 0
                    ]
                    if sat.size == 0 or float(np.median(sat)) < 120.0:
                        continue
                portals.append(Portal(box, portal_kind))
                continue
            if not allow_helper:
                continue
            on_surface = any(
                surface.left - cube_width * 0.2 <= box.center_x <= surface.right + cube_width * 0.2
                and abs(box.bottom - surface.y) <= cube_width * 0.30
                for surface in surfaces
            )
            if (
                on_surface
                and cube_width * 0.45 <= w <= cube_width * 1.8
                and max(2.0, cube_width * 0.05) <= h <= cube_width * 0.65
                and w >= h * 1.4
                and area >= w * h * 0.18
                and _pad_contrasts_background(hsv, mask, box)
            ):
                if _pad_has_overhead_hazard(pixels, box, cube_width, platforms):
                    trap_pads.append(box)
                else:
                    pads.append(box)
            elif (
                not on_surface
                and cube_width * 0.42 <= w <= cube_width * (1.18 if lo[0] >= 80 else 1.65)
                and cube_width * 0.42 <= h <= cube_width * (1.18 if lo[0] >= 80 else 1.65)
                and 0.55 <= w / h <= 1.75
                and area >= w * h * 0.22
                and _is_real_jump_orb(pixels, hsv, box, area, floor_y, cube_width)
                and not _orb_has_ahead_hazard(pixels, box, cube_width)
            ):
                orbs.append(box)
    if portals and orbs:
        margin = cube_width * 0.25
        orbs = [
            orb
            for orb in orbs
            if not any(
                orb.left <= portal.box.right + margin
                and orb.right >= portal.box.left - margin
                and orb.top <= portal.box.bottom + margin
                and orb.bottom >= portal.box.top - margin
                for portal in portals
            )
        ]
    return (
        tuple(sorted(pads, key=lambda box: box.left)),
        tuple(sorted(trap_pads, key=lambda box: box.left)),
        tuple(sorted(orbs, key=lambda box: box.left)),
        tuple(sorted(portals, key=lambda portal: portal.box.left)),
    )

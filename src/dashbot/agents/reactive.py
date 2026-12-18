from dataclasses import replace

import cv2

from dashbot.game import Frame
from dashbot.vision import Box, Portal, Scene, Surface, analyze


# Cube widths per square millisecond at normal speed.
FALL_ACCELERATION = 0.84 * 0.0105**2


class ReactivePlayer:
    def __init__(self) -> None:
        self._previous_gap: tuple[int, float] | None = None
        self._previous_clearance: float | None = None
        self._previous_flight: tuple[float, float] | None = None
        self._flight_held = False
        self._previous_support: tuple[Surface, float] | None = None
        self._inverted = False
        self._flip_evidence = 0
        self._last_portal_ms: float | None = None
        self._flight_probe: tuple[bool, list[tuple[float, float]]] | None = None
        self._recent_pad: tuple[Box, float] | None = None
        self._recent_orb: tuple[Box, float] | None = None
        self._approaching_portal: tuple[Portal, float] | None = None
        self._flight_history: list[tuple[float, float]] = []
        self._orb_offsets: list[tuple[float, tuple[tuple[float, float], ...]]] = []
        self._orb_press = False
        self._held = False
        self._grounded_cube_ms: float | None = None

    def _reset_motion_state(self) -> None:
        self._previous_gap = None
        self._previous_clearance = None
        self._previous_support = None
        self._previous_flight = None
        self._flip_evidence = 0
        self._flight_probe = None
        self._recent_pad = None
        self._recent_orb = None
        self._approaching_portal = None
        self._flight_history.clear()
        self._orb_offsets.clear()
        self._orb_press = False
        self._grounded_cube_ms = None

    def _portal_gravity_flip(self, scene: Scene, presented_ms: float) -> bool | None:
        if scene.player is None:
            if self._approaching_portal is not None:
                _, portal_ms = self._approaching_portal
                if not (0 <= presented_ms - portal_ms <= 360):
                    self._approaching_portal = None
            return None
        if self._last_portal_ms is not None and 0 <= presented_ms - self._last_portal_ms < 250:
            return None
        width = scene.cube_width or scene.player.width
        for portal in scene.gravity_portals:
            if (
                portal.box.left - width * 0.35 <= scene.player.center_x <= portal.box.right + width * 0.65
                and portal.box.top - width * 0.45 <= scene.player.center_y <= portal.box.bottom + width * 0.45
            ):
                self._last_portal_ms = presented_ms
                self._approaching_portal = None
                return portal.kind == "gravity_up"
        approaching = [
            portal
            for portal in scene.gravity_portals
            if scene.player.left - width * 0.2 <= portal.box.left <= scene.player.right + width * 2.5
            and portal.box.top - width * 0.8 <= scene.player.center_y <= portal.box.bottom + width * 0.8
        ]
        if approaching:
            nearest = min(approaching, key=lambda p: p.box.left)
            if self._approaching_portal is not None:
                prev_portal, prev_ms = self._approaching_portal
                prev_dt = presented_ms - prev_ms
                if 0 <= prev_dt <= 360:
                    prev_left = prev_portal.box.left - round(width * 0.0105 * prev_dt)
                    if nearest.kind != prev_portal.kind and nearest.box.left > prev_left + width * 0.5:
                        nearest = None
            if nearest is not None:
                self._approaching_portal = (nearest, presented_ms)
                return None
        if self._approaching_portal is not None:
            portal, portal_ms = self._approaching_portal
            dt = presented_ms - portal_ms
            if 0 < dt <= 360:
                shift = round(width * 0.0105 * dt)
                if (
                    portal.box.left - shift - width * 0.35
                    <= scene.player.center_x
                    <= portal.box.right - shift + width * 1.8
                    and portal.box.top - width * 1.6
                    <= scene.player.center_y
                    <= portal.box.bottom + width * 1.6
                ):
                    self._last_portal_ms = presented_ms
                    self._approaching_portal = None
                    return portal.kind == "gravity_up"
            else:
                self._approaching_portal = None
        return None

    def _detect_inverted_flight_thrust(self, scene: Scene, presented_ms: float, held: bool) -> bool:
        if scene.player is None or not scene.flying:
            self._flight_probe = None
            return False
        width = scene.cube_width or scene.player.width
        y = scene.player.center_y
        top_bound = (scene.ceiling_y if scene.ceiling_y is not None else 0) + width * 0.9
        bottom_bound = (
            scene.floor_y if scene.floor_y is not None else scene.frame_height
        ) - width * 0.9
        if (
            self._flight_probe is None
            or self._flight_probe[0] != held
            or presented_ms < self._flight_probe[1][-1][1]
            or presented_ms - self._flight_probe[1][-1][1] > 400
        ):
            self._flight_probe = (held, [(y, presented_ms)])
            return False
        samples = self._flight_probe[1]
        if presented_ms - samples[-1][1] >= 45:
            samples.append((y, presented_ms))
            if len(samples) > 4:
                del samples[:-4]
        if len(samples) < 3 or samples[-1][1] - samples[-3][1] < 140:
            return False
        if held and all(sample_y >= bottom_bound - width * 0.25 for sample_y, _ in samples[-3:]):
            return True
        if not held and all(sample_y <= top_bound + width * 0.25 for sample_y, _ in samples[-3:]):
            return True
        (y0, t0), (y1, t1), (y2, t2) = samples[-3:]
        v1 = (y1 - y0) / (t1 - t0)
        v2 = (y2 - y1) / (t2 - t1)
        if held and y2 < bottom_bound and y2 > y1 and y2 - y0 > width * 0.45:
            return v2 > width * 0.002 and v2 >= v1 - width * 0.0005
        if not held and y2 > top_bound and y2 < y1 and y0 - y2 > width * 0.45:
            return v2 < -width * 0.002 and v2 <= v1 + width * 0.0005
        return False

    @staticmethod
    def _rests_on_surface(scene: Scene) -> bool:
        if scene.grounded:
            return True
        if scene.player is None:
            return False
        # A trail that joins the outline raises the box center, but not its bottom edge.
        bottom = scene.player.bottom
        tolerance = scene.player.width * 0.14
        return (scene.floor_y is not None and abs(bottom - scene.floor_y) <= tolerance) or any(
            surface.left < scene.player.right
            and surface.right > scene.player.left
            and abs(bottom - surface.y) <= tolerance
            for surface in scene.platforms
        )

    def act(self, frame: Frame, scene: Scene, frame_age_ms: float, held: bool) -> bool:
        self._held = held
        if (
            scene.flying
            and scene.ceiling_y is None
            and self._previous_flight is None
            and self._rests_on_surface(scene)
        ):
            # A merged avatar outline can look like a ship while standing on a platform.
            scene = replace(scene, flying=False)
        portal_target = self._portal_gravity_flip(scene, frame.presented_ms)
        if portal_target is not None and portal_target != self._inverted:
            self._inverted = portal_target
            self._reset_motion_state()

        if not self._inverted:
            if scene.flying and scene.player is not None:
                self._flip_evidence = 0
                if self._detect_inverted_flight_thrust(scene, frame.presented_ms, held):
                    self._inverted = True
                    self._reset_motion_state()
                    return self.choose_jump(
                        analyze(cv2.flip(frame.pixels, 0)), frame.presented_ms, frame_age_ms,
                    )
                return self.choose_jump(scene, frame.presented_ms, frame_age_ms)
            self._flight_probe = None
            if scene.grounded:
                self._flip_evidence = 0
                return self.choose_jump(scene, frame.presented_ms, frame_age_ms)
            if scene.player is not None and scene.player.top < scene.frame_height * 0.55:
                head_strip = frame.pixels[
                    max(0, scene.player.top - 6) : min(scene.frame_height, scene.player.top + 2),
                    scene.player.left : scene.player.right,
                ]
                flipped_scene = (
                    analyze(cv2.flip(frame.pixels, 0))
                    if head_strip.size > 0 and int(head_strip.min(axis=2).max()) >= 155
                    else None
                )
                if flipped_scene is not None and flipped_scene.grounded and not flipped_scene.flying:
                    self._flip_evidence += 1
                    if self._flip_evidence >= 2:
                        self._inverted = True
                        self._reset_motion_state()
                        return self.choose_jump(flipped_scene, frame.presented_ms, frame_age_ms)
                else:
                    self._flip_evidence = 0
            else:
                self._flip_evidence = 0
            return self.choose_jump(scene, frame.presented_ms, frame_age_ms)

        flipped_scene = analyze(cv2.flip(frame.pixels, 0))
        if flipped_scene.flying and flipped_scene.player is not None:
            self._flip_evidence = 0
            if self._detect_inverted_flight_thrust(flipped_scene, frame.presented_ms, held):
                self._inverted = False
                self._reset_motion_state()
                return self.choose_jump(scene, frame.presented_ms, frame_age_ms)
            return self.choose_jump(flipped_scene, frame.presented_ms, frame_age_ms)
        self._flight_probe = None
        if not flipped_scene.grounded and scene.grounded and not scene.flying:
            self._flip_evidence += 1
            if self._flip_evidence >= 2:
                self._inverted = False
                self._reset_motion_state()
                return self.choose_jump(scene, frame.presented_ms, frame_age_ms)
        else:
            self._flip_evidence = 0
        return self.choose_jump(flipped_scene, frame.presented_ms, frame_age_ms)

    def _settle_ship_reading(self, scene: Scene, presented_ms: float) -> Scene:
        """Keep a cube that stood on a surface a frame ago from turning into a ship at once."""
        previous_ms = self._grounded_cube_ms
        self._grounded_cube_ms = presented_ms if scene.grounded and not scene.flying else None
        if (
            scene.flying
            and self._previous_flight is None
            and previous_ms is not None
            and 0 < presented_ms - previous_ms <= 85
            and self._rests_on_surface(scene)
        ):
            # A merged outline can read as a ship for one frame even where a ceiling is visible.
            return replace(scene, flying=False)
        return scene

    def choose_jump(self, scene: Scene, presented_ms: float, frame_age_ms: float) -> bool:
        scene = self._settle_ship_reading(scene, presented_ms)
        if scene.flying and scene.player is not None:
            self._previous_gap = None
            self._previous_clearance = None
            self._previous_support = None
            self._recent_pad = None
            self._recent_orb = None
            self._orb_offsets.clear()
            self._orb_press = False
            self._flight_held = self._fly(scene, presented_ms, frame_age_ms)
            return self._flight_held
        if (
            scene.player is None
            and self._previous_flight is not None
            and 0 <= presented_ms - self._previous_flight[1] < 85
        ):
            return self._flight_held
        self._previous_flight = None
        self._flight_history.clear()
        orbs = self._effective_jump_orbs(scene, presented_ms)
        orb_action = self._orb_action(scene, presented_ms, frame_age_ms, orbs)
        if orb_action is not None:
            self._previous_gap = None
            return orb_action
        pads = self._effective_jump_pads(scene, presented_ms)
        if not scene.grounded and scene.player is not None and pads:
            width = scene.cube_width or scene.player.width
            if any(
                -width * 0.35 <= pad.left - scene.player.right <= width * 2.0
                and -width * 0.4 <= pad.bottom - scene.feet_y <= width * 1.6
                for pad in pads
            ):
                self._previous_gap = None
                return False
        gap = scene.obstacle_gap
        platform = self._platform(scene, presented_ms)
        clearance = (
            scene.floor_y - scene.feet_y
            if scene.floor_y is not None and scene.feet_y is not None
            else None
        )
        landing_obstacle_ok = False
        if scene.player is not None and scene.next_obstacle is not None:
            width = scene.cube_width or scene.player.width
            if scene.next_obstacle.width < scene.player.width * 3:
                landing_obstacle_ok = True
            elif gap is not None:
                cluster_width = self._spike_cluster_width(scene, gap, width)
                landing_obstacle_ok = (
                    cluster_width is not None
                    and width * 2.35 <= cluster_width <= width * 3.55
                )
        landing_on_floor = (
            landing_obstacle_ok
            and clearance is not None
            and self._previous_clearance is not None
            and 0 <= clearance < min(self._previous_clearance, scene.player.width * 3.8)
        )
        if landing_on_floor and scene.player is not None and scene.floor_y is not None:
            width = scene.cube_width or scene.player.width
            if any(
                scene.floor_y - surface.y >= width * 0.5
                and surface.left <= scene.player.right + (
                    width * 1.4 if scene.feet_y <= surface.y - width * 0.25 else width * 1.05
                )
                and surface.right > scene.player.left
                and scene.feet_y <= surface.y + (
                    width * 0.25 if surface.left <= scene.player.right else 3
                )
                and not any(
                    spike.left < surface.right
                    and spike.right > surface.left
                    and abs(spike.bottom - surface.y) < width * 0.25
                    for spike in scene.raised_obstacles
                )
                for surface in scene.platforms
            ):
                landing_on_floor = False
        self._previous_clearance = clearance
        takeoff = None
        low_platform_gaps = []
        height = platform.y if platform is not None else scene.floor_y
        if scene.player is not None and height is not None:
            width = scene.cube_width or scene.player.width
            low_platform_gaps = [
                obstacle.left - scene.player.right
                for obstacle in scene.platforms
                if obstacle.left >= scene.player.center_x
                and width * 0.50 <= height - obstacle.y < width * 1.35
            ]
        edge_gap: int | None = None
        if scene.player is not None and platform is not None:
            # Decide before contact so a narrow platform remains jumpable.
            gaps = [
                spike.left - scene.player.right
                for spike in scene.raised_obstacles
                if spike.left >= scene.player.center_x
                and spike.top < platform.y - scene.player.width * 0.20
                and abs(spike.bottom - platform.y) < scene.player.width * 0.18
            ]
            gaps.extend(low_platform_gaps)
            if (
                gap is not None
                and scene.floor_y is not None
                and abs(platform.y - scene.floor_y) < scene.player.width * 0.18
            ):
                gaps.append(gap)
            if not (
                self._can_step_down(scene, platform.right, platform.y)
                or self._can_drop_below_spikes(scene, platform.right, platform.y)
                or self._can_drop_to_orb(scene, platform.right, platform.y)
                or self._can_walk_off(scene, platform.right, platform.y)
            ):
                if platform.right - platform.left >= width * 2.45:
                    takeoff = self._platform_takeoff(scene, platform.right, platform.y)
                    if takeoff is None:
                        takeoff = self._orb_takeoff(scene, platform.right, platform.y, orbs)
                if takeoff is None:
                    edge_gap = round(platform.right - scene.player.center_x)
                    gaps.append(edge_gap)
            gap = min(gaps, default=None)
        elif low_platform_gaps:
            gap = min(low_platform_gaps) if gap is None else min(gap, *low_platform_gaps)
        if platform is not None and scene.player is not None and gap is not None:
            w = scene.cube_width or scene.player.width
            if (
                edge_gap is not None
                and gap == edge_gap
                and scene.floor_y is None
                and platform.y >= scene.frame_height - w * 1.45
                and not any(
                    0 < surface.left - platform.right <= w * 4.5
                    and surface.y <= platform.y + w * 0.5
                    for surface in scene.platforms
                )
            ):
                self._previous_gap = None
                return False
            if (
                edge_gap is not None
                and gap == edge_gap
                and scene.floor_y is not None
                and scene.floor_y - platform.y >= w * 0.8
                and any(
                    surface.left <= platform.right + w * 0.35
                    and (
                        surface.right >= platform.right + w * 1.2
                        or (
                            platform.right - platform.left <= w * 1.6
                            and surface.right >= scene.player.center_x - w * 0.15
                        )
                    )
                    and w * 1.4 <= platform.y - surface.y <= w * 3.6
                    for surface in scene.platforms
                )
            ):
                self._previous_gap = None
                return False
            if gap > w * 0.45:
                cluster_width = self._spike_cluster_width(scene, gap, w)
                is_triple = (
                    cluster_width is not None and w * 2.35 <= cluster_width <= w * 3.55
                )
                if not is_triple and any(
                    surface.right - surface.left <= w * 3.2
                    and surface.left < scene.player.right + w * 0.35
                    and surface.right > scene.player.center_x + w * 0.05
                    and w * 1.4 <= platform.y - surface.y <= w * 4.6
                    for surface in scene.platforms
                ):
                    self._previous_gap = None
                    return False
        if (
            scene.grounded or platform is not None or landing_on_floor
        ) and self._approaching_jump_pad(scene, height, gap, pads):
            self._previous_gap = None
            return False
        if takeoff is not None:
            delay = 40 + min(60, max(0, frame_age_ms))
            advance = (scene.cube_width or scene.player.width) * 0.0105 * delay
            if scene.player.center_x + advance >= takeoff:
                self._previous_gap = None
                return True
        if (
            scene.player is None
            or gap is None
            or (not scene.grounded and platform is None and not landing_on_floor)
        ):
            self._previous_gap = None
            return False

        lead = scene.player.width * 1.5
        frame_age = min(60, max(0, frame_age_ms))
        interval = 0.0
        speed = 0.0
        if self._previous_gap is not None:
            previous_gap, previous_ms = self._previous_gap
            elapsed = presented_ms - previous_ms
            if 0 < elapsed <= 150:
                interval = elapsed
                if gap < previous_gap:
                    # Project the closing gap through image delivery and key dispatch.
                    speed = (previous_gap - gap) / interval
                    dispatch_ms = 35 + frame_age
                    lead = min(
                        scene.player.width * 1.8,
                        max(scene.player.width * 1.25, scene.player.width + speed * dispatch_ms),
                    )
        self._previous_gap = (gap, presented_ms)
        if platform is None:
            takeoff = self._floor_orb_takeoff(scene, orbs)
            if takeoff is not None:
                advance = (scene.cube_width or scene.player.width) * 0.0105 * (40 + frame_age)
                if scene.player.center_x + advance < takeoff:
                    return False
        is_triple_spike = False
        if scene.grounded or landing_on_floor:
            width = scene.cube_width or scene.player.width
            cluster_width = self._spike_cluster_width(scene, gap, width)
            is_triple_spike = (
                cluster_width is not None and width * 2.35 <= cluster_width <= width * 3.55
            )
            if is_triple_spike:
                # Aim for the narrow takeoff window between the first and last spike.
                if interval > 0:
                    speed = min(width * 0.018, max(width * 0.0115, speed))
                    lead = min(
                        width * 0.32 + speed * (24 + frame_age + min(33, interval)),
                        width * 1.10 + speed * max(0, frame_age - 18),
                    )
                else:
                    lead -= width * 0.48
                if not scene.grounded:
                    if clearance is None or clearance > width * 0.70 or gap > lead + clearance * 0.45:
                        return False
                    return True
            if scene.grounded and not is_triple_spike:
                if any(
                    abs(obs.left - scene.player.right - gap) < width * 0.15
                    and obs.height >= width * 1.72
                    and obs.width <= width * 1.65
                    for obs in (*scene.obstacles, *scene.raised_obstacles)
                ):
                    lead = min(
                        width * 2.75,
                        max(lead, width * 2.15 + speed * (35 + frame_age + min(40.0, interval * 0.5))),
                    )
                elif platform is None and scene.floor_y is not None and any(
                    abs(surface.left - scene.player.right - gap) < width * 0.2
                    and surface.right - surface.left > width * 1.65
                    and width * 1.72 <= scene.floor_y - surface.y <= width * 2.15
                    for surface in scene.platforms
                ):
                    # A jump reaches two blocks of height only near its peak.
                    lead = max(lead, width * (1.6 + 0.0105 * (35 + frame_age)))
                elif platform is None and scene.floor_y is not None:
                    single_spike = next(
                        (
                            obs
                            for obs in scene.obstacles
                            if abs(obs.left - scene.player.right - gap) < width * 0.15
                            and obs.width <= width * 1.35
                            and obs.height <= width * 1.15
                        ),
                        None,
                    )
                    if single_spike is not None and any(
                        width * 2.2 <= surface.left - single_spike.right <= width * 4.5
                        and width * 2.2 <= scene.floor_y - surface.y <= width * 3.8
                        for surface in scene.platforms
                    ):
                        lead = max(lead, width * 1.72)
        if landing_on_floor and platform is None and not is_triple_spike:
            lead += min(scene.player.width * 1.6, clearance * 0.65)
        if clearance is not None and abs(clearance) < scene.player.width * 0.18:
            takeoff = self._floor_takeoff(scene)
            if takeoff is not None:
                delay = 52 + min(60, max(0, frame_age_ms))
                advance = (scene.cube_width or scene.player.width) * 0.0105 * delay
                if scene.player.center_x + advance >= takeoff:
                    return True
        return gap <= lead

    @staticmethod
    def _short_spikes(scene: Scene, width: float) -> list[Box]:
        """List spikes of at most one block and leave out blocks, which have a platform on top."""
        return [
            spike
            for spike in (*scene.obstacles, *scene.raised_obstacles)
            if spike.height < width * 1.15
            and not any(
                abs(surface.left - spike.left) <= 6
                and surface.right >= spike.right - 6
                and abs(surface.y - spike.top) <= 6
                and not any(
                    raised.left < surface.right
                    and raised.right > surface.left
                    and abs(raised.bottom - surface.y) < width * 0.25
                    for raised in scene.raised_obstacles
                )
                for surface in scene.platforms
            )
        ]

    @staticmethod
    def _spike_cluster_width(scene: Scene, gap: int, width: float) -> float | None:
        if scene.player is None:
            return None
        short_spikes = ReactivePlayer._short_spikes(scene, width)
        matching = [
            spike
            for spike in short_spikes
            if abs(spike.left - scene.player.right - gap) < width * 0.15
        ]
        if not matching:
            if scene.floor_y is None:
                return None
            for obs in scene.obstacles:
                if (
                    abs(obs.left - scene.player.right - gap) < width * 0.15
                    and obs.width > width * 3.5
                ):
                    for surface in scene.platforms:
                        if (
                            width * 0.65 <= scene.floor_y - surface.y <= width * 1.35
                            and width * 2.35 <= surface.left - obs.left <= width * 3.55
                            and surface.left < obs.right
                        ):
                            return float(surface.left - obs.left)
            return None
        first = min(matching, key=lambda spike: spike.left)
        cluster_left = first.left
        cluster_right = first.right
        cluster_bottom = first.bottom
        for other in sorted(short_spikes, key=lambda spike: spike.left):
            if (
                abs(other.bottom - cluster_bottom) < width * 0.25
                and cluster_left - 2 <= other.left <= cluster_right + width * 0.35
            ):
                effective_right = other.right
                for surface in scene.platforms:
                    if (
                        other.left < surface.left <= other.right
                        and abs(surface.right - other.right) <= 6
                        and abs(surface.y - other.top) <= 6
                        and not any(
                            raised.left < surface.right
                            and raised.right > surface.left
                            and abs(raised.bottom - surface.y) < width * 0.25
                            for raised in scene.raised_obstacles
                        )
                    ):
                        effective_right = min(effective_right, surface.left - 2)
                cluster_right = max(cluster_right, effective_right)
        cluster_w = float(cluster_right - cluster_left)
        if scene.floor_y is not None and width * 1.65 <= cluster_w <= width * 2.35:
            for surface in scene.platforms:
                if (
                    cluster_right - 4 <= surface.left <= cluster_right + width * 0.35
                    and surface.right >= surface.left + width * 0.75
                    and width * 1.55 <= scene.floor_y - surface.y <= width * 2.35
                    and not any(
                        raised.left < surface.right
                        and raised.right > surface.left
                        and abs(raised.bottom - surface.y) < width * 0.25
                        for raised in scene.raised_obstacles
                    )
                ):
                    return float(min(surface.right, surface.left + width) - cluster_left)
        return cluster_w

    def _platform(self, scene: Scene, presented_ms: float) -> Surface | None:
        platform = scene.support or scene.landing_platform
        if self._previous_support is not None and scene.player is not None:
            previous, previous_ms = self._previous_support
            width = scene.cube_width or scene.player.width
            interval = presented_ms - previous_ms
            if (
                0 < interval < 85
                and previous.right - previous.left < width * 4
                and (scene.floor_y is None or scene.floor_y - previous.y > width * 0.4)
                and abs(scene.feet_y - previous.y) < width * 0.7
                and (platform is None or platform.y - previous.y > width * 0.45)
            ):
                offset = round(width * 0.0105 * interval)
                if (
                    previous.right - offset > scene.player.center_x - width * 0.40
                    and previous.left - offset < scene.player.right
                ):
                    return Surface(previous.left - offset, previous.right - offset, previous.y)
        if platform is None:
            self._previous_support = None
            return None
        if self._previous_support is not None and scene.player is not None:
            previous, previous_ms = self._previous_support
            width = scene.cube_width or scene.player.width
            interval = presented_ms - previous_ms
            movement = previous.left - platform.left
            expected_edge = platform.left + previous.right - previous.left
            if (
                0 < interval < 100
                and 0 <= movement <= width * 0.02 * interval
                and abs(platform.y - previous.y) < width * 0.55
                and scene.player.left <= platform.right <= scene.player.right + 3
                and width * 0.2 < expected_edge - platform.right < width * 1.25
            ):
                # The visible outline can end where the cube covers it.
                platform = Surface(platform.left, expected_edge, platform.y)
        self._previous_support = (platform, presented_ms)
        return platform

    def _fly(self, scene: Scene, presented_ms: float, frame_age_ms: float) -> bool:
        y = scene.player.center_y
        width = scene.cube_width or scene.player.width
        self._flight_history = [
            sample for sample in self._flight_history
            if 0 < presented_ms - sample[1] <= 150
        ]
        projected = y
        ref = next(
            (sample for sample in reversed(self._flight_history) if presented_ms - sample[1] >= 45),
            self._flight_history[0] if self._flight_history else None,
        )
        if ref is not None:
            previous_y, previous_ms = ref
            elapsed = presented_ms - previous_ms
            if 0 < elapsed <= 150:
                delay = 95 + min(60, max(0, frame_age_ms))
                velocity = (y - previous_y) / elapsed
                # Account for ship vertical braking inertia (v*|v| / 2a) so fast climbs/dives
                # release before overshooting into ceiling or floor spikes.
                brake = velocity * abs(velocity) / (2.0 * width * 0.000050)
                brake = max(-width * 2.2, min(width * 2.2, brake))
                projected += velocity * delay + brake
        self._flight_history.append((y, presented_ms))
        self._previous_flight = (y, presented_ms)
        return projected > self._fly_target_y(scene)

    @staticmethod
    def _fly_target_y(scene: Scene) -> float:
        default_y = scene.frame_height * 0.50
        if scene.player is None:
            return default_y
        width = scene.cube_width or scene.player.width
        top_limit = (scene.ceiling_y if scene.ceiling_y is not None else 0) + width * 0.85
        bottom_limit = (
            scene.floor_y if scene.floor_y is not None else scene.frame_height
        ) - width * 0.85
        if bottom_limit <= top_limit:
            return default_y
        pad = width * 0.65
        overlapping = [
            box
            for box in (*scene.flight_obstacles, *scene.obstacles, *scene.raised_obstacles)
            if box.left <= scene.player.right + width * 0.4 and box.right >= scene.player.left
        ]

        def is_blocked_across(target_y: float) -> bool:
            return any(
                (box.center_y > scene.player.center_y and target_y >= box.bottom - pad * 0.25)
                or (box.center_y < scene.player.center_y and target_y <= box.top + pad * 0.25)
                for box in overlapping
            )

        def best_gap_y(candidates: list[tuple[float, float]]) -> float:
            best_top, best_bottom = max(
                candidates,
                key=lambda gap: (
                    gap[1] - gap[0] >= width * 0.4,
                    round((gap[1] - gap[0]) / (width * 0.35)),
                    -abs((gap[0] + gap[1]) / 2 - scene.player.center_y),
                ),
            )
            return (best_top + best_bottom) / 2

        last_open_gaps: list[tuple[float, float]] = []
        for horizon_mult in (7.5, 5.0, 3.2, 1.8):
            horizon_end = scene.player.right + width * horizon_mult
            blocked: list[tuple[float, float]] = []
            for box in (*scene.flight_obstacles, *scene.obstacles, *scene.raised_obstacles):
                if box.right >= scene.player.left and box.left <= horizon_end:
                    lo = max(top_limit, box.top - pad)
                    hi = min(bottom_limit, box.bottom + pad)
                    if hi > lo:
                        blocked.append((lo, hi))
            for surface in scene.platforms:
                if surface.right >= scene.player.left and surface.left <= horizon_end:
                    lo = max(top_limit, surface.y - pad)
                    hi = min(bottom_limit, surface.y + width * 0.9 + pad)
                    if hi > lo:
                        blocked.append((lo, hi))
            if not blocked:
                return default_y
            merged: list[list[float]] = []
            for lo, hi in sorted(blocked):
                if merged and lo <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            center = min(bottom_limit, max(top_limit, default_y))
            if not any(lo <= center <= hi for lo, hi in merged) and not is_blocked_across(center):
                return default_y
            open_gaps: list[tuple[float, float]] = []
            cursor = top_limit
            for lo, hi in merged:
                if lo > cursor:
                    open_gaps.append((cursor, lo))
                cursor = max(cursor, hi)
            if cursor < bottom_limit:
                open_gaps.append((cursor, bottom_limit))
            reachable = [gap for gap in open_gaps if not is_blocked_across((gap[0] + gap[1]) / 2)]
            if reachable:
                # Prefer a nearby corridor to diving around a distant obstacle.
                y = scene.player.center_y
                nearby = [
                    (lo + hi) / 2
                    for lo, hi in reachable
                    if hi - lo >= width * 0.4 and lo - width * 1.15 <= y <= hi + width * 1.15
                ]
                if nearby:
                    return min(nearby, key=lambda target: abs(target - y))
                return best_gap_y(reachable)
            last_open_gaps = open_gaps
        if overlapping:
            return (
                top_limit
                if any(box.center_y > scene.player.center_y for box in overlapping)
                else bottom_limit
            )
        return best_gap_y(last_open_gaps) if last_open_gaps else default_y

    def _effective_jump_orbs(self, scene: Scene, presented_ms: float) -> tuple[Box, ...]:
        if scene.player is None:
            return scene.jump_orbs
        width = scene.cube_width or scene.player.width
        nearest = min(
            (orb for orb in scene.jump_orbs if orb.right >= scene.player.left - width * 0.15),
            key=lambda orb: orb.left,
            default=None,
        )
        if self._recent_orb is not None:
            orb, orb_ms = self._recent_orb
            dt = presented_ms - orb_ms
            if 0 < dt <= 130:
                projected = Box(orb.left - round(width * 0.0105 * dt), orb.top, orb.width, orb.height)
                if (
                    projected.right >= scene.player.left - width * 0.15
                    and (nearest is None or nearest.left > projected.left + width * 0.6)
                ):
                    # The cube can cover the next orb while later orbs stay visible.
                    return (*scene.jump_orbs, projected)
        self._recent_orb = None if nearest is None else (nearest, presented_ms)
        return scene.jump_orbs

    def _orb_action(
        self, scene: Scene, presented_ms: float, frame_age_ms: float, orbs: tuple[Box, ...],
    ) -> bool | None:
        """Press for an orb, release to allow a new press, or leave the key to other rules."""
        if scene.player is None or scene.grounded:
            self._orb_offsets.clear()
            self._orb_press = False
            return True if self._should_hit_orb(scene, frame_age_ms, orbs) else None
        width = scene.cube_width or scene.player.width
        offsets = tuple(
            (orb.center_x - scene.player.center_x, orb.center_y - scene.player.center_y)
            for orb in orbs
        )
        self._orb_offsets = [
            sample for sample in self._orb_offsets if 0 < presented_ms - sample[0] <= 110
        ]
        interval = presented_ms - self._orb_offsets[-1][0] if self._orb_offsets else 0.0
        fall_speed = self._fall_speed(width, presented_ms, offsets)
        self._orb_offsets.append((presented_ms, offsets))
        if fall_speed is None:
            hit = self._should_hit_orb(scene, frame_age_ms, orbs)
        else:
            delay = 35.0 + min(60.0, max(0.0, frame_age_ms))
            hit = any(
                self._orb_press_due(scene, orb, fall_speed, delay, interval, self._orb_press)
                for orb in offsets
            )
        if not hit:
            self._orb_press = False
            return None
        if self._held and not self._orb_press:
            # The press that started this jump is spent. The orb needs a new one.
            return False
        self._orb_press = True
        return True

    def _fall_speed(
        self, width: float, presented_ms: float, offsets: tuple[tuple[float, float], ...],
    ) -> float | None:
        """Measure the fall against the fixed orbs, so camera movement cancels out."""
        for past_ms, past_offsets in sorted(
            self._orb_offsets, key=lambda sample: abs(presented_ms - sample[0] - 40),
        ):
            elapsed = presented_ms - past_ms
            matches = [
                (abs(past_x - x - width * 0.0105 * elapsed), past_y - y)
                for x, y in offsets
                for past_x, past_y in past_offsets
            ]
            error, fall = min(matches, default=(width, 0.0))
            if elapsed >= 12 and error <= width * 0.45:
                return fall / elapsed + width * FALL_ACCELERATION * elapsed / 2
        return None

    @staticmethod
    def _orb_press_due(
        scene: Scene,
        orb: tuple[float, float],
        fall_speed: float,
        delay: float,
        interval: float,
        pressing: bool,
    ) -> bool:
        """Check whether this is the right observation to press for a predicted orb contact."""
        width = scene.cube_width or scene.player.width
        x, y = orb
        contact: list[int] = []
        for elapsed in range(0, 360, 6):
            shift = width * 0.0105 * elapsed
            fall = fall_speed * elapsed + width * FALL_ACCELERATION * elapsed**2 / 2
            if abs(x - shift) <= width and abs(y - fall) <= width:
                contact.append(elapsed)
            elif contact:
                break
            elif any(
                surface.left - shift < scene.player.center_x + width / 2
                and surface.right - shift > scene.player.center_x - width / 2
                and scene.feet_y <= surface.y + width * 0.2 <= scene.feet_y + fall + width * 0.2
                for surface in scene.platforms
            ) or (scene.floor_y is not None and scene.feet_y + fall >= scene.floor_y):
                return False
        if not contact or contact[-1] + 20 < delay:
            return False
        # The game keeps a press from the air until the cube touches the orb, so press one
        # observation early. A started press tolerates small changes in the prediction.
        next_chance = delay + max(16.0, min(100.0, interval))
        return contact[0] <= next_chance + (75.0 if pressing else 25.0)

    @staticmethod
    def _should_hit_orb(
        scene: Scene, frame_age_ms: float, orbs: tuple[Box, ...] | None = None,
    ) -> bool:
        candidates = scene.jump_orbs if orbs is None else orbs
        if scene.player is None or not candidates:
            return False
        width = scene.cube_width or scene.player.width
        advance = width * 0.0105 * (35.0 + min(60.0, max(0.0, frame_age_ms)))
        for orb in candidates:
            needs_late_hit = any(
                width * 2.8 <= surface.left - orb.center_x <= width * 5.2
                and width * 0.4 <= orb.center_y - surface.y <= width * 2.2
                for surface in scene.platforms
            ) or any(
                width * 2.8 <= other.center_x - orb.center_x <= width * 5.2
                and width * 0.4 <= orb.center_y - other.center_y <= width * 2.2
                for other in candidates
            )
            horiz_ok = (
                orb.center_x <= scene.player.center_x + advance + width * 0.20
                if needs_late_hit
                else (
                    orb.left <= scene.player.right + advance + width * 0.15
                    and (
                        orb.center_y - scene.player.center_y <= width * 0.5
                        or orb.center_x <= scene.player.right + advance
                    )
                )
            )
            if (
                horiz_ok
                and orb.right >= scene.player.left - width * 0.15
                and -width * 1.15 <= orb.center_y - scene.player.center_y <= width * 1.45
                # A jump from the ground reaches only orbs ahead. The cube's trail can look like one behind.
                and (
                    not scene.grounded
                    or (
                        orb.center_y < scene.player.center_y
                        and orb.center_x >= scene.player.center_x
                    )
                )
            ):
                return True
        return False

    def _effective_jump_pads(self, scene: Scene, presented_ms: float) -> tuple[Box, ...]:
        if scene.player is None:
            return scene.jump_pads
        if scene.jump_pads:
            ahead = min(
                (pad for pad in scene.jump_pads if pad.right >= scene.player.left),
                key=lambda pad: pad.left,
                default=None,
            )
            if ahead is not None:
                self._recent_pad = (ahead, presented_ms)
            return scene.jump_pads
        if self._recent_pad is not None:
            pad, pad_ms = self._recent_pad
            dt = presented_ms - pad_ms
            if 0 < dt <= 90:
                shift = round((scene.cube_width or scene.player.width) * 0.0105 * dt)
                return (Box(pad.left - shift, pad.top, pad.width, pad.height),)
            self._recent_pad = None
        return ()

    @staticmethod
    def _approaching_jump_pad(
        scene: Scene, surface_y: int | None, gap: int | None, pads: tuple[Box, ...],
    ) -> bool:
        if scene.player is None or surface_y is None or not pads:
            return False
        width = scene.cube_width or scene.player.width
        return any(
            abs(pad.bottom - surface_y) <= width * 0.30
            and -width * 0.35 <= pad.left - scene.player.right <= width * 1.9
            and (gap is None or (pad.left - scene.player.right) < gap)
            for pad in pads
        )

    @staticmethod
    def _jump_travel(width: float, rise: float) -> float:
        # Solve the measured jump arc at the desired landing height.
        return width * (1.92 + (1.92**2 - 1.68 * rise) ** 0.5) / 0.84

    def _floor_takeoff(self, scene: Scene) -> float | None:
        obstacle = scene.next_obstacle
        if obstacle is None or scene.floor_y is None:
            return None
        width = scene.cube_width or scene.player.width
        for surface in scene.platforms:
            rise = (scene.floor_y - surface.y) / width
            if (
                0.65 <= rise <= 1.3
                and width * 0.7 <= surface.right - surface.left <= width * 1.25
                and width * 1.45 <= surface.left - obstacle.left <= width * 2.6
                and not any(
                    hazard.left < surface.right
                    and hazard.right > surface.left
                    and abs(hazard.bottom - surface.y) < width * 0.2
                    for hazard in scene.raised_obstacles
                )
            ):
                return (surface.left + surface.right) / 2 - self._jump_travel(width, rise)
        return None

    @staticmethod
    def _can_walk_off(scene: Scene, edge: int, height: int) -> bool:
        width = scene.cube_width or scene.player.width
        surfaces = scene.platforms
        if scene.floor_span is not None:
            surfaces = (*surfaces, scene.floor_span)
        for surface in surfaces:
            drop = surface.y - height
            if not width * 0.65 < drop < width * 4.5:
                continue
            landing_x = edge + (drop * width / 0.42) ** 0.5
            if not surface.left < edge < landing_x + width < surface.right:
                continue
            if any(
                # A column that reaches below the cube's level is a wall in the fall path,
                # unlike a floating block that the falling cube can pass under.
                edge <= blocker.left < landing_x + width
                and -width * 0.3 <= height - blocker.y <= width * 2.2
                and blocker.bottom is not None
                and blocker.bottom >= height + width * 0.5
                for blocker in scene.platforms
            ):
                continue
            if any(
                abs(hazard.y - surface.y) < width * 0.14
                and hazard.left < landing_x + width
                and hazard.right > edge + width * 0.15
                and height + 0.42 * max(0, hazard.right + width * 0.4 - edge)**2 / width
                >= surface.y - width * 0.85
                for hazard in scene.floor_hazards
            ):
                continue
            if not any(
                abs(spike.bottom - surface.y) < width * 0.26
                and spike.left < landing_x + width * 0.7
                and spike.right > edge + width * 0.15
                and height + 0.42 * max(0, spike.right + width * 0.4 - edge)**2 / width
                >= spike.top - width * 0.08
                for spike in (*scene.raised_obstacles, *scene.obstacles)
            ):
                return True
        return False

    def _platform_takeoff(self, scene: Scene, edge: int, height: int) -> float | None:
        width = scene.cube_width or scene.player.width
        candidates = []
        for surface in scene.platforms:
            gap = (surface.left - edge) / width
            rise = (height - surface.y) / width
            if not 0.6 < gap < 4.25:
                continue
            if 0.42 <= rise <= 2.1 or (
                abs(rise) < 0.2
                and any(
                    edge <= spike.left < surface.left
                    and abs(spike.bottom - height) < width * 0.25
                    for spike in scene.raised_obstacles
                )
            ):
                candidates.append(surface)
        if not candidates:
            return None
        target = min(candidates, key=lambda surface: surface.left)
        safe_zone = target.left + min(width * 1.5, target.right - target.left)
        if any(
            spike.left < safe_zone
            and spike.right > target.left
            and abs(spike.bottom - target.y) < width * 0.25
            for spike in scene.raised_obstacles
        ):
            return None
        rise = (height - target.y) / width
        travel = self._jump_travel(width, rise)
        landing_x = target.left + min(width, target.right - target.left) / 2
        latest_takeoff = edge - width * 0.35 if abs(rise) < 0.2 else edge
        return min(latest_takeoff, max(edge - width * 1.8, landing_x - travel))

    def _orb_takeoff(
        self, scene: Scene, edge: int, height: int, orbs: tuple[Box, ...],
    ) -> float | None:
        if scene.player is None or not orbs:
            return None
        width = scene.cube_width or scene.player.width
        if any(
            0 < surface.left - edge <= width * 4.25
            and abs(surface.y - height) <= width * 2.2
            for surface in scene.platforms
        ):
            return None
        candidates = [
            orb
            for orb in orbs
            if width * 2.0 <= orb.center_x - edge <= width * 4.8
            and -width * 1.5 <= height - orb.center_y <= width * 2.2
        ]
        if not candidates:
            return None
        target = min(candidates, key=lambda orb: orb.center_x)
        rise = min(2.0, ((height - width * 0.5) - (target.center_y - width * 0.45)) / width)
        travel = self._jump_travel(width, rise)
        return min(float(edge), max(edge - width * 1.4, target.center_x - travel))

    def _floor_orb_takeoff(self, scene: Scene, orbs: tuple[Box, ...]) -> float | None:
        """Find where to leave the floor for an orb above a hazard row too wide for one jump."""
        first = scene.next_obstacle
        if first is None or scene.floor_y is None:
            return None
        width = scene.cube_width or scene.player.width
        row = [
            spike
            for spike in self._short_spikes(scene, width)
            if spike.left >= first.left and abs(spike.bottom - first.bottom) < width * 0.25
        ]
        if first not in row:
            return None
        end = first.right
        for spike in sorted(row, key=lambda spike: spike.left):
            if spike.left <= end + width * 0.5:
                end = max(end, spike.right)
        target = min(
            (orb for orb in orbs if first.left + width < orb.center_x < end),
            key=lambda orb: orb.left,
            default=None,
        )
        if target is None or end - first.left <= width * 3.55:
            return None
        # An early jump falls onto the orb from far below its peak and loses height for the landing.
        rise = min(2.0, (scene.floor_y - target.center_y) / width - 0.05)
        return min(first.left - width * 0.9, target.center_x - self._jump_travel(width, rise))

    @staticmethod
    def _can_drop_to_orb(scene: Scene, edge: int, height: int) -> bool:
        if scene.player is None or not scene.jump_orbs:
            return False
        width = scene.cube_width or scene.player.width
        for orb in scene.jump_orbs:
            dx = orb.center_x - edge
            if width * 0.8 <= dx <= width * 4.2 and orb.center_y >= height - width * 0.15:
                expected_cy = (height - width * 0.5) + 0.42 * max(0.0, dx - width * 0.5) ** 2 / width
                if abs(orb.center_y - expected_cy) <= width * 1.15:
                    return True
        return False

    @staticmethod
    def _can_step_down(scene: Scene, edge: int, height: int) -> bool:
        width = scene.cube_width or scene.player.width
        for surface in scene.platforms:
            drop = surface.y - height
            if (
                width * 0.30 <= drop <= width * 5.5
                and surface.left <= edge + width * 4.2
                and surface.right > edge
            ):
                # The observed cube falls about 0.42 cube heights over one
                # cube width of scroll after leaving the trailing edge.
                landing_x = edge + width * 0.5 + (drop * width / 0.42) ** 0.5
                # Reserve more clearance when the landing target is a narrow block.
                overhead_clearance = width * (2.5 if surface.right - surface.left < width * 2 else 1.5)
                if (
                    surface.left - width * 0.52 < landing_x < surface.right + width * 0.15
                    and not any(
                        abs(hazard.y - surface.y) < width * 0.14
                        and hazard.left < landing_x + width * 0.5
                        and hazard.right > landing_x - width * 0.5
                        for hazard in scene.floor_hazards
                    )
                    and not any(
                        spike.left < landing_x + width
                        and spike.right > landing_x - width
                        and abs(spike.bottom - surface.y) < width * 0.25
                        for spike in scene.raised_obstacles
                    )
                    and not any(
                        blocker.left < landing_x + width * 0.5
                        and blocker.right > edge + width * 0.25
                        and height - overhead_clearance <= blocker.y < surface.y - width * 0.5
                        and surface.y - blocker.y <= width * 6.0
                        for blocker in scene.platforms
                    )
                ):
                    return True
        return False

    @staticmethod
    def _can_drop_below_spikes(scene: Scene, edge: int, height: int) -> bool:
        width = scene.cube_width or scene.player.width

        def landing_clear(landing_y: int) -> bool:
            drop = landing_y - height
            landing_x = edge + (drop * width / 0.42) ** 0.5
            if any(
                abs(hazard.y - landing_y) < width * 0.14
                and hazard.left < landing_x + width
                and hazard.right > edge + width * 0.15
                for hazard in scene.floor_hazards
            ):
                return False
            if any(
                abs(obs.bottom - landing_y) < width * 0.26
                and obs.left < landing_x + width * 0.7
                and obs.right > edge + width * 0.15
                for obs in (*scene.obstacles, *scene.raised_obstacles)
            ):
                return False
            return True

        for spike in scene.raised_obstacles:
            if (
                height - width * 1.6 <= spike.bottom < height - width * 0.65
                and 0 < spike.left - edge < width * 4.5
            ):
                if (
                    scene.floor_y is not None
                    and scene.floor_y - height > width * 0.65
                    and scene.floor_y - spike.bottom > width * 1.55
                    and landing_clear(scene.floor_y)
                ):
                    return True
                if any(
                    surface.y - height > width * 0.65
                    and surface.y - spike.bottom > width * 1.8
                    and surface.left < edge + width * 2.7
                    and surface.right > spike.right
                    and landing_clear(surface.y)
                    for surface in scene.platforms
                ):
                    return True
        return False

from pathlib import Path
from time import monotonic
from typing import Protocol

import cv2
import numpy as np

from dashbot.game import Frame, Game, ObservationUnavailable
from dashbot.vision import (
    Scene, analyze, attempt_banner_visible, level_complete_visible, menu_visible, new_best_visible,
)


class Player(Protocol):
    def act(self, frame: Frame, scene: Scene, frame_age_ms: float, held: bool) -> bool: ...


async def run_attempt(
    game: Game, player: Player, seconds: float, evidence_file: Path | None = None
) -> dict:
    start = monotonic()
    last_seen = None
    last_x = None
    last_banner_ms = None
    frames = 0
    tracked_frames = 0
    tracked_ms = 0.0
    last_tracked_ms = None
    jump_held = False
    pending_landing = False
    observed_airborne = False
    landed_jumps = 0
    jump_events = []
    outcome = "time_limit"
    observation_error = None
    last_frame = None

    try:
        await game.reset()
        start = monotonic()
        while monotonic() - start < seconds:
            frame = await game.observe()
            last_frame = frame
            frames += 1
            now = monotonic()
            if last_seen is None and now - start < 3 and menu_visible(frame.pixels):
                continue
            if last_seen is not None and level_complete_visible(frame.pixels):
                outcome = "completed"
                break
            if last_seen is not None and new_best_visible(frame.pixels):
                outcome = "new_best"
                break
            if attempt_banner_visible(frame.pixels):
                # The opening title remains visible for several frames as the cube starts moving.
                if last_seen is not None and (
                    last_banner_ms is None or frame.presented_ms - last_banner_ms > 250
                ):
                    outcome = "player_restarted"
                    break
                last_banner_ms = frame.presented_ms
            scene = analyze(frame.pixels)
            if last_seen is None and (not scene.grounded or scene.flying):
                if now - start > 3:
                    outcome = "player_not_detected"
                    break
                continue
            frame_height, frame_width = frame.pixels.shape[:2]
            x = scene.player.center_x if scene.player is not None else None
            camera_locked = last_x is not None and last_x >= frame_width * 0.29
            frame_age_ms = game.now_ms() - frame.presented_ms
            if (
                camera_locked
                and x is not None
                and x < frame_width * 0.15
                and scene.floor_y is not None
                and abs(scene.floor_y - frame_height * 0.72) < frame_height * 0.025
                and abs(scene.feet_y - scene.floor_y) < frame_height * 0.014
            ):
                outcome = "player_restarted"
                break
            if x is None or (camera_locked and x < frame_width * 0.30):
                if last_seen is not None and now - last_seen > 5:
                    outcome = "player_lost"
                    break
                if last_seen is not None and now - last_seen <= 0.085:
                    continue
                next_jump = False
            else:
                last_seen = now
                last_x = x
                tracked_frames += 1
                if last_tracked_ms is not None:
                    elapsed = frame.presented_ms - last_tracked_ms
                    if 0 < elapsed <= 250:
                        tracked_ms += elapsed
                last_tracked_ms = frame.presented_ms
                if pending_landing:
                    if not scene.grounded:
                        observed_airborne = True
                    elif observed_airborne:
                        landed_jumps += 1
                        jump_events[-1]["landed"] = True
                        pending_landing = False
                        observed_airborne = False
                next_jump = player.act(frame, scene, frame_age_ms, jump_held)

            if next_jump != jump_held:
                await game.set_jump(next_jump)
                jump_held = next_jump
                if jump_held:
                    pending_landing = True
                    observed_airborne = False
                    jump_events.append(
                        {
                            "at_seconds": round(now - start, 3),
                            "obstacle_gap_px": scene.obstacle_gap,
                            "frame_age_ms": round(frame_age_ms, 2),
                            "frame_to_key_ms": round(
                                game.now_ms() - frame.presented_ms, 2
                            ),
                            "landed": False,
                        }
                    )
    except ObservationUnavailable as error:
        outcome = "observation_failure"
        observation_error = str(error)
    finally:
        await game.set_jump(False)

    duration = monotonic() - start
    if evidence_file is not None and last_frame is not None:
        encoded, pixels = cv2.imencode(".png", last_frame.pixels)
        if not encoded:
            raise RuntimeError("Could not encode the last frame.")
        with evidence_file.open("xb") as file:
            file.write(pixels.tobytes())

    latencies = [event["frame_to_key_ms"] for event in jump_events]
    return {
        "outcome": outcome,
        "seconds": round(duration, 3),
        "frames": frames,
        "tracked_frames": tracked_frames,
        "tracked_seconds": round(tracked_ms / 1000, 3),
        "landed_jumps": landed_jumps,
        "frame_to_key_samples": len(latencies),
        "frame_to_key_p95_ms": round(float(np.percentile(latencies, 95)), 2)
        if latencies
        else None,
        "jumps": jump_events,
        "evidence": str(evidence_file) if evidence_file is not None and last_frame else None,
        "observation_error": observation_error,
    }

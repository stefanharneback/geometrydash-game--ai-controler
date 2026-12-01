from time import monotonic, time

import numpy as np

from dashbot.agents.reactive import ReactivePlayer
from dashbot.game import Game
from dashbot.vision import analyze


async def run_attempt(game: Game, player: ReactivePlayer, seconds: float) -> dict:
    await game.reset()
    start = monotonic()
    last_seen = None
    last_x = None
    frames = 0
    tracked_frames = 0
    jump_held = False
    pending_landing = False
    observed_airborne = False
    landed_jumps = 0
    jump_events = []
    outcome = "time_limit"

    try:
        while monotonic() - start < seconds:
            frame = await game.observe()
            frames += 1
            now = monotonic()
            scene = analyze(frame.pixels)
            if scene.player is None:
                if last_seen is not None and now - last_seen > 0.25:
                    outcome = "player_lost"
                    break
                if last_seen is None and now - start > 3:
                    outcome = "player_not_detected"
                    break
            else:
                x = scene.player.center_x
                if last_x is not None and last_x - x > frame.pixels.shape[1] * 0.08:
                    outcome = "player_restarted"
                    break
                last_seen = now
                last_x = x
                tracked_frames += 1
                if pending_landing:
                    if not scene.grounded:
                        observed_airborne = True
                    elif observed_airborne:
                        landed_jumps += 1
                        jump_events[-1]["landed"] = True
                        pending_landing = False
                        observed_airborne = False

            frame_age_ms = time() * 1000 - frame.presented_ms
            next_jump = player.choose_jump(scene, frame.presented_ms, frame_age_ms)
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
                                time() * 1000 - frame.presented_ms, 2
                            ),
                            "landed": False,
                        }
                    )
    finally:
        await game.set_jump(False)

    latencies = [event["frame_to_key_ms"] for event in jump_events]
    return {
        "outcome": outcome,
        "seconds": round(monotonic() - start, 3),
        "frames": frames,
        "tracked_frames": tracked_frames,
        "landed_jumps": landed_jumps,
        "frame_to_key_p95_ms": round(float(np.percentile(latencies, 95)), 2)
        if latencies
        else None,
        "jumps": jump_events,
    }

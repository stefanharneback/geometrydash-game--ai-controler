import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

import cv2
from playwright.async_api import Error as PlaywrightError

from dashbot.agents.reactive import ReactivePlayer
from dashbot.envs.web import DEMO_URL, VIEWPORT, open_web_game
from dashbot.evaluation import run_attempt


async def run(args: argparse.Namespace) -> dict:
    attempts = []
    async with open_web_game(channel=args.channel, headed=args.headed) as game:
        for index in range(1, args.attempts + 1):
            evidence_file = (
                args.evidence_dir / f"attempt-{index}.png"
                if args.evidence_dir is not None else None
            )
            attempts.append(
                await run_attempt(game, ReactivePlayer(), args.seconds, evidence_file)
            )

    return {
        "game_url": DEMO_URL,
        "viewport": VIEWPORT,
        "channel": args.channel or "chromium",
        "headed": args.headed,
        "attempts": attempts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Play the Geometry Dash web demo from pixels.")
    parser.add_argument("--channel", choices=("msedge", "chrome"), help="Use an installed browser.")
    parser.add_argument("--headed", action="store_true", help="Show the browser window.")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=10, help="Time limit per attempt.")
    parser.add_argument("--report", type=Path, help="Write the JSON report to a new file.")
    parser.add_argument(
        "--evidence-dir", type=Path, help="Save the final frame of each attempt to this directory."
    )
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be at least 1")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be a positive finite number")
    if args.report is not None:
        if args.report.exists():
            parser.error("--report must point to a new file")
        if not args.report.parent.is_dir():
            parser.error("the report directory must exist")
    if args.evidence_dir is not None:
        if not args.evidence_dir.is_dir():
            parser.error("the evidence directory must exist")
        if any(
            (args.evidence_dir / f"attempt-{index}.png").exists()
            for index in range(1, args.attempts + 1)
        ):
            parser.error("the evidence directory already has an attempt image")

    try:
        # Keep small frame operations from competing with browser rendering.
        cv2.setNumThreads(1)
        report = json.dumps(asyncio.run(run(args)), indent=2)
        if args.report is not None:
            with args.report.open("x", encoding="utf-8") as file:
                file.write(report + "\n")
        print(report)
    except (RuntimeError, OSError, PlaywrightError) as error:
        print(f"dashbot: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

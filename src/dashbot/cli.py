import argparse
import asyncio
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from playwright.async_api import Error as PlaywrightError

from dashbot.agents.reactive import ReactivePlayer
from dashbot.envs.web import DEMO_URL, open_web_game
from dashbot.evaluation import run_attempt
from dashbot.game import VIEWPORT
from dashbot.levels import STEAM_LEVELS


def _git_status() -> tuple[str | None, bool | None]:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root, capture_output=True, text=True, check=False, timeout=5,
        )
        if revision.returncode != 0:
            return None, None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root, capture_output=True, text=True, check=False, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return revision.stdout.strip(), dirty


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


async def run(args: argparse.Namespace) -> dict:
    attempts = []
    training = None
    network = None
    controller = "reactive"
    if args.model is not None or args.train_dir is not None:
        try:
            import torch
            from dashbot.agents.learning import LearningPlayer, load_checkpoint
            from dashbot.training import train
        except ModuleNotFoundError as error:
            raise RuntimeError("Install the Dashbot learning extra to use PyTorch.") from error
        torch.set_num_threads(1)
        controller = "learning"
        if args.model is not None:
            network = load_checkpoint(args.model)
    selected_level = STEAM_LEVELS[args.steam_level] if args.steam_level is not None else None
    if args.backend == "steam":
        from dashbot.envs.windows import open_steam_game

        game_context = open_steam_game(
            background=args.steam_background,
            start_level_id=selected_level.level_id if selected_level is not None else None,
        )
    else:
        game_context = open_web_game(channel=args.channel, headed=args.headed)
    async with game_context as game:
        browser_version = getattr(game, "browser_version", None)
        if args.train_dir is not None:
            attempts, training = await train(
                game, args.train_dir, attempts=args.attempts, seconds=args.seconds,
                budget_seconds=args.training_budget_seconds, seed=args.seed,
                evidence_dir=args.evidence_dir,
            )
        else:
            for index in range(1, args.attempts + 1):
                evidence_file = (
                    args.evidence_dir / f"attempt-{index}.png"
                    if args.evidence_dir is not None else None
                )
                player = LearningPlayer(network) if network is not None else ReactivePlayer()
                attempts.append(await run_attempt(game, player, args.seconds, evidence_file))
                if network is not None:
                    attempts[-1]["decisions"] = player.decision_count

    is_web = args.backend == "web"
    source_revision, source_dirty = _git_status()
    checkpoint_sha256 = _sha256(args.model) if args.model is not None else None
    all_latencies = [
        jump["frame_to_key_ms"]
        for attempt in attempts
        for jump in attempt.get("jumps", ())
    ]
    clears = sum(1 for attempt in attempts if attempt.get("outcome") == "completed")
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "source_revision": source_revision,
        "source_dirty": source_dirty,
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "backend": args.backend,
        "game_url": DEMO_URL if is_web else None,
        "viewport": VIEWPORT,
        "channel": (args.channel or "chromium") if is_web else None,
        "browser_version": browser_version if is_web else None,
        "headed": args.headed or not is_web,
        "frame_timestamp_source": "browser_presentation" if is_web else "windows_capture_callback",
        **({} if is_web else {
            "steam_input": "geode" if args.steam_background else "foreground",
            "steam_level": args.steam_level,
            "steam_level_id": selected_level.level_id if selected_level is not None else None,
        }),
        "controller": controller,
        "checkpoint": str(args.model) if args.model is not None else None,
        "checkpoint_sha256": checkpoint_sha256,
        "attempt_limit": args.attempts,
        "seconds_per_attempt": args.seconds,
        "summary": {
            "attempts": len(attempts),
            "clears": clears,
            "clear_rate": round(clears / len(attempts), 4) if attempts else 0.0,
            "frame_to_key_samples": len(all_latencies),
            "frame_to_key_p95_ms": round(float(np.percentile(all_latencies, 95)), 2)
            if all_latencies
            else None,
        },
        "training": training,
        "attempts": attempts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Play Geometry Dash from pixels.")
    parser.add_argument("--backend", choices=("web", "steam"), default="web")
    parser.add_argument("--channel", choices=("msedge", "chrome"), help="Use an installed browser.")
    parser.add_argument("--headed", action="store_true", help="Show the browser window.")
    parser.add_argument(
        "--steam-background", action="store_true",
        help="Send Steam input through the Dashbot Geode mod without focusing the game.",
    )
    parser.add_argument(
        "--steam-level", choices=tuple(STEAM_LEVELS),
        help="Start this built-in classic level through the background Steam adapter.",
    )
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=10, help="Time limit per attempt.")
    parser.add_argument("--report", type=Path, help="Write the JSON report to a new file.")
    parser.add_argument(
        "--evidence-dir", type=Path, help="Save the final frame of each attempt to this directory."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", type=Path, help="Evaluate a frozen learning checkpoint.")
    mode.add_argument("--train-dir", type=Path, help="Train into an existing empty run directory.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for training.")
    parser.add_argument("--training-budget-seconds", type=float, default=1800)
    args = parser.parse_args()
    if args.backend == "steam" and (args.channel is not None or args.headed):
        parser.error("--channel and --headed apply to the web backend")
    if args.steam_background and args.backend != "steam":
        parser.error("--steam-background requires --backend steam")
    if args.steam_level is not None and not args.steam_background:
        parser.error("--steam-level requires --steam-background")
    if args.attempts < 1:
        parser.error("--attempts must be at least 1")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be a positive finite number")
    if args.model is not None and not args.model.is_file():
        parser.error("--model must point to a checkpoint file")
    if args.train_dir is not None:
        if not args.train_dir.is_dir() or any(args.train_dir.iterdir()):
            parser.error("--train-dir must be an existing empty directory")
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be between 0 and 4294967295")
        if not math.isfinite(args.training_budget_seconds) or args.training_budget_seconds <= 0:
            parser.error("--training-budget-seconds must be a positive finite number")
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

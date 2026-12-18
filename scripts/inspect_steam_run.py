"""Summarize saved Steam attempts or reanalyze a saved frame sequence locally."""

import argparse
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Regression:
    name: str
    run: str
    level: str
    attempt: int
    frame: int
    expected_hold: bool


# Frame numbers select observations for assertions and stay outside the player's inputs.
REGRESSIONS = (
    Regression("wide step", "steam-calib--c4r10", "back-on-track", 1, 968, False),
    Regression("narrow step", "steam-step-down--qw6k", "stereo-madness", 1, 3111, True),
    Regression("ship corridor", "steam-landing--o5s7", "back-on-track", 2, 2066, True),
    Regression("grounded cube", "steam-polargeist--h4l1", "polargeist", 2, 349, False),
    Regression("false portal", "steam-polargeist--8o9w", "polargeist", 4, 532, False),
    Regression("orb below a fast fall", "steam-polargeist--5y5e", "polargeist", 2, 2272, True),
    Regression("covered orb", "steam-polargeist--8o9w", "polargeist", 1, 855, True),
    Regression("cube below a decoration", "steam-orb-live--t8n2", "polargeist", 1, 4961, False),
    Regression("cube on a bright line", "steam-orb-live--t8n2", "polargeist", 5, 4814, False),
    Regression("trail behind the cube", "steam-orb-live--t8n2", "polargeist", 4, 1648, False),
    Regression("orb above a spike row", "steam-orb-live--t8n2", "polargeist", 3, 2834, False),
    Regression("surface below the floor", "steam-orb-live--b5x7", "stereo-madness", 1, 667, False),
    Regression("wide two-block step", "steam-orb-live--r4k9", "polargeist", 2, 3566, True),
    Regression("column in the fall path", "steam-dry-out--d7x3", "dry-out", 1, 1990, True),
    Regression("trail joined to a grounded cube", "steam-dry-out--k3p8", "polargeist", 2, 5083, False),
    Regression("ship reading below a ceiling", "steam-dry-out--m6v2", "dry-out", 2, 2082, False),
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_summary(path: Path) -> None:
    if path.is_dir():
        manifest = read_json(path / "manifest.json")
        report = read_json(path / "live.json")
        run_id = manifest.get("run_id") or path.name
        revision = manifest.get("source_revision")
        status = manifest["status"]
        patch = manifest.get("source_patch")
        if patch:
            status += f"  patch {patch['sha256'][:12]}"
        if "levels" not in report and (path / "report.json").is_file():
            report = read_json(path / "report.json")
    else:
        report = read_json(path)
        run_id = path.name
        revision = report.get("source_revision")
        status = report.get("controller", "")
        if report.get("source_dirty"):
            status += "  modified checkout"
    print(f"{run_id}  {(revision or 'unknown')[:7]}  {status}")
    print(f"{'Level':<20} {'Clears':>6}  Attempt outcomes and durations")
    levels = report.get("levels")
    if levels is None:
        label = report.get("steam_level") or report.get("backend") or "unknown"
        levels = [{"level": label, "attempts": report["attempts"]}]
    for level in levels:
        attempts = level.get("attempts")
        if attempts is None:
            attempts = [level]
        clears = sum(attempt["outcome"] == "completed" for attempt in attempts)
        results = ", ".join(
            f"{attempt['outcome']} {attempt['seconds']:.2f}s" for attempt in attempts
        )
        print(f"{level['level']:<20} {clears:>2}/{len(attempts):<3}  {results}")
    for field in ("error", "cleanup_error"):
        if report.get(field):
            print(f"{field}: {report[field]}")


def replay(trace_dir: Path, frame_age_ms: float, through: int | None):
    import cv2

    from dashbot.agents.reactive import ReactivePlayer
    from dashbot.game import Frame
    from dashbot.vision import analyze

    rows = read_json(trace_dir / "summary.json")
    player = ReactivePlayer()
    cv2.setNumThreads(1)
    for row in rows:
        if through is not None and row["frame"] > through:
            break
        image_path = trace_dir / row["file"]
        if image_path.parent != trace_dir:
            raise ValueError(f"Expected a frame in {trace_dir}")
        pixels = cv2.imread(str(image_path))
        if pixels is None:
            raise ValueError(f"Unable to read {image_path}")
        frame = Frame(pixels, row["presented_ms"])
        scene = analyze(pixels)
        decision = player.act(frame, scene, frame_age_ms, row["held"]) if scene.player else None
        timestamp = row["presented_ms"] - rows[0]["presented_ms"]
        yield row, timestamp, scene, decision


def trace_summary(trace_dir: Path, frame_age_ms: float, last: int, through: int | None) -> None:
    recent = deque(maxlen=last)
    untracked = total = 0
    for row, timestamp, scene, decision in replay(trace_dir, frame_age_ms, through):
        total += 1
        if decision is None:
            untracked += 1
            continue
        landing = scene.support or scene.landing_platform
        target = f"{landing.left},{landing.right},{landing.y}" if landing else "-"
        key = int(row["held"])
        gap = "-" if scene.obstacle_gap is None else str(scene.obstacle_gap)
        orb = min(
            scene.jump_orbs, key=lambda candidate: abs(candidate.center_x - scene.player.center_x),
            default=None,
        )
        offset = "-"
        if orb:
            offset = f"{orb.center_x - scene.player.center_x:.0f},{orb.center_y - scene.player.center_y:.0f}"
        recent.append(
            f"{row['frame']:>5}  {timestamp:>8.1f}  {key:>3}  {int(decision):>8}"
            f"  {int(scene.flying):>6}  {int(scene.grounded):>8}  {gap:>6}  {offset:>9}   {target}"
        )
    if total == 0:
        raise ValueError(f"No frames selected in {trace_dir}")
    print(f"Untracked: {untracked}/{total} frames. Assumed frame age: {frame_age_ms:g} ms.")
    if recent:
        print("Frame   Time ms  Key* Decision  Flying  Grounded  Gap px  Orb dx,dy   Landing (left,right,y)")
        print("\n".join(recent))
        print("*Recorded key state before this frame's decision.")


def check_regressions(root: Path) -> bool:
    passed = 0
    for case in REGRESSIONS:
        path = root / case.run / case.level / f"trace-attempt-{case.attempt}"
        try:
            decision = next(
                (action for row, _, _, action in replay(path, 16, case.frame) if row["frame"] == case.frame),
                None,
            )
        except (OSError, ValueError, KeyError) as error:
            print(f"ERROR {case.name}  {error}")
            continue
        if decision == case.expected_hold:
            passed += 1
            continue
        actual = "missing or untracked" if decision is None else int(decision)
        print(
            f"FAIL {case.name}  {path}  frame {case.frame}  "
            f"expected {int(case.expected_hold)}, got {actual}"
        )
    print(f"Archived decisions: {passed}/{len(REGRESSIONS)} passed at 16 ms assumed frame age.")
    return passed == len(REGRESSIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summary", help="compare one or more run reports")
    summary.add_argument("reports", type=Path, nargs="+", help="run directories or Dashbot JSON reports")
    check = commands.add_parser("check", help="check saved decisions against the current player")
    check.add_argument("runs_root", type=Path)
    trace = commands.add_parser("trace", help="inspect decisions on sampled frames with the current code")
    trace.add_argument("trace_dir", type=Path)
    trace.add_argument("--frame-age-ms", type=float, default=16)
    trace.add_argument("--last", type=int, default=12, help="number of tracked frames to print")
    trace.add_argument("--through", type=int, help="stop after this saved frame number")
    args = parser.parse_args()
    try:
        if args.command == "summary":
            for path in args.reports:
                run_summary(path)
        elif args.command == "check":
            if not check_regressions(args.runs_root):
                parser.exit(1)
        else:
            if args.last < 1:
                parser.error("--last must be positive")
            if not math.isfinite(args.frame_age_ms) or args.frame_age_ms < 0:
                parser.error("--frame-age-ms must be finite and nonnegative")
            trace_summary(args.trace_dir, args.frame_age_ms, args.last, args.through)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

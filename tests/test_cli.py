import argparse
import hashlib
import io
import json
import platform
import sys
import types
import unittest
from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from dashbot import cli


@asynccontextmanager
async def _fake_game_context(game: object):
    yield game


class CliValidationTests(unittest.TestCase):
    def _parse_error(self, argv: list[str]) -> None:
        with (
            patch.object(sys, "argv", ["dashbot", *argv]),
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exited:
                cli.main()
        self.assertEqual(exited.exception.code, 2)

    def test_rejects_invalid_flag_combinations_and_paths(self) -> None:
        with TemporaryDirectory() as root_str:
            root = Path(root_str)
            existing_report = root / "existing.json"
            existing_report.write_text("{}", encoding="utf-8")
            evidence_dir = root / "evidence"
            evidence_dir.mkdir()
            (evidence_dir / "attempt-1.png").write_bytes(b"png")
            non_empty_train = root / "train"
            non_empty_train.mkdir()
            (non_empty_train / "marker.txt").write_text("x", encoding="utf-8")

            cases = [
                ["--backend", "steam", "--headed"],
                ["--backend", "steam", "--channel", "msedge"],
                ["--steam-background"],
                ["--backend", "steam", "--steam-level", "stereo-madness"],
                ["--attempts", "0"],
                ["--seconds", "0"],
                ["--seconds", "nan"],
                ["--report", str(existing_report)],
                ["--report", str(root / "missing" / "report.json")],
                ["--evidence-dir", str(evidence_dir)],
                ["--model", str(root / "missing.pt")],
                ["--train-dir", str(non_empty_train)],
            ]
            for argv in cases:
                with self.subTest(argv=argv):
                    self._parse_error(argv)

    def test_git_status_returns_none_when_git_fails(self) -> None:
        with patch("dashbot.cli.subprocess.run", side_effect=OSError("no git")):
            self.assertEqual(cli._git_status(), (None, None))


class CliRunTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _args(**overrides: object) -> argparse.Namespace:
        defaults: dict[str, object] = {
            "backend": "web",
            "channel": None,
            "headed": False,
            "steam_background": False,
            "steam_level": None,
            "attempts": 1,
            "seconds": 10.0,
            "report": None,
            "evidence_dir": None,
            "model": None,
            "train_dir": None,
            "seed": 2026,
            "training_budget_seconds": 1800.0,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    async def test_run_web_records_traceability_metadata_and_summary(self) -> None:
        game = Mock(browser_version="136.0.1")
        attempt_results = [
            {
                "outcome": "completed",
                "jumps": [{"frame_to_key_ms": 10.0}, {"frame_to_key_ms": 20.0}],
            },
            {
                "outcome": "player_restarted",
                "jumps": [{"frame_to_key_ms": 30.0}],
            },
        ]
        with (
            patch("dashbot.cli.open_web_game", return_value=_fake_game_context(game)),
            patch("dashbot.cli.run_attempt", AsyncMock(side_effect=attempt_results)),
            patch("dashbot.cli._git_status", return_value=("abc123", False)),
        ):
            report = await cli.run(self._args(attempts=2, seconds=115.0))

        self.assertTrue(report["recorded_at_utc"].endswith("Z"))
        self.assertEqual(report["source_revision"], "abc123")
        self.assertIs(report["source_dirty"], False)
        self.assertEqual(report["python_version"], platform.python_version())
        self.assertEqual(report["platform"], sys.platform)
        self.assertEqual(report["browser_version"], "136.0.1")
        self.assertEqual(report["attempt_limit"], 2)
        self.assertEqual(report["seconds_per_attempt"], 115.0)
        self.assertIsNone(report["checkpoint_sha256"])
        self.assertEqual(
            report["summary"],
            {
                "attempts": 2,
                "clears": 1,
                "clear_rate": 0.5,
                "frame_to_key_samples": 3,
                "frame_to_key_p95_ms": 29.0,
            },
        )

    async def test_run_steam_passes_background_options(self) -> None:
        game = Mock(spec=[])
        open_steam = Mock(return_value=_fake_game_context(game))
        with (
            patch("dashbot.envs.windows.open_steam_game", open_steam),
            patch("dashbot.cli.run_attempt", AsyncMock(return_value={"outcome": "time_limit", "jumps": []})),
            patch("dashbot.cli._git_status", return_value=("def456", True)),
        ):
            report = await cli.run(
                self._args(backend="steam", steam_background=True, steam_level="stereo-madness")
            )

        open_steam.assert_called_once_with(background=True, start_level_id=1)
        self.assertEqual(report["steam_input"], "geode")
        self.assertEqual(report["steam_level"], "stereo-madness")
        self.assertEqual(report["steam_level_id"], 1)
        self.assertIsNone(report["browser_version"])
        self.assertIsNone(report["game_url"])
        self.assertIsNone(report["channel"])

    async def test_run_steam_accepts_new_classic_levels(self) -> None:
        for slug, level_id in (("back-on-track", 2), ("polargeist", 3)):
            with self.subTest(slug=slug):
                game = Mock(spec=[])
                open_steam = Mock(return_value=_fake_game_context(game))
                with (
                    patch("dashbot.envs.windows.open_steam_game", open_steam),
                    patch(
                        "dashbot.cli.run_attempt",
                        AsyncMock(return_value={"outcome": "time_limit", "jumps": []}),
                    ),
                    patch("dashbot.cli._git_status", return_value=("def456", False)),
                ):
                    report = await cli.run(
                        self._args(backend="steam", steam_background=True, steam_level=slug)
                    )

                open_steam.assert_called_once_with(background=True, start_level_id=level_id)
                self.assertEqual(report["steam_level"], slug)
                self.assertEqual(report["steam_level_id"], level_id)

    async def test_run_with_model_computes_checkpoint_sha256(self) -> None:
        with TemporaryDirectory() as root_str:
            checkpoint = Path(root_str) / "model.pt"
            payload = b"dashbot-checkpoint-bytes"
            checkpoint.write_bytes(payload)

            fake_torch = types.ModuleType("torch")
            fake_torch.set_num_threads = Mock()

            class FakeLearningPlayer:
                def __init__(self, network: object) -> None:
                    self.network = network
                    self.decision_count = 42

            fake_learning = types.ModuleType("dashbot.agents.learning")
            fake_learning.LearningPlayer = FakeLearningPlayer
            fake_learning.load_checkpoint = Mock(return_value="loaded-net")

            fake_training = types.ModuleType("dashbot.training")
            fake_training.train = AsyncMock()

            game = Mock(browser_version="136.0")
            with (
                patch.dict(
                    sys.modules,
                    {
                        "torch": fake_torch,
                        "dashbot.agents.learning": fake_learning,
                        "dashbot.training": fake_training,
                    },
                ),
                patch("dashbot.cli.open_web_game", return_value=_fake_game_context(game)),
                patch("dashbot.cli.run_attempt", AsyncMock(return_value={"outcome": "completed", "jumps": []})),
                patch("dashbot.cli._git_status", return_value=("abc123", False)),
            ):
                report = await cli.run(self._args(model=checkpoint))

        fake_torch.set_num_threads.assert_called_once_with(1)
        fake_learning.load_checkpoint.assert_called_once_with(checkpoint)
        self.assertEqual(report["controller"], "learning")
        self.assertEqual(report["checkpoint_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(report["attempts"][0]["decisions"], 42)

    async def test_run_with_model_without_torch_raises_helpful_error(self) -> None:
        with TemporaryDirectory() as root_str:
            checkpoint = Path(root_str) / "model.pt"
            checkpoint.write_bytes(b"pt")
            with patch.dict(sys.modules, {"torch": None}):
                with self.assertRaisesRegex(RuntimeError, "learning extra"):
                    await cli.run(self._args(model=checkpoint))

    def test_main_writes_report_file_and_returns_zero(self) -> None:
        with TemporaryDirectory() as root_str:
            report_path = Path(root_str) / "report.json"
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["dashbot", "--report", str(report_path)]),
                patch("dashbot.cli.run", AsyncMock(return_value={"ok": True})),
                redirect_stdout(stdout),
            ):
                code = cli.main()

            self.assertEqual(code, 0)
            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), {"ok": True})
            self.assertEqual(json.loads(stdout.getvalue()), {"ok": True})

    def test_main_returns_one_on_runtime_error(self) -> None:
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["dashbot"]),
            patch("dashbot.cli.run", AsyncMock(side_effect=RuntimeError("boom"))),
            redirect_stderr(stderr),
        ):
            code = cli.main()

        self.assertEqual(code, 1)
        self.assertIn("dashbot: boom", stderr.getvalue())

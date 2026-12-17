import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from scripts import inspect_steam_run as inspect_run


class InspectSteamRunTests(unittest.TestCase):
    def test_summary_counts_all_attempts_in_cli_and_archive_formats(self):
        cleared = {"outcome": "completed", "seconds": 88.8}
        failed = {"outcome": "observation_failure", "seconds": 1.0}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report = {"steam_level": "polargeist", "attempts": [failed, cleared]}
            (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
            manifest = {"run_id": "test", "source_revision": "1234567", "status": "completed"}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            live = {"levels": [
                {"level": "back-on-track", **cleared, "attempts": [failed, cleared]},
                {"level": "stereo-madness", **failed},
            ]}
            (root / "live.json").write_text(json.dumps(live), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                inspect_run.run_summary(root / "report.json")
                inspect_run.run_summary(root)
            self.assertEqual(output.getvalue().count("1/2"), 2)
            self.assertIn("0/1", output.getvalue())

    def test_check_requires_a_tracked_decision_at_the_exact_frame(self):
        case = inspect_run.Regression("cube", "test", "level", 1, 23, False)
        with TemporaryDirectory() as directory, patch.object(inspect_run, "REGRESSIONS", (case,)):
            root = Path(directory)
            trace = root / "test" / "level" / "trace-attempt-1"
            trace.mkdir(parents=True)
            rows = [
                {"frame": 23, "file": "cube.png", "presented_ms": 1000, "held": True},
                {"frame": 24, "file": "unused.png", "presented_ms": 1016, "held": False},
            ]
            (trace / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
            pixels = np.full((360, 640, 3), (122, 56, 20), dtype=np.uint8)
            cv2.line(pixels, (0, 268), (639, 268), (245, 245, 245), 1)
            cv2.rectangle(pixels, (220, 237), (250, 266), (0, 245, 0), -1)
            with redirect_stdout(io.StringIO()) as output:
                (trace / "cube.png").write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
                self.assertTrue(inspect_run.check_regressions(root))
                (trace / "cube.png").write_bytes(cv2.imencode(".png", np.zeros_like(pixels))[1].tobytes())
                self.assertFalse(inspect_run.check_regressions(root))
                (trace / "summary.json").write_text("[]", encoding="utf-8")
                self.assertFalse(inspect_run.check_regressions(root))
            self.assertEqual(output.getvalue().count("missing or untracked"), 2)

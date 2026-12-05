# Dashbot

Dashbot is a Python project for screen-based players in the official Geometry Dash
web demo. The reactive player estimates the cube or ship position, platforms
and obstacles from live frames. It uses recent frames to time Space presses
and releases in Stereo Madness.

## Run on Windows

Use Python 3.11 or newer and an installed Microsoft Edge or Google Chrome browser.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\dashbot.exe --channel msedge --headed --attempts 3
```

Use `--channel chrome` for Chrome. To use Playwright's bundled Chromium, run
`python -m playwright install chromium` in the virtual environment and omit
`--channel`. The default run is headless.

Each attempt starts from the demo menu. The report includes observed landings
and the time from frame presentation to the browser acknowledging a Space
press. The outcome identifies the visible completion or retry screen, return
to the start, tracking loss or time limit. Use `--seconds` to change the
per-attempt time limit and `--report` to save JSON to a new file in an existing
run directory. Pass `--evidence-dir` to save the last rendered frame of each
attempt to that directory. Use a fresh directory within the reserved run.

For a full-level evaluation, use `--attempts 5 --seconds 115`. Count attempts
with outcome `completed` and check their saved images for **Level Complete!**.

## Code and verification

- `envs/web.py` opens the demo, streams the rendered page, and sends keys.
- `vision.py` estimates the player, floor, and obstacles from pixels.
- `agents/reactive.py` decides when to jump. The `Game` protocol in `game.py`
  is the adapter boundary for a future learning player.
- `evaluation.py` runs attempts and records observations and actions.

Run the local tests with the virtual environment's Python.

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use synthetic images. To watch a live attempt, use the `dashbot.exe`
command in **Run on Windows**. Keep live screenshots and reports in run storage.

## Project documentation

- [Player specification and acceptance criteria](docs/SPEC.md)
- [Development plan and current milestone](docs/development-plan.md)
- [Research and proposed experiments](docs/research.md)
- [Learning curves, video and decision inspection](docs/learning-visualization.md)
- [Development, testing, commits and push](CONTRIBUTING.md)
- [Repository instructions for agents](AGENTS.md)

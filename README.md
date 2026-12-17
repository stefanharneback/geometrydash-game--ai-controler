# Dashbot

Dashbot plays the official Geometry Dash web demo and the Windows Steam game
from rendered frames. The reactive player tracks the avatar and nearby
hazards to time Space presses and releases. A separate learning player
trains on its own attempts.

**Continuing development?** Start with [current results and the next task](docs/STATUS.md).
The [runbook](docs/RUNBOOK.md) has short local checks, replay commands and
Steam verification steps for Codex, Claude Code and human contributors.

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

## Try the Steam adapter on Windows

On a new Windows host, clone `main` and create the virtual environment in
that checkout. Use 64-bit Python 3.13 for the dependency versions tested by
the Windows workflow.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -c requirements/windows-py313.txt -e '.[windows]'
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Steam and Dashbot run in the same interactive Windows session. In Geometry
Dash, use a windowed 16:9 size and start Stereo Madness in normal mode. Verify
that Space jumps and R restarts the level. Keep the game in the foreground
throughout the attempt when using foreground input. For background play,
use the [Geode adapter](#play-while-another-application-has-focus).

```powershell
& .\.venv\Scripts\dashbot.exe --backend steam --attempts 1 --seconds 10
```

The adapter captures the game window and crops its client area to the shared
640 × 360 viewport. The input timing measures elapsed time from the Windows
capture callback through Windows accepting the key event. While it plays,
Dashbot raises its own process priority from normal to above normal so other
busy programs delay its decisions less. It restores the priority afterwards.
Check frame delivery, avatar tracking and a visible jump in the short attempt
before evaluating full levels. The [development plan](docs/development-plan.md)
records the earlier VMware experiments and subsequent Windows host trials.

### Play while another application has focus

The background adapter supports Geometry Dash 2.2091 for Windows x64
(Steam build `26002420`) with Geode 6.1.0. With
[Zig 0.15.2](https://ziglang.org/download/) on PATH, build the local mod
into an existing run directory (`$runDir`).

```powershell
$mod = Join-Path $runDir 'dashbot.background-input.geode'
& .\.venv\Scripts\python.exe .\mods\background-input\build.py $mod
```

In the game folder, install [Geode 6.1.0](https://github.com/geode-sdk/geode/releases/tag/v6.1.0),
copy the package to `geode/mods/` and restart the game. Keep the game
windowed and visible. Use the main menu as the starting point for the
named level command.

```powershell
& .\.venv\Scripts\dashbot.exe --backend steam --steam-background --steam-level stereo-madness --seconds 10
```

With `--steam-level <slug>` (such as `stereo-madness`, `back-on-track` or
`polargeist`), mod 1.1.0 opens the selected level at the start of each attempt.
The [catalog](src/dashbot/levels.py) contains 22 classic levels. See
[verified results](docs/STATUS.md) for gameplay coverage. Upgrade older mods
to 1.1.0 to select levels beyond Stereo Madness. To play a level already open in
normal mode, omit `--steam-level` and the adapter restarts it with R. The mod
dispatches input inside the game while Dashbot reads the same window capture
and times its jumps from pixels.

Run reports, captured frames and trained checkpoints live in external run
storage. Bring the relevant run folders and their manifests when comparing
old results. A frozen learning evaluation needs the checkpoint passed to
`--model`.

## Train the learning player

Install the optional learning dependencies in the checkout environment. The
Windows Python 3.13 experiment used PyTorch 2.12.1 on the CPU.

```powershell
& .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'
& .\.venv\Scripts\python.exe -m pip install -e '.[learning]'
```

Use the reserved run directory as `$runDir`. Create fresh directories for
training and for the final frames of the two frozen evaluations.

```powershell
$trainingDir = Join-Path $runDir 'training'
$initialEvidence = Join-Path $runDir 'initial-evidence'
$trainedEvidence = Join-Path $runDir 'trained-evidence'
New-Item -ItemType Directory -Path $trainingDir, $initialEvidence, $trainedEvidence
& .\.venv\Scripts\dashbot.exe --channel msedge --attempts 60 --seconds 115 --seed 2026 --training-budget-seconds 1800 --train-dir $trainingDir --report (Join-Path $runDir 'training.json')
& .\.venv\Scripts\dashbot.exe --channel msedge --attempts 5 --seconds 115 --model (Join-Path $trainingDir 'initial.pt') --report (Join-Path $runDir 'initial.json') --evidence-dir $initialEvidence
& .\.venv\Scripts\dashbot.exe --channel msedge --attempts 5 --seconds 115 --model (Join-Path $trainingDir 'trained.pt') --report (Join-Path $runDir 'trained.json') --evidence-dir $trainedEvidence
```

The Double Deep Q-Network (Double DQN) sees grayscale frame history and the
current state of Space, using n-step returns so crash penalties reach the
preceding decisions. It learns from its own attempts. Weights update between
attempts so the game can keep running during decisions. Tracked gameplay time
gives a small survival reward, confirmed retries incur a penalty and the
completion panel gives a bonus. Training logs decisions, `hold_fraction`,
`mean_chosen_q`, rewards, elapsed time, outcomes, optimizer steps and mean loss
per attempt, and saves the initial weights, weights every 20 attempts and the
final weights. Training can also target `--backend steam --steam-background` for
faster restarts between attempts than browser page reloads.

Both evaluation commands load frozen weights and use the same end conditions
as the reactive player. Compare clears out of all attempts and check the
saved results for progress. Tracked seconds measure observation time in play.

## Code and verification

- [Web](src/dashbot/envs/web.py) and [Steam](src/dashbot/envs/windows.py)
  provide frames and controls through the [Game protocol](src/dashbot/game.py).
- [Vision](src/dashbot/vision.py) detects the player, surfaces and obstacles.
- The [reactive player](src/dashbot/agents/reactive.py) decides when to jump
  or apply thrust. The [learning player](src/dashbot/agents/learning.py)
  chooses actions from a frame history.
- [Evaluation](src/dashbot/evaluation.py) records attempts and outcomes.

Run the local tests with the virtual environment's Python.

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use synthetic images. To watch a live attempt, use the `dashbot.exe`
command in **Run on Windows**. Keep live screenshots and reports in run storage.

## Project documentation

- [Player specification and acceptance criteria](docs/SPEC.md)
- [Milestones and experiment history](docs/development-plan.md)
- [Research and proposed experiments](docs/research.md)
- [Learning curves, video and decision inspection](docs/learning-visualization.md)
- [Development, testing, commits and push](CONTRIBUTING.md)
- [Repository instructions for agents](AGENTS.md)

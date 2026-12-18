# Dashbot runbook

Open the repository root in Codex or Claude Code. Read [status](STATUS.md)
for the active task. Run the PowerShell blocks from that root. For a fresh
checkout, follow [Windows setup](../README.md#try-the-steam-adapter-on-windows).

## Offline checks

Use the checkout's Python. The first block works without Steam or saved runs.
Keep `$python` and `$inspect` in the same PowerShell session for the examples below.
Replace `orb` with the relevant test name fragment for a different task.

```powershell
git status --short --branch
$python = '.\.venv\Scripts\python.exe'
$inspect = '.\scripts\inspect_steam_run.py'
& $python -B -m unittest discover -s tests -k orb -q
```

With the archive available, set `$runs` to its root. The defaults below
match the Windows host. The sixteen checks cover landings, steps, a ship
corridor, orbs, false orbs and portals, cubes that blend into the
background, false ship readings, and a column in the path of a fall.

```powershell
$runs = 'V:\runs\geometrydash-game--ai-controler'
& $python -B $inspect check $runs
```

Expect `16/16` on the recorded baseline. A changed decision, missing frame,
lost player or unavailable archive returns a nonzero exit code. Check the
named case before changing its expectation. On a machine without the archive,
run the synthetic suite and report the gap. The case list in the
[inspector](../scripts/inspect_steam_run.py) identifies the needed folders.

## Inspect Polargeist

Use the variables above. Compare short reports before opening captured images.

```powershell
$latest = Join-Path $runs 'steam-orb-live--w2j6'
$failed = Join-Path $runs 'steam-orb-live--r4k9'
& $python -B $inspect summary $failed $latest
$level = Join-Path $failed 'polargeist'
& $python -B $inspect trace "$level\trace-attempt-2" --through 3572 --last 8
(Get-Content "$level\report-attempt-2.json" -Raw | ConvertFrom-Json).jumps | Select-Object -Last 4
```

The trace shows a late jump onto a two-block step. The current controller
presses at least five frames before the recorded key goes down.

`Key` is the recorded state **before** the frame. `Decision` is the current
controller's requested state. One means hold and zero means release.
`Orb dx,dy` measures the horizontally nearest detected orb from the player's
center in pixels, positive right and down. Time starts at the first saved
frame. Use the trace's `summary.json` to locate a frame image.

Replay starts with a fresh controller and assumes 16 ms frame age. Try
`--frame-age-ms 47` to test sensitivity. Earlier traces can omit frames.
Use `report-attempt-N.json` for recorded press and acknowledgement timings.
Verify any improvement in fresh play under the [player rules](SPEC.md).

## Verify a change

```powershell
& $python -B -m unittest discover -s tests -q
& $python -B -m pip --disable-pip-version-check check
git diff --check
```

Use `-v` to identify skips or isolate a failing test. Review the
[change and evidence](../CONTRIBUTING.md#review-before-publication) before publishing.

## Live Steam checks

Use normal mode on Geometry Dash 2.2091, Steam build `26002420`. Match the
host's 1600 × 900 client area on display 2, windowed, visible and unminimized.
The adapter works at 640 × 360. Use a fresh, reserved external run directory
for each job and record its revision, local patch if any, command, settings
and artifact hashes in its manifest. Keep game captures and packages outside Git.

Start the game through Steam before any runner. If another device plays on the
same account, Steam asks whether to disconnect it. Let the account owner answer.
The temporary-mod runner below launches the executable directly when no game
window opens within 35 seconds, which bypasses that question.

### With an active background mod

Use [Geode 6.1.0 and the Dashbot 1.1.0 mod](../README.md#play-while-another-application-has-focus)
and start from the main menu. Set `$runDir` to the reserved run directory.
The following runs two Polargeist attempts. Use separate output folders for
`back-on-track` and `stereo-madness`. Keep the same budget for comparisons.

```powershell
$slug = 'polargeist'
$out = New-Item -ItemType Directory -Path (Join-Path $runDir $slug) -ErrorAction Stop
$report = Join-Path $out.FullName 'report.json'
& $python -B -m dashbot.cli --backend steam --steam-background --steam-level $slug --attempts 2 --seconds 120 --report $report --evidence-dir $out.FullName | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Steam evaluation failed' }
& $python -B $inspect summary $report
```

The CLI saves one report and the final images. Count every attempt, including
tracking failures. Confirm each `completed` outcome against **Level Complete!**
in its `attempt-N.png`. Record errors, the number of presses and latency.

An `observation_failure` with "Windows stopped delivering game frames" means
that the capture stopped, not that the player failed. Make sure the session is
unlocked and the display is awake, then replay the level. It happened after
long inactivity in `steam-dry-out--p4t7`.

### Temporary mod and failure traces on the original host

The December diagnostic runs used a host-specific runner that restarts the
game, stages the mod, records focus samples and saves recent frames on failure.
Its cleanup restores the ordinary Steam installation. These dependencies live
in external run storage and are needed to repeat that procedure.

- Use `run_live_calib.py`, `start_detached.ps1`, `recover.py` and
  `dashbot.background-input.geode` from `steam-orb-live--w2j6`. Verify their
  hashes against its manifest.
- The probe directory is `C:\tmp\repos\_runs\geometrydash-game--ai-controler\steam-host-geode-background-20261211T095935Z`.
  Its sibling `steam-host-targeted-keys-20261209T110358Z` supplies the
  helper modules and verified Geode archives.
- Reserve a **new** run and a matching empty rollback directory on the
  game's volume. Copy the four verified files into the new run.
  Write a fresh `manifest.json` with `run_id`, `source_revision`, `status`
  set to `prepared`, `started_utc` set to `null` and a `configuration` based
  on the latest manifest. Set `rollback_dir`, `python`, levels and budget for
  this job. `complete_all_attempts` lists levels that continue after a clear.
  Record the current patch when testing a modified checkout.

Start the runner outside the agent session after preparing `$runDir` and
`$rollback`. It then finishes and cleans up even if the session ends.

```powershell
$probe = 'C:\tmp\repos\_runs\geometrydash-game--ai-controler\steam-host-geode-background-20261211T095935Z'
& "$runDir\start_detached.ps1" -RunDir $runDir -Repo (Get-Location).Path -Probe $probe -Rollback $rollback
```

Wait until `console.log` in the run shows `levels_tested`. Then read the results.

```powershell
& $python -B $inspect summary $runDir
```

Compare processor and memory in `host-load.csv` with earlier runs before
blaming a failure on the code. In `steam-reference--v5n2` the processor was
at 100 % and decisions used older frames than usual.
Inspect `live.json` for errors, focus counts and `stage_removed`. Confirm
cleanup in `steam-restored.json` before another run. The runner leaves the
ordinary game open. Close it, and stop the load sampler in `processes.json`.
Record the run ID, revision, verified clears and unresolved cases in
[status](STATUS.md).

A `steam-staged.json` in the rollback directory after the runner has stopped
means that the temporary mod is still installed. Remove it before anything else.

```powershell
& $python -B "$runDir\recover.py" (Get-Location).Path $probe $runDir $rollback
```

## Commit and push

Finish every change here. The [rules](../CONTRIBUTING.md#commit-and-push)
describe what belongs in a commit and when to push without asking. Run the
first block once for each purpose, with the paths that belong to it.

```powershell
git status --short --branch
git add -- src/dashbot/agents/reactive.py tests/test_reactive.py
git diff --cached --check
git diff --cached
git commit -m 'Name the change in the imperative'
```

If Git reports an unknown author identity, reuse the one from the latest
commit for that command.

```powershell
git -c user.name="$(git log -1 --format=%an)" -c user.email="$(git log -1 --format=%ae)" commit -m 'Name the change in the imperative'
```

Review everything that a push would publish.

```powershell
git fetch origin
git status --short --branch
git log --oneline --stat origin/main..HEAD
```

Push when the range meets the rules. Then wait for the tests on GitHub. A
new run can take a few seconds to appear.

```powershell
git push origin main
$run = gh run list --commit (git rev-parse HEAD) --limit 1 --json databaseId --jq '.[0].databaseId'
gh run watch $run --exit-status
```

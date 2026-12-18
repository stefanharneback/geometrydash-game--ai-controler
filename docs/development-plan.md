# Development plan and milestone evidence

See [status](STATUS.md) for the next task and [the runbook](RUNBOOK.md)
for reproducible checks. This page records earlier experiments and the
evidence for each milestone.

## Starting point

At revision `718de3b`, the web player recognized the opening ground obstacles
in Stereo Madness. Five live attempts recorded 2, 2, 2, 3 and 3 observed
landings. Six unit tests covered perception, jump timing and input cleanup.
The evaluation loop counted landings and reported tracking loss, restart or
timeout. Full-level completion detection and training came later.
The archived baseline is run `browser-prototype--bc58`.

The reactive controller completed Stereo Madness in normal mode in run
`first-clear--q7j4`, `finish-observation-v1/attempt-4`. The game's completion
panel shows one attempt and a time of 1:24. This was the first verified clear
from the level start. The evaluation loop recognizes the completion panel.
The final reactive controller cleared all five fresh attempts in
`first-clear--q7j4/full-evaluation-v1`.

## Milestones

| Order | Work | Evidence to advance |
| --- | --- | --- |
| 1. Episode outcomes | Add a visual completion detector and distinguish crash, automatic restart and tracking loss. Give a fresh attempt its own observation and control state. | Exercise all outcomes with synthetic frame sequences. Compare predictions with manually labelled game clips, including a “new best” screen and a real completion screen. Verify automatic reset and key release. |
| 2. Reactive full level | Use the first failing platform section to develop surface tracking. Add sustained hold/release control for ship sections. Keep measuring decision latency. | Preserve the opening check. Capture a confirmed normal-mode clear from start. Run five fresh full-length attempts and report the fraction cleared. |
| 3. Learning baseline | Wrap the adapter as training episodes. Start with a discrete hold/release Deep Q-Network (DQN). Reward new progress within an attempt and completion. Collect transitions with their actual elapsed time. | First reproduce a short training run from its config and reload its checkpoint. Evaluate a frozen model against the starting policy under the same conditions. For a full-level claim, retain a confirmed clear and all evaluation outcomes. |
| 4. Windows and more levels | Add a Steam window adapter. Calibrate capture, focus, reset and input timing on Stereo Madness. Add each new form or platformer control against the versioned level list. | Run the same outcome checks on Windows. Publish coverage per player, game version and level in the run report. |

## Learning work

The [trainer](../src/dashbot/training.py) now uses Double DQN, n-step
returns and versioned checkpoints. The benchmark below predates that update.
For a new comparison, record the interaction and time budgets, reload the
checkpoints and evaluate frozen starting and trained weights under the same
conditions for each seed. Report clears, retry screens, tracked duration and
infrastructure failures. [Learning visualizations](learning-visualization.md)
remain a separate proposal.

## First learning benchmark

Run `learning-baseline--l6d2/benchmark-v1` trained three independent models
for 60 attempts each. Each starting and trained checkpoint played five
fresh attempts with frozen weights. The percentages below come from the
game's saved retry screens.

| Random seed | Best before training | Best after training |
| --- | --- | --- |
| 2026 | 1% | 5% |
| 2027 | 1% | 1% |
| 2028 | 2% | 3% |

The trained checkpoints cleared zero of 15 attempts. The reactive reference
cleared all five fresh attempts through the same evaluation loop. The run
retains the per-attempt outcomes, progress images, training logs and weights
so later experiments can use the same comparison.

## Windows adapter verification

Run `windows-adapter--w8g4` exercised native capture and ordinary keyboard
input in a VMware Windows 11 guest. The synthetic OpenGL window used Mesa
llvmpipe. With rendering in a separate process, the adapter delivered 28.33
distinct observations per second and all 25 Space round trips. The 95th
percentile from rendering to receipt of Space was 50.8 milliseconds.

The browser reference cleared one of three full attempts in the same guest.
The standard and headless OpenCV packages gave identical scene, outcome and
action results on 1,005 stored frames.

## Browser demo stability in VMware

Run `web-stability--k4p8` compared five fresh normal-mode attempts per
revision in Microsoft Edge at 640 × 360 pixels with a 115-second attempt
limit. The percentages come from saved game panels.

| Evaluation | Results | Clears | Frame to input acknowledgement, 95th percentile |
| --- | --- | --- | --- |
| Baseline (`9a3c947`) | 100%, 56%, 63%, 63%, 56% | 1 of 5 | 62.69 ms (437 presses) |
| Updated reactive player | 100%, 100%, 100%, 100%, 100% | 5 of 5 | 54.21 ms (678 presses) |

The update filters bright particles out of platform outlines, accounts for
frame spacing near wide spike groups and estimates takeoff from the
landing surface. The run retains the final frames, input traces and reports.
Five opening checks through the command line each reached the ten-second
limit with four or five observed landings.

## Installed Steam pilot and host verification

Run `steam-background--s3h7` started Stereo Madness in normal mode using
Steam build `26002420` in a Windows 11 VMware guest. With the game in the
background, capture delivered about one frame per second when the window was
covered, partly visible and fully visible at a smaller size. The foreground
sample briefly delivered about 26 frames per second before returning to
one per second. Targeted Space messages reached the Windows queue. The
captures yielded no confirmed background jump.

The avatar in the guest pilot had a lime hue around 45–46 on the OpenCV scale.
The original detector expected 55–67. The subsequent host trials measured
capture cadence and player tracking separately.

## Steam on the Windows host

The windowed pilot on Steam build `26002420` measured a player hue of 45 in
the captured frame. With the adjusted green range, run
`steam-host-20261208T092814Z-7393c1` processed 485 frames in ten seconds,
tracked the player in 476 frames and observed eight landings.

Run `steam-five-20261208T092919Z-59a25f` scheduled five attempts with a
115-second limit. The first reached a visible **New Best! 80%** panel. The
second reached the time limit. The game lost foreground focus in the third
attempt and the last two ended at reset. The batch recorded zero confirmed
clears. Across 13,236 processed frames the evaluator averaged 48.48 frames
per second. The 95th percentile from the Windows capture callback to input
acknowledgement was 14.27 milliseconds across 623 Space presses.

In runs two and three, the opening sequence of jump timings and obstacle gaps
appears again about 72 and 71 seconds after it first appeared. The evaluator
reported a single attempt each time. This is evidence that Steam can restart
the level without ending the evaluator's attempt.

Run `steam-restarts-20261208T094517Z-45f27e` captured a collision and the
transition from **Attempt 291** to **Attempt 292**. The new banner appeared
before the cube was visible again. On replay, the original evaluator kept
reading until the recording ended. The updated evaluator reported
`player_restarted` at frame 71, when it first recognized the new banner.
Synthetic tests cover the opening banner and a later reappearance.

Run `steam-restart-check-20261208T095246Z-f791fa` verified five consecutive
foreground attempts with jump input withheld. Each attempt captured the
opening banner and the banner for the next attempt after the collision.
Dashbot reported `player_restarted` in all five cases, after 2.67–2.69 seconds.
The five ten-second Edge opening checks each recorded seven landings. Run
`web-restart-regression-20261208T095528Z-c09712` confirmed a full clear in Edge
with the visible **Level Complete!** panel.

Run `steam-late-trace-20261208T102559Z-ad4b4b` retained the last 4.5 seconds
of three foreground attempts. The first two showed **Level Complete!**. The
evaluator missed the Steam panel because its header and title are higher
than in the browser. The updated detector found both Steam result panels
on replay and still recognized the saved Edge result. The third attempt
fell into the spike gap before the next suspended platform, near the
previous 80% failure.

Four follow-up attempts with the updated detector ended with an observed
restart. Three reached the late platform section at about 70 seconds, and
one ended at 55 seconds. In the retained failures the controller released
Space on approach to the upper platform. It had classified a lower outline
as a reachable step despite detections of spikes near the projected landing.

The step-down check now rejects a landing over detected floor hazards.
In run `spike-gap-replay-20261209T094349Z`, the adjusted controller held Space
84–119 ms longer across four recorded failures. Run
`web-spike-gap-20261209T094307Z` completed Stereo Madness in Edge with the
adjustment and captured the **Level Complete!** panel. The following
background trials checked visible clears against the recorded outcomes.

## Background input on the Windows host

The Steam adapter can target a windowed game through the local Dashbot Geode
mod. The mod dispatches Space and R inside the game and can open Stereo
Madness before an attempt. Dashbot uses Windows Graphics Capture for the
player, obstacles and outcome. This path was tested with Geometry Dash
2.2091, Steam build `26002420` and Geode 6.1.0.

In `steam-geode-cli-20261213T023922Z`, both attempts started from the CLI
on display 2. Across 3,620 foreground samples during play, another window
held focus. The evaluator reported a restart at 90.92 and 91.16 seconds.
The timing sample from capture callback to input acknowledgement yielded
95th percentiles of 31.77 and 41.30 milliseconds.

The diagnostic run `steam-geode-cli-20261213T023922Z-late-retry` saved the
last 15 seconds of a repeat attempt. It showed the **Level Complete!**
banner before the panel slid in. Input continued, returning the game to
**Attempt 1**. The completion detector now recognizes the banner before
the replay button becomes available.

Run `steam-geode-cli-20261213T023922Z-finish` recorded a clear at 88.83
seconds through
`dashbot --backend steam --steam-background --steam-level stereo-madness`.
The report says `completed` and the saved frame shows
the banner. The game was windowed on display 2 and had no foreground
focus in the 1,794 samples taken during the run.

Run `steam-five-background--megf` cleared Stereo Madness in four of five
normal-mode attempts with a 115-second limit and a 1600 x 900 client area on
display 2. Clear times ranged from 88.81 to 88.84 seconds. The second
attempt restarted at 56.42 seconds. All four clears have a saved
**Level Complete!** frame and a `completed` result. The game had no foreground
focus in 8,208 samples. The 95th percentile from capture callback to input
acknowledgement was 30.40 milliseconds across 1,034 presses. The run
manifest and evidence are in the external run storage on V:.

## Multi-level Steam trials

The level catalog in `src/dashbot/levels.py` enumerates the 22 built-in
classic levels for Geometry Dash 2.2091 (Steam build `26002420`). The Geode
background adapter (`1.1.0`) accepts `--steam-level` slugs for all 22 classic
levels while preserving wire compatibility with `1.0.0` for Stereo Madness.

Synthetic unit tests cover the perception and reactive control additions
needed beyond Stereo Madness: corridor-aware ship flight (`ceiling_y`,
`flight_obstacles`), yellow/pink/cyan jump pads and jump orbs, strongly tinted
floor/ceiling ridge detection, horizontal mirror canonicalization, and vertical
inverted-gravity canonicalization for cube, ship and ball (via gravity portals
as well as ceiling/floor and ship-thrust self-correction).

The calibration series through `steam-calib--c4r10` exercised levels 1–8.
Stereo Madness and Back on Track produced confirmed clears. Dry Out first
cleared in `steam-dry-out--k3p8`. Base After Base, Can't Let Go, Jumper and
Time Machine still need verified clears.
The catalog establishes level selection. Later modes including UFO, Wave,
Robot, Spider, Swing and platformer controls require additional work.

The following background trials used successive working copies based on
`c08faa1`. The external manifests identify the exact patch for each run.
Some trials stopped a level at the first clear. Counts include all attempts
actually played and describe those runs only.

| Run | Evidence | What changed |
| --- | --- | --- |
| `steam-step-down--qw6k` | Back on Track 1/2, Polargeist 1/2, Stereo Madness 0/3 | A wider step-down rule helped at the 21 s obstacle but failed at narrow suspended blocks. |
| `steam-landing--o5s7` | Stereo Madness 1/1, Back on Track 0/2 | Restored the narrow-block guard. Both flight failures occurred near 46.5 s. |
| `steam-flight--8oif` | Back on Track 2/2, Stereo Madness 1/1 | Preferred a reachable nearby corridor when flying between staggered blocks. |
| `steam-polargeist--5y5e` | Polargeist 0/2, Back on Track 1/1, Stereo Madness 1/1 | Rejected a spurious gravity portal and a false ship detection. Both Polargeist attempts passed the 15 s section. |
| `steam-orb-live--t8n2` | Polargeist 0/5, Back on Track 1/1, Stereo Madness 1/1 | Pressed for orbs in time and captured every game frame. Three attempts passed 83 s. |
| `steam-orb-live--b5x7` | Polargeist 4/5, Back on Track 1/1, Stereo Madness 1/2 | Tracked a cube that blends into its surroundings and timed the takeoff to orbs. |
| `steam-orb-live--r4k9` | Polargeist 1/3, interrupted | Fixed a landing below the floor. Two attempts jumped too late onto a two-block step. |
| `steam-orb-live--w2j6` | Polargeist 5/5, Back on Track 1/1, Stereo Madness 1/1 | Left the floor earlier for wide two-block steps. |
| `steam-dry-out--d7x3` | Dry Out 0/3 | All three attempts walked off a column into a taller column in the inverted section at 37 s. |
| `steam-dry-out--k3p8` | Dry Out 2/3, Polargeist 2/3, Back on Track 1/1, Stereo Madness 1/1 | Treated columns in a fall path as walls. First Dry Out clears. A trail read as a ship ended one Polargeist attempt. |
| `steam-dry-out--m6v2` | Dry Out 3/5, Polargeist 5/5, Back on Track 1/1, Stereo Madness 1/1 | Ignored a ship reading when a trail joins a cube on the floor. |
| `steam-dry-out--p4t7` | Dry Out 4/5, Polargeist 5/5, Back on Track stopped by the capture at 37.9 s | Waited a frame before flying a cube that stood on a surface. |
| `steam-reference--v5n2` | Back on Track 1/1, Stereo Madness 1/2 | No controller change. On a fully loaded host, a late key release in the last ship section read as inverted gravity. |

The last row corresponds to controller commit `b0568e9`. See the
[latest results](STATUS.md#latest-verified-steam-runs) for evidence locations,
latency and the remaining work.

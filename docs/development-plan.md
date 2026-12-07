# Development plan

## Starting point

At revision `718de3b`, the web player recognizes the opening ground obstacles
in Stereo Madness. Five live attempts recorded 2, 2, 2, 3 and 3 observed
landings. Six unit tests cover perception, jump timing and input cleanup.
The evaluation loop counts landings and reports tracking loss, restart or
timeout. Full-level completion detection and training are planned work.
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

For the first learning comparison, choose and record an interaction and
wall-clock budget before training. A proposed starting evaluation uses three
independently trained seeds and five fresh attempts per checkpoint. Report
per-seed results and infrastructure failures. Increase the sample before
drawing conclusions from small differences.

## Next development change

The learning controller now uses the same episode outcomes as the reactive
controller. It updates a small Deep Q-Network between attempts and saves
frozen checkpoints. Compare the starting and trained checkpoints within
each seed using the same real-time game settings. Check the retry screenshots
alongside tracked duration and clear count before making a learning claim.

After the learner produces checkpoints, add training curves and aligned
evaluation clips. The Windows adapter can proceed independently once the
episode signals are stable. Update milestone status alongside the change and
cite the run that meets its acceptance criteria.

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

On the Windows host, first repeat the short web opening check, then measure
frame delivery, restart and visible jump response in Steam with the game in
the foreground. Record the Steam build, capture settings and result frame.
The avatar in the guest pilot had a lime hue around 45–46 on the OpenCV scale.
The current detector expects 55–67, so use the host frames to verify and
calibrate tracking. Keep the pilot's capture scripts and manifest with the
other run evidence. Measure capture cadence independently of the player
detector when comparing the two machines. Use Back on Track and Polargeist
to test transfer once the shared evaluator recognizes Steam gameplay and
results reliably.

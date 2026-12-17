# Dashbot handoff

Updated 17 December 2026, Stockholm time. The active task is **reactive play
in the windowed Steam game on display 2 while another app has focus**.
Start with the [offline checks](RUNBOOK.md#offline-checks) from the repository root.

## Next task

Make the jump onto the two-block step at 66 seconds in Polargeist safe. The
cube leaves the floor so close to the step that a late frame makes it hit the
edge. That ended two of three attempts in `steam-orb-live--r4k9`. All
versions share the weakness, and 12 of 14 recorded attempts passed. Give wide
two-block steps an earlier takeoff and check a one-block step for the same
decision as before. Then play five Polargeist attempts, Back on Track and
Stereo Madness with the [live steps](RUNBOOK.md#live-steam-checks).

## Latest verified Steam run

Three runs on 17 December used the same configuration. Each row lists every
attempt. The [runbook](RUNBOOK.md#inspect-polargeist) explains how to read them.

| Run and code | Polargeist | Back on Track | Stereo Madness |
| --- | --- | --- | --- |
| `steam-orb-live--t8n2`: orb timing and capture only | 0/5, restarts at 85.5, 85.5, 50.3, 29.9 and 83.2 s | 1/1, 84.4 s | 1/1, 88.9 s |
| `steam-orb-live--b5x7`: also cube tracking, orb takeoff and trail | 4/5, clears at 92.9 s | 1/1, 84.4 s | 1/2, restart at 12.7 s, clear at 88.8 s |
| `steam-orb-live--r4k9`: commit `6c06f94` | 1/3, restarts at 67.6 and 67.6 s, clear at 93.0 s | Not played | Not played |

- All nine clears show **Level Complete!** in the final image.
- Polargeist attempt 4 in `b5x7` did not crash. A bush was read as a restarted
  cube and ended the attempt at 89.0 s. Commit `368e39d` fixes this.
- `r4k9` was interrupted after three attempts because the session that owned
  the runner ended. The temporary Geode files were removed afterwards. The
  reference levels still need a run with the committed code.
- Dashbot ran at 58–60 observations per second in the first two runs and at
  54–57 in `r4k9`, while other software kept the processor at 83–100% load.
  Earlier Polargeist runs had 26–46. The oldest image behind a key press was
  62 ms old, compared with 63–188 ms before.
- The 95th percentile from capture callback to input acknowledgement was
  32–53 ms. The game never held focus in 24,162 samples from the first two runs.

## What changed

| Commit | Problem it solves | Found in |
| --- | --- | --- |
| `21b72ef` | Late orb presses during fast falls, and orbs covered by the cube | `5y5e`, `8o9w` |
| `6f1eb44` | Skipped game frames and old images when the host is busy | `8o9w`, `h4l1` |
| `368e39d` | A cube that blends into lime decorations or background lines | `t8n2` attempts 1, 2 and 5 |
| `9416f6a` | Leaving the floor too early for an orb above a wide spike row | `t8n2` attempt 3 |
| `4f531fa` | The trail behind the cube read as an orb | `t8n2` attempt 4 |
| `422a85b` | Landing on a surface below the floor | `b5x7` Stereo Madness attempt 1 |

Each fix has synthetic tests, and most have an archived frame in the
[offline checks](RUNBOOK.md#offline-checks). Across 199 archived traces, the
four fixes after `6f1eb44` changed decisions during play only at the faults
above and at three takeoffs to orbs, two of them in Dry Out. The earlier
simulations and comparison scripts are in `steam-capture--q3v8`.

**Local verification.** Commit `6c06f94` passes 174 unit tests on Python
3.11.9, `pip check` and all 12 archived decisions. The six optional learning
tests were skipped because PyTorch is absent. See the
[learning setup](../README.md#train-the-learning-player).

**Earlier evidence.** Polargeist cleared once in two attempts in
`steam-step-down--qw6k` with an earlier controller. Back on Track cleared
twice in two attempts in `steam-flight--8oif`. The [milestone history](development-plan.md)
records the other levels and the separate learning benchmark.

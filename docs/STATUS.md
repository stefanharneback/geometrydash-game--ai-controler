# Dashbot handoff

Updated 17 December 2026, Stockholm time. The active task is **reactive play
in the windowed Steam game on display 2 while another app has focus**.
Start with the [offline checks](RUNBOOK.md#offline-checks) from the repository root.

## Next task

Continue with Dry Out, the next level without a clear. Its last attempts come
from an older controller and all ended at 37.8 seconds. Play three attempts
with the current code and the [live steps](RUNBOOK.md#live-steam-checks).
Then reproduce the first repeated failure from the saved frames. Replay
Polargeist, Back on Track and Stereo Madness after a controller change.

## Latest verified Steam run

`steam-orb-live--w2j6` played commit `954e231` on 17 December. **Every attempt
cleared its level.**

| Level | Clears | Durations | Frame to input p95 in ms (presses) |
| --- | ---: | --- | --- |
| Polargeist | 5/5 | 93.0, 93.0, 92.9, 93.1 and 92.9 s | 48–52 (190–207) |
| Back on Track | 1/1 | 84.6 s | 51 (164) |
| Stereo Madness | 1/1 | 88.8 s | 50 (161) |

- All seven final images show **Level Complete!**.
- Dashbot ran at 55–57 observations per second while other software kept the
  processor at 100% load. The oldest image behind a key press was 64 ms old.
- The game held focus in 0 of 13,224 samples. The runner removed its temporary
  Geode installation after play.

Three earlier runs that evening led to the fixes below.

| Run | Polargeist | Back on Track | Stereo Madness |
| --- | --- | --- | --- |
| `steam-orb-live--t8n2` | 0/5, restarts at 85.5, 85.5, 50.3, 29.9 and 83.2 s | 1/1 | 1/1 |
| `steam-orb-live--b5x7` | 4/5, attempt 4 was cut off at 89.0 s while the cube was alive | 1/1 | 1/2, restart at 12.7 s |
| `steam-orb-live--r4k9` | 1/3, restarts at 67.6 and 67.6 s, interrupted | Not played | Not played |

**Remaining risk.** The reference levels have one attempt each with the final
code. Stereo Madness failed once in its last four Steam attempts, before
`422a85b`. The browser check in `web-orb-timing--w7d3` cleared 2 of 4 attempts
and predates the later fixes.

## What changed

| Commit | Problem it solves | Found in |
| --- | --- | --- |
| `21b72ef` | Late orb presses during fast falls, and orbs covered by the cube | `5y5e`, `8o9w` |
| `6f1eb44` | Skipped game frames and old images when the host is busy | `8o9w`, `h4l1` |
| `368e39d` | A cube that blends into lime decorations or background lines | `t8n2` attempts 1, 2 and 5 |
| `9416f6a` | Leaving the floor too early for an orb above a wide spike row | `t8n2` attempt 3 |
| `4f531fa` | The trail behind the cube read as an orb | `t8n2` attempt 4 |
| `422a85b` | Landing on a surface below the floor | `b5x7` Stereo Madness attempt 1 |
| `954e231` | Leaving the floor too close to a wide two-block step | `r4k9` attempts 1 and 2 |

Each fix has synthetic tests, and most have an archived frame in the
[offline checks](RUNBOOK.md#offline-checks). Across the archived traces, the
fixes after `6f1eb44` changed decisions during play only at the faults above
and at three takeoffs to orbs, two of them in Dry Out. The simulations and
comparison scripts are in `steam-capture--q3v8` and `steam-orb-live--w2j6`.

**Local verification.** Commit `954e231` passes 175 unit tests on Python
3.11.9, `pip check` and all 13 archived decisions. The six optional learning
tests were skipped locally because PyTorch is absent. They pass in the GitHub
workflow. See the [learning setup](../README.md#train-the-learning-player).

**Earlier evidence.** Polargeist cleared once in two attempts in
`steam-step-down--qw6k` with an earlier controller. Back on Track cleared
twice in two attempts in `steam-flight--8oif`. The [milestone history](development-plan.md)
records the other levels and the separate learning benchmark.

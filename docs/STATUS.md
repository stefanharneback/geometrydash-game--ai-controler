# Dashbot handoff

Updated 18 December 2026, Stockholm time. The active task is **reactive play
in the windowed Steam game on display 2 while another app has focus**.
Start with the [offline checks](RUNBOOK.md#offline-checks) from the repository root.

## Next task

Continue with Dry Out. In its inverted sections the controller also analyzes
a vertically flipped frame. There a cube standing on a column can still read
as a ship for one frame, because the guard from `28ac817` checks only the
unflipped frame. Reproduce frame 2082 of `steam-dry-out--m6v2` attempt 2,
apply the same guard to the flipped scene and play Dry Out with the
[live steps](RUNBOOK.md#live-steam-checks). Replay Polargeist, Back on Track
and Stereo Madness after the change.

## Latest verified Steam run

`steam-dry-out--m6v2` played commit `28ac817` on 18 December. **Dry Out
cleared for the first time, and Polargeist cleared every attempt.**

| Level | Clears | Durations | Frame to input p95 in ms (presses) |
| --- | ---: | --- | --- |
| Dry Out | 3/5 | 84.1, 84.1 and 84.1 s; restarts at 38.9 and 16.7 s | 37–54 (39–191) |
| Polargeist | 5/5 | 92.9 s each | 38–52 (191–214) |
| Back on Track | 1/1 | 84.5 s | 37 (169) |
| Stereo Madness | 1/1 | 88.9 s | 44 (172) |

- All ten final images of completed attempts show **Level Complete!**.
  The first Dry Out clear also unlocked an icon on the game account.
- Dashbot ran at 55–60 observations per second while the processor
  averaged 92% load. The game held focus in 0 of 19,756 samples. The runner
  removed its temporary Geode installation after play.
- Dry Out attempt 2 crossed the column section and then ended at 38.9 s
  after the false ship reading described above. Attempt 4 ended at 16.7 s,
  where the cube jumped from a hanging box into a block with spikes on its
  side instead of dropping to the platform below. Older controllers failed
  there too.

Two earlier runs that night led to the fixes below. The run before them,
`steam-orb-live--w2j6` on commit `954e231`, cleared Polargeist 5/5 and both
other reference levels.

| Run | Commit | Dry Out | Polargeist | Back on Track | Stereo Madness |
| --- | --- | --- | --- | --- | --- |
| `steam-dry-out--d7x3` | `8006b54` | 0/3, restarts at 37.8, 37.0 and 37.8 s | Not played | Not played | Not played |
| `steam-dry-out--k3p8` | `1952271` | 2/3, restart at 43.3 s | 2/3, restart at 88.6 s | 1/1 | 1/1 |

**Remaining risk.** Dry Out cleared 5 of 8 attempts with the column rule.
Its failures came at 43.3 s, where the cube must jump through a gravity
portal at the end of the inverted section, at 38.9 s and at 16.7 s.
Back on Track and Stereo Madness have one attempt per run. The browser check
in `web-orb-timing--w7d3` cleared 2 of 4 attempts and predates these fixes.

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
| `1952271` | Walking off a column while a taller column stands in the fall path | `d7x3` attempts 1 and 3 |
| `28ac817` | A trail joined to a cube on the floor read as a ship for one frame | `k3p8` Polargeist attempt 2 |

Each fix has synthetic tests, and most have an archived frame in the
[offline checks](RUNBOOK.md#offline-checks). Across the archived traces,
`1952271` changes decisions only in the Dry Out column section, and
`28ac817` only at its own frame and in crash animations. Vision now records
how far the side outlines of each platform continue downward, so the
controller can tell a column from a floating block. The comparisons and
notes are in the `analysis` folder of each run.

**Local verification.** Commit `28ac817` passes 178 unit tests on Python
3.11.9, `pip check` and all 15 archived decisions. The six optional learning
tests were skipped locally because PyTorch is absent. They pass in the GitHub
workflow. See the [learning setup](../README.md#train-the-learning-player).

**Earlier evidence.** The [milestone history](development-plan.md)
records the earlier runs, the other levels and the separate learning benchmark.

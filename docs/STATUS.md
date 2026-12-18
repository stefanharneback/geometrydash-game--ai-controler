# Dashbot handoff

Updated 18 December 2026, Stockholm time. The active task is **reactive play
in the windowed Steam game on display 2 while another app has focus**.
Start with the [offline checks](RUNBOOK.md#offline-checks) from the repository root.

## Next task

Keep a ship from switching to inverted gravity when it keeps rising after a
release only because the release reached the game late. Stereo Madness
attempt 1 in `steam-reference--v5n2` died this way at 79.8 s, as described
below. Add frames 4225–4232 of that trace to the archived decisions, keep
the existing inversion checks passing, and replay Stereo Madness and
Polargeist. Then continue with the Dry Out jump chain at 43 s.

## Latest verified Steam runs

Both runs played the controller of commit `b0568e9` on 18 December.
`steam-reference--v5n2` ran from `f24a5c4`, which changes only documents.

| Run | Level | Clears | Durations | Frame to input p95 in ms (presses) |
| --- | --- | ---: | --- | --- |
| `steam-dry-out--p4t7` | Dry Out | 4/5 | 84.1 s four times; restart at 43.2 s | 49–51 (89–187) |
| `steam-dry-out--p4t7` | Polargeist | 5/5 | 92.9 s each | 36–47 (201–212) |
| `steam-reference--v5n2` | Back on Track | 1/1 | 84.5 s | 52 (157) |
| `steam-reference--v5n2` | Stereo Madness | 1/2 | Restart at 79.8 s; 88.9 s | 48–51 (131–157) |

- All eleven final images of completed attempts show **Level Complete!**.
- The game held focus in 0 of 18,567 samples in `p4t7` and 0 of 5,239 in
  `v5n2`. Both runners removed their temporary Geode installation.
- `p4t7` ran at 55–60 observations per second. `v5n2` ran at about 54, but
  the host processor was at 100 % throughout and only 0.3–1.2 GB of memory
  was free, while a virtual machine ran. In the last ship section of
  Stereo Madness, frames were 30–45 ms old at decisions, against about 19 ms
  at the start of the level.
- **Stereo Madness restart.** The controller released the key while the ship
  rose, and the ship kept rising for about 180 ms. The inverted-flight probe
  read that as reversed gravity at frame 4232. The controller then analyzed a
  flipped copy of every frame, which halved its frame rate, and held the key
  with reversed thrust. That pinned the ship under a block, so the probe saw
  no motion until the block ended. It switched back at frame 4258, two frames
  before the ship hit the ceiling spikes. Commits `0e1c481` and `b0568e9`
  decide identically on the whole trace. The probe dates from `8ff6c66`.
- In `p4t7`, Back on Track ended with "Windows stopped delivering game
  frames." after 89 minutes without user input, and the retry
  `steam-reference--q8w3` received no frames. `v5n2` replaces both.

Earlier runs that night:

| Run | Commit | Dry Out | Polargeist | Back on Track | Stereo Madness |
| --- | --- | --- | --- | --- | --- |
| `steam-dry-out--d7x3` | `8006b54` | 0/3, restarts at 37.8, 37.0 and 37.8 s | Not played | Not played | Not played |
| `steam-dry-out--k3p8` | `1952271` | 2/3, restart at 43.3 s | 2/3, restart at 88.6 s | 1/1 | 1/1 |
| `steam-dry-out--m6v2` | `28ac817` | 3/5, restarts at 38.9 and 16.7 s | 5/5 | 1/1 | 1/1 |

The run before them, `steam-orb-live--w2j6` on commit `954e231`, cleared
Polargeist 5/5 and both other reference levels.

**Remaining risk.** The inverted-flight probe can mistake a late release for
inverted gravity in any ship section, most likely on a loaded host. Dry Out
cleared 9 of 13 attempts since the column rule. At 43 s the cube must land on
a one-block hanging block, jump onto a two-block pillar and jump again through
a gravity portal. The first landing leaves too little room for the second
jump, which ended one attempt each in `k3p8` and `p4t7`. Dry Out also failed
once at 16.7 s, where the cube jumps from a hanging box into a block with
spikes on its side; older controllers failed there too. The browser check in
`web-orb-timing--w7d3` cleared 2 of 4 attempts and predates these fixes.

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
| `b0568e9` | A cube on a column read as a ship in the flipped frame of an inverted section | `m6v2` Dry Out attempt 2 |

Each fix has synthetic tests, and most have an archived frame in the
[offline checks](RUNBOOK.md#offline-checks). Across the archived traces,
`1952271` changes decisions only in the Dry Out column section, and `28ac817`
and `b0568e9` only at their own frames and after crashes. Vision now records
how far the side outlines of each platform continue downward, so the
controller can tell a column from a floating block. The comparisons and
notes are in the `analysis` folder of each run.

**Local verification.** Commit `b0568e9` passes 179 unit tests on Python
3.11.9, `pip check` and all 16 archived decisions. The six optional learning
tests were skipped locally because PyTorch is absent. They pass in the GitHub
workflow. See the [learning setup](../README.md#train-the-learning-player).

**Earlier evidence.** The [milestone history](development-plan.md)
records the earlier runs, the other levels and the separate learning benchmark.

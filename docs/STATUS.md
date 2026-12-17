# Dashbot handoff

Updated 17 December 2026, Stockholm time. The active task is **reactive play
in the windowed Steam game on display 2 while another app has focus**.
Start with the [offline checks](RUNBOOK.md#offline-checks) from the repository root.

## Next task

Investigate the last jump orb in Polargeist attempt 2. Open the
[two short traces](RUNBOOK.md#inspect-polargeist) from `steam-polargeist--5y5e`.
At frame 2276 the replay asks for a press with the orb already 17 pixels
behind the player horizontally. Compare frames 2274–2280 with attempt 1,
frames 816–821. Check detection, the press timing and the recorded delay
before deciding what to change. The cause of the two restarts is open.

Start in [the orb decision](../src/dashbot/agents/reactive.py) at
`_should_hit_orb` and [the tests](../tests/test_reactive.py). If an orb
disappears or duplicates, check `find_interactive_objects` in
[vision.py](../src/dashbot/vision.py). Capture the failing geometry in a
synthetic test. Verify the change on fresh Polargeist attempts and check
Back on Track and Stereo Madness for regressions under the same conditions.

## Latest verified Steam run

`steam-polargeist--5y5e` used the controller now committed as `bee8e97`.
The [runbook](RUNBOOK.md#inspect-polargeist) locates the external evidence.
The archived manifest records base `c08faa1` plus `controller.patch` with
SHA-256 `83a4d110250304b430f8d2afac364c3ff6208fe4e3d11f6a17e81aec9b0def35`.

| Level | Clears | Outcomes in order | Frame to input p95 in ms (presses) |
| --- | ---: | --- | --- |
| Polargeist | 0/2 | Restart at 22.547 s and 59.640 s | 86 (36), 78 (118) |
| Back on Track | 1/1 | Completed at 84.422 s | 62.05 (160) |
| Stereo Madness | 1/1 | Completed at 89.015 s | 78 (134) |

Both clears have a visible **Level Complete!** image. Times are elapsed
attempt durations. The 95th percentile measures capture callback to input
acknowledgement. The game held focus in 0 of 4,794 samples. The runner
removed its temporary Geode installation after play.

**Earlier evidence.** Polargeist cleared once in two attempts in
`steam-step-down--qw6k` with an earlier controller. Back on Track cleared
twice in two attempts in `steam-flight--8oif`. The [milestone history](development-plan.md)
records the other levels and the separate learning benchmark.

**Local verification.** Run `handoff--gez4` checked the code at `3c1c764`
on Python 3.11.9. All five archived decisions matched, 155 unit tests
passed and `pip check` passed. The six optional learning tests were skipped
because PyTorch is absent. See the [learning setup](../README.md#train-the-learning-player).

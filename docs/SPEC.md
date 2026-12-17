# Player specification

## What counts as a clear?

An attempt starts at the beginning of a named level in normal mode. A clear
requires the game's visible completion screen for that attempt. Record one
outcome per attempt. Report clears out of all attempts, including tracking
failures, and retain the evidence for each claimed clear.

Use Stereo Madness in the [official browser demo](https://www.geometrydash.com/game/)
as the web reference. The longer-term target is every built-in level of a
recorded Steam release on Windows. The [level catalog](../src/dashbot/levels.py)
currently covers 22 classic levels by ID, version and mode. Extend coverage
to platformer levels with their directional controls. Evaluate community
levels only against a named, versioned set.

## What each player may use

| Player | Information and actions | Acceptance evidence |
| --- | --- | --- |
| Reactive | Read the rendered frames and their timing. Estimate motion, surfaces and hazards from recent frames. Choose controls on the live attempt through rules or short-horizon planning. | Capture the frame and input around a decision. A synthetic change in a hazard's position or speed should change the timing of the response. Verify clears in the playable game. |
| Learning | Start from randomly initialized weights. Learn from its own interactions and rewards. Observe a short history of game images plus the previous button state. | Save training budget, seeds and model checkpoint. Freeze the model for evaluation, report its clears per level and compare with its starting policy and the reactive player. |

Both use ordinary player controls. Keep the agent's inputs limited to visible
game information, previous actions and timing. Scripted level solutions, internal
engine state and expert demonstrations fall outside this comparison.

## Shared interface and episode signals

The adapter starts an attempt, delivers the latest timestamped image and sets
the held/released state of the jump key. The web adapter uses the browser's
presentation timestamp. The Windows adapter timestamps frames on receipt of
the capture callback. The game continues moving during inference. Record
which observation prompted an action and when the adapter acknowledged it.
[Game interface](../src/dashbot/game.py)

Distinguish a confirmed crash or restart, a confirmed clear, a time limit and
an observation failure. End the episode on a confirmed crash or clear.
Truncate an interrupted or timed-out episode and keep its reason. Reset held
controls and observation history between attempts.
Validate any progress estimate against visible landmarks before using its
increase as a training reward. For platformer levels, use ordered objectives
where horizontal movement can reverse.

The first learning baseline uses tracked gameplay duration as a survival
reward for the continuously scrolling demo. Count intervals between accepted
observations up to 250 milliseconds. Compare the duration against the
percentage on retry panels before interpreting it as progress. Use the
visible result to confirm a clear and distinguish it from training reward.

## Evaluation

Record game target, build or demo date, display size, browser version for web
runs, source revision, controller or checkpoint, attempt count and time limit.
Use the same conditions for a comparison. Report clear rate, furthest verified
progress, and frame-to-input acknowledgement latency with its timestamp source
and sample count.
Use separate evaluations for trained levels and previously unseen levels.
Keep the historical opening-obstacle test as a regression check.

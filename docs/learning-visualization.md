# Visualizing the learning player

The [training workflow](../README.md#train-the-learning-player) already saves
checkpoints and per-attempt metrics. The following views are proposed for
inspecting those results and the [learning benchmark](development-plan.md#first-learning-benchmark).

## How did performance change?

Plot confirmed clear rate and verified progress by training step and elapsed
wall-clock time. Show individual seeds, evaluation batch sizes and checkpoint
IDs. Plot training reward separately so a reward increase can be checked against
actual clears. Stable-Baselines3 supports custom TensorBoard metrics and
periodic videos through callbacks. [TensorBoard integration](https://stable-baselines3.readthedocs.io/en/master/guide/tensorboard.html)

Save evaluation clips from the initial, intermediate and final checkpoints
on the same level. Include a representative failure. Align clips to a visible
landmark to show, for example, when the agent began holding the button through
the ship section. Gymnasium's `RecordVideo` is an option once the adapter
provides an RGB render frame. [Gymnasium recording support](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.RecordVideo)

## What caused this jump?

Show the game image alongside the exact preprocessed input history and an action
timeline. For DQN, display the estimated discounted return for holding and for
releasing the key. Mark the chosen action and whether exploration selected it.
These scores have units of expected reward. The display should also show what
actually followed the action, including reward components and the episode outcome.

To investigate one jump, reload the checkpoint, mask a small region of the
input and recompute both scores. Show the score differences beside the
original image. A similar-sized background perturbation gives the viewer a
control. Label the overlay as model sensitivity. A confident causal account of
a gameplay strategy needs additional behavioral tests. [Perturbation study](https://proceedings.mlr.press/v80/greydanus18a.html)

## Minimal recording contract

At selected evaluations, link run ID, attempt ID, decision index, checkpoint
hash and preprocessing configuration. Save the observation sequence or its
reconstructible frame references, frame presentation time, action selection
and acknowledgement times, both scores, exploration flag, reward and outcome.
Keep the timestamps and time base for each stream. Store clips and weights in
run storage. Render overlays after the run to keep rendering work outside the
control loop.

The first visualization is ready when a viewer can select an evaluated
checkpoint on a curve, open its clip, pause at a jump and reproduce its two
scores from the saved model and input within a recorded numerical tolerance.
Measure decision latency and clear rate with recording enabled and disabled.

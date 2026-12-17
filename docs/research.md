# Research behind the player designs

Reviewed 1 December 2026. This is a targeted review of a Geometry Dash study,
real-time control, learning from pixels and interpreting game policies. The
prototype's own browser runs provide the evidence about this particular demo.
The experiments below are proposals.

For implemented milestones and the current task, see the
[development plan](development-plan.md) and [status](STATUS.md).

## How can we measure jump timing?

The reactive player estimates the closing gap from recent frames and uses
landing surfaces to decide when to jump again. First measure the error in
estimated platform tops and cube motion against labelled frames around the
first failing landing. Then compare the existing rule with a controller that
projects a few candidate takeoff times through the observed jump arc. Use the
same level and capture size and compare verified progress, misses and latency.
This tests whether the limiting factor is perception, timing or the decision rule.

Riemer et al. studied games that continue to evolve during action inference.
They evaluated staggered asynchronous inference on real-time game environments.
The immediate implication here is to measure frame age, inference time and
key acknowledgement around misses. For the learner, compare collection with
frozen weights during an attempt against learning updates in the control loop.
Only consider more complex scheduling if late decisions explain failures.
[Riemer et al., ICLR 2025](https://openreview.net/pdf/029877b6045b1e6411e8357be363ea5f054cc74d.pdf)

## What is the first useful learning experiment?

Fontaine's 2024 master's thesis studies Geometry Dash as a game model using
convolutional deep Q-learning and varies game parameters and disturbances.
Mnih et al. demonstrated how a Deep Q-Network (DQN) can learn discrete
controls from image sequences on Atari. Together these motivate a small
hold/release DQN benchmark here. Start with one level, the agent's own
transitions and a fixed training budget. Evaluate changes in frame timing or
visual appearance one at a time. Success on the live demo remains an empirical
question. [Fontaine, UCLouvain, 2024](https://hdl.handle.net/2078.2/37861) ·
[Mnih et al., Nature, 2015](https://www.nature.com/articles/nature14236)

Compare frozen checkpoints with the untrained model and the rule-based player.
Record interactions and elapsed time to first clear, clear rate by seed and
the section where each attempt ended. If all agents appear to improve when
tracking fails, inspect the outcome labels and reward before changing the model.

## Which later experiments justify their complexity?

| Candidate | What the paper established | When and how to test it here |
| --- | --- | --- |
| Learn a world model | DreamerV3 learned a model of its environment and used imagined trajectories to train behavior across varied tasks. [Hafner et al., Nature, 2025](https://www.nature.com/articles/s41586-025-08744-2) | If DQN needs too many real attempts, compare verified clears at equal real interactions. Also report training time, inference latency and errors predicting collisions on withheld footage. |
| Share dynamics across modes | A modular world model trained across Atari games was competitive with an ensemble on the authors' benchmark. [Zhang et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/33b47b3d2441a17b95344cd635f3dd01-Abstract-Conference.html) | Once cube and ship both have benchmarks, compare one shared model with a mode-conditioned model at equal data and compute. Infer the mode from visible frames. Retain the added complexity only if per-mode performance or transfer improves. |

## How can we inspect a decision?

Greydanus et al. perturbed regions in Atari observations and measured changes
in the network output. Apply that technique offline to the exact input history
of a frozen Dashbot model. Compare a masked upcoming obstacle with a similarly
sized patch of background. A changed action score measures sensitivity to that
intervention. Repeat across frames and seeds before attributing a strategy to
the player. [Greydanus et al., ICML 2018](https://proceedings.mlr.press/v80/greydanus18a.html)

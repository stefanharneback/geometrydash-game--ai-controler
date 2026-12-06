import importlib.util
import unittest

import numpy as np

from dashbot.game import Frame
from dashbot.vision import Scene


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Install the learning extra")
class LearningTests(unittest.TestCase):
    def test_records_real_elapsed_time_and_distinguishes_truncation(self) -> None:
        import torch

        from dashbot.agents.learning import GAMMA, LearningPlayer, QNetwork

        torch.set_num_threads(1)
        player = LearningPlayer(QNetwork(), rng=np.random.default_rng(42), epsilon=1)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        scene = Scene(None, None, ())
        held = player.act(Frame(frame, 0), scene, 0, False)
        self.assertEqual(player.act(Frame(frame, 30), scene, 0, held), held)
        player.act(Frame(frame, 100), scene, 0, held)
        player.finish("time_limit")

        self.assertEqual(len(player.transitions), 1)
        transition = player.transitions[0]
        self.assertEqual(transition.elapsed_ms, 100)
        self.assertEqual(transition.reward, 0.1)
        self.assertAlmostEqual(transition.discount, GAMMA ** (100 / 70))
        self.assertEqual(transition.observation.images.shape, (3, 45, 80))
        self.assertEqual(transition.next_observation.held, held)

    def test_terminal_result_does_not_bootstrap(self) -> None:
        from dashbot.agents.learning import LearningPlayer, QNetwork

        frame = Frame(np.zeros((360, 640, 3), dtype=np.uint8), 0)
        player = LearningPlayer(QNetwork(), rng=np.random.default_rng(42), epsilon=1)
        player.act(frame, Scene(None, None, ()), 0, False)
        player.finish("completed")

        self.assertEqual(len(player.transitions), 1)
        self.assertGreater(player.transitions[0].reward, 0)
        self.assertEqual(player.transitions[0].discount, 0)

    def test_seeded_training_changes_weights_consistently(self) -> None:
        import torch

        from dashbot.agents.learning import Observation, Trainer, Transition

        torch.set_num_threads(1)
        observation = Observation(np.zeros((3, 45, 80), dtype=np.uint8), False)
        batch = [Transition(observation, 1, 1, observation, 0, 0)] * 32
        first = Trainer(2026)
        second = Trainer(2026)
        start = first.online.head[-1].bias.detach().clone()
        self.assertIsNotNone(first.learn(batch))
        second.learn(batch)

        self.assertEqual(first.steps, 32)
        self.assertFalse(torch.equal(first.online.head[-1].bias, start))
        for left, right in zip(first.online.parameters(), second.online.parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

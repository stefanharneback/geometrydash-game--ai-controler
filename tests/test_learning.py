import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dashbot.game import Frame
from dashbot.vision import Scene


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Install the learning extra")
class LearningTests(unittest.TestCase):
    def test_records_real_elapsed_time_and_distinguishes_truncation(self) -> None:
        import torch

        from dashbot.agents.learning import (
            DECISION_MS, FRAME_HEIGHT, FRAME_WIDTH, GAMMA, HISTORY_LENGTH, LearningPlayer, QNetwork,
        )

        torch.set_num_threads(1)
        player = LearningPlayer(QNetwork(), rng=np.random.default_rng(42), epsilon=1, n_step=1)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        scene = Scene(None, None, ())
        held = player.act(Frame(frame, 0), scene, 0, False)
        self.assertEqual(player.act(Frame(frame, DECISION_MS - 10), scene, 0, held), held)
        player.act(Frame(frame, 100), scene, 0, held)
        player.finish("time_limit")

        self.assertEqual(len(player.transitions), 1)
        transition = player.transitions[0]
        self.assertEqual(transition.elapsed_ms, 100)
        self.assertEqual(transition.reward, 0.1)
        self.assertAlmostEqual(transition.discount, GAMMA ** (100 / DECISION_MS))
        self.assertEqual(transition.observation.images.shape, (HISTORY_LENGTH, FRAME_HEIGHT, FRAME_WIDTH))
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

    def test_n_step_propagates_terminal_penalty_across_recent_decisions(self) -> None:
        from dashbot.agents.learning import DECISION_MS, GAMMA, LearningPlayer, QNetwork

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        scene = Scene(None, None, ())
        player = LearningPlayer(QNetwork(), rng=np.random.default_rng(7), epsilon=1, n_step=3)
        held = False
        for index in range(3):
            held = player.act(Frame(frame, index * DECISION_MS), scene, 0, held)
        player.finish("player_restarted")

        self.assertEqual(len(player.transitions), 3)
        for transition in player.transitions:
            self.assertEqual(transition.discount, 0)
        expected_first = (
            (DECISION_MS / 1000)
            + GAMMA * (DECISION_MS / 1000)
            + (GAMMA ** 2) * (-0.75)
        )
        self.assertAlmostEqual(player.transitions[0].reward, expected_first)

    def test_checkpoint_saves_format_two_and_loads_legacy_format_one(self) -> None:
        import torch

        from dashbot.agents.learning import (
            LEGACY_CHECKPOINT_CONFIG, QNetwork, load_checkpoint, save_checkpoint,
        )

        with TemporaryDirectory() as root_str:
            root = Path(root_str)
            v2_path = root / "v2.pt"
            network = QNetwork()
            save_checkpoint(v2_path, network)
            reloaded = load_checkpoint(v2_path)
            self.assertEqual(reloaded.config, network.config)
            for left, right in zip(network.parameters(), reloaded.parameters()):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

            v1_path = root / "v1.pt"
            legacy = QNetwork(LEGACY_CHECKPOINT_CONFIG)
            with v1_path.open("xb") as file:
                torch.save({"format": 1, "state_dict": legacy.state_dict()}, file)
            loaded_legacy = load_checkpoint(v1_path)
            self.assertEqual(loaded_legacy.config, LEGACY_CHECKPOINT_CONFIG)

    def test_tracks_hold_fraction_mean_q_and_resets_on_backward_timestamp(self) -> None:
        from dashbot.agents.learning import DECISION_MS, LearningPlayer, QNetwork

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        scene = Scene(None, None, ())
        player = LearningPlayer(QNetwork(), rng=np.random.default_rng(11), epsilon=0, n_step=3)
        held = player.act(Frame(frame, 200), scene, 0, False)
        held = player.act(Frame(frame, 200 + DECISION_MS), scene, 0, held)
        player.act(Frame(frame, 100), scene, 0, held)
        player.finish("time_limit")

        self.assertEqual(player.decision_count, 3)
        self.assertIsNotNone(player.hold_fraction)
        self.assertIsNotNone(player.mean_chosen_q)
        self.assertEqual(len(player.transitions), 1)
        self.assertAlmostEqual(player.transitions[0].elapsed_ms, DECISION_MS)

    def test_seeded_training_changes_weights_consistently(self) -> None:
        import torch

        from dashbot.agents.learning import (
            FRAME_HEIGHT, FRAME_WIDTH, HISTORY_LENGTH, Observation, Trainer, Transition,
        )

        torch.set_num_threads(1)
        observation = Observation(
            np.zeros((HISTORY_LENGTH, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8), False,
        )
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

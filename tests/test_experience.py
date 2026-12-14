import unittest

import numpy as np

from dashbot.agents.experience import (
    CheckpointConfig,
    NStepBuffer,
    Observation,
    Transition,
    epsilon_for_attempt,
    preprocess_frame,
)


def _obs(tag: int, held: bool = False) -> Observation:
    return Observation(np.full((4, 54, 96), tag, dtype=np.uint8), held)


class ExperienceTests(unittest.TestCase):
    def test_n_step_buffer_accumulates_variable_time_returns_and_discounts(self) -> None:
        buffer = NStepBuffer(n_step=3)
        s0, s1, s2, s3, s4 = (_obs(i, i % 2 == 1) for i in range(5))
        t0 = Transition(s0, 1, 0.1, s1, 0.9, 100.0)
        t1 = Transition(s1, 0, 0.2, s2, 0.8, 200.0)
        t2 = Transition(s2, 1, 0.3, s3, 0.7, 300.0)
        t3 = Transition(s3, 0, 0.4, s4, 0.6, 400.0)

        self.assertEqual(buffer.push(t0), [])
        self.assertEqual(buffer.push(t1), [])

        out1 = buffer.push(t2)
        self.assertEqual(len(out1), 1)
        self.assertIs(out1[0].observation, s0)
        self.assertEqual(out1[0].action, 1)
        self.assertIs(out1[0].next_observation, s3)
        self.assertAlmostEqual(out1[0].reward, 0.1 + 0.9 * 0.2 + 0.9 * 0.8 * 0.3)
        self.assertAlmostEqual(out1[0].discount, 0.9 * 0.8 * 0.7)
        self.assertAlmostEqual(out1[0].elapsed_ms, 600.0)

        out2 = buffer.push(t3)
        self.assertEqual(len(out2), 1)
        self.assertIs(out2[0].observation, s1)
        self.assertIs(out2[0].next_observation, s4)
        self.assertAlmostEqual(out2[0].reward, 0.2 + 0.8 * 0.3 + 0.8 * 0.7 * 0.4)
        self.assertAlmostEqual(out2[0].discount, 0.8 * 0.7 * 0.6)
        self.assertAlmostEqual(out2[0].elapsed_ms, 900.0)

    def test_n_step_buffer_propagates_terminal_penalty_without_bootstrapping(self) -> None:
        buffer = NStepBuffer(n_step=3)
        s0, s1, s2 = _obs(0), _obs(1), _obs(2)
        t0 = Transition(s0, 1, 0.04, s1, 0.9, 40.0)
        t1 = Transition(s1, 0, 0.05, s2, 0.8, 50.0)
        terminal = Transition(s2, 1, -0.75, s2, 0.0, 0.0)

        self.assertEqual(buffer.push(t0), [])
        self.assertEqual(buffer.push(t1), [])
        emitted = buffer.push(terminal)

        self.assertEqual(len(emitted), 3)
        for item in emitted:
            self.assertEqual(item.discount, 0.0)
            self.assertIs(item.next_observation, s2)
        self.assertAlmostEqual(emitted[0].reward, 0.04 + 0.9 * 0.05 + 0.9 * 0.8 * (-0.75))
        self.assertAlmostEqual(emitted[1].reward, 0.05 + 0.8 * (-0.75))
        self.assertAlmostEqual(emitted[2].reward, -0.75)

    def test_n_step_buffer_flush_preserves_truncation_bootstrapping_and_isolates_segments(self) -> None:
        buffer = NStepBuffer(n_step=3)
        s0, s1, s2, s3 = _obs(0), _obs(1), _obs(2), _obs(3)
        t0 = Transition(s0, 0, 0.1, s1, 0.9, 40.0)
        t1 = Transition(s1, 1, 0.2, s2, 0.85, 50.0)

        buffer.push(t0)
        buffer.push(t1)
        flushed = buffer.flush()

        self.assertEqual(len(flushed), 2)
        self.assertAlmostEqual(flushed[0].discount, 0.9 * 0.85)
        self.assertAlmostEqual(flushed[1].discount, 0.85)
        self.assertIs(flushed[0].next_observation, s2)

        later = buffer.push(Transition(s3, 0, -0.75, s3, 0.0, 0.0))
        self.assertEqual(len(later), 1)
        self.assertIs(later[0].observation, s3)
        self.assertEqual(later[0].reward, -0.75)

    def test_n_step_buffer_with_n_one_emits_each_step_immediately(self) -> None:
        buffer = NStepBuffer(n_step=1)
        step = Transition(_obs(0), 1, 0.05, _obs(1), 0.95, 45.0)
        self.assertEqual(buffer.push(step), [step])
        self.assertEqual(buffer.flush(), [])

    def test_preprocess_frame_converts_to_grayscale_and_resizes(self) -> None:
        bgr = np.full((360, 640, 3), (30, 120, 210), dtype=np.uint8)

        default_out = preprocess_frame(bgr)
        legacy_out = preprocess_frame(bgr, width=80, height=45)

        self.assertEqual(default_out.shape, (54, 96))
        self.assertEqual(default_out.dtype, np.uint8)
        self.assertEqual(legacy_out.shape, (45, 80))

    def test_epsilon_for_attempt_decays_to_floor_and_validates_inputs(self) -> None:
        self.assertAlmostEqual(epsilon_for_attempt(1, 60), 1.0)
        self.assertAlmostEqual(epsilon_for_attempt(51, 60), 0.1)
        self.assertAlmostEqual(epsilon_for_attempt(60, 60), 0.1)
        self.assertAlmostEqual(epsilon_for_attempt(1, 1), 1.0)

        with self.assertRaises(ValueError):
            epsilon_for_attempt(0, 10)
        with self.assertRaises(ValueError):
            epsilon_for_attempt(1, 0)
        with self.assertRaises(ValueError):
            NStepBuffer(0)

    def test_checkpoint_config_round_trip_and_validation(self) -> None:
        config = CheckpointConfig(frame_width=96, frame_height=54, history_length=4, decision_ms=40)
        restored = CheckpointConfig.from_dict(config.to_dict())
        self.assertEqual(restored, config)

        invalid_cases: list[object] = [
            "not-a-dict",
            {},
            {"frame_width": 96, "frame_height": 54, "history_length": 4},
            {"frame_width": 0, "frame_height": 54, "history_length": 4, "decision_ms": 40},
            {"frame_width": True, "frame_height": 54, "history_length": 4, "decision_ms": 40},
        ]
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(RuntimeError):
                    CheckpointConfig.from_dict(bad)

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

DECISION_MS = 40
HISTORY_LENGTH = 4
FRAME_WIDTH, FRAME_HEIGHT = 96, 54
MAX_INTERVAL_MS = 250
GAMMA = 0.97
N_STEP = 5
TERMINAL_REWARD = {"completed": 12.0, "new_best": -0.75, "player_restarted": -0.75}


@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    """Model input shape and decision cadence stored with a checkpoint."""

    frame_width: int = FRAME_WIDTH
    frame_height: int = FRAME_HEIGHT
    history_length: int = HISTORY_LENGTH
    decision_ms: int = DECISION_MS

    def to_dict(self) -> dict[str, int]:
        return {
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "history_length": self.history_length,
            "decision_ms": self.decision_ms,
        }

    @classmethod
    def from_dict(cls, data: object) -> "CheckpointConfig":
        if not isinstance(data, dict):
            raise RuntimeError("Invalid Dashbot checkpoint configuration.")
        keys = ("frame_width", "frame_height", "history_length", "decision_ms")
        values: dict[str, int] = {}
        for key in keys:
            value = data.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise RuntimeError(f"Invalid Dashbot checkpoint configuration field: {key}.")
            values[key] = value
        return cls(**values)


LEGACY_CHECKPOINT_CONFIG = CheckpointConfig(
    frame_width=80, frame_height=45, history_length=3, decision_ms=70,
)
DEFAULT_CHECKPOINT_CONFIG = CheckpointConfig()


@dataclass(frozen=True, slots=True)
class Observation:
    images: NDArray[np.uint8]
    held: bool


@dataclass(frozen=True, slots=True)
class Transition:
    observation: Observation
    action: int
    reward: float
    next_observation: Observation
    discount: float
    elapsed_ms: float


def preprocess_frame(
    pixels: NDArray[np.uint8], *, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT
) -> NDArray[np.uint8]:
    """Convert a BGR frame to a resized grayscale observation frame."""
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)


def epsilon_for_attempt(
    attempt: int,
    attempts: int,
    *,
    initial: float = 1.0,
    final: float = 0.1,
    decay_fraction: float = 0.85,
) -> float:
    """Compute the linear exploration rate for a 1-based training attempt."""
    if attempt < 1 or attempts < 1:
        raise ValueError("attempt and attempts must be at least 1.")
    span = max(1.0, attempts * decay_fraction - 1.0)
    fraction = min(1.0, (attempt - 1) / span)
    return initial - (initial - final) * fraction


class NStepBuffer:
    """Accumulates variable-interval transitions into n-step return targets."""

    def __init__(self, n_step: int = N_STEP) -> None:
        if n_step < 1:
            raise ValueError("n_step must be at least 1.")
        self.n_step = n_step
        self._window: deque[Transition] = deque()

    def _collapse(self) -> Transition:
        first = self._window[0]
        total_reward = 0.0
        total_discount = 1.0
        total_elapsed = 0.0
        next_observation = first.next_observation
        for step in self._window:
            total_reward += total_discount * step.reward
            total_elapsed += step.elapsed_ms
            next_observation = step.next_observation
            total_discount *= step.discount
            if step.discount == 0.0:
                break
        return Transition(
            first.observation,
            first.action,
            total_reward,
            next_observation,
            total_discount,
            total_elapsed,
        )

    def push(self, step: Transition) -> list[Transition]:
        self._window.append(step)
        if step.discount == 0.0:
            return self.flush()
        if len(self._window) < self.n_step:
            return []
        collapsed = self._collapse()
        self._window.popleft()
        return [collapsed]

    def flush(self) -> list[Transition]:
        emitted: list[Transition] = []
        while self._window:
            emitted.append(self._collapse())
            self._window.popleft()
        return emitted

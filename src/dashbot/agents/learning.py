from collections import deque
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn.functional import smooth_l1_loss

from dashbot.agents.experience import (
    DECISION_MS,
    DEFAULT_CHECKPOINT_CONFIG,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    GAMMA,
    HISTORY_LENGTH,
    LEGACY_CHECKPOINT_CONFIG,
    MAX_INTERVAL_MS,
    N_STEP,
    TERMINAL_REWARD,
    CheckpointConfig,
    NStepBuffer,
    Observation,
    Transition,
    preprocess_frame,
)
from dashbot.game import Frame
from dashbot.vision import Scene

CHECKPOINT_FORMAT = 2
BATCH_SIZE = 32
REPLAY_CAPACITY = 16_000
TARGET_UPDATE_STEPS = 100


class QNetwork(nn.Module):
    def __init__(self, config: CheckpointConfig = DEFAULT_CHECKPOINT_CONFIG) -> None:
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Conv2d(config.history_length, 16, kernel_size=5, stride=3),
            nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            features = self.encoder(
                torch.zeros(1, config.history_length, config.frame_height, config.frame_width)
            )
        self.head = nn.Sequential(nn.Linear(features.shape[1] + 1, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, images: Tensor, held: Tensor) -> Tensor:
        features = self.encoder(images.float() / 255)
        return self.head(torch.cat((features, held[:, None].float()), dim=1))


def observation_tensors(observations: list[Observation]) -> tuple[Tensor, Tensor]:
    return (
        torch.from_numpy(np.stack([observation.images for observation in observations])),
        torch.tensor([observation.held for observation in observations]),
    )


class LearningPlayer:
    def __init__(
        self,
        network: QNetwork,
        *,
        rng: np.random.Generator | None = None,
        epsilon: float = 0,
        n_step: int = N_STEP,
    ) -> None:
        self.network = network
        self.config = network.config
        self.rng = rng
        self.epsilon = epsilon
        self.history: deque[NDArray[np.uint8]] = deque(maxlen=self.config.history_length)
        self._buffer = NStepBuffer(n_step)
        self.transitions: list[Transition] = []
        self.decision_count = 0
        self.hold_count = 0
        self._q_sum = 0.0
        self._greedy_count = 0
        self._previous: tuple[Observation, int, float] | None = None

    @property
    def hold_fraction(self) -> float | None:
        if not self.decision_count:
            return None
        return round(self.hold_count / self.decision_count, 4)

    @property
    def mean_chosen_q(self) -> float | None:
        if not self._greedy_count:
            return None
        return round(self._q_sum / self._greedy_count, 4)

    def act(self, frame: Frame, _scene: Scene, _frame_age_ms: float, held: bool) -> bool:
        previous = self._previous
        if previous is not None:
            elapsed = frame.presented_ms - previous[2]
            if 0 <= elapsed < self.config.decision_ms:
                return held
            if elapsed < 0 or elapsed > MAX_INTERVAL_MS or held != bool(previous[1]):
                self.history.clear()
                if self.rng is not None:
                    self.transitions.extend(self._buffer.flush())
                previous = None
        pixels = preprocess_frame(
            frame.pixels, width=self.config.frame_width, height=self.config.frame_height,
        )
        if not self.history:
            self.history.extend([pixels] * (self.config.history_length - 1))
        self.history.append(pixels)
        observation = Observation(np.stack(self.history), held)

        if self.rng is not None and previous is not None:
            old_state, old_action, timestamp = previous
            elapsed = frame.presented_ms - timestamp
            step = Transition(
                old_state,
                old_action,
                elapsed / 1000,
                observation,
                GAMMA ** (elapsed / self.config.decision_ms),
                elapsed,
            )
            self.transitions.extend(self._buffer.push(step))
        if self.rng is not None and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(2))
        else:
            with torch.inference_mode():
                q_values = self.network(*observation_tensors([observation]))
                action = int(q_values.argmax(dim=1).item())
                self._q_sum += float(q_values[0, action].item())
                self._greedy_count += 1
        self._previous = observation, action, frame.presented_ms
        self.decision_count += 1
        if action:
            self.hold_count += 1
        return bool(action)

    def finish(self, outcome: str) -> None:
        if self.rng is None:
            return
        if self._previous is not None and outcome in TERMINAL_REWARD:
            state, action, _ = self._previous
            terminal = Transition(state, action, TERMINAL_REWARD[outcome], state, 0.0, 0.0)
            self.transitions.extend(self._buffer.push(terminal))
        else:
            self.transitions.extend(self._buffer.flush())
        self._previous = None


class Trainer:
    def __init__(self, seed: int, config: CheckpointConfig = DEFAULT_CHECKPOINT_CONFIG) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork(config).eval()
        self.target = QNetwork(config).eval()
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=3e-4, amsgrad=True)
        self.replay: deque[Transition] = deque(maxlen=REPLAY_CAPACITY)
        self.steps = 0

    def learn(self, transitions: list[Transition]) -> float | None:
        self.replay.extend(transitions)
        if len(self.replay) < BATCH_SIZE:
            return None
        losses = []
        for _ in range(min(len(transitions), 64)):
            indices = self.rng.choice(len(self.replay), size=BATCH_SIZE, replace=False)
            batch = [self.replay[int(index)] for index in indices]
            current = observation_tensors([item.observation for item in batch])
            following = observation_tensors([item.next_observation for item in batch])
            actions = torch.tensor([item.action for item in batch], dtype=torch.long)
            rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32)
            discounts = torch.tensor([item.discount for item in batch], dtype=torch.float32)
            predicted = self.online(*current).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                next_actions = self.online(*following).argmax(dim=1, keepdim=True)
                next_values = self.target(*following).gather(1, next_actions).squeeze(1)
                target = rewards + discounts * next_values
            loss = smooth_l1_loss(predicted, target)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), 10)
            self.optimizer.step()
            self.steps += 1
            if self.steps % TARGET_UPDATE_STEPS == 0:
                self.target.load_state_dict(self.online.state_dict())
            losses.append(loss.item())
        return float(np.mean(losses)) if losses else None


def save_checkpoint(path: Path, network: QNetwork) -> None:
    with path.open("xb") as file:
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "config": network.config.to_dict(),
                "state_dict": network.state_dict(),
            },
            file,
        )


def load_checkpoint(path: Path) -> QNetwork:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise RuntimeError("Unsupported Dashbot checkpoint format.")
        version = payload.get("format")
        if version == 1:
            config = LEGACY_CHECKPOINT_CONFIG
        elif version == CHECKPOINT_FORMAT:
            config = CheckpointConfig.from_dict(payload.get("config"))
        else:
            raise RuntimeError("Unsupported Dashbot checkpoint format.")
        network = QNetwork(config)
        network.load_state_dict(payload["state_dict"])
        return network.requires_grad_(False).eval()
    except (ValueError, KeyError, TypeError, UnpicklingError) as error:
        raise RuntimeError(f"Could not load Dashbot checkpoint {path}.") from error

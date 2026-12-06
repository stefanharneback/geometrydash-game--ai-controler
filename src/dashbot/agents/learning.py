from collections import deque
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn.functional import smooth_l1_loss

from dashbot.game import Frame
from dashbot.vision import Scene

DECISION_MS = 70
HISTORY_LENGTH = 3
FRAME_WIDTH, FRAME_HEIGHT = 80, 45
MAX_INTERVAL_MS = 250
GAMMA = 0.97
BATCH_SIZE = 32
REPLAY_CAPACITY = 16_000
TARGET_UPDATE_STEPS = 100
TERMINAL_REWARD = {"completed": 12.0, "new_best": -0.75, "player_restarted": -0.75}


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


class QNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(HISTORY_LENGTH, 16, kernel_size=5, stride=3),
            nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            features = self.encoder(torch.zeros(1, HISTORY_LENGTH, FRAME_HEIGHT, FRAME_WIDTH))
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
        self, network: QNetwork, *, rng: np.random.Generator | None = None, epsilon: float = 0
    ) -> None:
        self.network = network
        self.rng = rng
        self.epsilon = epsilon
        self.history: deque[NDArray[np.uint8]] = deque(maxlen=HISTORY_LENGTH)
        self.transitions: list[Transition] = []
        self.decision_count = 0
        self._previous: tuple[Observation, int, float] | None = None

    def act(self, frame: Frame, _scene: Scene, _frame_age_ms: float, held: bool) -> bool:
        previous = self._previous
        if previous is not None:
            elapsed = frame.presented_ms - previous[2]
            if elapsed < DECISION_MS:
                return held
            if elapsed > MAX_INTERVAL_MS or held != bool(previous[1]):
                self.history.clear()
                previous = None
        gray = cv2.cvtColor(frame.pixels, cv2.COLOR_BGR2GRAY)
        pixels = cv2.resize(gray, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        if not self.history:
            self.history.extend([pixels] * (HISTORY_LENGTH - 1))
        self.history.append(pixels)
        observation = Observation(np.stack(self.history), held)

        if self.rng is not None and previous is not None:
            old_state, old_action, timestamp = previous
            elapsed = frame.presented_ms - timestamp
            self.transitions.append(
                Transition(
                    old_state, old_action, elapsed / 1000, observation,
                    GAMMA ** (elapsed / DECISION_MS), elapsed,
                )
            )
        if self.rng is not None and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(2))
        else:
            with torch.inference_mode():
                action = int(self.network(*observation_tensors([observation])).argmax(dim=1).item())
        self._previous = observation, action, frame.presented_ms
        self.decision_count += 1
        return bool(action)

    def finish(self, outcome: str) -> None:
        if self.rng is None or self._previous is None or outcome not in TERMINAL_REWARD:
            return
        state, action, _ = self._previous
        self.transitions.append(Transition(state, action, TERMINAL_REWARD[outcome], state, 0, 0))
        self._previous = None


class Trainer:
    def __init__(self, seed: int) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork().eval()
        self.target = QNetwork().eval()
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
                target = rewards + discounts * self.target(*following).amax(dim=1)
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
        torch.save({"format": 1, "state_dict": network.state_dict()}, file)


def load_checkpoint(path: Path) -> QNetwork:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != 1:
            raise RuntimeError("Unsupported Dashbot checkpoint format.")
        network = QNetwork()
        network.load_state_dict(payload["state_dict"])
        return network.requires_grad_(False).eval()
    except (ValueError, KeyError, TypeError, UnpicklingError) as error:
        raise RuntimeError(f"Could not load Dashbot checkpoint {path}.") from error

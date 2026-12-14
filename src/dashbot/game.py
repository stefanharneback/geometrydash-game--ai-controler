from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

VIEWPORT = {"width": 640, "height": 360}


@dataclass(frozen=True, slots=True)
class Frame:
    pixels: NDArray[np.uint8]
    presented_ms: float


class ObservationUnavailable(RuntimeError):
    """The game adapter cannot supply another usable frame."""


class Game(Protocol):
    async def reset(self) -> None: ...

    async def observe(self) -> Frame: ...

    async def set_jump(self, held: bool) -> None: ...

    def now_ms(self) -> float: ...

from dashbot.vision import Scene


class ReactivePlayer:
    def __init__(self) -> None:
        self._previous_gap: tuple[int, float] | None = None

    def choose_jump(self, scene: Scene, presented_ms: float, frame_age_ms: float) -> bool:
        gap = scene.obstacle_gap
        if scene.player is None or not scene.grounded or gap is None:
            self._previous_gap = None
            return False

        lead = scene.player.width * 1.5
        if self._previous_gap is not None:
            previous_gap, previous_ms = self._previous_gap
            interval = presented_ms - previous_ms
            if 0 < interval <= 150 and gap < previous_gap:
                # Project the closing gap through image delivery and key dispatch.
                speed = (previous_gap - gap) / interval
                dispatch_ms = 35 + min(60, max(0, frame_age_ms))
                lead = min(
                    scene.player.width * 1.8,
                    max(scene.player.width * 1.25, scene.player.width + speed * dispatch_ms),
                )
        self._previous_gap = (gap, presented_ms)
        return gap <= lead

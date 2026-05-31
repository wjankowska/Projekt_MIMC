"""Rozpoznawanie stanu neutralnego (idle)."""

from __future__ import annotations

from enum import Enum

from src.detection.jump import JumpSignal
from src.detection.movement import MoveAction


class PlayerMode(str, Enum):
    IDLE = "idle"
    ACTIVE = "active"


class IdleDetector:
    """Gracz jest idle gdy brak ruchu/skoku przez N kolejnych klatek."""

    def __init__(self, hold_frames: int = 8) -> None:
        self.hold_frames = hold_frames
        self._counter = 0
        self._mode = PlayerMode.IDLE

    @property
    def mode(self) -> PlayerMode:
        return self._mode

    def update(
        self,
        move: MoveAction | None = None,
        jump: JumpSignal | None = None,
        bonus_active: bool = False,
    ) -> PlayerMode:
        active = (
            (move is not None and move != MoveAction.IDLE)
            or (jump is not None and jump != JumpSignal.NONE)
            or bonus_active
        )

        if active:
            self._counter = 0
            self._mode = PlayerMode.ACTIVE
        else:
            self._counter += 1
            if self._counter >= self.hold_frames:
                self._mode = PlayerMode.IDLE

        return self._mode

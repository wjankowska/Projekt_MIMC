"""Detekcja ruchu lewo/prawo na podstawie przechylenia głowy"""

from __future__ import annotations

from enum import Enum

import numpy as np

from src.utils import LEFT_CHEEK, RIGHT_CHEEK


class MoveAction(str, Enum):
    IDLE = "idle"
    LEFT = "left"
    RIGHT = "right"


class MovementDetector:
    """
    Przechylenie głowy w bok (ucho w stronę ramienia).
    Kąt linii między policzkami: =0° w pozie neutralnym.
    """

    def __init__(self, tilt_threshold_deg: float = 12.0, debounce_frames: int = 3) -> None:
        self.tilt_threshold = tilt_threshold_deg
        self.debounce_frames = debounce_frames
        self._pending: MoveAction = MoveAction.IDLE
        self._pending_count = 0
        self._stable: MoveAction = MoveAction.IDLE
        self._last_roll = 0.0
        self._baseline_roll = 0.0

    def _head_roll_deg(self, landmarks: np.ndarray) -> float:
        """Kąt nachylenia linii lewy–prawy policzek w stopniach."""
        left = landmarks[LEFT_CHEEK]
        right = landmarks[RIGHT_CHEEK]
        dx = float(right[0] - left[0])
        dy = float(right[1] - left[1])
        if abs(dx) < 1e-6:
            return 0.0

        return float(np.degrees(np.arctan2(dy, dx)))

    def calibrate_neutral(self, landmarks: np.ndarray) -> None:
        """Ustawiamy bieżącą pozę jako neutralną (klawisz M w main.py)."""
        self._baseline_roll = self._head_roll_deg(landmarks)

    def detect(self, landmarks: np.ndarray) -> MoveAction:
        roll = self._head_roll_deg(landmarks) - self._baseline_roll
        self._last_roll = roll

        if roll > self.tilt_threshold:
            raw = MoveAction.LEFT
        elif roll < -self.tilt_threshold:
            raw = MoveAction.RIGHT
        else:
            raw = MoveAction.IDLE

        if raw == self._pending:
            self._pending_count += 1
        else:
            self._pending = raw
            self._pending_count = 1

        if self._pending_count >= self.debounce_frames:
            self._stable = raw

        return self._stable

    @property
    def roll_degrees(self) -> float:
        return self._last_roll

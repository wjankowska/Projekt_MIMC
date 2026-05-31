"""Detekcja skoku: otwarcie ust, mrugnięcie lub uniesienie brwi."""

from __future__ import annotations

import time
from enum import Enum

import numpy as np

from src.utils import (
    LEFT_EYE,
    LEFT_EYEBROW,
    MOUTH,
    RIGHT_EYE,
    RIGHT_EYEBROW,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)


class JumpSignal(str, Enum):
    NONE = "none"
    MOUTH = "mouth"
    BLINK = "blink"
    EYEBROW = "eyebrow"


class JumpDetector:
    def __init__(
        self,
        mouth_threshold: float = 0.55,
        blink_ear: float = 0.18,
        eyebrow_raise: float = 0.025,
        cooldown_ms: int = 400,
    ) -> None:
        self.mouth_threshold = mouth_threshold
        self.blink_ear = blink_ear
        self.eyebrow_raise = eyebrow_raise
        self.cooldown_ms = cooldown_ms
        self._last_jump_time = 0.0
        self._baseline_eyebrow: float | None = None
        self._last_signal = JumpSignal.NONE

    def _eyebrow_gap(self, landmarks: np.ndarray) -> float:
        left_y = landmarks[LEFT_EYEBROW, 1].mean()
        right_y = landmarks[RIGHT_EYEBROW, 1].mean()
        eye_y = (landmarks[LEFT_EYE[1], 1] + landmarks[RIGHT_EYE[1], 1]) / 2
        return float(eye_y - (left_y + right_y) / 2)

    def calibrate_neutral(self, landmarks: np.ndarray) -> None:
        self._baseline_eyebrow = self._eyebrow_gap(landmarks)

    def detect(self, landmarks: np.ndarray) -> JumpSignal:
        now = time.time() * 1000
        if now - self._last_jump_time < self.cooldown_ms:
            self._last_signal = JumpSignal.NONE
            return JumpSignal.NONE

        mar = mouth_aspect_ratio(landmarks, MOUTH)
        ear_l = eye_aspect_ratio(landmarks, LEFT_EYE)
        ear_r = eye_aspect_ratio(landmarks, RIGHT_EYE)
        ear = min(ear_l, ear_r)

        if mar >= self.mouth_threshold:
            self._last_jump_time = now
            self._last_signal = JumpSignal.MOUTH
            return JumpSignal.MOUTH

        if ear < self.blink_ear:
            self._last_jump_time = now
            self._last_signal = JumpSignal.BLINK
            return JumpSignal.BLINK

        if self._baseline_eyebrow is not None:
            gap = self._eyebrow_gap(landmarks)
            if gap - self._baseline_eyebrow >= self.eyebrow_raise:
                self._last_jump_time = now
                self._last_signal = JumpSignal.EYEBROW
                return JumpSignal.EYEBROW

        self._last_signal = JumpSignal.NONE
        return JumpSignal.NONE

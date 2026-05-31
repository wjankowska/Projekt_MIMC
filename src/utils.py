"""Wspólne narzędzia geometryczne i konfiguracja."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Brak pliku konfiguracji: {config_path}")
    with config_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def euclidean(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def eye_aspect_ratio(landmarks: np.ndarray, indices: list[int]) -> float:
    """ wykrywanie mrugnięcia."""
    p = landmarks[indices]
    vertical = euclidean(p[1], p[5]) + euclidean(p[2], p[4])
    horizontal = euclidean(p[0], p[3])
    if horizontal < 1e-6:
        return 0.0
    return vertical / (2.0 * horizontal)


def mouth_aspect_ratio(landmarks: np.ndarray, indices: list[int]) -> float:
    """otwarcie ust."""
    p = landmarks[indices]
    vertical = euclidean(p[2], p[6]) + euclidean(p[3], p[5])
    horizontal = euclidean(p[0], p[4])
    if horizontal < 1e-6:
        return 0.0
    return vertical / (2.0 * horizontal)


# Indeksy MediaPipe Face Mesh 
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 39, 181, 0, 17, 269, 405]
LEFT_EYEBROW = [70, 63, 105, 66, 107]
RIGHT_EYEBROW = [300, 293, 334, 296, 336]
NOSE_TIP = 1
CHIN = 152
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

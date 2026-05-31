"""Ekstrakcja cech z landmarków MediaPipe do klasyfikatora bonusu."""

from __future__ import annotations

import numpy as np

from src.utils import (
    LEFT_EYE,
    LEFT_EYEBROW,
    MOUTH,
    NOSE_TIP,
    RIGHT_EYE,
    RIGHT_EYEBROW,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)


def extract_landmark_features(
    landmarks_norm: np.ndarray,
    landmarks_px: np.ndarray,
) -> np.ndarray:

    lm_n = landmarks_norm
    lm_p = landmarks_px
    nose = lm_n[NOSE_TIP, :2]

    coords = lm_n[:, :2] - nose
    scale = float(np.linalg.norm(lm_n[:, :2].max(axis=0) - lm_n[:, :2].min(axis=0)))
    if scale < 1e-6:
        scale = 1.0
    coords = coords / scale

    key_indices = sorted(
        set(LEFT_EYE + RIGHT_EYE + MOUTH + LEFT_EYEBROW + RIGHT_EYEBROW)
    )
    flat_coords = coords[key_indices].flatten()

    mar = mouth_aspect_ratio(lm_p, MOUTH)
    ear_l = eye_aspect_ratio(lm_p, LEFT_EYE)
    ear_r = eye_aspect_ratio(lm_p, RIGHT_EYE)

    left_open = lm_p[LEFT_EYE[2], 1] - lm_p[LEFT_EYE[4], 1]
    right_open = lm_p[RIGHT_EYE[2], 1] - lm_p[RIGHT_EYE[4], 1]
    asym_eye = float(left_open - right_open)
    asym_mouth = float(lm_p[61, 0] - lm_p[291, 0])

    extra = np.array([mar, ear_l, ear_r, asym_eye, asym_mouth], dtype=np.float32)
    return np.concatenate([flat_coords.astype(np.float32), extra])

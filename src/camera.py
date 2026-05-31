"""Otwieranie kamery na Windows """

from __future__ import annotations

import sys
from typing import Optional

import cv2


def open_camera(
    index: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> tuple[cv2.VideoCapture, int, str]:

    backends: list[tuple[int, str]] = []
    if sys.platform == "win32":
        backends = [
            (cv2.CAP_DSHOW, "DSHOW"),
            (cv2.CAP_MSMF, "MSMF"),
            (cv2.CAP_ANY, "ANY"),
        ]
    else:
        backends = [(cv2.CAP_ANY, "ANY")]

    indices = [index]
    for alt in (0, 1, 2):
        if alt not in indices:
            indices.append(alt)

    for idx in indices:
        for api, name in backends:
            cap = cv2.VideoCapture(idx, api)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, idx, name
            cap.release()

    cap = cv2.VideoCapture(index)
    return cap, index, "default"


def make_no_camera_frame(width: int = 640, height: int = 480, message: str = "") -> "cv2.Mat":
    import numpy as np

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    lines = [
        "Brak obrazu z kamery",
        message or "Sprawdz uprawnienia Windows (Ustawienia -> Kamera)"]
    y = 40
    for line in lines:
        cv2.putText(
            frame,
            line[:70],
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )
        y += 32
    return frame

"""Overlay informacyjny wizualizacja akcji na podglądzie kamery."""

from __future__ import annotations

import cv2
import numpy as np

from src.detection.face_tracker import FaceState


def _color_bgr(name: str) -> tuple[int, int, int]:
    colors = {
        "idle": (180, 180, 180),
        "left": (0, 200, 255),
        "right": (255, 150, 0),
        "jump": (0, 255, 120),
        "bonus": (255, 0, 255),
        "warn": (0, 0, 255),
        "ok": (0, 255, 0),
    }
    return colors.get(name, (255, 255, 255))


def draw_overlay(
    frame: np.ndarray,
    faces: list[FaceState],
    status: dict,
    fps: float,
    show_landmarks: bool = True,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # Panel statusu
    panel_h = 140
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)

    y = 28
    line_h = 26

    def text(line: str, color=(255, 255, 255)) -> None:
        nonlocal y
        cv2.putText(
            out,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
        y += line_h

    text(f"FPS: {fps:.1f}", _color_bgr("ok"))
    roll = status.get("head_roll_deg")
    roll_txt = f" | kat={roll:.1f}" if roll is not None else ""
    text(
        f"Gracz RUCH: {status.get('move_action', 'brak twarzy')} | "
        f"tryb: {status.get('move_mode', '-')}{roll_txt}",
        _color_bgr(status.get("move_action", "idle")),
    )
    text(
        f"Gracz SKOK: {status.get('jump_signal', 'brak twarzy')} | "
        f"tryb: {status.get('action_mode', '-')}",
        _color_bgr("jump" if status.get("jump_signal") not in (None, "none") else "idle"),
    )
    bonus = status.get("bonus_label", "neutral")
    conf = status.get("bonus_confidence", 0.0)
    text(
        f"BONUS (ML): {bonus} ({conf:.0%})",
        _color_bgr("bonus" if bonus != "neutral" else "idle"),
    )
    latency = status.get("latency_ms", 0)
    lat_color = _color_bgr("ok" if latency < 200 else "warn")
    text(f"Opoznienie petli: {latency:.0f} ms", lat_color)

    # Ramki twarzy
    labels = status.get("face_labels", [])
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox
        label = labels[i] if i < len(labels) else f"Twarz {i}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out,
            label,
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
        if show_landmarks:
            for pt in face.landmarks[::18]:
                cv2.circle(out, (int(pt[0]), int(pt[1])), 1, (0, 200, 255), -1)

    # Aktywne klawisze
    keys_active = status.get("keys_active", [])
    if keys_active:
        cv2.putText(
            out,
            "Klawisze: " + ", ".join(keys_active),
            (12, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

    hint = "Q=wyjscie | C=kalibracja neutralna (gracz skok)"
    cv2.putText(
        out,
        hint,
        (12, h - 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
    )
    return out

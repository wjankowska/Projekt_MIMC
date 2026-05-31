"""Śledzenie twarzy: legacy Face Mesh  lub Face Landmarker"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np

# Oficjalny model Tasks (float16, ~3.6 MB)
_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def _ensure_landmarker_model(model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return
    print(f"Pobieranie modelu Face Landmarker do: {model_path}")
    tmp = model_path.with_suffix(".tmp")
    urllib.request.urlretrieve(_FACE_LANDMARKER_URL, tmp)  # noqa: S310 — stały URL Google
    tmp.replace(model_path)


def _landmarks_to_arrays(
    face_lm: Any, w: int, h: int
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.array([(lm.x * w, lm.y * h) for lm in face_lm], dtype=np.float32)
    norm = np.array([(lm.x, lm.y, lm.z) for lm in face_lm], dtype=np.float32)
    return pts, norm


@dataclass
class FaceState:
    """Stan jednej wykrytej twarzy."""

    landmarks: np.ndarray  # (N, 2) w pikselach
    landmarks_norm: np.ndarray  # (N, 3) znormalizowane
    bbox: tuple[int, int, int, int]
    present: bool = True


@dataclass
class FaceTracker:
    """Wykrywanie wielu twarzy (max 2 graczy)."""

    max_faces: int = 2
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.6
    model_path: Optional[Path] = None
    _backend: str = field(init=False, repr=False)
    _face_mesh: Any = field(init=False, repr=False, default=None)
    _landmarker: Any = field(init=False, repr=False, default=None)
    _video_ts_ms: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        has_legacy = hasattr(mp, "solutions") and hasattr(
            getattr(mp, "solutions", None), "face_mesh"
        )
        if has_legacy:
            self._backend = "legacy"
            fm = mp.solutions.face_mesh
            self._face_mesh = fm.FaceMesh(
                max_num_faces=self.max_faces,
                refine_landmarks=True,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._landmarker = None
            return

        self._backend = "tasks"
        from mediapipe.tasks.python.core import base_options as base_options_lib
        from mediapipe.tasks.python.vision.core import (
            vision_task_running_mode as running_mode_lib,
        )
        from mediapipe.tasks.python.vision.face_landmarker import (
            FaceLandmarker,
            FaceLandmarkerOptions,
        )

        root = Path(__file__).resolve().parents[2]
        path = self.model_path or (root / "data" / "models" / "face_landmarker.task")
        _ensure_landmarker_model(path)

        base_options = base_options_lib.BaseOptions(model_asset_path=str(path))
        options = FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode_lib.VisionTaskRunningMode.VIDEO,
            num_faces=self.max_faces,
            min_face_detection_confidence=self.min_detection_confidence,
            min_face_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._face_mesh = None
        self._video_ts_ms = 0

    def process(self, frame_bgr: np.ndarray) -> list[FaceState]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        faces: list[FaceState] = []

        if self._backend == "legacy":
            assert self._face_mesh is not None
            result = self._face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                return faces
            for face_lm in result.multi_face_landmarks:
                pts, norm = _landmarks_to_arrays(face_lm.landmark, w, h)
                bbox = self._bbox_from_pts(pts, w, h)
                faces.append(FaceState(landmarks=pts, landmarks_norm=norm, bbox=bbox))
        else:
            assert self._landmarker is not None
            self._video_ts_ms += 33
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, self._video_ts_ms)
            if not result.face_landmarks:
                return faces
            for face_lm in result.face_landmarks:
                pts, norm = _landmarks_to_arrays(face_lm, w, h)
                bbox = self._bbox_from_pts(pts, w, h)
                faces.append(FaceState(landmarks=pts, landmarks_norm=norm, bbox=bbox))

        faces.sort(key=lambda f: f.landmarks[:, 0].mean())
        return faces

    @staticmethod
    def _bbox_from_pts(pts: np.ndarray, w: int, h: int) -> tuple[int, int, int, int]:
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        pad = 20
        return (
            max(0, int(x_min) - pad),
            max(0, int(y_min) - pad),
            min(w, int(x_max) + pad),
            min(h, int(y_max) + pad),
        )

    def close(self) -> None:
        if self._face_mesh is not None:
            self._face_mesh.close()
        if self._landmarker is not None:
            self._landmarker.close()

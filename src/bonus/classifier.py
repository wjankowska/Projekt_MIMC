"""Klasyfikator ML gestów bonusowych """

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.bonus.features import extract_landmark_features


class BonusClassifier:
    def __init__(
        self,
        model_path: str | Path,
        class_names: list[str],
        min_confidence: float = 0.75,
        backend: str = "mlp",
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names = class_names
        self.min_confidence = min_confidence
        self.backend = backend
        self._pipeline: Pipeline | None = None
        self._neutral_index = self._index("neutral")

        if self.model_path.is_file():
            self.load()

    def _index(self, name: str) -> int:
        try:
            return self.class_names.index(name)
        except ValueError:
            return -1

    def load(self) -> None:
        self._pipeline = joblib.load(self.model_path)

    def save(self) -> None:
        if self._pipeline is None:
            raise RuntimeError("Brak wytrenowanego modelu")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, self.model_path)

    @property
    def is_ready(self) -> bool:
        return self._pipeline is not None

    def build_pipeline(self) -> Pipeline:
        if self.backend == "svm":
            clf = SVC(kernel="rbf", probability=True, class_weight="balanced")
        else:
            clf = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=500,
                early_stopping=True,
                random_state=42,
            )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    def predict(
        self, landmarks_norm: np.ndarray, landmarks_px: np.ndarray
    ) -> tuple[str, float]:
        if not self.is_ready:
            return "neutral", 0.0

        features = extract_landmark_features(landmarks_norm, landmarks_px).reshape(
            1, -1
        )
        proba = self._pipeline.predict_proba(features)[0]
        clf_step = self._pipeline.named_steps["clf"]
        class_order = np.asarray(clf_step.classes_)
        idx = int(np.argmax(proba))
        class_idx = int(class_order[idx])
        conf = float(proba[idx])
        label = self.class_names[class_idx]

        if label == "neutral" or conf < self.min_confidence:
            return "neutral", conf
        return label, conf

    def is_bonus_gesture(
        self, landmarks_norm: np.ndarray, landmarks_px: np.ndarray
    ) -> tuple[bool, str, float]:
        label, conf = self.predict(landmarks_norm, landmarks_px)
        if label == "neutral":
            return False, label, conf
        return True, label, conf

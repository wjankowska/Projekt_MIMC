#!/usr/bin/env python3
"""
Zbieranie próbek do datasetu gestów bonusowych.
Klawisze 0-3 = etykieta klasy (zgodnie z kolejnością w config bonus.classes),
SPACJA = zapis próbki, Q = koniec.

Wymagane min. 50 próbek na klasę przed treningiem.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bonus.features import extract_landmark_features
from src.detection.face_tracker import FaceTracker
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=_ROOT / "config.yaml")
    parser.add_argument(
        "--out",
        type=Path,
        default=_ROOT / "data" / "dataset" / "bonus_samples.npz",
        help="Plik .npz z features i etykietami",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    classes = list(cfg["bonus"]["classes"])
    cam = cfg["camera"]

    cap = cv2.VideoCapture(cam["index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    tracker = FaceTracker(max_faces=1)

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    print("Klasy:", {i: c for i, c in enumerate(classes)})
    print("0-3 = wybór klasy, SPACJA = zapis, Q = wyjście")

    current_label = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            faces = tracker.process(frame)
            hint = f"Klasa: {current_label} ({classes[current_label]}) | probek: {len(labels_list)}"
            cv2.putText(
                frame,
                hint,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            if faces:
                f = faces[0]
                feat = extract_landmark_features(f.landmarks_norm, f.landmarks)
                for pt in f.landmarks[::20]:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 200, 255), -1)
            else:
                feat = None

            cv2.imshow("Collect bonus samples", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("0") <= key <= ord("9"):
                idx = key - ord("0")
                if idx < len(classes):
                    current_label = idx
            if key == ord(" ") and feat is not None:
                features_list.append(feat)
                labels_list.append(current_label)
                print(f"Zapisano próbkę #{len(features_list)} -> {classes[current_label]}")

    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    if not features_list:
        print("Brak próbek — nic nie zapisano.")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    X = np.stack(features_list, axis=0)
    y = np.array(labels_list, dtype=np.int64)
    np.savez_compressed(args.out, X=X, y=y, class_names=np.array(classes))
    meta = {
        "path": str(args.out),
        "n_samples": int(len(y)),
        "per_class": {classes[i]: int((y == i).sum()) for i in range(len(classes))},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with (args.out.with_suffix(".json")).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Zapisano:", args.out, meta)


if __name__ == "__main__":
    main()


"""
Trening klasyfikatora bonusu + walidacja (accuracy, raport JSON).
Uruchom po zebraniu datasetu: python scripts/train_bonus.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bonus.classifier import BonusClassifier
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=_ROOT / "config.yaml")
    parser.add_argument(
        "--data",
        type=Path,
        default=_ROOT / "data" / "dataset" / "bonus_samples.npz",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--backend", choices=("mlp", "svm"), default="mlp")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bonus_cfg = cfg["bonus"]
    classes = list(bonus_cfg["classes"])
    model_path = _ROOT / bonus_cfg["model_path"]

    if not args.data.is_file():
        raise SystemExit(f"Brak pliku datasetu: {args.data} — uruchom collect_bonus_samples.py")

    data = np.load(args.data, allow_pickle=True)
    X, y = data["X"], data["y"]
    class_names = list(data["class_names"]) if "class_names" in data else classes

    for i, name in enumerate(class_names):
        n = int((y == i).sum())
        if n < 50:
            print(f"UWAGA: klasa '{name}' ma tylko {n} próbek (wymagane min. 50).")

    counts = np.bincount(y, minlength=len(class_names))
    stratify = y if int(counts.min()) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=stratify
    )

    clf = BonusClassifier(
        model_path=model_path,
        class_names=list(class_names),
        min_confidence=float(bonus_cfg["min_confidence"]),
        backend=args.backend,
    )
    pipe = clf.build_pipeline()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=list(class_names), digits=4, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    print("Accuracy (hold-out):", f"{acc:.4f}")
    print(report)

    clf._pipeline = pipe
    clf.save()

    out_report = model_path.with_name("validation_report.json")
    payload = {
        "accuracy": float(acc),
        "test_size": args.test_size,
        "n_total": int(len(y)),
        "backend": args.backend,
        "classification_report_text": report,
        "confusion_matrix": cm,
        "class_names": list(class_names),
    }
    with out_report.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print("Model zapisany:", model_path)
    print("Raport walidacji:", out_report)


if __name__ == "__main__":
    main()

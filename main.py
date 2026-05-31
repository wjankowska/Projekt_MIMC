"""
Główna aplikacja: kamera → MediaPipe → detekcja → klawiatura → overlay.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2


_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from typing import Optional

from src.bonus.classifier import BonusClassifier
from src.camera import make_no_camera_frame, open_camera
from src.control.keyboard import KeyboardController
from src.detection.face_tracker import FaceTracker
from src.detection.idle import IdleDetector
from src.detection.jump import JumpDetector, JumpSignal
from src.detection.movement import MoveAction, MovementDetector
from src.ui.overlay import draw_overlay
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Sterowanie Blobby Volley przez mimikę")
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "config.yaml",
        help="Ścieżka do config.yaml",
    )
    parser.add_argument(
        "--no-bonus",
        action="store_true",
        help="Wyłącz bonus (ML) — tylko ruch i skok, bez klawisza special",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    cam_cfg = cfg["camera"]
    keys_cfg = cfg["keys"]
    players = cfg["players"]
    th = cfg["thresholds"]
    bonus_cfg = cfg["bonus"]
    overlay_cfg = cfg["overlay"]

    cam_index = int(cam_cfg["index"])
    cam_w = int(cam_cfg["width"])
    cam_h = int(cam_cfg["height"])
    cam_fps = int(cam_cfg["fps"])

    cap, used_index, backend = open_camera(cam_index, cam_w, cam_h, cam_fps)
    camera_ok = cap.isOpened()
    if camera_ok:
        ok_probe, _ = cap.read()
        camera_ok = bool(ok_probe)
    if camera_ok:
        print(f"Kamera OK: index={used_index}, backend={backend}")
    else:
        print("UWAGA: Nie mozna odczytac kamery — okno i tak sie pojawi z komunikatem." )

    window_name = "Blobby Face Control"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(cam_w, 960), min(cam_h, 540))

    tracker = FaceTracker(max_faces=2)
    move_idx = int(players["movement_face_index"])
    action_idx = int(players["action_face_index"])

    move_det = MovementDetector(
        tilt_threshold_deg=float(th["head_tilt_deg"]),
        debounce_frames=int(th["debounce_frames"]),
    )
    jump_det = JumpDetector(
        mouth_threshold=float(th["mouth_open_ratio"]),
        blink_ear=float(th["blink_ear"]),
        eyebrow_raise=float(th["eyebrow_raise"]),
        cooldown_ms=int(th["cooldown_jump_ms"]),
    )
    idle_move = IdleDetector(hold_frames=int(th["idle_hold_frames"]))
    idle_action = IdleDetector(hold_frames=int(th["idle_hold_frames"]))

    bonus_on = bool(bonus_cfg.get("enabled", True)) and not args.no_bonus
    bonus: Optional[BonusClassifier] = None
    if bonus_on:
        bonus = BonusClassifier(
            model_path=_ROOT / bonus_cfg["model_path"],
            class_names=list(bonus_cfg["classes"]),
            min_confidence=float(bonus_cfg["min_confidence"]),
        )
    kb = KeyboardController(
        keys_cfg,
        special_cooldown_ms=int(th["cooldown_special_ms"]),
    )

    fps_smooth = 0.0
    last_t = time.perf_counter()

    print("Sterowanie Blobby Volley — uruchomiono.")
    if not bonus_on:
        print("Bonus (ML): wyłączony — tylko ruch i skok.")
    print("Okno musi być aktywne; w grze ustaw te same klawisze co w config.yaml.")
    print("Q — wyjście | C — kalibracja skoku | M — kalibracja neutralnej głowy (ruch)")
    print(f"Szukaj okna: '{window_name}' (moze byc za innymi oknami — Alt+Tab).")

    boot = make_no_camera_frame(640, 480, "Ladowanie kamery...")
    cv2.imshow(window_name, boot)
    cv2.waitKey(1)

    try:
        while True:
            try:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    frame = make_no_camera_frame(
                        min(cam_w, 640),
                        min(cam_h, 480),
                        f"index={cam_index}, backend={backend}",
                    )
                    faces = []
                else:
                    faces = tracker.process(frame)

                move_action = MoveAction.IDLE
                jump_signal = JumpSignal.NONE
                if not bonus_on:
                    bonus_label = "wylaczony"
                elif bonus is not None and bonus.is_ready:
                    bonus_label = "neutral"
                else:
                    bonus_label = "brak_modelu"
                bonus_conf = 0.0
                bonus_triggered = False
                keys_active: list[str] = []

                face_move = faces[move_idx] if len(faces) > move_idx else None
                face_action = faces[action_idx] if len(faces) > action_idx else None

                invert_move = bool(th.get("invert_movement", False))

                if face_move is not None:
                    move_action = move_det.detect(face_move.landmarks)
                    if invert_move:
                        if move_action == MoveAction.LEFT:
                            move_action = MoveAction.RIGHT
                        elif move_action == MoveAction.RIGHT:
                            move_action = MoveAction.LEFT
                    if move_action == MoveAction.LEFT:
                        kb.set_movement("left")
                        keys_active.append(keys_cfg["left"])
                    elif move_action == MoveAction.RIGHT:
                        kb.set_movement("right")
                        keys_active.append(keys_cfg["right"])
                    else:
                        kb.set_movement("idle")

                else:
                    kb.set_movement("idle")

                if face_action is not None:
                    jump_signal = jump_det.detect(face_action.landmarks)
                    if jump_signal != JumpSignal.NONE:
                        kb.tap_jump()
                        keys_active.append(keys_cfg["jump"])

                    if bonus is not None and bonus.is_ready:
                        is_b, bonus_label, bonus_conf = bonus.is_bonus_gesture(
                            face_action.landmarks_norm,
                            face_action.landmarks,
                        )
                        if is_b:
                            bonus_triggered = kb.tap_special(
                                cooldown_ms=int(th["cooldown_special_ms"])
                            )
                            if bonus_triggered:
                                keys_active.append(keys_cfg["special"])

                idle_move.update(move=move_action, jump=None, bonus_active=False)
                idle_action.update(
                    move=None,
                    jump=jump_signal,
                    bonus_active=bonus_triggered,
                )

                t1 = time.perf_counter()
                latency_ms = (t1 - t0) * 1000.0
                dt = t1 - last_t
                last_t = t1
                if dt > 1e-6:
                    fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt)

                face_labels = []
                for i in range(len(faces)):
                    tags = []
                    if i == move_idx:
                        tags.append("RUCH")
                    if i == action_idx:
                        tags.append("SKOK+BONUS")
                    face_labels.append(" + ".join(tags) if tags else f"Gracz {i + 1}")

                status = {
                    "move_action": move_action.value if face_move else "brak twarzy",
                    "head_roll_deg": move_det.roll_degrees if face_move else None,
                    "move_mode": idle_move.mode.value,
                    "jump_signal": jump_signal.value if face_action else "brak twarzy",
                    "action_mode": idle_action.mode.value,
                    "bonus_label": bonus_label,
                    "bonus_confidence": bonus_conf,
                    "latency_ms": latency_ms,
                    "face_labels": face_labels,
                    "keys_active": keys_active,
                }

                vis = draw_overlay(
                    frame,
                    faces,
                    status,
                    fps_smooth,
                    show_landmarks=bool(overlay_cfg.get("show_landmarks", True)),
                )
                cv2.imshow(window_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    break
                if key in (ord("c"), ord("C")) and face_action is not None:
                    jump_det.calibrate_neutral(face_action.landmarks)
                    print("Kalibracja neutralnej pozycji brwi (gracz skok).")
                if key in (ord("m"), ord("M")) and face_move is not None:
                    move_det.calibrate_neutral(face_move.landmarks)
                    print("Kalibracja neutralnej głowy (gracz ruch).")

            except Exception as exc:  # noqa: BLE001 — stabilność przez cały mecz
                print(f"[WARN] Klatka pominięta: {exc}")
                kb.set_movement("idle")
                time.sleep(0.02)

    finally:
        kb.release_all()
        tracker.close()
        cap.release()
        cv2.destroyWindow(window_name)


if __name__ == "__main__":
    main()

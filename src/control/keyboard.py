"""Symulacja naciśnięć klawiszy (pynput) dla Blobby Online."""

from __future__ import annotations

import time
from pynput.keyboard import Controller, Key

# Mapowanie nazw z config.yaml na klawisze pynput
_KEY_MAP = {
    "left": Key.left,
    "right": Key.right,
    "up": Key.up,
    "down": Key.down,
    "space": Key.space,
    "shift": Key.shift,
    "ctrl": Key.ctrl,
    "alt": Key.alt,
}


def _resolve_key(name: str):
    key = name.lower().strip()
    if key in _KEY_MAP:
        return _KEY_MAP[key]
    if len(key) == 1:
        return key
    raise ValueError(f"Nieznany klawisz: {name}")


class KeyboardController:
    """Trzyma klawisze ruchu, pulsuje skok i bonus."""

    def __init__(
        self,
        keys_config: dict[str, str],
        special_cooldown_ms: int = 1500,
    ) -> None:
        self._kb = Controller()
        self._keys = {k: _resolve_key(v) for k, v in keys_config.items()}
        self._held: set = set()
        self._last_special = 0.0
        self._special_cooldown_ms = special_cooldown_ms

    def set_movement(self, direction: str) -> None:
        """direction: 'left' | 'right' | 'idle'."""
        target = set()
        if direction == "left":
            target.add("left")
        elif direction == "right":
            target.add("right")

        for name in ("left", "right"):
            key = self._keys[name]
            if name in target and name not in self._held:
                self._kb.press(key)
                self._held.add(name)
            elif name not in target and name in self._held:
                self._kb.release(key)
                self._held.discard(name)

    def tap_jump(self) -> None:
        key = self._keys["jump"]
        self._kb.press(key)
        time.sleep(0.03)
        self._kb.release(key)

    def tap_special(self, cooldown_ms: int = 1500) -> bool:
        now = time.time() * 1000
        if now - self._last_special < cooldown_ms:
            return False
        key = self._keys["special"]
        self._kb.press(key)
        time.sleep(0.05)
        self._kb.release(key)
        self._last_special = now
        return True

    def release_all(self) -> None:
        for name in list(self._held):
            self._kb.release(self._keys[name])
        self._held.clear()

# Raport projektu: sterowanie Blobby Volley (mimika + ML)

## 1. Cel
Interfejs steruje postacią w grze [Blobby Online](https://www.blobby-online.com/) poprzez analizę obrazu z kamery w czasie rzeczywistym. Dwóch graczy steruje jednym „Blobbem”: jeden odpowiada za ruch w poziomie, drugi za skok i aktywację bonusu.

## 2. Biblioteka CV (wymóg MediaPipe)
Użyto **MediaPipe Face Mesh** (`mediapipe.solutions.face_mesh`) do lokalizacji 468 landmarków twarzy. Zapewnia to stabilne śledzenie w wideo przy niskim opóźnieniu i spełnia wymaganie projektu. Alternatywy (np. OpenCV Haar, dlib) można opisać w raporcie jako gorsze pod kątem gęstości punktów lub integracji z gestami mimicznych.

## 3. Akcje podstawowe (nie bonus)
| Akcja | Sygnał | Implementacja |
|--------|--------|----------------|
| Lewo / prawo | Przechylenie głowy | Kąt roll z wektorów policzków + nos/broda (`src/detection/movement.py`) |
| Skok | Otwarcie ust / mrugnięcie / uniesienie brwi | MAR, EAR, odległość brwi (`src/detection/jump.py`) |
| Idle | Brak ruchu i skoku przez N klatek | `IdleDetector` (`src/detection/idle.py`) |

**Opóźnienie:** mierzone w pętli jako `latency_ms` na overlay; docelowo &lt; 200 ms przy rozdzielczości i FPS z `config.yaml`.

## 4. Bonus (wymóg ML, nie reguły if/else)
- **Cechy:** wektor znormalizowanych współrzędnych wybranych landmarków + MAR/EAR/asymetria (`src/bonus/features.py`).
- **Klasyfikator:** MLP lub SVM z `sklearn` w `Pipeline(StandardScaler → klasyfikator)` (`src/bonus/classifier.py`). Decyzja na podstawie `predict_proba`, próg pewności w `config.yaml`.
- **Dataset:** zbierany skryptem `scripts/collect_bonus_samples.py` (min. **50 próbek na klasę**). Zapis: `data/dataset/bonus_samples.npz` + metadane JSON.
- **Walidacja:** `scripts/train_bonus.py` — hold-out, `accuracy`, macierz pomyłek, raport `data/models/validation_report.json`. W raporcie należy wkleić **accuracy &gt; 85%** po zebraniu wystarczającej liczby próbek.

## 5. Sterowanie grą
Symulacja klawiatury: **pynput** (`src/control/keyboard.py`). Klawisze muszą być **identyczne** jak w ustawieniach gry (menu Controls). Domyślnie w `config.yaml`: strzałki + spacja.

## 6. Overlay
`src/ui/overlay.py` — FPS, tryb idle, sygnały ruchu/skoku, etykieta bonusu z pewnością, szacowane opóźnienie pętli, aktywne klawisze.

## 7. Multiplayer online
Gra działa w przeglądarce; interfejs wysyła klawisze do aktywnego okna — **okno przeglądarki z grą musi być na pierwszym planie** (lub użyć drugiego monitora z grą w pełnym ekranie i narzędzia do fokusu okna — opcjonalnie opisać w raporcie).

## 8. Stabilność
Obsługa braku twarzy (zwolnienie klawiszy ruchu), `try/finally` przy wyjściu, cooldown skoku/bonusu, debouncing ruchu — redukcja „drgań” i resetów.

---
*Uzupełnij sekcje wynikami pomiarów (FPS, latency), wykresami z treningu oraz zrzutami ekranu overlay i macierzą pomyłek.*

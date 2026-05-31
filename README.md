# Blobby Volley — sterowanie mimiką (MediaPipe + ML)

Projekt MICM: sterowanie postacią w [Blobby Online](https://www.blobby-online.com/) z kamery — **dwóch graczy**, jedna postać:

- **Gracz 1 (lewa twarz w kadrze):** ruch lewo/prawo (przechylenie głowy).
- **Gracz 2 (prawa twarz):** skok (usta / mrugnięcie / brwi) oraz **bonus** rozpoznawany przez **model ML** (nie reguły if/else).

## Wymagania

- Python 3.10+
- Windows 10/11 (testowane z `pynput`)
- Kamera internetowa
- Przeglądarka z grą; w grze ustaw **te same klawisze** co w `config.yaml` (domyślnie: `←` `→` ruch — zmień na własne zgodnie z grą; skok `↑`, przedmiot/bonus `spacja`).

## Instalacja

```powershell
cd "c:\Users\wikto\OneDrive\Pulpit\MICM\projekt"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Python 3.12 / 3.13 — brak `mediapipe.solutions`

W nowszych wersjach pakietu **usunięto** API `mp.solutions.face_mesh`. Ten projekt wykrywa to automatycznie i używa **Face Landmarker (Tasks)**. Przy **pierwszym** uruchomieniu `main.py` pobierze plik `data/models/face_landmarker.task` z serwerów Google (potrzebna sieć).

### PowerShell blokuje `Activate.ps1`

Użyj Pythona ze ścieżki (bez aktywacji venv):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --no-bonus
```

Albo włącz skrypty dla profilu: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Dataset i trening bonusu (wymóg ≥ 50 próbek / klasa)

1. Zbierz próbki (jedna twarz w kadrze):

   ```powershell
   python scripts/collect_bonus_samples.py
   ```

   - Cyfry **0–3** — wybór klasy (kolejność jak w `config.yaml` → `neutral`, `tongue_out`, `wink_left`, `wink_right`).
   - **Spacja** — zapis wektora cech z bieżącej klatki.
   - **Q** — wyjście i zapis `data/dataset/bonus_samples.npz`.

2. Wytrenuj model i wygeneruj raport walidacji:

   ```powershell
   python scripts/train_bonus.py
   ```

   Powstaną: `data/models/bonus_classifier.joblib` oraz `data/models/validation_report.json` (accuracy, confusion matrix). W dokumencie projektowym wklej wynik **accuracy > 85%**.

## Uruchomienie sterowania

```powershell
python main.py
```

**Test bez bonusu (ML):** w `config.yaml` ustaw `bonus.enabled: false` **albo** uruchom `python main.py --no-bonus` — działa tylko ruch i skok, bez klawisza `special` i bez ładowania modelu.

- **Q** — wyjście (zwolnienie klawiszy).
- **C** — kalibracja neutralnej pozycji brwi dla gracza skoku (zmniejsza fałszywe skoki od uniesienia brwi).

Ustaw dwóch graczy w kadrze: **od lewej do prawej** — pierwszy = ruch, drugi = skok/bonus.

## Struktura

| Ścieżka | Opis |
|---------|------|
| `main.py` | Pętla główna: kamera → detekcja → klawiatura → overlay |
| `config.yaml` | Kamera, progi, klawisze, ścieżka modelu |
| `src/detection/` | MediaPipe (Face Mesh **lub** Face Landmarker Tasks), ruch, skok, idle |
| `src/bonus/` | Cechy + klasyfikator ML |
| `src/control/keyboard.py` | pynput |
| `src/ui/overlay.py` | Wizualizacja stanu |
| `scripts/` | Zbieranie datasetu, trening |
| `docs/RAPORT_szablon.md` | Szablon sekcji do raportu |

## Uwagi (Windows / pynput)

- Okno z grą musi **odbierać fokus klawiatury** — kliknij w okno przeglądarki przed meczem.
- Jeśli klawisze nie docierają do gry, uruchom terminal **jako administrator** lub sprawdź oprogramowanie antywirusowe blokujące symulację wejścia.

## Raport

Skorzystaj z `docs/RAPORT_szablon.md` i uzupełnij: pomiary opóźnienia, opis datasetu, metryki walidacji, uzasadnienie MediaPipe, konfigurację klawiszy z Blobby Online.

## Docker

Projekt można spakować w obraz Docker — szczegóły w [`docker/README.md`](docker/README.md).

```powershell
docker build -t blobby-face-control:latest .
docker run --rm blobby-face-control:latest python -c "import mediapipe; print('OK')"
```

**Uwaga:** na Windows Docker Desktop kamera, overlay i sterowanie grą na hoście działają słabo — do gry używaj natywnego `.\.venv\Scripts\python.exe main.py`. Kontener nadaje się do archiwizacji projektu i treningu ML na Linuxie.

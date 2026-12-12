# Multimodal Gaze + Gesture Control System

Real-time Windows desktop control application built on **Gaze-to-Select, Gesture-to-Act**, combining **EyeTrax** webcam eye tracking, **MediaPipe** 3D Hand Landmarker (`G01`–`G08`), a click-through **Main Screen Gaze Pointer**, and a DPI-aware Win32 command dispatcher.

---

## Key Features

- **Zero-Delay Gaze Tracking & Drift Suppression (`gaze/stabilizer.py`):**
  - Default `one_euro` stabilizer (`buffer_delay_ms: 0`, `one_euro_min_cutoff: 0.25`, `one_euro_beta: 0.003`) with a continuous soft-knee `drift_deadband_px: 28.0` to keep slow ocular wander calm without adding input buffering latency.
  - Configurable `low` / `medium` / `high` drift presets directly in the Control Hub UI, alongside `fixation_cluster` and `none` stabilizer modes.
- **Main Screen Click-Through Gaze Pointer (`ui/screen_overlay.py`):**
  - Always-on-top transparent Win32 reticle rendered directly across your main desktop (`GAZE` cyan crosshair while tracking live eyes, `LOCKED` / `HOLD X.Xs` emerald reticle when pinned, `PAUSED` red reticle when disarmed).
- **8-Command Palm-Normalized Hand Gesture Vocabulary (`gestures/`):**
  - Scale- and translation-invariant 3D hand normalization relative to palm size ($S = \|P_9 - P_0\|_2 + \varepsilon$) with hysteresis pinch detection and a 20-frame sliding trajectory buffer.
- **Closed-Fist Spot Lock + Wrist Fine-Adjustment + 3 s Hold (`G08`):**
  - Hold a closed fist (`>= 500 ms`) to lock the last valid gaze coordinate, shift your closed wrist to fine-adjust the pointer (`wrist_adjust_gain_px: 900.0`), then open your hand to hold that exact spot stationary for **`3.0 s`** (`post_adjust_hold_sec`) or until the next gesture command executes.
- **Simultaneous Mouse & Gesture Coexistence (`actions/dispatcher.py`):**
  - A 64-bit-safe `WH_MOUSE_LL` hardware mouse monitor (`pause_on_physical_mouse: false`, `mouse_yield_ms: 1500`) keeps hand gestures armed while you freely move, drag, click, or scroll with a physical mouse/touchpad.
- **Safety-First Dry-Run Default:**
  - Launches in safe overlay/log-only **DRY-RUN** mode by default; real OS mouse/keyboard events require enabling **`Live OS Actions (--live)`** in the UI or passing `--live` on the CLI.

---

## Project Structure

```text
multimodal-gaze-gesture/
├── run_app.py                     # Application entrypoint (source & frozen .exe)
├── build_exe.py                   # PyInstaller one-file Windows build script
├── config.yaml                    # Camera, gaze, gesture, fusion, action & UI config
├── requirements.txt               # Python runtime dependencies
├── .gitignore                     # Ignores .venv, build artifacts, .exe, and *.pkl calibration
├── actions/
│   └── dispatcher.py              # DPI-aware Win32 SendInput / PyAutoGUI + PhysicalMouseGuard
├── assets/
│   └── app_icon.ico               # Application icon used for MultimodalGazeGesture.exe
├── core/
│   ├── camera_worker.py           # Single shared webcam producer (1280x720, monotonic timestamps)
│   ├── config_loader.py           # YAML config & source/PyInstaller bundle path resolver
│   ├── pipeline.py                # Multi-threaded orchestrator & CLI parser
│   └── types.py                   # FramePacket, GazeSample, GestureEvent, ActionCommand, FSM types
├── fusion/
│   └── fusion_engine.py           # Explicit Multimodal Fusion FSM (PAUSED..COOLDOWN + Spot Lock)
├── gaze/
│   ├── gaze_worker.py             # EyeTrax calibration (9p / 5p / lissajous) & async worker
│   └── stabilizer.py              # Zero-delay One Euro + drift deadband & fixation cluster filter
├── gestures/
│   ├── normalizer.py              # 21-landmark 3D palm normalization & 20-frame history buffer
│   └── gesture_worker.py          # MediaPipe Hand Landmarker worker & G01..G08 classifier
├── models/
│   ├── face_landmarker.task       # MediaPipe Face Landmarker bundle (~3.58 MB)
│   ├── hand_landmarker.task       # MediaPipe Hand Landmarker bundle (~7.46 MB)
│   └── SOURCES.md                 # Official model URLs, sizes, and SHA-256 checksums
├── ui/
│   ├── launcher.py                # High-DPI Tkinter Control Hub UI
│   ├── debug_hud.py               # Webcam HUD overlay (skeleton, FSM state, mini-map, telemetry)
│   └── screen_overlay.py          # Main-screen transparent click-through Win32 reticle overlay
└── tests/
    ├── test_fusion_fsm.py
    ├── test_gaze_and_config.py
    ├── test_gaze_stabilizer.py
    └── test_normalizer_and_gestures.py
```

---

## Setup & Usage

### Prerequisites
- Windows 10 / 11 with a webcam
- Python **3.11 or 3.12** (if running from source)

### 1. Install Dependencies (From Source)
```powershell
cd multimodal-gaze-gesture
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Launch the Control Hub UI
```powershell
.\.venv\Scripts\python.exe run_app.py
```
*(Or double-click `MultimodalGazeGesture.exe` after building with `build_exe.py`.)*

In the Control Hub:
1. Click **`1. EyeTrax Calibration`** and follow the calibration dots (`9p`, `5p`, or `lissajous`).
2. *(Optional)* Click **`2. 8-Gesture Hand Preview`** to practice gestures safely in dry-run HUD mode.
3. Check **`Live OS Actions (--live)`** when ready for real Windows mouse/keyboard control, adjust **`Follow Gaze Cursor`**, **`Main Screen Pointer`**, and **`Drift`** (`low` / `medium` / `high`), then click **`Launch Multimodal Gaze + Gesture Control`**.

### 3. CLI Modes & Flags
```powershell
.\.venv\Scripts\python.exe run_app.py gui                    # Open Control Hub UI (default)
.\.venv\Scripts\python.exe run_app.py calibrate              # Run EyeTrax calibration
.\.venv\Scripts\python.exe run_app.py hand-preview           # Practice G01..G08 in dry-run HUD
.\.venv\Scripts\python.exe run_app.py run                    # Start pipeline in safe dry-run mode
.\.venv\Scripts\python.exe run_app.py run --live             # Enable live OS mouse/key actions
.\.venv\Scripts\python.exe run_app.py run --live --no-hud    # Run without webcam HUD window
```

Available flags in `core/pipeline.py`: `--config <path>`, `--calib-method {9p,5p,lissajous}`, `--live`, `--no-hud`, `--no-screen-overlay`, `--duration <sec>`.

---

## Gesture Vocabulary (`G01`–`G08`) & HUD Hotkeys

| ID | Gesture | Detection Rule | Mapped Action |
| :--- | :--- | :--- | :--- |
| `G01` | `PALM_HOLD` | All 5 fingers extended + low wrist speed (`>= 500 ms`) | Toggle `PAUSED` $\leftrightarrow$ `IDLE_ARMED` |
| `G02` | `INDEX_PINCH_TAP` | Thumb + index tips pinched (`< 0.30` palm units), released `< 350 ms` | Left click at locked/active target |
| `G03` | `INDEX_PINCH_DRAG` | Index pinch held `>= 350 ms` + wrist translation | Left-button drag & drop |
| `G04` | `MIDDLE_PINCH_TAP` | Thumb + middle tips pinched (`< 0.30`), index extended, `< 400 ms` | Right click at locked/active target |
| `G05` | `TWO_FINGER_SWIPE` | Index + middle extended (ring + pinky curled), swipe in `<= 300 ms` | Up/Down: scroll wheel (`3` notches); Left/Right: `Alt+Left` / `Alt+Right` |
| `G06` | `TWO_HAND_SPREAD` | Both hands pinching simultaneously; delta inter-hand wrist distance | Analog zoom (`Ctrl + Mouse Wheel`) |
| `G07` | `PINCH_WRIST_ROLL` | Index pinch held stationary `>= 350 ms` while rotating wrist (`>= 10 deg`) | Analog dial (`volume` keys or arrow scrubbing) |
| `G08` | `FIST_HOLD` | All 4 fingers curled `>= 500 ms` + closed-wrist translation | Lock/unlock last gaze spot; move closed wrist to adjust (`3.0 s` or next-gesture hold) |

### HUD Window Keyboard Shortcuts
- **`C`** — Re-run EyeTrax calibration (`gaze.calibration_hotkey`)
- **`L`** — Toggle stationary lock on the last gaze spot
- **`P`** — Toggle `PAUSED` / `IDLE_ARMED`
- **`Q` / `Esc`** — Stop and exit pipeline cleanly

---

## Build Standalone Windows `.exe`

Requires `pyinstaller` and `pillow` in the virtual environment:

```powershell
.\.venv\Scripts\python.exe build_exe.py
```

This bundles `config.yaml`, `models/*.task`, `mediapipe`, and `eyetrax` into `MultimodalGazeGesture.exe` using `assets/app_icon.ico`. Note that personal calibration (`models/eyetrax_calibration.pkl`) and overrides (`config.yaml` placed beside the `.exe`) are resolved dynamically from the executable directory at runtime.

---

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Notes & Known Limitations

- **Elevated (Administrator) Windows:** Windows UIPI blocks synthetic `SendInput` events from non-elevated processes into Administrator prompts or elevated applications.
- **Calibration Persistence:** EyeTrax calibration saves to `models/eyetrax_calibration.pkl` (excluded from Git via `.gitignore`).
- **Model Attribution:** Official MediaPipe model URLs and hashes are recorded in [models/SOURCES.md](models/SOURCES.md).

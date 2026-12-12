<div align="center">

![Lazimatus Slothesis](assets/banner.svg)

# lazimatus slothesis

**Zero desk. Maximum chill. Eyes pick the target, hand gestures run the show.**

*Built for glorious laziness and effortless accessibility — as long as you can aim a webcam or virtual camera toward your face and hand, you can browse, click, drag, scroll, and zoom your Windows PC from your bed, couch, beanbag, or across the room using only your eyes and hand.*

[![Python 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-38BDF8?style=flat-square&logo=python&logoColor=white)](#setup--usage)
[![OS](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-22C55E?style=flat-square&logo=windows&logoColor=white)](#notes--known-limitations)
[![Input](https://img.shields.io/badge/Control-EyeTrax%20%2B%20MediaPipe%203D-818CF8?style=flat-square)](#the-lazy-command-deck-g01g08)
[![Safety](https://img.shields.io/badge/Default-Dry--Run%20Safe-F59E0B?style=flat-square)](#safety--coexistence)

</div>

---

## Why Get Up?

Whether you're wrapped in a blanket five feet from your monitor, reclined on the sofa with a virtual camera pointed your way, or just giving your wrists a break from a physical mouse, **Lazimatus Slothesis** turns any laptop webcam or virtual camera (phone-cam apps, OBS Virtual Camera, DroidCam, Iriun, etc.) into a full-screen hands-free pointer and gesture deck:

- **Eyes aim the pointer across your entire screen** in real time (`0 ms` deliberate buffering delay).
- **Hand gestures confirm clicks, drags, right-clicks, swipes, dials, and zoom** — normalized relative to your palm size ($S = \|P_9 - P_0\|_2 + \varepsilon$), so it scales cleanly whether you're close to the laptop or reclined across the room.
- **Sloth-Proof Gaze Stability:** Low-sensitivity One Euro filtering (`one_euro_min_cutoff: 0.25`, `one_euro_beta: 0.003`) + a soft `28 px` radial drift deadzone (`low` / `medium` / `high` UI presets) keeps casual head sway and micro ocular drift calm.
- **Pin & Nudge Micro-Precision (`G08` Closed Fist):** Spot too tiny for raw eye accuracy? Hold a closed fist for `0.5 s` to lock the last gaze spot, nudge it pixel-by-pixel with your closed wrist, then open your hand to freeze it stationary for **`3.0 s`** (or until your next gesture command) while you tap to click.
- **Main Screen Click-Through Pointer (`ui/screen_overlay.py`):** A lightweight always-on-top transparent reticle (`GAZE` cyan / `LOCKED` or `HOLD 2.9s` green / `PAUSED` red) follows your eyes directly on the main Windows desktop without stealing clicks or focus.
- **Play Nice With Real Mice & Trackpads:** Physical mouse motion, dragging, wheel scrolling, and clicks never pause your hand gestures (`pause_on_physical_mouse: false`, 64-bit Win32 `WH_MOUSE_LL` monitoring).

---

## Project Structure

```text
lazimatus-slothesis/
├── assets/
│   ├── banner.svg                 # Chill hero banner
│   └── app_icon.ico               # Custom icon for LazimatusSlothesis.exe
├── actions/
│   └── dispatcher.py              # DPI-aware Win32 SendInput / PyAutoGUI + PhysicalMouseGuard
├── core/
│   ├── camera_worker.py           # Shared webcam / virtual-camera capture (1280x720, monotonic ts)
│   ├── config_loader.py           # YAML loader & frozen/source asset path resolver
│   ├── pipeline.py                # Concurrent multi-worker orchestrator + CLI flags
│   └── types.py                   # FramePacket, GazeSample, GestureEvent, ActionCommand, FSM types
├── fusion/
│   └── fusion_engine.py           # Gaze-to-Select, Gesture-to-Act FSM + Fist Lock + 3s Hold
├── gaze/
│   ├── gaze_worker.py             # EyeTrax calibration (9p / 5p / lissajous) & async tracker
│   └── stabilizer.py              # Zero-delay One Euro + drift deadzone & fixation cluster filter
├── gestures/
│   ├── normalizer.py              # Scale- & distance-invariant 3D palm normalizer (20-frame buffer)
│   └── gesture_worker.py          # MediaPipe 21-landmark Hand Landmarker + G01..G08 classifier
├── models/
│   ├── face_landmarker.task       # MediaPipe Face Landmarker bundle (~3.58 MB)
│   ├── hand_landmarker.task       # MediaPipe Hand Landmarker bundle (~7.46 MB)
│   └── SOURCES.md                 # Official model URLs, byte sizes, and SHA-256 checksums
├── ui/
│   ├── launcher.py                # High-DPI Tkinter Chill Control Hub UI
│   ├── debug_hud.py               # Webcam HUD (hand skeleton, FSM state, mini-map, telemetry)
│   └── screen_overlay.py          # Click-through transparent main-screen gaze pointer
├── tests/
│   ├── test_fusion_fsm.py
│   ├── test_gaze_and_config.py
│   ├── test_gaze_stabilizer.py
│   └── test_normalizer_and_gestures.py
├── build_exe.py                   # PyInstaller single-file Windows EXE builder
├── config.yaml                    # Camera ID (webcam or virtual cam), thresholds & bindings
├── requirements.txt
└── run_app.py                     # Main entrypoint
```

---

## Setup & Usage

### Requirements
- Windows 10 or Windows 11
- Any USB/built-in webcam **or Virtual Camera** (`Cam:` index selectable in the UI or `camera.device_id` in [config.yaml](config.yaml))
- Python **3.11 or 3.12** (when running from source)

### 1. Install From Source
```powershell
git clone https://github.com/yo-yogya/lazimatus-slothesis.git
cd lazimatus-slothesis
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Chill Launch (GUI Control Hub)
```powershell
.\.venv\Scripts\python.exe run_app.py
```
*(Or double-click **`LazimatusSlothesis.exe`** after building with `build_exe.py`.)*

Quick 3-step couch flow:
1. Pick your **`Cam:`** index (physical webcam or virtual camera) and click **`1. EyeTrax Calibration`** (`9p`, `5p`, or `lissajous`).
2. *(Optional)* Click **`2. 8-Gesture Hand Preview`** to vibe-check all 8 gestures in safe dry-run HUD mode.
3. Toggle **`Live OS Actions (--live)`** when ready for real Windows input, leave **`Follow Gaze Cursor`** and **`Main Screen Pointer`** checked, choose your **`Drift:`** preset (`low`, `medium`, `high`), and hit **Launch**!

### 3. CLI Modes & Flags
```powershell
.\.venv\Scripts\python.exe run_app.py gui                    # Launch Chill Control Hub UI
.\.venv\Scripts\python.exe run_app.py calibrate              # Run EyeTrax calibration
.\.venv\Scripts\python.exe run_app.py hand-preview           # Safe G01..G08 gesture sandbox
.\.venv\Scripts\python.exe run_app.py run                    # Dry-run overlay pipeline
.\.venv\Scripts\python.exe run_app.py run --live             # Live Windows mouse & keyboard actions
.\.venv\Scripts\python.exe run_app.py run --live --no-hud    # Pure desktop mode (main-screen pointer only)
```

Supported CLI flags: `--config <path>`, `--calib-method {9p,5p,lissajous}`, `--live`, `--no-hud`, `--no-screen-overlay`, `--duration <sec>`.

---

## The Lazy Command Deck (`G01`–`G08`)

Because palm-scale normalization divides all distances by your wrist-to-knuckle size ($S = \|P_9 - P_0\|_2 + \varepsilon$), gestures stay consistent whether your hand is close to a laptop or held out from the sofa:

| ID | Gesture | How To Do It (Zero Sweat) | Action |
| :--- | :--- | :--- | :--- |
| `G01` | `PALM_HOLD` | Hold open palm (all 5 fingers extended, steady) `>= 0.5 s` | Sleep / Wake clutch (`PAUSED` $\leftrightarrow$ `IDLE_ARMED`) |
| `G02` | `INDEX_PINCH_TAP` | Look at target, tap thumb + index (`< 0.35 s`) | **Left Click** at target / pinned spot |
| `G03` | `INDEX_PINCH_DRAG` | Pinch thumb + index `>= 0.35 s` and move hand | **Grab & Drag** until unpinch |
| `G04` | `MIDDLE_PINCH_TAP` | Keep index straight, tap thumb + middle (`< 0.40 s`) | **Right Click** context menu |
| `G05` | `TWO_FINGER_SWIPE` | Peace sign (index + middle up, others curled), quick flick (`<= 0.30 s`) | **Up/Down:** Wheel scroll (`3` notches)<br>**Left/Right:** `Alt+Left` / `Alt+Right` |
| `G06` | `TWO_HAND_SPREAD` | Pinch thumb + index on **both hands** & move apart/together | **Analog Zoom** (`Ctrl + Mouse Wheel`) |
| `G07` | `PINCH_WRIST_ROLL` | Pinch thumb + index, hold wrist still & twist (`>= 10 deg`) | **Volume** up/down (or arrow scrub in `config.yaml`) |
| `G08` | `FIST_HOLD` | Curl all 4 fingers into a closed fist `>= 0.5 s`, then move wrist & open | **Lock last gaze spot** $\to$ **Closed-wrist nudge** $\to$ holds **`3.0 s`** or until next gesture |

### HUD Keyboard Shortcuts
- **`C`** — Re-run EyeTrax calibration from your current lounge spot
- **`L`** — Manually toggle stationary spot lock on/off
- **`P`** — Toggle `PAUSED` / `IDLE_ARMED`
- **`Q` / `Esc`** — Exit pipeline cleanly

---

## Safety & Coexistence

- **Dry-Run By Default:** Starts safely in overlay/log-only mode (`actions.dry_run: true`) until `--live` is enabled.
- **No Fighting Your Real Mouse:** Hardware mouse/touchpad clicks, drags, wheel scrolls, and keyboard input never pause gesture recognition (`pause_on_physical_mouse: false`), while `mouse_yield_ms: 1500` prevents gaze snaps during active mouse positioning.
- **Dropout Guard:** If your hand drifts out of camera view mid-drag or zoom (`dropout_grace_ms: 120 ms`), held buttons/`Ctrl` keys release automatically.
- **Virtual Camera Support:** Set `Cam:` in the Control Hub (`0`..`4`) or `camera.device_id` in [config.yaml](config.yaml) to connect any virtual camera source (`OBS`, `DroidCam`, `Iriun`, USB cam).

---

## Build Standalone `.exe` & Run Tests

```powershell
# Run full unit test suite (22 tests covering normalizer, gestures, FSM, stabilizer & overlay)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Build standalone Windows executable (requires pyinstaller & pillow)
.\.venv\Scripts\python.exe build_exe.py
```

`build_exe.py` bundles `config.yaml`, `models/*.task`, `mediapipe`, and `eyetrax` into `LazimatusSlothesis.exe` (`assets/app_icon.ico`). User calibration (`models/eyetrax_calibration.pkl`) and external `config.yaml` overrides resolve dynamically beside the executable.

---

## Notes & Known Limitations

- **Elevated Admin Windows:** Windows UIPI blocks synthetic `SendInput` from non-elevated apps into Administrator windows or UAC prompts.
- **Model Bundles:** Pretrained MediaPipe task bundles (`face_landmarker.task`, `hand_landmarker.task`) and their official `storage.googleapis.com` URLs/SHA-256 hashes are documented in [models/SOURCES.md](models/SOURCES.md).

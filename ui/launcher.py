"""Chill Control Hub UI for Lazimatus Slothesis — couch-ready eye gaze & hand gesture control."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import os
import queue
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from typing import Callable

from actions.dispatcher import enable_dpi_awareness
from core.config_loader import AppConfig, load_config, resolve_asset_path, resolve_writable_path
from core.pipeline import run_calibration_mode, run_multimodal_pipeline
from eyetrax.utils.screen import get_screen_size

logger = logging.getLogger(__name__)

BG_APP = "#0B1120"
BG_CARD = "#162033"
BG_CARD_ALT = "#1E293B"
BG_LOG = "#090E1A"
BORDER = "#2B3B55"
FG_TEXT = "#F8FAFC"
FG_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_GREEN = "#22C55E"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
ACCENT_INDIGO = "#818CF8"


class _QueueLogHandler(logging.Handler):
    def __init__(self, q: queue.Queue[str]) -> None:
        super().__init__()
        self.q = q
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.q.put_nowait(self.format(record))
        except Exception:
            pass


def _dark_titlebar(root: tk.Tk) -> None:
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        val = wintypes.DWORD(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


class MultimodalLauncherApp:
    """Easy-access Lazimatus Slothesis Control Hub for Gaze-to-Select, Gesture-to-Act."""

    def __init__(self, root: tk.Tk, cfg: AppConfig) -> None:
        self.root = root
        self.cfg = cfg
        self.screen_w, self.screen_h = get_screen_size()

        self.log_queue: queue.Queue[str] = queue.Queue()
        self._log_handler = _QueueLogHandler(self.log_queue)
        logging.getLogger().addHandler(self._log_handler)

        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._action_buttons: list[tk.Button] = []

        self.var_live = tk.BooleanVar(value=not bool(cfg.actions.get("dry_run", True)))
        self.var_follow_cursor = tk.BooleanVar(value=bool(cfg.actions.get("follow_gaze_cursor", True)))
        self.var_hud = tk.BooleanVar(value=bool(cfg.ui.get("show_hud", True)))
        self.var_screen_overlay = tk.BooleanVar(value=bool(cfg.ui.get("show_screen_overlay", True)))
        self.var_calib_method = tk.StringVar(value=str(cfg.gaze.get("calibration_method", "9p")))
        self.var_gaze_model = tk.StringVar(value=str(cfg.gaze.get("model_name", "ridge")))
        self.var_smoother = tk.StringVar(value=str(cfg.gaze.get("smoother", "kalman")))
        self.var_stabilizer = tk.StringVar(value=str(cfg.gaze.get("stabilizer", "one_euro")))
        self.var_drift_preset = tk.StringVar(value=str(cfg.gaze.get("drift_sensitivity", "low")))
        self.var_cam_id = tk.IntVar(value=int(cfg.camera.get("device_id", 0)))
        self.var_status = tk.StringVar(value="Idle — Ready")

        self._configure_window()
        self._build_ui()
        self._refresh_badges()
        self._poll_logs()

    def _configure_window(self) -> None:
        self.root.title("Lazimatus Slothesis — Lazy Gaze + Gesture Hub")
        try:
            icon_p = resolve_asset_path("assets/app_icon.ico")
            if icon_p.exists():
                self.root.iconbitmap(str(icon_p))
        except Exception:
            pass
        self.root.configure(bg=BG_APP)
        try:
            dpi = ctypes.windll.user32.GetDpiForSystem()
        except Exception:
            dpi = 96
        scale = max(1.0, dpi / 96.0)
        w = min(int(1020 * scale), int(self.screen_w * 0.90))
        h = min(int(800 * scale), int(self.screen_h * 0.90))
        x = max(0, (self.screen_w - w) // 2)
        y = max(0, (self.screen_h - h) // 2)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(int(820 * scale), int(640 * scale))
        _dark_titlebar(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.TCombobox", fieldbackground=BG_CARD_ALT, background=BG_CARD_ALT, foreground=FG_TEXT)

    def _card_btn(
        self,
        parent: tk.Widget,
        title: str,
        subtitle: str,
        accent: str,
        command: Callable[[], None],
        row: int,
        col: int,
        colspan: int = 1,
        hero: bool = False,
    ) -> tk.Button:
        frame = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        frame.grid(row=row, column=col, columnspan=colspan, sticky="nsew", padx=6, pady=6)
        tk.Frame(frame, bg=accent, height=3).pack(fill="x", side="top")
        btn = tk.Button(
            frame,
            text=f"▶  {title} — {subtitle}" if hero else f"{title}\n{subtitle}",
            font=("Segoe UI", 11 if hero else 10, "bold" if hero else "normal"),
            bg=accent if hero else BG_CARD,
            fg="#061018" if hero else FG_TEXT,
            activebackground="#7DD3FC" if hero else BG_CARD_ALT,
            activeforeground="#061018" if hero else FG_TEXT,
            relief="flat",
            bd=0,
            cursor="hand2",
            justify="center" if hero else "left",
            anchor="center" if hero else "w",
            padx=14,
            pady=12 if hero else 10,
            command=command,
        )
        btn.pack(fill="both", expand=True)
        self._action_buttons.append(btn)
        return btn

    def _build_ui(self) -> None:
        outer = tk.Frame(self.root, bg=BG_APP, padx=16, pady=14)
        outer.pack(fill="both", expand=True)
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_rowconfigure(6, weight=1)

        # Header
        hdr = tk.Frame(outer, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=16, pady=12)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        hdr.grid_columnconfigure(0, weight=1)

        lh = tk.Frame(hdr, bg=BG_CARD)
        lh.grid(row=0, column=0, sticky="w")
        tk.Label(lh, text="lazimatus slothesis", font=("Segoe UI", 16, "bold"), bg=BG_CARD, fg=ACCENT_CYAN).pack(anchor="w")
        tk.Label(
            lh,
            text=f"Control from anywhere with a webcam or virtual camera — eyes aim, hands act   |   Screen: {self.screen_w}x{self.screen_h} px",
            font=("Segoe UI", 9),
            bg=BG_CARD,
            fg=FG_MUTED,
        ).pack(anchor="w", pady=(2, 0))

        rh = tk.Frame(hdr, bg=BG_CARD)
        rh.grid(row=0, column=1, sticky="e")
        self.lbl_mode = tk.Label(rh, text="DRY-RUN", font=("Segoe UI", 9, "bold"), padx=10, pady=4)
        self.lbl_mode.pack(anchor="e")
        self.lbl_calib = tk.Label(rh, text="...", font=("Segoe UI", 9), bg=BG_CARD, fg=FG_MUTED, pady=4)
        self.lbl_calib.pack(anchor="e")

        # Settings Strip (Row 1 + Row 2)
        opts = tk.Frame(outer, bg=BG_CARD_ALT, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=7)
        opts.grid(row=1, column=0, sticky="ew", pady=(0, 4))

        tk.Checkbutton(
            opts, text="Live OS Actions (--live)", variable=self.var_live, command=self._refresh_badges,
            font=("Segoe UI", 9, "bold"), bg=BG_CARD_ALT, fg=FG_TEXT, selectcolor=BG_APP,
            activebackground=BG_CARD_ALT, activeforeground=FG_TEXT,
        ).pack(side="left", padx=(0, 12))

        tk.Checkbutton(
            opts, text="Follow Gaze Cursor", variable=self.var_follow_cursor,
            font=("Segoe UI", 9, "bold"), bg=BG_CARD_ALT, fg=ACCENT_CYAN, selectcolor=BG_APP,
            activebackground=BG_CARD_ALT, activeforeground=ACCENT_CYAN,
        ).pack(side="left", padx=(0, 12))

        tk.Checkbutton(
            opts, text="Show Debug HUD", variable=self.var_hud,
            font=("Segoe UI", 9), bg=BG_CARD_ALT, fg=FG_TEXT, selectcolor=BG_APP,
            activebackground=BG_CARD_ALT, activeforeground=FG_TEXT,
        ).pack(side="left", padx=(0, 10))

        tk.Checkbutton(
            opts, text="Main Screen Pointer", variable=self.var_screen_overlay,
            font=("Segoe UI", 9, "bold"), bg=BG_CARD_ALT, fg=ACCENT_GREEN, selectcolor=BG_APP,
            activebackground=BG_CARD_ALT, activeforeground=ACCENT_GREEN,
        ).pack(side="left", padx=(0, 12))

        tk.Label(opts, text="Cam:", bg=BG_CARD_ALT, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side="left")
        tk.Spinbox(opts, from_=0, to=4, width=3, textvariable=self.var_cam_id, bg=BG_APP, fg=FG_TEXT, relief="flat").pack(side="left", padx=(4, 0))

        opts2 = tk.Frame(outer, bg=BG_CARD_ALT, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=6)
        opts2.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        for lbl_txt, var, vals, w in [
            ("Calib:", self.var_calib_method, ["9p", "5p", "lissajous"], 9),
            ("Model:", self.var_gaze_model, ["ridge", "elastic_net", "svr", "tiny_mlp"], 10),
            ("Base Filter:", self.var_smoother, ["kalman", "kalman_ema", "kde", "noop"], 10),
            ("Stabilizer:", self.var_stabilizer, ["one_euro", "none", "fixation_cluster"], 15),
            ("Drift:", self.var_drift_preset, ["low", "medium", "high"], 8),
        ]:
            tk.Label(opts2, text=lbl_txt, bg=BG_CARD_ALT, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side="left")
            ttk.Combobox(opts2, textvariable=var, values=vals, width=w, state="readonly", style="Dark.TCombobox").pack(side="left", padx=(4, 12))

        # Action Grid
        grid = tk.Frame(outer, bg=BG_APP)
        grid.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        for c in range(3):
            grid.grid_columnconfigure(c, weight=1, uniform="cards")

        self._card_btn(
            grid,
            "1. EyeTrax Calibration",
            "Run 9p / 5p / Lissajous & save",
            ACCENT_GREEN,
            lambda: self._launch("calibrate"),
            row=0, col=0,
        )
        self._card_btn(
            grid,
            "2. 8-Gesture Hand Preview",
            "Test palm-norm G01..G08 + HUD",
            ACCENT_INDIGO,
            lambda: self._launch("hand-preview"),
            row=0, col=1,
        )
        self._card_btn(
            grid,
            "3. Open config.yaml",
            "Edit thresholds & action bindings",
            ACCENT_AMBER,
            self._open_config,
            row=0, col=2,
        )
        self._card_btn(
            grid,
            "Launch Lazimatus Slothesis",
            "Couch & Desk Ready: Eyes Aim + 8-Gesture FSM + Virtual Cam Friendly",
            ACCENT_CYAN,
            lambda: self._launch("run"),
            row=1, col=0, colspan=3, hero=True,
        )

        # 8-Command Vocabulary Reference Box
        vocab = tk.Frame(outer, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=8)
        vocab.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        tk.Label(vocab, text="8-Command Baseline Vocabulary (Section 5)", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=ACCENT_CYAN).pack(anchor="w")
        vocab_lines = (
            "G01 PALM_HOLD (5 fingers >=0.5s): Arm/Pause Clutch   |   "
            "G02 INDEX_PINCH_TAP (<0.35s): Click at Gaze/Lock   |   "
            "G03 INDEX_PINCH_DRAG (>=0.35s): Drag   |   "
            "G04 MIDDLE_PINCH_TAP: Right-Click\n"
            "G05 TWO_FINGER_SWIPE (Index+Mid): Scroll/Panel   |   "
            "G06 TWO_HAND_SPREAD (Both Pinch): Analog Zoom   |   "
            "G07 PINCH_WRIST_ROLL: Analog Dial   |   "
            "G08 FIST_HOLD (>=0.5s): Lock Last Gaze Spot + Closed-Wrist Adjust (3s Hold)"
        )
        tk.Label(vocab, text=vocab_lines, font=("Segoe UI", 8), bg=BG_CARD, fg=FG_MUTED, justify="left").pack(anchor="w", pady=(2, 0))

        # Controls Row
        ctrl = tk.Frame(outer, bg=BG_APP)
        ctrl.grid(row=5, column=0, sticky="ew", pady=(0, 8))
        self.btn_stop = tk.Button(
            ctrl, text="■  STOP RUNNING PIPELINE", font=("Segoe UI", 10, "bold"),
            bg=ACCENT_RED, fg="#FFFFFF", activebackground="#DC2626", activeforeground="#FFFFFF",
            relief="flat", padx=14, pady=6, state="disabled", cursor="hand2", command=self._stop,
        )
        self.btn_stop.pack(side="left", padx=(0, 10))
        tk.Button(
            ctrl, text="Reload config.yaml", font=("Segoe UI", 9),
            bg=BG_CARD_ALT, fg=FG_TEXT, relief="flat", padx=10, pady=6, cursor="hand2", command=self._reload_config,
        ).pack(side="left", padx=(0, 10))
        tk.Button(
            ctrl, text="Clear Log", font=("Segoe UI", 9),
            bg=BG_CARD_ALT, fg=FG_MUTED, relief="flat", padx=10, pady=6, cursor="hand2",
            command=lambda: self.log_box.delete("1.0", "end"),
        ).pack(side="left")
        tk.Label(ctrl, textvariable=self.var_status, font=("Segoe UI", 9, "bold"), bg=BG_APP, fg=ACCENT_CYAN).pack(side="right")

        # Log Console
        log_frame = tk.Frame(outer, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=8, pady=8)
        log_frame.grid(row=6, column=0, sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(0, weight=1)
        self.log_box = scrolledtext.ScrolledText(
            log_frame, bg=BG_LOG, fg="#E2E8F0", font=("Consolas", 9), relief="flat", height=9, wrap="word"
        )
        self.log_box.grid(row=0, column=0, sticky="nsew")

    def _refresh_badges(self) -> None:
        if self.var_live.get():
            self.lbl_mode.configure(text="LIVE OS ACTIONS", bg=ACCENT_RED, fg="#FFFFFF")
        else:
            self.lbl_mode.configure(text="DRY-RUN (Safe Overlay)", bg=ACCENT_AMBER, fg="#0B1120")

        calib_path = resolve_writable_path(self.cfg.gaze.get("calibration_file", "models/eyetrax_calibration.pkl"))
        if calib_path.exists():
            self.lbl_calib.configure(text=f"Calibrated: {calib_path.name}", fg=ACCENT_GREEN)
        else:
            self.lbl_calib.configure(text="Uncalibrated — Run Step 1 first", fg=ACCENT_AMBER)

    def _apply_ui_to_config(self) -> AppConfig:
        self.cfg.raw["camera"]["device_id"] = int(self.var_cam_id.get())
        self.cfg.raw["gaze"]["calibration_method"] = self.var_calib_method.get()
        self.cfg.raw["gaze"]["model_name"] = self.var_gaze_model.get()
        self.cfg.raw["gaze"]["smoother"] = self.var_smoother.get()
        self.cfg.raw["gaze"]["stabilizer"] = self.var_stabilizer.get()
        preset = self.var_drift_preset.get()
        self.cfg.raw["gaze"]["drift_sensitivity"] = preset
        if preset == "low":
            self.cfg.raw["gaze"]["one_euro_min_cutoff"] = 0.25
            self.cfg.raw["gaze"]["one_euro_beta"] = 0.003
            self.cfg.raw["gaze"]["drift_deadband_px"] = 28.0
        elif preset == "medium":
            self.cfg.raw["gaze"]["one_euro_min_cutoff"] = 0.55
            self.cfg.raw["gaze"]["one_euro_beta"] = 0.007
            self.cfg.raw["gaze"]["drift_deadband_px"] = 14.0
        else:
            self.cfg.raw["gaze"]["one_euro_min_cutoff"] = 1.0
            self.cfg.raw["gaze"]["one_euro_beta"] = 0.015
            self.cfg.raw["gaze"]["drift_deadband_px"] = 0.0
        self.cfg.raw["actions"]["dry_run"] = not bool(self.var_live.get())
        self.cfg.raw["actions"]["follow_gaze_cursor"] = bool(self.var_follow_cursor.get())
        self.cfg.raw["ui"]["show_hud"] = bool(self.var_hud.get())
        self.cfg.raw["ui"]["show_screen_overlay"] = bool(self.var_screen_overlay.get())
        return self.cfg

    def _launch(self, mode: str) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        cfg = self._apply_ui_to_config()
        if mode == "run":
            calib_path = resolve_writable_path(cfg.gaze.get("calibration_file", "models/eyetrax_calibration.pkl"))
            if not calib_path.exists():
                if messagebox.askyesno("Calibration Missing", "No EyeTrax calibration saved yet.\nRun Calibration first?"):
                    mode = "calibrate"

        self._stop_event.clear()
        for b in self._action_buttons:
            b.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.var_status.set(f"Running: {mode}")
        self._append_log(f"--- Starting '{mode}' (calib={self.var_calib_method.get()}, model={self.var_gaze_model.get()}, live={self.var_live.get()}) ---")

        def worker() -> None:
            try:
                if mode == "calibrate":
                    run_calibration_mode(cfg, method=self.var_calib_method.get(), stop_event=self._stop_event)
                elif mode == "hand-preview":
                    run_multimodal_pipeline(cfg, dry_run=True, show_hud=True, hand_only=True, stop_event=self._stop_event)
                else:
                    run_multimodal_pipeline(
                        cfg,
                        dry_run=not self.var_live.get(),
                        show_hud=self.var_hud.get(),
                        show_screen_overlay=self.var_screen_overlay.get(),
                        stop_event=self._stop_event,
                    )
            except Exception as exc:
                logger.exception("Pipeline error: %s", exc)
            finally:
                self.root.after(0, self._on_done, mode)

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    def _on_done(self, mode: str) -> None:
        for b in self._action_buttons:
            b.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.var_status.set("Idle — Ready")
        self._refresh_badges()
        self._append_log(f"--- Finished '{mode}' ---")

    def _stop(self) -> None:
        self._stop_event.set()
        self.var_status.set("Stopping...")

    def _open_config(self) -> None:
        p = resolve_asset_path("config.yaml")
        os.startfile(str(p))

    def _reload_config(self) -> None:
        self.cfg = load_config()
        self.var_live.set(not bool(self.cfg.actions.get("dry_run", True)))
        self.var_follow_cursor.set(bool(self.cfg.actions.get("follow_gaze_cursor", True)))
        self.var_hud.set(bool(self.cfg.ui.get("show_hud", True)))
        self.var_screen_overlay.set(bool(self.cfg.ui.get("show_screen_overlay", True)))
        self.var_calib_method.set(str(self.cfg.gaze.get("calibration_method", "9p")))
        self.var_gaze_model.set(str(self.cfg.gaze.get("model_name", "ridge")))
        self.var_smoother.set(str(self.cfg.gaze.get("smoother", "kalman")))
        self.var_stabilizer.set(str(self.cfg.gaze.get("stabilizer", "one_euro")))
        self.var_drift_preset.set(str(self.cfg.gaze.get("drift_sensitivity", "low")))
        self.var_cam_id.set(int(self.cfg.camera.get("device_id", 0)))
        self._refresh_badges()
        self._append_log("Reloaded config.yaml")

    def _append_log(self, msg: str) -> None:
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")

    def _poll_logs(self) -> None:
        while True:
            try:
                self._append_log(self.log_queue.get_nowait())
            except queue.Empty:
                break
        if self.root.winfo_exists():
            self.root.after(100, self._poll_logs)

    def _on_close(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.5)
        logging.getLogger().removeHandler(self._log_handler)
        self.root.destroy()


def launch_control_hub(cfg: AppConfig | None = None, auto_close_ms: int | None = None) -> int:
    enable_dpi_awareness()
    app_cfg = cfg or load_config()
    root = tk.Tk()
    app = MultimodalLauncherApp(root, app_cfg)
    if auto_close_ms is not None:
        root.after(auto_close_ms, app._on_close)
    root.mainloop()
    return 0

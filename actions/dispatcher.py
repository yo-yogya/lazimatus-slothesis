"""Decoupled Command Dispatcher (PyAutoGUI / Win32 DPI-aware SendInput / custom callbacks)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import threading
import time
from typing import Callable

import pyautogui

from core.types import ActionCommand

logger = logging.getLogger(__name__)

DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
WHEEL_DELTA = 120
OUR_EXTRA_INFO = 0x4D474743  # 'MGGC'
WH_MOUSE_LL = 14
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_RBUTTONDOWN = 0x0204
WM_MOUSEWHEEL = 0x020A
WM_QUIT = 0x0012
LLMHF_INJECTED = 0x00000001
LLMHF_LOWER_IL_INJECTED = 0x00000002


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


def _make_user32() -> ctypes.WinDLL:
    """Create a private user32 handle with explicit 64-bit-safe hook/SendInput signatures."""
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.GetSystemMetrics.argtypes = [ctypes.c_int]
    u32.GetSystemMetrics.restype = ctypes.c_int
    u32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    u32.GetCursorPos.restype = wintypes.BOOL
    u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    u32.GetAsyncKeyState.restype = ctypes.c_short
    u32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    u32.SendInput.restype = wintypes.UINT
    u32.SetWindowsHookExW.argtypes = [ctypes.c_int, ctypes.c_void_p, wintypes.HINSTANCE, wintypes.DWORD]
    u32.SetWindowsHookExW.restype = wintypes.HHOOK
    u32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    u32.CallNextHookEx.restype = ctypes.c_ssize_t
    u32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
    u32.UnhookWindowsHookEx.restype = wintypes.BOOL
    u32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    u32.GetMessageW.restype = ctypes.c_int
    u32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    u32.TranslateMessage.restype = wintypes.BOOL
    u32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    u32.DispatchMessageW.restype = ctypes.c_ssize_t
    u32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    u32.PostThreadMessageW.restype = wintypes.BOOL
    return u32


_USER32 = _make_user32()
_KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
_KERNEL32.GetCurrentThreadId.argtypes = []
_KERNEL32.GetCurrentThreadId.restype = wintypes.DWORD
_KERNEL32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_KERNEL32.GetModuleHandleW.restype = wintypes.HMODULE

WM_LBUTTONUP = 0x0202
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_XBUTTONDOWN = 0x020B
WM_XBUTTONUP = 0x020C
WM_MOUSEHWHEEL = 0x020E
VK_LBUTTON = 0x01
VK_RBUTTON = 0x02
VK_MBUTTON = 0x04


def enable_dpi_awareness() -> None:
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def get_cursor_pos() -> tuple[int, int]:
    pt = wintypes.POINT()
    _USER32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def any_mouse_button_down() -> bool:
    return bool(
        (_USER32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
        or (_USER32.GetAsyncKeyState(VK_RBUTTON) & 0x8000)
        or (_USER32.GetAsyncKeyState(VK_MBUTTON) & 0x8000)
    )


class CommandDispatcher:
    """Executes ActionCommands via Win32 SendInput, PyAutoGUI, or registered callbacks."""

    def __init__(
        self,
        dry_run: bool = True,
        backend: str = "win32",
        scroll_notches: int = 3,
        zoom_sensitivity: float = 12.0,
        dial_mode: str = "volume",
    ) -> None:
        enable_dpi_awareness()
        self.dry_run = dry_run
        self.backend = backend.lower()
        self.scroll_notches = scroll_notches
        self.zoom_sensitivity = zoom_sensitivity
        self.dial_mode = dial_mode
        self._user32 = _USER32
        self._left_down = False
        self._zoom_accum = 0.0
        self._dial_accum = 0.0
        self._last_cursor_xy: tuple[int, int] | None = None
        self._callbacks: dict[str, Callable[[ActionCommand], None]] = {}
        self.history: list[str] = []

        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.0

    def move_cursor(self, x_px: int, y_px: int, min_delta_px: int = 1) -> bool:
        """Continuously move the OS cursor to follow gaze or closed-wrist adjustment in live mode."""
        if self.dry_run:
            return False
        if self._last_cursor_xy is not None:
            if abs(x_px - self._last_cursor_xy[0]) < min_delta_px and abs(y_px - self._last_cursor_xy[1]) < min_delta_px:
                return False
        if self.backend == "win32":
            self._win32_move(x_px, y_px)
        else:
            pyautogui.moveTo(x_px, y_px)
        self._last_cursor_xy = (x_px, y_px)
        return True

    def register_callback(self, action_name: str, fn: Callable[[ActionCommand], None]) -> None:
        """Allow pluggable application-level action handlers."""
        self._callbacks[action_name] = fn

    def _win32_move(self, x_px: int, y_px: int) -> None:
        vx = self._user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = self._user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = max(1, self._user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = max(1, self._user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        ax = max(0, min(65535, int(((x_px - vx) * 65535) / max(1, vw - 1))))
        ay = max(0, min(65535, int(((y_px - vy) * 65535) / max(1, vh - 1))))
        inp = _INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=ax,
                    dy=ay,
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=OUR_EXTRA_INFO,
                )
            ),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def _win32_mouse_flag(self, flags: int, mouse_data: int = 0) -> None:
        inp = _INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=0,
                    dy=0,
                    mouseData=wintypes.DWORD(mouse_data & 0xFFFFFFFF),
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=OUR_EXTRA_INFO,
                )
            ),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def release_all(self) -> None:
        if not self.dry_run and self._left_down:
            if self.backend == "win32":
                self._win32_mouse_flag(MOUSEEVENTF_LEFTUP)
            else:
                pyautogui.mouseUp(button="left")
        self._left_down = False
        self._zoom_accum = 0.0
        self._dial_accum = 0.0

    def dispatch(self, cmd: ActionCommand | None) -> str | None:
        if cmd is None:
            return None

        tag = f"{cmd.action_name}@({cmd.x_px},{cmd.y_px})"
        if cmd.direction:
            tag += f"[{cmd.direction}]"
        if abs(cmd.analog_value) > 1e-4:
            tag += f"(val={cmd.analog_value:+.2f})"
        self.history.append(tag)
        if len(self.history) > 100:
            self.history.pop(0)

        # Custom callback override
        if cmd.action_name in self._callbacks:
            if not self.dry_run:
                self._callbacks[cmd.action_name](cmd)
            else:
                logger.info("[DRY-RUN callback] %s", tag)
            return tag

        if self.dry_run:
            logger.info("[DRY-RUN] %s (start=%s upd=%s end=%s cancel=%s)", tag, cmd.is_continuous_start, cmd.is_continuous_update, cmd.is_continuous_end, cmd.is_cancel)
            return tag

        if cmd.is_cancel:
            self.release_all()
            return tag

        if cmd.action_name == "lock_gaze_spot":
            if cmd.metadata.get("release_drag"):
                self.release_all()
            if cmd.metadata.get("locked", True):
                self.move_cursor(cmd.x_px, cmd.y_px, min_delta_px=1)
            return tag

        if cmd.action_name == "wrist_adjust_cursor":
            self.move_cursor(cmd.x_px, cmd.y_px, min_delta_px=1)
            return tag

        if cmd.action_name == "left_click":
            if self.backend == "win32":
                self._win32_move(cmd.x_px, cmd.y_px)
                self._win32_mouse_flag(MOUSEEVENTF_LEFTDOWN)
                self._win32_mouse_flag(MOUSEEVENTF_LEFTUP)
            else:
                pyautogui.click(cmd.x_px, cmd.y_px, button="left")

        elif cmd.action_name == "right_click":
            if self.backend == "win32":
                self._win32_move(cmd.x_px, cmd.y_px)
                self._win32_mouse_flag(MOUSEEVENTF_RIGHTDOWN)
                self._win32_mouse_flag(MOUSEEVENTF_RIGHTUP)
            else:
                pyautogui.click(cmd.x_px, cmd.y_px, button="right")

        elif cmd.action_name == "drag_move":
            if cmd.is_continuous_start:
                if self.backend == "win32":
                    self._win32_move(cmd.x_px, cmd.y_px)
                    self._win32_mouse_flag(MOUSEEVENTF_LEFTDOWN)
                else:
                    pyautogui.mouseDown(cmd.x_px, cmd.y_px, button="left")
                self._left_down = True
            elif cmd.is_continuous_update:
                if self.backend == "win32":
                    self._win32_move(cmd.x_px, cmd.y_px)
                else:
                    pyautogui.moveTo(cmd.x_px, cmd.y_px)
            elif cmd.is_continuous_end:
                self.release_all()

        elif cmd.action_name == "scroll_up":
            if self.backend == "win32":
                self._win32_move(cmd.x_px, cmd.y_px)
                self._win32_mouse_flag(MOUSEEVENTF_WHEEL, mouse_data=self.scroll_notches * WHEEL_DELTA)
            else:
                pyautogui.scroll(self.scroll_notches * 120)

        elif cmd.action_name == "scroll_down":
            if self.backend == "win32":
                self._win32_move(cmd.x_px, cmd.y_px)
                self._win32_mouse_flag(MOUSEEVENTF_WHEEL, mouse_data=-self.scroll_notches * WHEEL_DELTA)
            else:
                pyautogui.scroll(-self.scroll_notches * 120)

        elif cmd.action_name == "panel_prev":
            pyautogui.hotkey("alt", "left")

        elif cmd.action_name == "panel_next":
            pyautogui.hotkey("alt", "right")

        elif cmd.action_name == "zoom_analog":
            if cmd.is_continuous_start:
                self._win32_move(cmd.x_px, cmd.y_px)
                self._zoom_accum = 0.0
            elif cmd.is_continuous_update and abs(cmd.analog_value) > 0:
                self._zoom_accum += cmd.analog_value * self.zoom_sensitivity
                steps = int(self._zoom_accum)
                if steps != 0:
                    self._zoom_accum -= steps
                    pyautogui.keyDown("ctrl")
                    try:
                        self._win32_mouse_flag(MOUSEEVENTF_WHEEL, mouse_data=steps * WHEEL_DELTA)
                    finally:
                        pyautogui.keyUp("ctrl")
            elif cmd.is_continuous_end:
                self._zoom_accum = 0.0

        elif cmd.action_name == "dial_analog":
            if cmd.is_continuous_start:
                self._dial_accum = 0.0
            elif cmd.is_continuous_update and abs(cmd.analog_value) > 0:
                self._dial_accum += cmd.analog_value / 6.0
                steps = int(self._dial_accum)
                if steps != 0:
                    self._dial_accum -= steps
                    if self.dial_mode == "volume":
                        key = "volumeup" if steps > 0 else "volumedown"
                    else:
                        key = "right" if steps > 0 else "left"
                    for _ in range(abs(steps)):
                        pyautogui.press(key)
            elif cmd.is_continuous_end:
                self._dial_accum = 0.0

        return tag


class PhysicalMouseGuard:
    """Tracks physical hardware mouse motion & clicks without blocking gestures.

    Uses WH_MOUSE_LL with 64-bit-safe argtypes/restype to ignore injected gaze/wrist
    cursor moves (LLMHF_INJECTED / OUR_EXTRA_INFO), with a GetCursorPos fallback if unavailable.
    """

    def __init__(self, pause_sec: float = 1.5, threshold_px: int = 4) -> None:
        self.pause_sec = pause_sec
        self.threshold_px = threshold_px
        self._lock = threading.Lock()
        self._prev = get_cursor_pos()
        self._last_motion_t = -1e9
        self._hw_buttons_down = 0
        self._hook_errors = 0
        self._hook_active = False
        self._thread_id: int | None = None
        self._thread: threading.Thread | None = None
        self._cb = None
        self._ready = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._ready.clear()
        self._thread = threading.Thread(target=self._hook_loop, name="PhysicalMouseGuard", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.0)

    def stop(self) -> None:
        tid = self._thread_id
        if tid is not None:
            _USER32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def sync_cursor(self, xy: tuple[int, int] | None = None) -> None:
        """Record synthetic cursor placement so fallback motion polling never false-triggers."""
        pos = xy if xy is not None else get_cursor_pos()
        with self._lock:
            self._prev = pos

    def clear_move(self) -> None:
        with self._lock:
            self._last_motion_t = -1e9

    def elapsed_since_move(self, now: float) -> float:
        with self._lock:
            return now - self._last_motion_t

    def has_hw_button_held(self) -> bool:
        with self._lock:
            hooked_down = self._hw_buttons_down > 0
        return hooked_down or any_mouse_button_down()

    def is_moving(self, now: float, yield_sec: float | None = None) -> bool:
        win = self.pause_sec if yield_sec is None else yield_sec
        if win <= 0.0:
            return False
        curr = get_cursor_pos()
        with self._lock:
            if not self._hook_active:
                dx = abs(curr[0] - self._prev[0])
                dy = abs(curr[1] - self._prev[1])
                if dx > self.threshold_px or dy > self.threshold_px:
                    self._last_motion_t = now
            self._prev = curr
            hook_btn = self._hw_buttons_down > 0
            recent = (now - self._last_motion_t) < win
        return recent or hook_btn or any_mouse_button_down()

    def _hook_loop(self) -> None:
        self._thread_id = int(_KERNEL32.GetCurrentThreadId())
        hook_proto = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        def mouse_proc(nCode: int, wParam: int, lParam: int) -> int:
            try:
                if nCode >= 0 and lParam:
                    info = ctypes.cast(lParam, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                    injected = bool(info.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED))
                    ours = info.dwExtraInfo == OUR_EXTRA_INFO
                    if not injected and not ours:
                        now = time.perf_counter()
                        with self._lock:
                            if wParam in (
                                WM_MOUSEMOVE,
                                WM_LBUTTONDOWN,
                                WM_RBUTTONDOWN,
                                WM_MBUTTONDOWN,
                                WM_XBUTTONDOWN,
                                WM_MOUSEWHEEL,
                                WM_MOUSEHWHEEL,
                            ):
                                self._last_motion_t = now
                            if wParam == WM_LBUTTONDOWN:
                                self._hw_buttons_down |= 1
                            elif wParam == WM_LBUTTONUP:
                                self._hw_buttons_down &= ~1
                            elif wParam == WM_RBUTTONDOWN:
                                self._hw_buttons_down |= 2
                            elif wParam == WM_RBUTTONUP:
                                self._hw_buttons_down &= ~2
                            elif wParam == WM_MBUTTONDOWN:
                                self._hw_buttons_down |= 4
                            elif wParam == WM_MBUTTONUP:
                                self._hw_buttons_down &= ~4
                            elif wParam == WM_XBUTTONDOWN:
                                self._hw_buttons_down |= 8
                            elif wParam == WM_XBUTTONUP:
                                self._hw_buttons_down &= ~8
            except Exception:
                with self._lock:
                    self._hook_errors += 1
            return int(_USER32.CallNextHookEx(None, nCode, wParam, lParam))

        self._cb = hook_proto(mouse_proc)
        hmod = _KERNEL32.GetModuleHandleW(None)
        hook_id = _USER32.SetWindowsHookExW(WH_MOUSE_LL, self._cb, hmod, 0)
        if not hook_id:
            hook_id = _USER32.SetWindowsHookExW(WH_MOUSE_LL, self._cb, None, 0)
        with self._lock:
            self._hook_active = bool(hook_id)
        self._ready.set()

        msg = wintypes.MSG()
        try:
            while _USER32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                _USER32.TranslateMessage(ctypes.byref(msg))
                _USER32.DispatchMessageW(ctypes.byref(msg))
        finally:
            if hook_id:
                _USER32.UnhookWindowsHookEx(hook_id)
            with self._lock:
                self._hook_active = False

    def poll(self, now: float, ignore: bool = False) -> bool:
        if ignore:
            self.sync_cursor()
            return False
        return self.is_moving(now, self.pause_sec)

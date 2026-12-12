"""Always-on-top transparent click-through Win32 overlay showing gaze pointer on main screen."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import queue
import threading
import time

WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000

CS_HREDRAW = 0x0002
CS_VREDRAW = 0x0001
WM_DESTROY = 0x0002
WM_PAINT = 0x000F
WM_ERASEBKGND = 0x0014
WM_QUIT = 0x0012
WM_APP_UPDATE = 0x8001

HWND_TOPMOST = ctypes.c_void_p(-1)
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
SWP_HIDEWINDOW = 0x0080
LWA_COLORKEY = 0x00000001
LWA_ALPHA = 0x00000002
PS_SOLID = 0
TRANSPARENT_BK = 1
DT_CENTER = 0x00000001
DT_SINGLELINE = 0x00000020
DT_NOCLIP = 0x00000100

# Near-black magenta key avoids colliding with true black (0x000000) contrast outlines
KEY_COLORREF = 0x00010001

WIN_W = 160
WIN_H = 104

_u32 = ctypes.WinDLL("user32", use_last_error=True)
_g32 = ctypes.WinDLL("gdi32", use_last_error=True)
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class _PAINTSTRUCT(ctypes.Structure):
    _fields_ = [
        ("hdc", wintypes.HDC),
        ("fErase", wintypes.BOOL),
        ("rcPaint", wintypes.RECT),
        ("fRestore", wintypes.BOOL),
        ("fIncUpdate", wintypes.BOOL),
        ("rgbReserved", ctypes.c_byte * 32),
    ]


_WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


def _setup_win32_types() -> None:
    _k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _k32.GetModuleHandleW.restype = wintypes.HMODULE
    _k32.GetCurrentThreadId.argtypes = []
    _k32.GetCurrentThreadId.restype = wintypes.DWORD

    _u32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _u32.RegisterClassExW.restype = wintypes.ATOM
    _u32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    _u32.UnregisterClassW.restype = wintypes.BOOL
    _u32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _u32.CreateWindowExW.restype = wintypes.HWND
    _u32.DestroyWindow.argtypes = [wintypes.HWND]
    _u32.DestroyWindow.restype = wintypes.BOOL
    _u32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _u32.DefWindowProcW.restype = ctypes.c_ssize_t
    _u32.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD]
    _u32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    _u32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
    ]
    _u32.SetWindowPos.restype = wintypes.BOOL
    _u32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL]
    _u32.InvalidateRect.restype = wintypes.BOOL
    _u32.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(_PAINTSTRUCT)]
    _u32.BeginPaint.restype = wintypes.HDC
    _u32.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(_PAINTSTRUCT)]
    _u32.EndPaint.restype = wintypes.BOOL
    _u32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
    _u32.FillRect.restype = ctypes.c_int
    _u32.DrawTextW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), wintypes.UINT]
    _u32.DrawTextW.restype = ctypes.c_int
    _u32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _u32.GetMessageW.restype = ctypes.c_int
    _u32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _u32.TranslateMessage.restype = wintypes.BOOL
    _u32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _u32.DispatchMessageW.restype = ctypes.c_ssize_t
    _u32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _u32.PostThreadMessageW.restype = wintypes.BOOL
    _u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _u32.PostMessageW.restype = wintypes.BOOL

    _g32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
    _g32.CreateSolidBrush.restype = wintypes.HBRUSH
    _g32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.COLORREF]
    _g32.CreatePen.restype = wintypes.HPEN
    _g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _g32.SelectObject.restype = wintypes.HGDIOBJ
    _g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _g32.DeleteObject.restype = wintypes.BOOL
    _g32.GetStockObject.argtypes = [ctypes.c_int]
    _g32.GetStockObject.restype = wintypes.HGDIOBJ
    _g32.Ellipse.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _g32.Ellipse.restype = wintypes.BOOL
    _g32.MoveToEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPVOID]
    _g32.MoveToEx.restype = wintypes.BOOL
    _g32.LineTo.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _g32.LineTo.restype = wintypes.BOOL
    _g32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
    _g32.SetBkMode.restype = ctypes.c_int
    _g32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    _g32.SetTextColor.restype = wintypes.COLORREF
    _g32.CreateFontW.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR,
    ]
    _g32.CreateFontW.restype = wintypes.HFONT


_setup_win32_types()

NULL_BRUSH = 5


class ScreenGazeOverlay:
    """Click-through main-screen gaze pointer (cyan live eye ray; green pinned/hold reticle)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._state: tuple[int, int, bool, bool, float, bool] = (0, 0, False, False, 0.0, False)
        self._q: queue.Queue[tuple[int, int, bool, bool, float, bool]] = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._hwnd: wintypes.HWND | None = None
        self._ready = threading.Event()
        self._stop_event = threading.Event()
        self._wndproc_ref = None
        self.active = False

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._stop_event.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="ScreenGazeOverlay", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.5)

    def stop(self) -> None:
        self._stop_event.set()
        hwnd = self._hwnd
        tid = self._thread_id
        if hwnd:
            _u32.PostMessageW(hwnd, WM_QUIT, 0, 0)
        elif tid is not None:
            _u32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self.active = False

    def update(
        self,
        x_px: int,
        y_px: int,
        visible: bool,
        spot_locked: bool = False,
        hold_remaining_sec: float = 0.0,
        paused: bool = False,
    ) -> None:
        if not self.enabled:
            return
        payload = (int(x_px), int(y_px), bool(visible), bool(spot_locked), float(hold_remaining_sec), bool(paused))
        with self._lock:
            self._state = payload
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except queue.Empty:
            pass
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            pass
        hwnd = self._hwnd
        if hwnd:
            _u32.PostMessageW(hwnd, WM_APP_UPDATE, 0, 0)

    def _draw_reticle(self, hdc: wintypes.HDC, x: int, y: int, spot_locked: bool, hold_rem: float, paused: bool) -> None:
        bg_brush = _g32.CreateSolidBrush(KEY_COLORREF)
        rc = wintypes.RECT(0, 0, WIN_W, WIN_H)
        _u32.FillRect(hdc, ctypes.byref(rc), bg_brush)
        _g32.DeleteObject(bg_brush)

        cx = WIN_W // 2
        cy = 34

        if paused:
            main_col = 0x004444EF  # RGB(239, 68, 68) red in BGR COLORREF
            label = "PAUSED"
        elif spot_locked:
            main_col = 0x005EC522  # RGB(34, 197, 94) emerald green
            label = f"HOLD {hold_rem:.1f}s" if hold_rem > 0.05 else "LOCKED"
        else:
            main_col = 0x00F8BD38  # RGB(56, 189, 248) bright cyan
            label = "GAZE"

        halo_pen = _g32.CreatePen(PS_SOLID, 5, 0x00000000)
        color_pen = _g32.CreatePen(PS_SOLID, 3, main_col)
        dot_brush = _g32.CreateSolidBrush(main_col)
        null_brush = _g32.GetStockObject(NULL_BRUSH)

        old_brush = _g32.SelectObject(hdc, null_brush)
        old_pen = _g32.SelectObject(hdc, halo_pen)

        # Black contrast outer ring + crosshair
        _g32.Ellipse(hdc, cx - 22, cy - 22, cx + 22, cy + 22)
        for dx1, dy1, dx2, dy2 in ((-30, 0, -10, 0), (10, 0, 30, 0), (0, -30, 0, -10), (0, 10, 0, 30)):
            _g32.MoveToEx(hdc, cx + dx1, cy + dy1, None)
            _g32.LineTo(hdc, cx + dx2, cy + dy2)

        # Colored reticle ring + crosshair
        _g32.SelectObject(hdc, color_pen)
        _g32.Ellipse(hdc, cx - 22, cy - 22, cx + 22, cy + 22)
        for dx1, dy1, dx2, dy2 in ((-30, 0, -10, 0), (10, 0, 30, 0), (0, -30, 0, -10), (0, 10, 0, 30)):
            _g32.MoveToEx(hdc, cx + dx1, cy + dy1, None)
            _g32.LineTo(hdc, cx + dx2, cy + dy2)

        # Solid center dot
        _g32.SelectObject(hdc, dot_brush)
        _g32.Ellipse(hdc, cx - 5, cy - 5, cx + 5, cy + 5)

        # Crisp label pill below reticle
        _g32.SetBkMode(hdc, TRANSPARENT_BK)
        font = _g32.CreateFontW(15, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI")
        old_font = _g32.SelectObject(hdc, font)
        tr_shadow = wintypes.RECT(1, 67, WIN_W + 1, 95)
        _g32.SetTextColor(hdc, 0x00000000)
        _u32.DrawTextW(hdc, label, -1, ctypes.byref(tr_shadow), DT_CENTER | DT_SINGLELINE | DT_NOCLIP)
        tr_fg = wintypes.RECT(0, 66, WIN_W, 94)
        _g32.SetTextColor(hdc, main_col)
        _u32.DrawTextW(hdc, label, -1, ctypes.byref(tr_fg), DT_CENTER | DT_SINGLELINE | DT_NOCLIP)

        _g32.SelectObject(hdc, old_font)
        _g32.SelectObject(hdc, old_pen)
        _g32.SelectObject(hdc, old_brush)
        _g32.DeleteObject(font)
        _g32.DeleteObject(dot_brush)
        _g32.DeleteObject(color_pen)
        _g32.DeleteObject(halo_pen)

    def _run(self) -> None:
        self._thread_id = int(_k32.GetCurrentThreadId())
        hinst = _k32.GetModuleHandleW(None)
        cls_name = f"MGG_ScreenGazeOverlay_{int(time.perf_counter() * 1e6)}"

        def wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_ERASEBKGND:
                return 1
            if msg == WM_PAINT:
                ps = _PAINTSTRUCT()
                hdc = _u32.BeginPaint(hwnd, ctypes.byref(ps))
                if hdc:
                    with self._lock:
                        x, y, _vis, spot_locked, hold_rem, paused = self._state
                    self._draw_reticle(hdc, x, y, spot_locked, hold_rem, paused)
                    _u32.EndPaint(hwnd, ctypes.byref(ps))
                return 0
            if msg == WM_APP_UPDATE:
                try:
                    x, y, vis, _sl, _hr, _p = self._q.get_nowait()
                except queue.Empty:
                    with self._lock:
                        x, y, vis, _sl, _hr, _p = self._state
                if vis:
                    wx = x - (WIN_W // 2)
                    wy = y - 34
                    _u32.SetWindowPos(hwnd, HWND_TOPMOST, wx, wy, WIN_W, WIN_H, SWP_NOACTIVATE | SWP_SHOWWINDOW)
                    _u32.InvalidateRect(hwnd, None, False)
                else:
                    _u32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, WIN_W, WIN_H, SWP_NOACTIVATE | SWP_HIDEWINDOW)
                return 0
            if msg == WM_DESTROY:
                return 0
            return int(_u32.DefWindowProcW(hwnd, msg, wparam, lparam))

        self._wndproc_ref = _WNDPROC(wnd_proc)
        wc = _WNDCLASSEXW(
            cbSize=ctypes.sizeof(_WNDCLASSEXW),
            style=CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc=self._wndproc_ref,
            cbClsExtra=0,
            cbWndExtra=0,
            hInstance=hinst,
            hIcon=None,
            hCursor=None,
            hbrBackground=None,
            lpszMenuName=None,
            lpszClassName=cls_name,
            hIconSm=None,
        )
        atom = _u32.RegisterClassExW(ctypes.byref(wc))
        ex_style = WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_NOACTIVATE
        hwnd = _u32.CreateWindowExW(ex_style, cls_name, "", WS_POPUP, 0, 0, WIN_W, WIN_H, None, None, hinst, None)
        if hwnd:
            _u32.SetLayeredWindowAttributes(hwnd, KEY_COLORREF, 225, LWA_COLORKEY | LWA_ALPHA)
            self._hwnd = hwnd
            self.active = True
        self._ready.set()

        if not hwnd:
            if atom:
                _u32.UnregisterClassW(cls_name, hinst)
            return

        msg = wintypes.MSG()
        try:
            while not self._stop_event.is_set():
                ret = _u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                _u32.TranslateMessage(ctypes.byref(msg))
                _u32.DispatchMessageW(ctypes.byref(msg))
        finally:
            _u32.DestroyWindow(hwnd)
            if atom:
                _u32.UnregisterClassW(cls_name, hinst)
            self._hwnd = None
            self.active = False

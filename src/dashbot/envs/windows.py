import asyncio
import ctypes
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from ctypes import wintypes
from pathlib import PureWindowsPath
from time import monotonic

import cv2

from dashbot.game import VIEWPORT, Frame, ObservationUnavailable

SPACE = 0x20
RESTART = ord("R")
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
DWMWA_EXTENDED_FRAME_BOUNDS = 9
GEODE_WINDOW_CLASS = "Dashbot.GeometryDash.Input.1"
GEODE_MESSAGE = 0x8000 + 0x41
GEODE_READY = 0x44504254
GEODE_START_LEVEL_KEY = 0x100


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouse_data", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra_info", ctypes.c_size_t),
    ]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("virtual_key", wintypes.WORD),
        ("scan_code", wintypes.WORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra_info", ctypes.c_size_t),
    ]


class _InputData(ctypes.Union):
    # The mouse structure determines the Win32 INPUT size on 64-bit Windows.
    _fields_ = [("keyboard", _KeyboardInput), ("mouse", _MouseInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("data", _InputData)]


class WindowsDesktop:
    def __init__(self) -> None:
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.dwm = ctypes.WinDLL("dwmapi", use_last_error=True)
        self.enum_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        for library, name, result, arguments in (
            (self.user, "EnumWindows", wintypes.BOOL, [self.enum_callback, wintypes.LPARAM]),
            (self.user, "IsWindowVisible", wintypes.BOOL, [wintypes.HWND]),
            (self.user, "IsIconic", wintypes.BOOL, [wintypes.HWND]),
            (self.user, "GetForegroundWindow", wintypes.HWND, []),
            (
                self.user, "SetThreadDpiAwarenessContext", wintypes.HANDLE, [wintypes.HANDLE],
            ),
            (
                self.user, "GetWindowThreadProcessId", wintypes.DWORD,
                [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)],
            ),
            (
                self.user, "GetClientRect", wintypes.BOOL,
                [wintypes.HWND, ctypes.POINTER(wintypes.RECT)],
            ),
            (
                self.user, "ClientToScreen", wintypes.BOOL,
                [wintypes.HWND, ctypes.POINTER(wintypes.POINT)],
            ),
            (
                self.user, "SendInput", wintypes.UINT,
                [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int],
            ),
            (
                self.kernel, "OpenProcess", wintypes.HANDLE,
                [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD],
            ),
            (
                self.kernel, "QueryFullProcessImageNameW", wintypes.BOOL,
                [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)],
            ),
            (self.kernel, "CloseHandle", wintypes.BOOL, [wintypes.HANDLE]),
            (
                self.dwm, "DwmGetWindowAttribute", wintypes.LONG,
                [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD],
            ),
        ):
            function = getattr(library, name)
            function.restype = result
            function.argtypes = arguments

    def window_pid(self, hwnd: int) -> int:
        pid = wintypes.DWORD()
        self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value

    def _executable(self, hwnd: int) -> str:
        process = self.kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, self.window_pid(hwnd))
        if not process:
            return ""
        try:
            name = ctypes.create_unicode_buffer(32_768)
            length = wintypes.DWORD(len(name))
            if self.kernel.QueryFullProcessImageNameW(process, 0, name, ctypes.byref(length)):
                return PureWindowsPath(name.value).name.casefold()
            return ""
        finally:
            self.kernel.CloseHandle(process)

    def geometry_dash_window(self) -> int:
        windows: list[int] = []

        @self.enum_callback
        def find(hwnd: int, _parameter: int) -> bool:
            if (
                self.user.IsWindowVisible(hwnd)
                and not self.user.IsIconic(hwnd)
                and self._executable(hwnd) == "geometrydash.exe"
            ):
                windows.append(hwnd)
            return True

        if not self.user.EnumWindows(find, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        foreground = self.user.GetForegroundWindow()
        if foreground in windows:
            return foreground
        if len(windows) == 1:
            return windows[0]
        if windows:
            raise RuntimeError("Focus the intended Geometry Dash window and try again.")
        raise RuntimeError("Open Geometry Dash in windowed mode and start the intended level.")

    def focused(self, hwnd: int) -> bool:
        return self.user.GetForegroundWindow() == hwnd and not self.user.IsIconic(hwnd)

    def client_in_capture(self, hwnd: int) -> tuple[int, int, int, int]:
        bounds = wintypes.RECT()
        origin = wintypes.POINT()
        frame = wintypes.RECT()
        # Match the physical pixels in the DWM capture on scaled displays.
        previous = self.user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        try:
            if not self.user.GetClientRect(hwnd, ctypes.byref(bounds)) or not self.user.ClientToScreen(
                hwnd, ctypes.byref(origin)
            ):
                raise ObservationUnavailable("Could not locate the game window.")
            if self.dwm.DwmGetWindowAttribute(
                hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(frame), ctypes.sizeof(frame)
            ) != 0:
                raise ObservationUnavailable("Could not locate the captured window frame.")
        finally:
            if previous:
                self.user.SetThreadDpiAwarenessContext(previous)
        width, height = bounds.right - bounds.left, bounds.bottom - bounds.top
        if width <= 0 or height <= 0:
            raise ObservationUnavailable("The game window has no visible client area.")
        left, top = origin.x - frame.left, origin.y - frame.top
        return left, top, left + width, top + height

    def key_event(self, virtual_key: int, held: bool) -> None:
        flags = 0 if held else KEYEVENTF_KEYUP
        key = _KeyboardInput(virtual_key, 0, flags, 0, 0)
        event = _Input(INPUT_KEYBOARD, _InputData(keyboard=key))
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise RuntimeError("Windows did not accept the requested keyboard event.")


class GeodeKeyboard:
    def __init__(
        self, desktop: WindowsDesktop, hwnd: int, start_level: int | bool | None = None,
    ) -> None:
        self.desktop = desktop
        self.hwnd = hwnd
        self.pid = desktop.window_pid(hwnd)
        if start_level is True:
            self.start_level_id: int | None = 1
        elif start_level is False or start_level is None:
            self.start_level_id = None
        elif isinstance(start_level, int) and 1 <= start_level <= 22:
            self.start_level_id = start_level
        else:
            raise ValueError(f"Unsupported Steam main level ID: {start_level!r}")
        find_window = desktop.user.FindWindowExW
        find_window.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
        find_window.restype = wintypes.HWND
        self.send_message = desktop.user.SendMessageTimeoutW
        self.send_message.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
            wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t),
        ]
        self.send_message.restype = ctypes.c_ssize_t
        if not self.pid:
            raise RuntimeError("The Geometry Dash window closed.")
        receiver = find_window(ctypes.c_void_p(-3), None, GEODE_WINDOW_CLASS, None)
        while receiver and desktop.window_pid(receiver) != self.pid:
            receiver = find_window(ctypes.c_void_p(-3), receiver, GEODE_WINDOW_CLASS, None)
        if not receiver:
            raise RuntimeError("Dashbot's Geode mod is missing from the selected Geometry Dash process.")
        self.receiver = receiver
        if self._send(0, 0) != GEODE_READY:
            raise RuntimeError("The Dashbot Geode mod version does not match this adapter.")

    def available(self) -> bool:
        user = self.desktop.user
        return (
            self.desktop.window_pid(self.hwnd) == self.pid
            and bool(user.IsWindowVisible(self.hwnd))
            and not user.IsIconic(self.hwnd)
        )

    def _send(self, key: int, value: int, timeout: int = 1000) -> int:
        if self.desktop.window_pid(self.receiver) != self.pid:
            raise RuntimeError("The Dashbot Geode input window closed.")
        result = ctypes.c_size_t()
        # Stop waiting if the receiver hangs or exits during delivery.
        if not self.send_message(
            self.receiver, GEODE_MESSAGE, key, value, 0x0023, timeout, ctypes.byref(result),
        ):
            raise RuntimeError("The Dashbot Geode mod did not acknowledge input.")
        return ctypes.c_ssize_t(result.value).value

    def key_event(self, key: int, held: bool) -> None:
        if self._send(key, int(held)) not in (1, 2):
            raise RuntimeError("The Dashbot Geode mod could not dispatch the key.")

    def start_requested_level(self) -> bool:
        if self.start_level_id is None:
            return False
        if self.start_level_id == 1:
            result = self._send(0, -3, 6500)
        else:
            result = self._send(GEODE_START_LEVEL_KEY, self.start_level_id, 6500)
        if result == -1:
            raise RuntimeError(
                "Rebuild and reinstall dashbot.background-input.geode to start levels beyond Stereo Madness."
            )
        if result != 3:
            raise RuntimeError(
                f"The Geode mod could not start level {self.start_level_id} on this game build."
            )
        return True


class WindowsGame:
    def __init__(
        self, desktop: WindowsDesktop, hwnd: int,
        receive: Callable[[], Awaitable[Frame | None]],
        keyboard: GeodeKeyboard | None = None,
    ) -> None:
        self.desktop = desktop
        self.hwnd = hwnd
        self.receive = receive
        self._background_keyboard = keyboard
        self._key_event = desktop.key_event if keyboard is None else keyboard.key_event
        self._jump_held = False
        self._capture_after_ms = 0.0

    def _require_window(self) -> None:
        if self._background_keyboard is not None:
            if not self._background_keyboard.available():
                raise ObservationUnavailable("The game window was hidden, minimized or closed.")
        elif not self.desktop.focused(self.hwnd):
            raise ObservationUnavailable("The game window lost foreground focus.")

    async def reset(self) -> None:
        await self.set_jump(False)
        self._require_window()
        keyboard = self._background_keyboard
        if keyboard is None or not keyboard.start_requested_level():
            try:
                self._key_event(RESTART, True)
                await asyncio.sleep(0.04)
            finally:
                self._key_event(RESTART, False)
        self._capture_after_ms = self.now_ms()

    async def observe(self) -> Frame:
        self._require_window()
        deadline = monotonic() + 3
        while True:
            try:
                frame = await asyncio.wait_for(self.receive(), timeout=deadline - monotonic())
            except TimeoutError as error:
                raise ObservationUnavailable("Windows stopped delivering game frames.") from error
            if frame is None:
                raise ObservationUnavailable("Windows closed the game capture.")
            if frame.presented_ms >= self._capture_after_ms:
                break
        self._require_window()
        left, top, right, bottom = self.desktop.client_in_capture(self.hwnd)
        frame_height, frame_width = frame.pixels.shape[:2]
        if not (0 <= left < right <= frame_width and 0 <= top < bottom <= frame_height):
            raise ObservationUnavailable("The game client area does not match the captured frame.")
        image = cv2.cvtColor(frame.pixels[top:bottom, left:right], cv2.COLOR_BGRA2BGR)
        width, height = VIEWPORT["width"], VIEWPORT["height"]
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return Frame(image, frame.presented_ms)

    async def set_jump(self, held: bool) -> None:
        if held == self._jump_held:
            return
        if held:
            self._require_window()
            # Keep a release pending even if the acknowledgement is lost.
            self._jump_held = True
        self._key_event(SPACE, held)
        self._jump_held = held

    def now_ms(self) -> float:
        return monotonic() * 1000


@asynccontextmanager
async def open_window_game(
    desktop: WindowsDesktop, hwnd: int, *, keyboard: GeodeKeyboard | None = None,
) -> AsyncIterator[WindowsGame]:
    try:
        from windows_capture import WindowsCapture
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the Dashbot windows extra to capture a Steam window.") from error

    if keyboard is None and not desktop.focused(hwnd):
        print("Focus the Geometry Dash window within 15 seconds.", file=sys.stderr)
        deadline = monotonic() + 15
        while not desktop.focused(hwnd):
            if monotonic() >= deadline:
                raise RuntimeError("The Geometry Dash window did not receive foreground focus.")
            await asyncio.sleep(0.1)

    loop = asyncio.get_running_loop()
    frames: asyncio.Queue[Frame | None] = asyncio.Queue(maxsize=1)
    capture = WindowsCapture(cursor_capture=False, window_hwnd=hwnd)

    def publish(frame: Frame | None) -> None:
        if frames.full():
            frames.get_nowait()
        frames.put_nowait(frame)

    @capture.event
    def on_frame_arrived(frame, _control) -> None:
        received_ms = monotonic() * 1000
        loop.call_soon_threadsafe(publish, Frame(frame.frame_buffer.copy(), received_ms))

    @capture.event
    def on_closed() -> None:
        loop.call_soon_threadsafe(publish, None)

    control = capture.start_free_threaded()
    game = WindowsGame(desktop, hwnd, frames.get, keyboard)
    try:
        yield game
    finally:
        try:
            await game.set_jump(False)
        finally:
            if not control.is_finished():
                control.stop()


@asynccontextmanager
async def open_steam_game(
    *, background: bool = False, start_level_id: int | None = None,
) -> AsyncIterator[WindowsGame]:
    if sys.platform != "win32":
        raise RuntimeError("The Steam adapter requires Windows.")
    desktop = WindowsDesktop()
    hwnd = desktop.geometry_dash_window()
    keyboard = GeodeKeyboard(desktop, hwnd, start_level_id) if background else None
    async with open_window_game(desktop, hwnd, keyboard=keyboard) as game:
        yield game

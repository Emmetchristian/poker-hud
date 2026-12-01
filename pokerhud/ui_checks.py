"""Platform helpers and friendly startup checks for the HUD window.

Nothing here raises: every check returns a problem description (or None) so the
UI can show a dialog instead of a traceback.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

TESSERACT_WIN_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]
TESSERACT_URL = "https://github.com/UB-Mannheim/tesseract/wiki"


# ------------------------------------------------------------------ Windows niceties
def set_dpi_aware():
    """Crisp text on scaled Windows displays, and window coordinates in the same real
    pixels that the screen grabber (mss) uses. Must run before tk.Tk()."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def exclude_from_capture(win) -> bool:
    """Ask Windows to leave this window out of screenshots, so the grabber never sees
    the HUD (it sees whatever is behind it). Windows 10 2004+; older Windows shows the
    window as black in captures instead. Returns True if it worked."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        win.update_idletasks()
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(win.winfo_id()) or win.winfo_id()
        WDA_EXCLUDEFROMCAPTURE, WDA_MONITOR = 0x11, 0x01
        if user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            return True
        return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_MONITOR))
    except Exception:
        return False


# ------------------------------------------------------------------ checks
def find_tesseract() -> str | None:
    """Locate tesseract and point pytesseract at it. Returns the path, or None."""
    path = shutil.which("tesseract")
    if not path and sys.platform == "win32":
        path = next((p for p in TESSERACT_WIN_PATHS if os.path.isfile(p)), None)
    if not path and sys.platform == "darwin":
        path = next((p for p in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract")
                     if os.path.isfile(p)), None)
    if path:
        try:
            import pytesseract
            pytesseract.pytesseract.tesseract_cmd = path
        except Exception:
            pass
    return path


def tesseract_problem() -> tuple[str, str] | None:
    try:
        import pytesseract  # noqa: F401
    except Exception:
        return ("A helper package is missing",
                "The text reader package (pytesseract) isn't installed.\n\n"
                "Open a terminal in the poker_hud folder and run:\n"
                "    pip install -r requirements.txt")
    if find_tesseract():
        return None
    if sys.platform == "win32":
        how = ("1. Click \"Open download page\" and download the Windows installer (64-bit).\n"
               "2. Run it and keep the default folder:\n"
               "       C:\\Program Files\\Tesseract-OCR\n"
               "3. Start the HUD again. It finds Tesseract there automatically.\n\n"
               "(If you installed it somewhere else, add that folder to your PATH:\n"
               "Start menu > \"Edit the system environment variables\" > Environment Variables >\n"
               "Path > Edit > New, then restart the terminal.)")
    elif sys.platform == "darwin":
        how = "In Terminal run:\n    brew install tesseract\nthen start the HUD again."
    else:
        how = "Install it with your package manager, e.g.\n    sudo apt install tesseract-ocr"
    return ("Tesseract isn't installed",
            "The HUD uses a free program called Tesseract to read names, stacks and the pot.\n\n" + how)


def capture_problem() -> tuple[str, str] | None:
    """Try one tiny screenshot."""
    try:
        import mss
    except Exception:
        return ("A helper package is missing",
                "The screenshot package (mss) isn't installed.\n\nIn the poker_hud folder run:\n"
                "    pip install -r requirements.txt")
    try:
        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            sct.grab({"left": mon["left"], "top": mon["top"], "width": 4, "height": 4})
        return None
    except Exception as e:
        if sys.platform == "darwin":
            how = ("Mac blocks screenshots until you allow it:\n"
                   "System Settings > Privacy & Security > Screen Recording >\n"
                   "turn on Terminal (or VS Code), then quit and reopen it.")
        elif sys.platform == "win32":
            how = ("This usually happens when the screen is locked, during Remote Desktop, or\n"
                   "right after waking from sleep. Unlock the screen and start the HUD again.")
        else:
            how = "Make sure you're running in a desktop session with a display."
        return ("Can't take screenshots", f"The HUD needs to see your screen to read the table.\n\n{how}\n\n({e})")


def missing_package_message(e: BaseException) -> str:
    name = getattr(e, "name", None) or str(e)
    return (f"A required package ({name}) isn't installed.\n\n"
            "Open a terminal in the poker_hud folder and run:\n"
            "    pip install -r requirements.txt")


# ------------------------------------------------------------------ settings
DEFAULT_SETTINGS = {"x": None, "y": None, "w": 380, "compact_w": 330,
                    "compact": False, "topmost": True}


def load_settings(path: str) -> dict:
    s = dict(DEFAULT_SETTINGS)
    try:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            s.update({k: v for k, v in data.items() if k in DEFAULT_SETTINGS})
    except Exception:
        pass
    return s


def save_settings(path: str, s: dict):
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(s, f, indent=1)
        os.replace(tmp, path)
    except Exception:
        pass

"""Colours, fonts and symbols for the HUD window (tkinter only)."""
from __future__ import annotations

import sys

BG = "#111318"        # window background
PANEL = "#191c23"     # cards / sections
PANEL2 = "#222631"    # raised controls
LINE = "#2b303b"      # separators, empty card slots
FG = "#e9edf3"        # main text
DIM = "#8b93a1"       # secondary text
FAINT = "#5b6270"     # hints

GOOD = "#3ecf8e"
BAD = "#ef5b5b"
WARN = "#f5b83d"
INFO = "#4ea8ff"
TURN = "#f5b83d"      # "your turn" border / pill

ACTION_COLORS = {
    "FOLD": BAD, "CHECK": "#b4bccb", "CALL": INFO, "BET": GOOD, "RAISE": GOOD,
    "3-BET": GOOD, "4-BET": GOOD, "ALL-IN": WARN, "WAIT": "#7d8796", "-": DIM,
}

STATE_STYLE = {  # state -> (pill text, pill colour)
    "starting": ("STARTING", DIM),
    "searching": ("LOOKING FOR TABLE", INFO),
    "waiting": ("WAITING", DIM),
    "your_turn": ("YOUR TURN", TURN),
    "not_your_turn": ("NOT YOUR TURN", "#7d8796"),
    "not_found": ("TABLE NOT FOUND", BAD),
    "error": ("ERROR", BAD),
    "paused": ("PAUSED", WARN),
    "busy": ("WORKING", INFO),
}

TYPE_COLORS = {
    "Calling station": "#4ea8ff", "Maniac": "#ef5b5b", "LAG": "#f08a3c", "TAG": "#3ecf8e",
    "Nit": "#a98bff", "Loose-passive": "#5ec8d8", "Semi-loose": "#b4bccb",
    "Passive preflop, aggressive postflop": "#e3a6ff",
}
TYPE_LABELS = {  # short, plain-language badge text
    "Calling station": "Calling station", "Maniac": "Maniac", "LAG": "Loose-aggressive",
    "TAG": "Tight-aggressive", "Nit": "Very tight", "Loose-passive": "Loose-passive",
    "Semi-loose": "Semi-loose", "Passive preflop, aggressive postflop": "Sneaky aggressive",
}

CARD_BG = "#f4f1ea"
CARD_RED = "#d23c3c"
CARD_BLACK = "#1d2128"
CARD_UNKNOWN_BG = "#343a46"


def type_badge(t: str | None) -> tuple[str, str]:
    """('Calling station', colour) for a tracker type string."""
    if not t:
        return "New player", FAINT
    if t.startswith("Unknown"):
        n = "".join(ch for ch in t if ch.isdigit())
        return (f"New ({n} hands)" if n else "New player"), FAINT
    return TYPE_LABELS.get(t, t), TYPE_COLORS.get(t, DIM)


class Fonts:
    """Picks a nice font family that exists on this machine."""

    def __init__(self, root):
        import tkinter.font as tkfont
        fams = {f.lower() for f in tkfont.families(root)}
        prefs = ["Segoe UI", "SF Pro Text", "Helvetica Neue", "Inter", "Ubuntu", "DejaVu Sans",
                 "Helvetica", "Arial"]
        self.family = next((f for f in prefs if f.lower() in fams), "TkDefaultFont")
        mono = ["Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Courier"]
        self.mono = next((f for f in mono if f.lower() in fams), "TkFixedFont")
        f = self.family
        self.huge = (f, 26, "bold")
        self.big = (f, 15, "bold")
        self.body = (f, 10)
        self.bold = (f, 10, "bold")
        self.small = (f, 9)
        self.small_bold = (f, 8, "bold")
        self.tiny = (f, 8)
        self.code = (self.mono, 8)
        self.card_rank = (f, 13, "bold")
        self.card_rank_small = (f, 10, "bold")


def windowing_system(root) -> str:
    try:
        return root.tk.call("tk", "windowingsystem")
    except Exception:
        return "win32" if sys.platform == "win32" else "x11"


class Symbols:
    """Unicode symbols, with plain fallbacks for old X11 Tk builds that can't draw them."""

    def __init__(self, root):
        self.glyphs = windowing_system(root) in ("win32", "aqua")
        g = self.glyphs
        self.ok = "✓" if g else "OK"
        self.bad = "✗" if g else "X"
        self.dot = "●" if g else "*"
        self.sep = "  ·  " if g else "  |  "
        self.bullet = "•" if g else "-"
        self.suits = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}

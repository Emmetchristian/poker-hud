"""Small custom tkinter widgets for the HUD: card chips, equity bar, flat buttons, dialogs."""
from __future__ import annotations

import tkinter as tk

from . import ui_theme as T


def rounded_rect(c: tk.Canvas, x0, y0, x1, y1, r, **kw):
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
           x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return c.create_polygon(pts, smooth=True, **kw)


def draw_suit(c: tk.Canvas, suit: str, cx, cy, s, color):
    """Suit as shapes, for Tk builds that can't render the unicode glyphs."""
    kw = dict(fill=color, outline=color, width=1)
    if suit == "d":
        c.create_polygon(cx, cy - s, cx + .72 * s, cy, cx, cy + s, cx - .72 * s, cy, **kw)
    elif suit == "h":
        c.create_oval(cx - s, cy - .75 * s, cx, cy + .25 * s, **kw)
        c.create_oval(cx, cy - .75 * s, cx + s, cy + .25 * s, **kw)
        c.create_polygon(cx - .97 * s, cy - .1 * s, cx + .97 * s, cy - .1 * s, cx, cy + s, **kw)
    elif suit == "s":
        c.create_oval(cx - s, cy - .2 * s, cx, cy + .65 * s, **kw)
        c.create_oval(cx, cy - .2 * s, cx + s, cy + .65 * s, **kw)
        c.create_polygon(cx - .97 * s, cy + .25 * s, cx + .97 * s, cy + .25 * s, cx, cy - s, **kw)
        c.create_polygon(cx, cy + .3 * s, cx - .35 * s, cy + s, cx + .35 * s, cy + s, **kw)
    elif suit == "c":
        r = .42 * s
        for ox, oy in ((0, -.5), (-.5, .12), (.5, .12)):
            c.create_oval(cx + ox * s - r, cy + oy * s - r, cx + ox * s + r, cy + oy * s + r, **kw)
        c.create_polygon(cx, cy, cx - .32 * s, cy + s, cx + .32 * s, cy + s, **kw)


class CardRow(tk.Canvas):
    """A row of card chips. set_cards([('A','h'), '?', None, ...])."""

    def __init__(self, parent, n, w, h, gap, fonts, sym, bg=T.BG, label=None):
        self.n, self.cw, self.ch, self.gap = n, w, h, gap
        self.fonts, self.sym, self.bgc = fonts, sym, bg
        self.label = label
        width = n * w + (n - 1) * gap + 2
        super().__init__(parent, width=width, height=h + 2, bg=bg, highlightthickness=0, bd=0)
        self._last = None
        self.set_cards([None] * n)

    def set_cards(self, cards):
        cards = list(cards) + [None] * (self.n - len(cards))
        key = tuple(cards[: self.n])
        if key == self._last:
            return
        self._last = key
        self.delete("all")
        small = self.cw < 30
        rank_font = self.fonts.card_rank_small if small else self.fonts.card_rank
        for i, c in enumerate(key):
            x0 = 1 + i * (self.cw + self.gap)
            x1, y0, y1 = x0 + self.cw, 1, 1 + self.ch
            r = max(3, self.cw // 7)
            if c is None:
                rounded_rect(self, x0, y0, x1, y1, r, fill=self.bgc, outline=T.LINE, width=1)
                continue
            if c == "?":
                rounded_rect(self, x0, y0, x1, y1, r, fill=T.CARD_UNKNOWN_BG, outline=T.WARN, width=1)
                self.create_text((x0 + x1) / 2, (y0 + y1) / 2, text="?", fill=T.WARN, font=rank_font)
                continue
            rank, suit = c
            color = T.CARD_RED if suit in "hd" else T.CARD_BLACK
            rounded_rect(self, x0, y0, x1, y1, r, fill=T.CARD_BG, outline=T.CARD_BG)
            rtxt = "10" if rank == "T" else rank
            cx = (x0 + x1) / 2
            self.create_text(cx, y0 + self.ch * 0.30, text=rtxt, fill=color, font=rank_font)
            sy, ss = y0 + self.ch * 0.70, self.ch * (0.15 if small else 0.16)
            if self.sym.glyphs:
                fam = self.fonts.family
                self.create_text(cx, sy, text=self.sym.suits[suit], fill=color,
                                 font=(fam, int(rank_font[1] * (1.0 if small else 1.15))))
            else:
                draw_suit(self, suit, cx, sy, ss, color)


class EquityBar(tk.Canvas):
    """Equity fill with a pot-odds marker."""

    def __init__(self, parent, height, fonts, bg=T.BG):
        super().__init__(parent, height=height, bg=bg, highlightthickness=0, bd=0)
        self.h = height
        self.fonts = fonts
        self._data = None
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, equity, need=None, color=T.GOOD, show_text=True):
        self._data = (equity, need, color, show_text)
        self._draw()

    def _draw(self):
        self.delete("all")
        w = max(self.winfo_width(), 40)
        h = self.h
        rounded_rect(self, 0, 0, w, h, h / 2, fill=T.PANEL2, outline=T.PANEL2)
        if not self._data:
            return
        eq, need, color, show_text = self._data
        if eq is not None:
            fw = max(h, w * max(0.0, min(1.0, eq)))
            rounded_rect(self, 0, 0, fw, h, h / 2, fill=color, outline=color)
            if show_text and h >= 14:
                txt = f"{eq:.0%}"
                inside = fw > 44
                self.create_text(fw - 8 if inside else fw + 8, h / 2, text=txt,
                                 anchor="e" if inside else "w",
                                 fill=T.BG if inside else T.FG, font=self.fonts.small_bold)
        if need:
            x = max(2, min(w - 2, w * need))
            self.create_line(x, -1, x, h + 1, fill=T.FG, width=3)
            self.create_line(x, -1, x, h + 1, fill=T.WARN, width=1)


class FlatButton(tk.Label):
    """A dark button that looks the same on Windows, Mac and Linux."""

    def __init__(self, parent, text, command, fonts, accent=False, small=False, **kw):
        self.command = command
        self.accent = accent
        self.enabled = True
        super().__init__(parent, text=text, font=fonts.small_bold if small else fonts.bold,
                         padx=8, pady=4 if small else 6, cursor="hand2", **kw)
        self._style()
        self.bind("<Enter>", lambda e: self._style(hover=True))
        self.bind("<Leave>", lambda e: self._style())
        self.bind("<ButtonRelease-1>", self._click)

    def _style(self, hover=False):
        if not self.enabled:
            self.config(bg=T.PANEL, fg=T.FAINT)
            return
        if self.accent:
            self.config(bg="#3a3220" if not hover else "#4a3f27", fg=T.WARN)
        else:
            self.config(bg=T.PANEL2 if not hover else "#2d3240", fg=T.FG)

    def set_accent(self, on: bool):
        if on != self.accent:
            self.accent = on
            self._style()

    def set_enabled(self, on: bool):
        self.enabled = on
        self._style()

    def _click(self, e):
        if self.enabled and 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
            self.command()


def ask(root, title: str, message: str, buttons: list[tuple[str, str]], fonts=None, detail: str = "",
        on_map=None) -> str | None:
    """Modal dark dialog. buttons = [(label, value)]; the first is the default. Returns the value."""
    fonts = fonts or T.Fonts(root)
    win = tk.Toplevel(root)
    win.title(title)
    win.configure(bg=T.BG)
    win.resizable(False, False)
    try:
        win.attributes("-topmost", True)
    except tk.TclError:
        pass
    result = {"v": None}
    pad = tk.Frame(win, bg=T.BG, padx=22, pady=18)
    pad.pack(fill="both", expand=True)
    tk.Label(pad, text=title, bg=T.BG, fg=T.FG, font=fonts.big, anchor="w").pack(fill="x")
    tk.Label(pad, text=message, bg=T.BG, fg=T.FG, font=fonts.body, justify="left", anchor="w",
             wraplength=520).pack(fill="x", pady=(10, 0))
    if detail:
        tk.Label(pad, text=detail, bg=T.BG, fg=T.DIM, font=fonts.code, justify="left", anchor="w",
                 wraplength=520).pack(fill="x", pady=(8, 0))
    row = tk.Frame(pad, bg=T.BG)
    row.pack(fill="x", pady=(18, 0))

    def choose(v):
        result["v"] = v
        win.destroy()

    for i, (label, value) in enumerate(reversed(buttons)):
        FlatButton(row, label, lambda v=value: choose(v), fonts,
                   accent=(i == len(buttons) - 1)).pack(side="right", padx=(8, 0))
    win.protocol("WM_DELETE_WINDOW", lambda: choose(None))
    win.bind("<Return>", lambda e: choose(buttons[0][1]))
    win.bind("<Escape>", lambda e: choose(None))
    win.update_idletasks()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    w, h = win.winfo_reqwidth(), win.winfo_reqheight()
    win.geometry(f"+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
    if on_map:
        on_map(win)
    try:
        win.grab_set()
    except tk.TclError:
        pass
    win.focus_force()
    root.wait_window(win)
    return result["v"]

"""The HUD window: big action line, equity vs pot odds, cards, opponents, health, buttons.

All drawing happens on the Tk thread from `UIUpdate`s that a feed (ui_feed.py)
puts on a queue. Nothing here blocks: tools run as subprocesses on a helper thread.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk

from . import ui_theme as T
from .ui_checks import exclude_from_capture, load_settings, save_settings
from .ui_model import (UIUpdate, action_line, equity_text, fmt_bb, fmt_chips, health_items,
                       seen_strip, short_reasons, unsure_note, pct)
from .ui_widgets import CardRow, EquityBar, FlatButton

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEALTH_COLORS = {"good": T.GOOD, "bad": T.BAD, "warn": T.WARN, "dim": T.DIM}
VERDICT_COLORS = {"good": T.GOOD, "bad": T.BAD, "close": T.WARN, "info": T.INFO}
MAX_OPPS = 8
MAX_SEATS = 10

TOOL_TEXT = {
    "label": ("Labelling cards",
              "A window opened with the cards it doesn't know yet. Type each one (like Ah, Td, 7c) "
              "and press Enter. The HUD reloads the card library and resumes when you close it."),
    "calibrate": ("Recalibrating",
                  "Follow the steps in the calibrate window. The HUD reloads your table setup and "
                  "resumes when it's done."),
}


class HudApp:
    def __init__(self, root: tk.Tk, feed, settings_path: str, title: str = "Poker HUD", vision_ref=None):
        self.root = root
        self.feed = feed
        self.settings_path = settings_path
        self.vision_ref = vision_ref  # callable -> current Vision (to tell it where the HUD is), optional
        self.settings = load_settings(settings_path)
        self.fonts = T.Fonts(root)
        self.sym = T.Symbols(root)
        self.ui_q: queue.Queue = queue.Queue()
        self.tool_busy: str | None = None
        self.compact = bool(self.settings.get("compact"))
        self.topmost = bool(self.settings.get("topmost", True))
        self.details_open = False
        self.seen_open = True
        self.last: UIUpdate | None = None
        self._notice_until = 0.0
        self._save_job = None
        self._closing = False
        self._stats_win = None
        self.s = self._scale()

        root.title(title)
        root.configure(bg=T.BG)
        root.minsize(self.px(260), self.px(60))
        self._build()
        self._restore_geometry()
        self._apply_mode(initial=True)
        self._set_topmost(self.topmost)
        for key in ("p", "c", "l", "P", "C", "L"):
            root.bind(f"<KeyPress-{key}>", self._key)
        root.bind("<Configure>", self._on_configure)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(300, self._after_map)
        self.render(UIUpdate("starting"))

    # ================================================================== building
    def _scale(self) -> float:
        if sys.platform != "win32":
            return 1.0
        try:
            return max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        except Exception:
            return 1.0

    def px(self, n) -> int:
        return int(round(n * self.s))

    def _lbl(self, parent, text="", font=None, fg=T.FG, bg=T.BG, **kw):
        return tk.Label(parent, text=text, font=font or self.fonts.body, fg=fg, bg=bg, anchor="w",
                        justify="left", **kw)

    def _section_title(self, parent, text):
        return self._lbl(parent, text, self.fonts.small_bold, T.FAINT)

    def _build(self):
        f, px = self.fonts, self.px
        root = self.root
        # outer border: turns gold on "your turn"
        self.border = tk.Frame(root, bg=T.BG)
        self.border.pack(fill="both", expand=True)
        self.wrap = tk.Frame(self.border, bg=T.BG, padx=px(12), pady=px(8))
        self.wrap.pack(fill="both", expand=True, padx=px(3), pady=px(3))
        self.wrap.bind("<Configure>", self._on_wrap_resize)

        # ---------------------------------------------------------- compact strip
        self.cmp = tk.Frame(self.wrap, bg=T.BG)
        self.cmp_pill = self._lbl(self.cmp, "", f.small_bold, T.BG, T.DIM, padx=px(6), pady=px(1))
        self.cmp_pill.grid(row=0, column=0, sticky="w")
        self.cmp_action = self._lbl(self.cmp, "", f.big)
        self.cmp_action.grid(row=1, column=0, columnspan=2, sticky="w")
        self.cmp_eq = self._lbl(self.cmp, "", f.small, T.DIM)
        self.cmp_eq.grid(row=0, column=1, sticky="e")
        self.cmp_bar = EquityBar(self.cmp, px(8), f)
        self.cmp_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(px(4), 0))
        self.cmp_btn = FlatButton(self.cmp, "Expand", self.toggle_compact, f, small=True)
        self.cmp_btn.grid(row=0, column=2, rowspan=2, sticky="ne", padx=(px(8), 0))
        self.cmp.columnconfigure(1, weight=1)

        # ---------------------------------------------------------- expanded
        self.exp = tk.Frame(self.wrap, bg=T.BG)
        # bottom-pinned: buttons, health
        self.btns = tk.Frame(self.exp, bg=T.BG)
        self.btns.pack(side="bottom", fill="x", pady=(px(8), 0))
        self.b_pause = FlatButton(self.btns, "Pause", self.toggle_pause, f, small=True)
        self.b_compact = FlatButton(self.btns, "Compact", self.toggle_compact, f, small=True)
        self.b_top = FlatButton(self.btns, "On top", self.toggle_topmost, f, small=True)
        self.b_label = FlatButton(self.btns, "Label cards", lambda: self.run_tool("label"), f, small=True)
        self.b_stats = FlatButton(self.btns, "Player stats", self.open_stats, f, small=True)
        self.b_cal = FlatButton(self.btns, "Recalibrate", lambda: self.run_tool("calibrate"), f, small=True)
        for i, b in enumerate([self.b_pause, self.b_compact, self.b_top, self.b_label, self.b_stats, self.b_cal]):
            b.grid(row=i // 3, column=i % 3, sticky="ew", padx=px(2), pady=px(2))
        for c in range(3):
            self.btns.columnconfigure(c, weight=1, uniform="b")
        self.keys_hint = self._lbl(self.exp, "Keys: P pause  -  C compact  -  L label cards", f.tiny, T.FAINT)
        self.keys_hint.pack(side="bottom", fill="x")
        self.health = tk.Frame(self.exp, bg=T.BG)
        self.health.pack(side="bottom", fill="x", pady=(px(6), 0))
        self.health_lbls = [self._lbl(self.health, "", f.tiny, T.DIM) for _ in range(7)]
        tk.Frame(self.exp, bg=T.LINE, height=1).pack(side="bottom", fill="x", pady=(px(6), 0))

        # top: header
        hdr = tk.Frame(self.exp, bg=T.BG)
        hdr.pack(fill="x")
        self.pill = self._lbl(hdr, "", f.small_bold, T.BG, T.DIM, padx=px(7), pady=px(2))
        self.pill.pack(side="left")
        self.hdr_right = self._lbl(hdr, "", f.bold, T.DIM)
        self.hdr_right.pack(side="right")
        self.notice = self._lbl(self.exp, "", f.small, T.INFO, wraplength=px(340))

        # message area (non-hand states)
        self.msg = tk.Frame(self.exp, bg=T.BG)
        self.msg_title = self._lbl(self.msg, "", f.big)
        self.msg_title.pack(fill="x", pady=(px(10), px(2)))
        self.msg_text = self._lbl(self.msg, "", f.body, T.DIM, wraplength=px(340))
        self.msg_text.pack(fill="x")
        self.err_toggle = self._lbl(self.msg, "", f.small, T.INFO, cursor="hand2")
        self.err_toggle.bind("<Button-1>", lambda e: self._toggle_details())
        self.err_box = tk.Frame(self.msg, bg=T.PANEL)
        self.err_text = tk.Text(self.err_box, height=8, bg=T.PANEL, fg=T.DIM, font=f.code, wrap="word",
                                bd=0, highlightthickness=0, padx=px(6), pady=px(6))
        self.err_text.pack(fill="both", expand=True)
        FlatButton(self.err_box, "Copy details", self._copy_details, f, small=True).pack(anchor="e", pady=px(4),
                                                                                       padx=px(4))

        # hand area
        self.hand = tk.Frame(self.exp, bg=T.BG)
        self.action = self._lbl(self.hand, "", f.huge)
        self.action.pack(fill="x", pady=(px(4), 0))
        self.action_sub = self._lbl(self.hand, "", f.body, T.DIM)
        self.action_sub.pack(fill="x")
        cards = tk.Frame(self.hand, bg=T.BG)
        cards.pack(fill="x", pady=(px(10), 0))
        self.hero_row = CardRow(cards, 2, px(36), px(50), px(4), f, self.sym)
        self.hero_row.pack(side="left")
        tk.Frame(cards, bg=T.BG, width=px(14)).pack(side="left")
        self.board_row = CardRow(cards, 5, px(30), px(42), px(4), f, self.sym)
        self.board_row.pack(side="left", anchor="s")
        self.made = self._lbl(self.hand, "", f.small, T.DIM)
        self.made.pack(fill="x", pady=(px(4), 0))
        self.bar = EquityBar(self.hand, px(18), f)
        self.bar.pack(fill="x", pady=(px(10), px(3)))
        self.verdict = self._lbl(self.hand, "", f.body, T.FG, wraplength=px(340))
        self.verdict.pack(fill="x", pady=(px(6), 0))
        self.reasons_title = self._section_title(self.hand, "WHY")
        self.reasons = self._lbl(self.hand, "", f.small, T.FG, wraplength=px(340))

        # opponents
        self.opp_frame = tk.Frame(self.exp, bg=T.BG)
        self._section_title(self.opp_frame, "OPPONENTS IN THE HAND").pack(fill="x", pady=(px(10), px(2)))
        self.opp_rows = []
        for _ in range(MAX_OPPS):
            row = tk.Frame(self.opp_frame, bg=T.PANEL, padx=px(8), pady=px(4))
            top = tk.Frame(row, bg=T.PANEL)
            top.pack(fill="x")
            name = self._lbl(top, "", f.bold, T.FG, T.PANEL)
            name.pack(side="left")
            badge = self._lbl(top, "", f.small_bold, T.BG, T.DIM, padx=px(5))
            badge.pack(side="left", padx=(px(6), 0))
            nums = self._lbl(top, "", f.small, T.DIM, T.PANEL)
            nums.pack(side="right")
            tip = self._lbl(row, "", f.small, T.DIM, T.PANEL, wraplength=px(320))
            tip.pack(fill="x")
            self.opp_rows.append((row, name, badge, nums, tip))

        # what it sees
        self.seen = tk.Frame(self.exp, bg=T.BG)
        self.seen_hdr = self._lbl(self.seen, "", f.small_bold, T.FAINT, cursor="hand2")
        self.seen_hdr.pack(fill="x", pady=(px(10), px(2)))
        self.seen_hdr.bind("<Button-1>", lambda e: self._toggle_seen())
        self.seen_body = tk.Frame(self.seen, bg=T.PANEL, padx=px(8), pady=px(6))
        self.seen_body.pack(fill="x")
        line = tk.Frame(self.seen_body, bg=T.PANEL)
        line.pack(fill="x")
        self.seen_board = CardRow(line, 5, px(20), px(26), px(3), f, self.sym, bg=T.PANEL)
        self.seen_board.pack(side="left")
        tk.Frame(line, bg=T.PANEL, width=px(10)).pack(side="left")
        self.seen_hero = CardRow(line, 2, px(20), px(26), px(3), f, self.sym, bg=T.PANEL)
        self.seen_hero.pack(side="left")
        self.seen_pot = self._lbl(line, "", f.small_bold, T.FG, T.PANEL)
        self.seen_pot.pack(side="right")
        self.seat_grid = tk.Frame(self.seen_body, bg=T.PANEL)
        self.seat_grid.pack(fill="x", pady=(px(4), 0))
        self.seat_cells = []
        for i in range(MAX_SEATS):  # two columns of seats
            r, c0 = i // 2, (i % 2) * 3
            cells = [self._lbl(self.seat_grid, "", f.tiny, T.DIM, T.PANEL) for _ in range(3)]
            cells[0].grid(row=r, column=c0, sticky="w")
            cells[1].grid(row=r, column=c0 + 1, sticky="w", padx=(px(2), px(4)))
            cells[2].grid(row=r, column=c0 + 2, sticky="e", padx=(0, px(10) if c0 == 0 else 0))
            self.seat_cells.append(cells)
        self.seat_grid.columnconfigure(1, weight=1)
        self.seat_grid.columnconfigure(4, weight=1)
        self.unsure = self._lbl(self.seen_body, "", f.tiny, T.WARN, T.PANEL)
        self._toggle_seen(initial=True)

    # ================================================================== geometry & settings
    def _virtual_screen(self):
        if sys.platform == "win32":
            try:
                import ctypes
                m = ctypes.windll.user32.GetSystemMetrics
                return m(76), m(77), m(78), m(79)
            except Exception:
                pass
        return 0, 0, self.root.winfo_screenwidth(), self.root.winfo_screenheight()

    def _restore_geometry(self):
        s = self.settings
        vx, vy, vw, vh = self._virtual_screen()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w = int(s.get("compact_w") if self.compact else s.get("w") or 380)
        w = max(self.px(260), min(w, vw))
        x, y = s.get("x"), s.get("y")
        ok = isinstance(x, int) and isinstance(y, int) and vx - w + 60 <= x <= vx + vw - 60 \
            and vy - 10 <= y <= vy + vh - 60
        if not ok:  # default: right edge of the main screen, away from the table
            x, y = sw - w - self.px(16), self.px(60)
        self._pos = (x, y)

    def _apply_mode(self, initial=False):
        root = self.root
        old_x = root.winfo_x() if not initial else self._pos[0]
        old_y = root.winfo_y() if not initial else self._pos[1]
        old_w = root.winfo_width() if not initial else None
        if self.compact:
            self.exp.pack_forget()
            self.cmp.pack(fill="x")
            w = int(self.settings.get("compact_w") or 330)
            root.update_idletasks()
            h = self._content_height()
            root.resizable(True, False)
        else:
            self.cmp.pack_forget()
            self.exp.pack(fill="both", expand=True)
            w = int(self.settings.get("w") or 380)
            root.update_idletasks()
            h = self._content_height()
            root.resizable(True, False)
        x = old_x if (initial or not old_w or old_w <= 1) else old_x + old_w - w  # keep right edge
        root.geometry(f"{w}x{h}+{max(0, x) if not initial else x}+{old_y}")
        self.b_compact.config(text="Expand" if self.compact else "Compact")

    def _content_height(self) -> int:
        frame = self.cmp if self.compact else self.exp
        h = frame.winfo_reqheight() + 2 * self.px(8) + 2 * self.px(3)
        try:
            top = max(0, self.root.winfo_rooty())
            h = min(h, self.root.winfo_screenheight() - top - self.px(40))
        except tk.TclError:
            pass
        return max(h, self.px(60))

    def _fit_height(self):
        """The window grows/shrinks to fit what it's showing (width is the user's)."""
        self._fit_job = None
        try:
            want = self._content_height()
            if abs(want - self.root.winfo_height()) > 2:
                self.root.geometry(f"{self.root.winfo_width()}x{want}")
        except tk.TclError:
            pass

    def _on_wrap_resize(self, e):
        wl = max(self.px(200), e.width - 2 * self.px(12) - 4)
        if wl == getattr(self, "_wl", None):
            return
        self._wl = wl
        for lbl in (self.msg_text, self.verdict, self.reasons, self.notice):
            lbl.config(wraplength=wl)
        for row in self.opp_rows:
            row[4].config(wraplength=wl - self.px(16))
        if not getattr(self, "_fit_job", None):
            self._fit_job = self.root.after_idle(self._fit_height)

    def _on_configure(self, e):
        if e.widget is not self.root:
            return
        if self._save_job:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(600, self._remember_geometry)

    def _remember_geometry(self):
        self._save_job = None
        r = self.root
        try:
            w, h, x, y = r.winfo_width(), r.winfo_height(), r.winfo_x(), r.winfo_y()
        except tk.TclError:
            return
        if w <= 1:
            return
        self.settings.update(x=x, y=y)
        if self.compact:
            self.settings["compact_w"] = w
        else:
            self.settings.update(w=w)
        self.settings["compact"] = self.compact
        self.settings["topmost"] = self.topmost
        save_settings(self.settings_path, self.settings)
        self._tell_vision()

    def _tell_vision(self):
        """Let the reader know where the HUD is so it never mistakes it for the table."""
        v = self.vision_ref() if self.vision_ref else None
        if v is None:
            return
        try:
            r = self.root
            rect = (r.winfo_rootx(), r.winfo_rooty(), r.winfo_width(), r.winfo_height())
            v.exclude_rects = [rect]
        except Exception:
            pass

    def _after_map(self):
        self.capture_excluded = exclude_from_capture(self.root)
        self._tell_vision()

    # ================================================================== controls
    def _key(self, e):
        if isinstance(e.widget, (tk.Entry, tk.Text)):
            return
        k = e.keysym.lower()
        if k == "p":
            self.toggle_pause()
        elif k == "c":
            self.toggle_compact()
        elif k == "l":
            self.run_tool("label")

    def toggle_pause(self):
        if self.tool_busy:
            return
        if self.feed.paused:
            self.feed.resume()
            self.b_pause.config(text="Pause")
        else:
            self.feed.pause()
            self.b_pause.config(text="Resume")
            self.render(UIUpdate("paused", health=self.last.health if self.last else {}))

    def toggle_compact(self):
        self._remember_geometry()
        self.compact = not self.compact
        self.settings["compact"] = self.compact
        self._apply_mode()
        if self.last:
            self.render(self.last)
        self.root.after(50, self._remember_geometry)

    def _set_topmost(self, on: bool):
        try:
            self.root.attributes("-topmost", bool(on))
        except tk.TclError:
            pass

    def toggle_topmost(self):
        self.topmost = not self.topmost
        self._set_topmost(self.topmost)
        self.b_top.config(text="On top" if self.topmost else "Not on top")
        self.b_top.set_accent(False)
        self.settings["topmost"] = self.topmost
        save_settings(self.settings_path, self.settings)
        self.show_notice("Window stays on top of other windows." if self.topmost
                         else "Window can now go behind other windows.")

    def open_stats(self):
        from .ui_stats import StatsWindow
        if self._stats_win is not None and self._stats_win.win.winfo_exists():
            self._stats_win.win.lift()
            self._stats_win.refresh()
            return
        self._stats_win = StatsWindow(self.root, getattr(self.feed, "tracker", None), self.fonts,
                                      on_map=exclude_from_capture)

    def show_notice(self, text: str, color=T.INFO, seconds=6.0):
        self.notice.config(text=text, fg=color)
        self._notice_until = time.time() + seconds
        self._layout_notice(True)
        self.root.after(int(seconds * 1000) + 50, self._expire_notice)

    def _expire_notice(self):
        if time.time() >= self._notice_until:
            self._layout_notice(False)

    def _layout_notice(self, on):
        self._notice_on = on
        self._relayout()

    def _relayout(self):
        """Pack the middle sections that should be visible, in order (only when that set changes)."""
        want = [(self.notice, getattr(self, "_notice_on", False), (self.px(6), 0)),
                (self.msg, getattr(self, "_show_msg", True), 0),
                (self.hand, getattr(self, "_show_hand", False), 0),
                (self.opp_frame, getattr(self, "_show_opps", False), 0),
                (self.seen, getattr(self, "_show_seen", False), 0)]
        key = tuple(on for _, on, _ in want)
        if key == getattr(self, "_layout_key", None):
            return
        self._layout_key = key
        for w, _, _ in want:
            w.pack_forget()
        for w, on, pady in want:
            if on:
                w.pack(fill="x", pady=pady)

    # ------------------------------------------------------------------ tools
    def run_tool(self, name: str):
        if self.tool_busy:
            return
        self.tool_busy = name
        was_paused = self.feed.paused
        self._tool_was_paused = was_paused
        self.feed.pause()
        self._set_topmost(False)  # let the tool's window come to the front
        title, msg = TOOL_TEXT.get(name, ("Working", ""))
        self.render(UIUpdate("busy", title=title, message=msg, health=self.last.health if self.last else {}),
                    force=True)
        for b in (self.b_label, self.b_cal, self.b_pause):
            b.set_enabled(False)
        cmd = self.feed.tool_command(name)
        if cmd is None:  # demo
            self.root.after(2500, lambda: self._tool_done(name, 0, "Demo mode: nothing was changed."))
            return
        threading.Thread(target=self._tool_thread, args=(name, cmd), daemon=True).start()

    def _tool_thread(self, name, cmd):
        tail = ""
        try:
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            try:  # make sure the tool finds Tesseract too, even if it isn't on PATH
                from .ui_checks import find_tesseract
                tess = find_tesseract()
                if tess:
                    env["PATH"] = os.path.dirname(tess) + os.pathsep + env.get("PATH", "")
            except Exception:
                pass
            p = subprocess.Popen(cmd, cwd=PKG_PARENT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
            buf = b""
            out = getattr(sys.stdout, "buffer", None)
            while True:
                chunk = p.stdout.read1(4096) if hasattr(p.stdout, "read1") else p.stdout.read(1)
                if not chunk:
                    break
                buf = (buf + chunk)[-4000:]
                if out is not None:  # echo to the terminal so any prompts still show
                    try:
                        out.write(chunk)
                        out.flush()
                    except Exception:
                        out = None
            rc = p.wait()
            tail = buf.decode("utf-8", "replace")
        except Exception as e:
            rc, tail = -1, f"Couldn't start the {name} tool: {e}"
        self.ui_q.put(("tool", name, rc, tail))

    def _tool_done(self, name, rc, tail):
        self.tool_busy = None
        self.feed.request_reload(full=(name == "calibrate"))
        if not getattr(self, "_tool_was_paused", False):
            self.feed.resume()
            self.b_pause.config(text="Pause")
        self._set_topmost(self.topmost)
        for b in (self.b_label, self.b_cal, self.b_pause):
            b.set_enabled(True)
        lines = [ln.strip() for ln in (tail or "").splitlines() if ln.strip()]
        last_line = lines[-1] if lines else ""
        if rc == 0:
            what = "Card library reloaded." if name == "label" else "Table setup reloaded."
            self.show_notice(f"{what} {last_line}".strip(), T.GOOD, 8)
        else:
            self.show_notice(f"The {name} tool closed with a problem: {last_line[:160]}", T.BAD, 12)
        if self.feed.paused:
            self.render(UIUpdate("paused", health=self.last.health if self.last else {}), force=True)

    # ================================================================== pump
    def pump(self):
        if self._closing:
            return
        latest = None
        try:
            for _ in range(200):
                latest = self.feed.q.get_nowait()
        except queue.Empty:
            pass
        try:
            while True:
                kind, *rest = self.ui_q.get_nowait()
                if kind == "tool":
                    self._tool_done(*rest)
        except queue.Empty:
            pass
        if latest is not None and not self.tool_busy:
            try:
                self.render(latest)
            except Exception as e:  # never let a drawing bug kill the window
                import traceback
                self.render(UIUpdate("error", message="The window had trouble drawing that frame.",
                                     error=traceback.format_exc()), force=True)
                del e
        elif latest is not None and self.last is not None:
            self.last.health = latest.health or self.last.health
        self.root.after(80, self.pump)

    def close(self):
        self._closing = True
        try:
            self._remember_geometry()
        except Exception:
            pass
        try:
            self.feed.stop()
        except Exception:
            pass
        self.root.destroy()

    # ================================================================== rendering
    def render(self, u: UIUpdate, force=False):
        self.last = u
        state = u.state
        pill_text, pill_col = T.STATE_STYLE.get(state, (state.upper(), T.DIM))
        turn = state == "your_turn"
        self.border.config(bg=T.TURN if turn else T.LINE)
        for p in (self.pill, self.cmp_pill):
            p.config(text=f" {pill_text} ", bg=pill_col, fg=T.BG)
        self.b_label.config(text=self._label_text(u.health))
        self.b_label.set_accent(bool((u.health or {}).get("unknown_cards")))
        if state == "paused":
            self.b_pause.config(text="Resume")
        elif not self.tool_busy:
            self.b_pause.config(text="Pause")
        if self.compact:
            self._render_compact(u)
        else:
            self._render_expanded(u)
        if not getattr(self, "_fit_job", None):
            self._fit_job = self.root.after_idle(self._fit_height)

    def _label_text(self, h):
        n = (h or {}).get("unknown_cards")
        return f"Label cards ({n})" if n else "Label cards"

    def _hero_header(self, u: UIUpdate) -> str:
        t, a = u.table, u.advice
        if t is None:
            return ""
        parts = []
        if a is not None and a.position and a.position != "?":
            parts.append(a.position)
        try:
            hero = t.seats[t.hero_seat]
            if hero.stack is not None:
                bb = t.bb or 1
                parts.append(fmt_bb(hero.stack, bb) if bb != 1 else f"{fmt_chips(hero.stack)} bb")
        except Exception:
            pass
        return self.sym.sep.strip().join(f" {p} " for p in parts).strip()

    # ------------------------------------------------------------------ compact
    def _render_compact(self, u: UIUpdate):
        a = u.advice
        if a is not None and u.state in ("your_turn", "not_your_turn"):
            head, sub = action_line(a, u.table)
            self.cmp_action.config(text=head, fg=T.ACTION_COLORS.get(a.action, T.FG))
            eq = "" if a.equity is None else f"win {a.equity:.0%}"
            if a.to_call and a.pot_odds:
                eq += f"  need {a.pot_odds:.0%}"
            self.cmp_eq.config(text=eq.strip())
            _, key = equity_text(a)
            self.cmp_bar.set(a.equity, a.pot_odds if a.to_call else None, VERDICT_COLORS[key], show_text=False)
        else:
            self.cmp_action.config(text=u.title, fg=T.FG if u.state != "error" else T.BAD)
            self.cmp_eq.config(text="")
            self.cmp_bar.set(None)

    # ------------------------------------------------------------------ expanded
    def _render_expanded(self, u: UIUpdate):
        in_hand = u.state in ("your_turn", "not_your_turn") and u.advice is not None
        self.hdr_right.config(text=self._hero_header(u))
        if in_hand:
            self._render_hand(u)
        else:
            self._render_message(u)
        self._show_hand, self._show_msg = in_hand, not in_hand
        self._notice_on = time.time() < self._notice_until
        self._render_opponents(u.opponents if in_hand else [])
        self._render_seen(u)
        self._relayout()
        self._render_health(u.health or {})

    def _render_message(self, u: UIUpdate):
        col = {"error": T.BAD, "not_found": T.BAD, "paused": T.WARN}.get(u.state, T.FG)
        self.msg_title.config(text=u.title, fg=col)
        msg = u.message
        if u.state == "waiting" and u.table is not None:
            msg = "Advice appears as soon as you're dealt cards. Check \"What it sees\" below to make sure it's reading the table right."
        self.msg_text.config(text=msg)
        if u.state == "error" and u.error:
            self.err_toggle.config(text=("Hide details" if self.details_open else "Show details"))
            self.err_toggle.pack(fill="x", pady=(self.px(6), 0))
            self.err_text.config(state="normal")
            self.err_text.delete("1.0", "end")
            self.err_text.insert("1.0", u.error.strip())
            self.err_text.config(state="disabled")
            if self.details_open:
                self.err_box.pack(fill="x", pady=(self.px(4), 0))
            else:
                self.err_box.pack_forget()
        else:
            self.err_toggle.pack_forget()
            self.err_box.pack_forget()

    def _toggle_details(self):
        self.details_open = not self.details_open
        if self.last:
            self.render(self.last)

    def _copy_details(self):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.err_text.get("1.0", "end"))
            self.show_notice("Details copied. Paste them to whoever is helping you.", T.GOOD)
        except tk.TclError:
            pass

    def _render_hand(self, u: UIUpdate):
        a, t = u.advice, u.table
        head, sub = action_line(a, t)
        self.action.config(text=head, fg=T.ACTION_COLORS.get(a.action, T.FG))
        if a.action == "WAIT":
            sub = "Not your turn yet. Here's how your hand is doing."
        self.action_sub.config(text=sub)
        seen = seen_strip(t, u.health)
        self.hero_row.set_cards(seen.get("hero", [None, None]))
        self.board_row.set_cards(seen.get("board", [None] * 5))
        street = (a.street or "").capitalize()
        bits = []
        for x in (a.hand, a.made, street):
            if x and x not in bits:
                bits.append(x)
        self.made.config(text=self.sym.sep.join(bits))
        text, key = equity_text(a)
        self.bar.set(a.equity, a.pot_odds if a.to_call else None, VERDICT_COLORS[key])
        if a.equity is None:
            self.bar.pack_forget()
        else:
            self.bar.pack(fill="x", pady=(self.px(10), self.px(3)), before=self.verdict)
        self.verdict.config(text=text, fg=VERDICT_COLORS[key] if key in ("good", "bad", "close") else T.FG)
        rs = short_reasons(a)
        if rs:
            self.reasons.config(text="\n".join(f"{self.sym.bullet} {r}" for r in rs))
            self.reasons_title.pack(fill="x", pady=(self.px(10), self.px(2)))
            self.reasons.pack(fill="x")
        else:
            self.reasons_title.pack_forget()
            self.reasons.pack_forget()

    def _render_opponents(self, opps):
        self._show_opps = bool(opps)
        if not opps:
            return
        for i, (row, name, badge, nums, tip) in enumerate(self.opp_rows):
            if i >= len(opps):
                row.pack_forget()
                continue
            o = opps[i]
            text, col = T.type_badge(o.get("type"))
            name.config(text=o["name"])
            badge.config(text=f" {text} ", bg=col)
            if o.get("vpip") is not None:
                nums.config(text=f"VPIP {pct(o['vpip'])}  PFR {pct(o['pfr'])}  ({o.get('hands', 0)}h)")
            else:
                nums.config(text=f"{o.get('hands', 0)} hands")
            tip.config(text=o.get("tip", ""))
            row.pack(fill="x", pady=(0, self.px(3)))

    def _toggle_seen(self, initial=False):
        if not initial:
            self.seen_open = not self.seen_open
        arrow = ("▾ " if self.seen_open else "▸ ") if self.sym.glyphs else ("- " if self.seen_open else "+ ")
        self.seen_hdr.config(text=arrow + "WHAT IT SEES  (check for misreads)")
        if self.seen_open:
            self.seen_body.pack(fill="x")
        else:
            self.seen_body.pack_forget()

    def _render_seen(self, u: UIUpdate):
        seen = seen_strip(u.table, u.health) if u.table is not None else {}
        self._show_seen = bool(seen)
        if not seen:
            return
        self.seen_board.set_cards(seen["board"])
        self.seen_hero.set_cards(seen["hero"])
        bb = seen.get("bb") or 1
        pot = seen.get("pot")
        pot_txt = f"Pot {fmt_chips(pot)}" + (f"  ({fmt_bb(pot, bb)})" if pot and bb != 1 else "")
        self.seen_pot.config(text=pot_txt)
        seats = seen["seats"]
        for i, cells in enumerate(self.seat_cells):
            if i >= len(seats):
                for c in cells:
                    c.grid_remove()
                continue
            s = seats[i]
            mark = ("D" if s["dealer"] else " ") + (self.sym.dot if s["in_hand"] else " ")
            nm = s["name"] if len(s["name"]) <= 11 else s["name"][:10] + "."
            name = nm + (" (you)" if s["hero"] and nm.lower() not in ("you", "hero", "?") else "")
            if s["hero"] and nm == "?":
                name = "You"
            money = fmt_chips(s["stack"]) + (f"  bet {fmt_chips(s['bet'])}" if s["bet"] else "")
            fg = T.FG if s["in_hand"] else T.FAINT
            cells[0].config(text=mark, fg=T.GOOD if s["in_hand"] else T.FAINT)
            cells[1].config(text=name, fg=fg)
            cells[2].config(text=money, fg=T.WARN if s["bet"] else fg)
            for c in cells:
                c.grid()

    def _render_health(self, h: dict):
        items = health_items(h, self.sym)
        if self.tool_busy:
            items = [(f"{TOOL_TEXT.get(self.tool_busy, ('Working',))[0]}...", "warn")] + items
        for i, lbl in enumerate(self.health_lbls):
            if i < len(items):
                text, key = items[i]
                lbl.config(text=text, fg=HEALTH_COLORS.get(key, T.DIM))
                lbl.grid(row=i // 4, column=i % 4, sticky="w", padx=(0, self.px(9)))
            else:
                lbl.grid_remove()
        note = unsure_note(h)
        self.unsure.config(text=note)
        if note:
            self.unsure.pack(fill="x", pady=(self.px(4), 0))
        else:
            self.unsure.pack_forget()

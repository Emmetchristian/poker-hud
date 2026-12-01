"""'Player stats' window: a sortable table of every tracked player."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from . import ui_theme as T
from .ui_model import pct, player_table

COLUMNS = [  # key, heading, width, anchor, numeric
    ("name", "Player", 120, "w", False),
    ("hands", "Hands", 56, "e", True),
    ("type", "Type", 130, "w", False),
    ("vpip", "VPIP", 50, "e", True),
    ("pfr", "PFR", 46, "e", True),
    ("3bet", "3B", 42, "e", True),
    ("af", "AF", 42, "e", True),
    ("wtsd", "WTSD", 52, "e", True),
    ("tip", "Top tip", 330, "w", False),
]

HELP = ("VPIP = how often they put money in preflop.  PFR = how often they raise preflop.  "
        "3B = 3-bet %.  AF = aggression (bets+raises per call).  WTSD = how often they go to "
        "showdown after seeing a flop.  Click a column to sort.")


def _style(root, fonts):
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass
    st.configure("Hud.Treeview", background=T.PANEL, fieldbackground=T.PANEL, foreground=T.FG,
                 rowheight=int(fonts.body[1] * 2.6), font=fonts.body, borderwidth=0)
    st.configure("Hud.Treeview.Heading", background=T.PANEL2, foreground=T.DIM, font=fonts.small_bold,
                 relief="flat", borderwidth=0)
    st.map("Hud.Treeview", background=[("selected", "#2d3a52")], foreground=[("selected", T.FG)])
    st.map("Hud.Treeview.Heading", background=[("active", "#2d3240")])
    try:
        st.layout("Hud.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    except tk.TclError:
        pass
    st.configure("Hud.Vertical.TScrollbar", background=T.PANEL2, troughcolor=T.BG, borderwidth=0,
                 arrowcolor=T.DIM, bordercolor=T.BG, lightcolor=T.PANEL2, darkcolor=T.PANEL2, relief="flat")
    st.map("Hud.Vertical.TScrollbar", background=[("active", "#2d3240")])


class StatsWindow:
    def __init__(self, root, tracker, fonts, on_map=None):
        self.tracker = tracker
        self.fonts = fonts
        self.sort_key, self.sort_rev = "hands", True
        self.rows: list[dict] = []
        self.glyphs = T.windowing_system(root) in ("win32", "aqua")
        self.win = w = tk.Toplevel(root)
        w.title("Player stats")
        w.configure(bg=T.BG)
        w.geometry("980x520")
        w.minsize(600, 300)
        _style(root, fonts)

        top = tk.Frame(w, bg=T.BG, padx=14, pady=10)
        top.pack(fill="x")
        tk.Label(top, text="Player stats", bg=T.BG, fg=T.FG, font=fonts.big).pack(side="left")
        self.count = tk.Label(top, text="", bg=T.BG, fg=T.DIM, font=fonts.small)
        self.count.pack(side="left", padx=10)
        from .ui_widgets import FlatButton
        FlatButton(top, "Refresh", self.refresh, fonts, small=True).pack(side="right")
        tk.Label(w, text=HELP, bg=T.BG, fg=T.FAINT, font=fonts.tiny, wraplength=940, justify="left",
                 anchor="w").pack(fill="x", padx=14)

        mid = tk.Frame(w, bg=T.BG, padx=14, pady=8)
        mid.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(mid, columns=[c[0] for c in COLUMNS], show="headings",
                                 style="Hud.Treeview", selectmode="browse")
        for key, head, width, anchor, _num in COLUMNS:
            self.tree.heading(key, text=head, anchor=anchor, command=lambda k=key: self.sort_by(k))
            self.tree.column(key, width=width, anchor=anchor, stretch=(key == "tip"))
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview, style="Hud.Vertical.TScrollbar")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.tag_configure("odd", background="#1d2029")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._show_detail())

        self.detail = tk.Label(w, text="Select a player to see all notes.", bg=T.PANEL, fg=T.FG,
                               font=fonts.body, justify="left", anchor="nw", padx=12, pady=10,
                               wraplength=940)
        self.detail.pack(fill="x", padx=14, pady=(0, 14))
        self.refresh()
        self._tick()
        if on_map:
            w.after(150, lambda: on_map(w))

    def _tick(self):
        if not self.win.winfo_exists():
            return
        self.refresh()
        self.win.after(5000, self._tick)

    def refresh(self):
        try:
            self.rows = player_table(self.tracker)
        except Exception:
            return
        self.count.config(text=f"{len(self.rows)} players")
        self._fill()

    def sort_by(self, key):
        if key == self.sort_key:
            self.sort_rev = not self.sort_rev
        else:
            self.sort_key = key
            self.sort_rev = next(c[4] for c in COLUMNS if c[0] == key)  # numbers: high first
        self._fill()

    def _fill(self):
        sel = self.tree.selection()
        sel_name = sel[0] if sel else None
        num = next(c[4] for c in COLUMNS if c[0] == self.sort_key)

        def k(r):
            v = r.get(self.sort_key)
            if num:
                return (v is not None, v if v is not None else 0)
            return str(v or "").lower()

        rows = sorted(self.rows, key=k, reverse=self.sort_rev)
        if num and not self.sort_rev:  # keep blanks at the bottom either way
            rows = [r for r in rows if r.get(self.sort_key) is not None] + \
                   [r for r in rows if r.get(self.sort_key) is None]
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(rows):
            badge, _ = T.type_badge(r.get("type"))
            af = "-" if r.get("af") is None else f"{r['af']:.1f}"
            vals = [r["name"], r["hands"], badge, pct(r["vpip"]), pct(r["pfr"]), pct(r["3bet"]), af,
                    pct(r["wtsd"]), r["tip"]]
            self.tree.insert("", "end", iid=r["name"], values=vals, tags=("odd",) if i % 2 else ())
        for key, head, *_ in COLUMNS:
            down, up = (" ▼", " ▲") if self.glyphs else (" v", " ^")
            arrow = (down if self.sort_rev else up) if key == self.sort_key else ""
            self.tree.heading(key, text=head + arrow)
        if sel_name and self.tree.exists(sel_name):
            self.tree.selection_set(sel_name)

    def _show_detail(self):
        sel = self.tree.selection()
        if not sel:
            return
        r = next((x for x in self.rows if x["name"] == sel[0]), None)
        if not r:
            return
        badge, _ = T.type_badge(r.get("type"))
        lines = [f"{r['name']}  -  {badge}  -  {r['hands']} hands"]
        lines += [f"  - {n}" for n in r["all_notes"]] or ["  - No notes yet"]
        for sd in r["showdowns"][-3:]:
            lines.append(f"  Showed {' '.join(sd.get('cards', []))} on {' '.join(sd.get('board', []))}"
                         f" ({sd.get('made', '')})")
        self.detail.config(text="\n".join(lines))

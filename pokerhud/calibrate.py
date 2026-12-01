"""Calibration wizard (mark table regions) and card-labelling tool. Uses tkinter."""
from __future__ import annotations

import glob
import json
import os
import time
import tkinter as tk
from tkinter import messagebox, simpledialog

import cv2
import numpy as np
from PIL import Image, ImageTk

from .vision import Vision, _dedupe_key, card_boxes, crop


def _to_tk(img_bgr, max_w=1300, max_h=850):
    h, w = img_bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb).resize((int(w * scale), int(h * scale)))
    return ImageTk.PhotoImage(pil), scale


class Picker:
    """Shows an image and asks the user to drag boxes (or click points) for a list of steps.

    Keys: Enter = accept box, S = skip this step, Esc = cancel.
    """

    def __init__(self, root, img_bgr, steps, title="Calibrate"):
        self.root, self.img, self.steps = root, img_bgr, steps
        self.win = tk.Toplevel(root)
        self.win.title(title)
        self.photo, self.scale = _to_tk(img_bgr)
        self.label = tk.Label(self.win, font=("Helvetica", 15, "bold"), fg="#fff", bg="#222", anchor="w", padx=10)
        self.label.pack(fill="x")
        tk.Label(self.win, text="Drag a box, then press Enter.  S = skip step.  Esc = cancel.",
                 bg="#222", fg="#aaa", anchor="w", padx=10).pack(fill="x")
        self.canvas = tk.Canvas(self.win, width=self.photo.width(), height=self.photo.height(), cursor="cross")
        self.canvas.pack()
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self._down)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._up)
        self.win.bind("<Return>", self._accept)
        self.win.bind("<KeyPress-s>", self._skip)
        self.win.bind("<Escape>", self._cancel)
        self.i, self.result, self.rect, self.start, self.cur = 0, {}, None, None, None
        self.cancelled = False
        self._show()
        self.win.focus_force()

    def _show(self):
        if self.i >= len(self.steps):
            self.win.destroy()
            return
        key, prompt, kind = self.steps[self.i]
        self.label.config(text=f"[{self.i + 1}/{len(self.steps)}] {prompt}" + (" (click once)" if kind == "point" else ""))

    def _down(self, e):
        self.start = (e.x, e.y)
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="#ff0", width=2)

    def _drag(self, e):
        if self.rect:
            self.canvas.coords(self.rect, self.start[0], self.start[1], e.x, e.y)

    def _up(self, e):
        x0, y0 = self.start
        self.cur = (min(x0, e.x), min(y0, e.y), abs(e.x - x0), abs(e.y - y0))
        if self.steps[self.i][2] == "point":
            self.cur = (e.x, e.y, 1, 1)
            self._accept()

    def _accept(self, _e=None):
        if not self.cur:
            return
        s = self.scale
        x, y, w, h = self.cur
        self.result[self.steps[self.i][0]] = [int(x / s), int(y / s), max(1, int(w / s)), max(1, int(h / s))]
        if self.rect:
            self.canvas.itemconfig(self.rect, outline="#0f0")
            self.canvas.create_text(x + 3, y + 3, text=self.steps[self.i][0], anchor="nw", fill="#0f0")
        self.rect, self.cur = None, None
        self.i += 1
        self._show()

    def _skip(self, _e=None):
        self.i += 1
        self._show()

    def _cancel(self, _e=None):
        self.cancelled = True
        self.win.destroy()

    def run(self):
        self.root.wait_window(self.win)
        return None if self.cancelled else self.result


def _grab_monitor(monitor_idx=1):
    import mss
    with mss.mss() as sct:
        mon = sct.monitors[monitor_idx]
        shot = np.array(sct.grab(mon))
    img = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
    return img, mon, img.shape[1] / mon["width"]


def _interp(a, b, n):
    return [[int(a[0] + (b[0] - a[0]) * k / (n - 1)), int(a[1] + (b[1] - a[1]) * k / (n - 1)), a[2], a[3]]
            for k in range(n)]


def calibrate(config_path: str, monitor_idx: int = 1):
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("Calibrate", "Open the poker table in Chrome and leave it where it will stay.\n"
                        "Best time: a hand at showdown, with board cards and the dealer button visible.\n\n"
                        "Click OK, then drag a box around the whole table.")
    full, mon, scale = _grab_monitor(monitor_idx)
    r = Picker(root, full, [("table", "Drag around the whole poker table", "box")]).run()
    if not r:
        return
    x, y, w, h = r["table"]
    table = [int(mon["left"] + x / scale), int(mon["top"] + y / scale), int(w / scale), int(h / scale)]
    img = crop(full, r["table"])

    n = simpledialog.askinteger("Seats", "How many seats at the table (including you)?", minvalue=2, maxvalue=10,
                                initialvalue=6, parent=root)
    if not n:
        return
    messagebox.showinfo("Seats", "Seats are numbered clockwise starting with YOU as seat 0.")
    steps = [("pot", "Pot amount text", "box"),
             ("board1", "FIRST board card (left-most slot)", "box"),
             ("board5", "FIFTH board card (right-most slot), same size", "box"),
             ("hero1", "YOUR first hole card", "box"),
             ("hero2", "YOUR second hole card", "box"),
             ("buttons", "Your action buttons (Fold/Call/Raise) - optional", "box"),
             ("felt", "Click a plain spot of table felt", "point")]
    for i in range(n):
        who = "YOUR" if i == 0 else f"Seat {i}'s"
        steps += [(f"s{i}_name", f"{who} name", "box"), (f"s{i}_stack", f"{who} chip stack number", "box"),
                  (f"s{i}_bet", f"{who} bet amount (where it shows in front of them)", "box"),
                  (f"s{i}_cards", f"{who} hole cards / card backs area", "box"),
                  (f"s{i}_dealer", f"Where the dealer button sits when it's {who.lower().replace('your', 'yours')}", "box")]
    r2 = Picker(root, img, steps, "Mark regions").run()
    if r2 is None:
        return
    bb = simpledialog.askfloat("Blinds", "Big blind amount (as shown in chips)?", initialvalue=2.0, parent=root)
    pib = messagebox.askyesno("Pot", "Does the pot number already include the current street's bets?")

    fx, fy = r2.get("felt", [5, 5])[:2]
    felt = img[fy, fx].tolist()
    board = _interp(r2["board1"], r2["board5"], 5) if "board1" in r2 and "board5" in r2 else []
    seats = []
    for i in range(n):
        seats.append({k: r2.get(f"s{i}_{k}") for k in ("name", "stack", "bet", "cards", "dealer")})
    cfg = {"table": table, "monitor": monitor_idx, "hero_seat": 0, "big_blind": bb or 1.0,
           "pot_includes_bets": pib, "felt_bgr": felt, "pot": r2.get("pot"), "board": board,
           "hero_cards": [b for b in (r2.get("hero1"), r2.get("hero2")) if b], "action_buttons": r2.get("buttons"),
           "seats": seats, "card_match_threshold": 0.80, "felt_tolerance": 45,
           "in_hand_threshold": 0.25, "dealer_threshold": 0.30, "poll_seconds": 0.4, "equity_iters": 2500}
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=1)
    # picture of the table for the tracker (finds it again after the window moves)
    data_dir = os.path.join(os.path.dirname(os.path.abspath(config_path)), "data")
    os.makedirs(data_dir, exist_ok=True)
    anchor = img if (img.shape[1], img.shape[0]) == (table[2], table[3]) else \
        cv2.resize(img, (table[2], table[3]), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(data_dir, "table_anchor.png"), anchor)
    prev = img.copy()
    for box in board + cfg["hero_cards"] + [cfg["pot"]] + [b for s in seats for b in s.values() if b]:
        if box:
            cv2.rectangle(prev, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 255, 255), 1)
    cv2.imwrite(os.path.join(os.path.dirname(config_path), "calibration_preview.png"), prev)
    messagebox.showinfo("Done", f"Saved {config_path}\nNext: run `python -m pokerhud label` to teach it the cards.")
    root.destroy()


# ------------------------------------------------------------------ card labelling
def _norm_label(t: str) -> str | None:
    t = t.strip().replace(" ", "")
    if t.startswith("10"):
        t = "T" + t[2:]
    if len(t) == 2 and t[0].upper() in "23456789TJQKA" and t[1].lower() in "shdc":
        return t[0].upper() + t[1].lower()
    return None


class _Labeler:
    """One crop at a time; the reader's guess is pre-filled, so Enter accepts it."""

    def __init__(self, root, crops):
        self.root, self.crops, self.i, self.labels = root, crops, 0, []
        self.win = tk.Toplevel(root)
        self.win.title("Label cards")
        tk.Label(self.win, text="Type the card like  Ah  Td  7c  Qs  and press Enter.\n"
                 "If the guess is right just press Enter.  Blank + Enter = skip (not a card / can't tell).  "
                 "Esc = stop.", justify="left").pack(padx=10, pady=6)
        self.img_label = tk.Label(self.win)
        self.img_label.pack(padx=10)
        self.hint = tk.Label(self.win, fg="#555", justify="left")
        self.hint.pack(padx=10)
        self.entry = tk.Entry(self.win, font=("Helvetica", 18), width=6, justify="center")
        self.entry.pack(pady=8)
        self.entry.bind("<Return>", self._next)
        self.win.bind("<Escape>", lambda e: self.win.destroy())
        self._show()
        self.entry.focus_force()

    def _show(self):
        if self.i >= len(self.crops):
            self.win.destroy()
            return
        _, img, guess, why = self.crops[self.i]
        h, w = img.shape[:2]
        k = max(1, int(160 / max(h, 1)))
        big = cv2.resize(img, (w * k, h * k), interpolation=cv2.INTER_NEAREST)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)))
        self.img_label.config(image=self.photo)
        self.hint.config(text=(f"Guess: {guess}" if guess else "No guess") + (f"  ({why})" if why else ""))
        self.entry.delete(0, "end")
        if guess:
            self.entry.insert(0, guess)
            self.entry.select_range(0, "end")
        self.win.title(f"Label cards ({self.i + 1}/{len(self.crops)})")

    def _next(self, _e=None):
        t = self.entry.get().strip()
        if t:
            lab = _norm_label(t)
            if lab is None:
                messagebox.showwarning("Format", "Use rank+suit, e.g. Ah, Td, 7c")
                return
            self.labels.append((self.crops[self.i], lab))
        else:
            self.labels.append((self.crops[self.i], None))
        self.i += 1
        self._show()


def collect_crops(v: Vision, img=None):
    """Crops to label: saved unsure cards plus any card on the live table the reader
    can't read with confidence. Non-cards are skipped (and removed from unknown_cards).
    Returns [(path or None, crop, guess or None, why)]."""
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(v.unknown_dir, "*.png"))):
        im = cv2.imread(p)
        if im is None:
            continue
        label, _, info = v.rec.recognize(im)
        if not info.get("is_card"):
            try:
                os.remove(p)  # results badges, popups: not cards
            except OSError:
                pass
            continue
        seen.add(_dedupe_key(im))
        out.append((p, im, label, "" if label and not info.get("provisional") else info.get("why", "")))
    if img is not None:
        regions = [(crop(img, b), 1) for b in v.cfg.get("board", []) + v.cfg.get("hero_cards", []) if b]
        regions += [(crop(img, s["cards"]), 2) for s in v.cfg.get("seats", []) if s.get("cards")]
        for reg, n in regions:
            faces = card_boxes(reg, n)
            if n == 2 and len(faces) != 2:
                continue
            for t in faces:
                if not v.card_present(t):
                    continue
                label, _, info = v.rec.recognize(t)
                if info.get("is_card") and (label is None or info.get("provisional")) \
                        and _dedupe_key(t) not in seen:
                    seen.add(_dedupe_key(t))
                    out.append((None, t, label, info.get("why", "")))
    return out


def learn_labels(v: Vision, labelled):
    """Teach the glyph bank; keep the labelled crops in card_templates (so `cards audit`
    can re-learn from them). Returns how many were learned."""
    os.makedirs(v.template_dir, exist_ok=True)
    n = 0
    for (path, img, _guess, _why), label in labelled:
        if label is None:
            continue
        if v.rec.learn(img, label):
            n += 1
            cv2.imwrite(os.path.join(v.template_dir, f"{label}_{int(time.time() * 1000)}_{n}.png"), img)
        else:
            print(f"  could not learn {label} from that crop (colour doesn't match the suit, or no clear corner)")
            continue
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
    if n:
        v.rec.save()
    return n


def label_cards(cfg: dict, data_dir: str):
    v = Vision(cfg, data_dir)
    img = None
    try:
        img = v.grab()
        if img is None:
            print("Live capture skipped: the table isn't visible right now.")
    except Exception as e:  # capture can fail without screen permission
        print("Live capture skipped:", e)
    crops = collect_crops(v, img)
    cov = v.rec.coverage()
    if not crops:
        print(f"Nothing new to label. Readable cards: {cov['readable']} / 52 "
              f"(ranks {cov['ranks'] or '-'}, suits {cov['suits'] or '-'})")
        return
    root = tk.Tk()
    root.withdraw()
    lab = _Labeler(root, crops)
    root.wait_window(lab.win)
    n = learn_labels(v, lab.labels)
    cov = v.rec.coverage()
    print(f"Learned {n} cards. Readable cards: {cov['readable']} / 52 "
          f"(missing ranks: {cov['missing_ranks'] or 'none'}, missing suits: {cov['missing_suits'] or 'none'})")
    root.destroy()

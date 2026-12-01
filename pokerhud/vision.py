"""Screen reading: capture the table region, OCR numbers/names, recognise cards.

Everything is driven by config.json, produced by `python -m pokerhud calibrate`.
Boxes are [x, y, w, h] relative to the table region.

Cards are read by recognize.CardRecognizer (rank and suit glyphs in the card corner).
The table is found on screen every frame by locator.Locator, so moving the window
doesn't need a recalibration.
"""
from __future__ import annotations

import glob
import os
import re
import time

import cv2
import numpy as np
import pytesseract

from . import recognize as R
from .locator import Locator, box_mask, config_boxes, yellow_free
from .models import Seat, TableState

MAX_UNKNOWN = 300  # cap on saved unsure card crops
NUM_CFG = "--psm 7 -c tessedit_char_whitelist=0123456789.,$KMBkmb"


def crop(img, box):
    if not box:
        return np.zeros((0, 0, 3), np.uint8)
    x, y, w, h = [int(v) for v in box]
    return img[max(0, y): y + h, max(0, x): x + w]


def parse_amount(text: str) -> float | None:
    t = text.replace(",", "").replace("$", "").replace(" ", "").upper()
    m = re.search(r"(\d+(?:\.\d+)?)([KMB]?)", t)
    if not m:
        return None
    return float(m.group(1)) * {"K": 1e3, "M": 1e6, "B": 1e9}.get(m.group(2), 1)


def _prep_text(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    if g.mean() < 127:
        g = 255 - g
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.copyMakeBorder(th, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)


_CACHE: dict = {}


def _cached(kind, img, fn):
    """OCR is the slow part (~50ms a call); skip it when a region hasn't changed."""
    key = (kind, img.shape, hash(img.tobytes()))
    if key not in _CACHE:
        if len(_CACHE) > 4000:
            _CACHE.clear()
        _CACHE[key] = fn(img)
    return _CACHE[key]


def ocr_number(img) -> float | None:
    if img.size == 0:
        return None
    return _cached("num", img, lambda im: parse_amount(
        pytesseract.image_to_string(_prep_text(im), config=NUM_CFG)))


def ocr_text(img) -> str:
    if img.size == 0:
        return ""
    return _cached("txt", img, lambda im: re.sub(
        r"[^\w .\-]", "", pytesseract.image_to_string(_prep_text(im), config="--psm 7")).strip())


def light_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] > 170) & (hsv[..., 1] < 70)).astype(np.uint8)


def fit_card(img, box, pad=12):
    """Crop of the card under a board box, even when the box was drawn a few px too
    small or off (which clips the rank glyph): look in a slightly larger area and take
    the light card face that overlaps the box most. Falls back to the box itself."""
    if not box:
        return np.zeros((0, 0, 3), np.uint8)
    x, y, w, h = [int(v) for v in box]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    reg = img[y0:y1, x0:x1]
    if reg.size == 0:
        return crop(img, box)
    m = light_mask(reg)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # no closing: keep gaps between cards
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return crop(img, box)
    bx0, by0 = x - x0, y - y0
    inbox = np.zeros(m.shape, bool)
    inbox[max(0, by0):by0 + h, max(0, bx0):bx0 + w] = True
    best, bo = 0, 0
    for i in range(1, n):
        o = int(((lab == i) & inbox).sum())
        if o > bo:
            best, bo = i, o
    if bo < 0.3 * w * h:
        return crop(img, box)
    cx, cy, cw, ch = st[best][:4]
    if cw > 1.6 * w or ch > 1.6 * h:  # merged with something big: don't trust it
        return crop(img, box)
    return reg[cy:cy + ch, cx:cx + cw]


def _split_col(blob):
    """Where the front (right) card starts in a blob of two overlapping cards: the
    shadow along its left edge is the darkest column of the card faces' upper part."""
    h, w = blob.shape[:2]
    v = blob[: max(4, int(h * 0.7))].max(axis=2).astype(np.float32)
    prof = v.mean(axis=0)
    lo, hi = int(w * 0.3), int(w * 0.7)
    if hi - lo < 3:
        return w // 2
    seg = prof[lo:hi]
    j = int(np.argmin(seg))
    if seg[j] > np.median(prof[lo:hi]) - 8:
        return w // 2
    # step right off the shadow onto the front card's face
    k = lo + j
    while k + 1 < hi and prof[k + 1] < prof[k] + 0.5 * (np.median(seg) - prof[k]) and prof[k + 1] < np.median(seg) - 4:
        k += 1
    return k + 1


def card_boxes(img, max_cards=2):
    """Find face-up cards (light rectangles) inside a region; returns tight crops left to right."""
    if img.size == 0:
        return []
    m = light_mask(img)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    area_min = 0.12 * img.shape[0] * img.shape[1] / max_cards
    if max_cards == 1:  # the biggest card face, not a sliver of a neighbour
        big = [i for i in range(1, n) if stats[i][4] >= area_min]
        if not big:
            return []
        x, y, w, h = stats[max(big, key=lambda i: stats[i][4])][:4]
        return [img[y:y + h, x:x + w]]
    boxes = sorted([tuple(stats[i][:4]) for i in range(1, n) if stats[i][4] >= area_min], key=lambda b: b[0])
    out = []
    for x, y, w, h in boxes:
        if max_cards >= 2 and len(boxes) == 1 and w > 1.1 * h:  # two overlapping cards in one blob
            sx = _split_col(img[y:y + h, x:x + w])
            out += [img[y:y + h, x:x + sx], img[y:y + h, x + max(0, sx - 1):x + w]]
        else:
            out.append(img[y:y + h, x:x + w])
    return out[:max_cards]


def _dedupe_key(img):
    """Small fingerprint of a card crop, so the same card isn't saved every frame."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t = cv2.resize(g, (12, 16), interpolation=cv2.INTER_AREA)
    return (t // 32).tobytes()


class Vision:
    def __init__(self, cfg: dict, data_dir: str, locate: bool = True):
        self.cfg = cfg
        self.data_dir = data_dir
        self.root_dir = os.path.dirname(os.path.abspath(data_dir))
        os.makedirs(data_dir, exist_ok=True)
        self.template_dir = os.path.join(data_dir, "card_templates")
        self.suspect_dir = os.path.join(data_dir, "suspect_cards")
        self.unknown_dir = os.path.join(data_dir, "unknown_cards")
        os.makedirs(self.unknown_dir, exist_ok=True)
        R.FELT_BGR = np.array(cfg.get("felt_bgr", [40, 100, 40]), dtype=np.int16)
        self.felt = np.array(cfg.get("felt_bgr", [40, 100, 40]), dtype=np.float32)
        self._rec = None
        self._sct = None
        self._seen_unknown: set = set()
        self._n_unknown = None
        self.locator = self._make_locator() if locate else None
        self.status = {"table_found": None, "scale": 1.0, "moved": False, "unknown_cards": 0, "known_cards": 0,
                       "last_unsure": [], "known_ranks": "", "known_suits": "", "cards_read": 0,
                       "tracking": self.locator is not None, "grab_ms": 0.0}
        self._unsure: list = []
        self._read_count = 0

    # -------------------------------------------------------------- card recognizer
    @property
    def rec(self) -> R.CardRecognizer:
        """Glyph bank; built from data/card_templates the first time (old installs)."""
        if self._rec is None:
            rec = R.CardRecognizer(self.data_dir)
            if not rec.loaded and glob.glob(os.path.join(self.template_dir, "*.png")):
                print("First run with the new card reader: learning from your saved cards...")
                R.bootstrap(rec, self.template_dir, self.suspect_dir)
                rec.save()
            self._rec = rec
            self._update_card_status()
        return self._rec

    def reload_cards(self):
        self._rec = None
        return self.rec

    def _update_card_status(self):
        cov = self._rec.coverage() if self._rec is not None else None
        if cov:
            self.status.update(known_ranks=cov["ranks"], known_suits=cov["suits"], known_cards=cov["readable"])
        self.status["unknown_cards"] = self._count_unknown()

    def _count_unknown(self):
        if self._n_unknown is None:
            try:
                files = [f for f in os.listdir(self.unknown_dir) if f.lower().endswith(".png")]
            except OSError:
                files = []
            self._n_unknown = len(files)
            for f in files[:MAX_UNKNOWN]:
                im = cv2.imread(os.path.join(self.unknown_dir, f))
                if im is not None:
                    self._seen_unknown.add(_dedupe_key(im))
        return self._n_unknown

    # -------------------------------------------------------------- capture
    def _make_locator(self):
        t = self.cfg.get("table")
        if not t:
            return None
        anchor = None
        p = os.path.join(self.data_dir, "table_anchor.png")
        if os.path.exists(p):
            anchor = cv2.imread(p)
        if anchor is None:  # installs calibrated before tracking existed
            prev = os.path.join(self.root_dir, "calibration_preview.png")
            if os.path.exists(prev):
                im = cv2.imread(prev)
                if im is not None:
                    anchor = yellow_free(im)
                    try:
                        cv2.imwrite(p, anchor)
                    except Exception:
                        pass
        if anchor is None:
            return None
        W, H = int(t[2]), int(t[3])
        if anchor.shape[1] != W or anchor.shape[0] != H:
            anchor = cv2.resize(anchor, (W, H), interpolation=cv2.INTER_AREA)
        try:
            return Locator(anchor, box_mask(anchor.shape, config_boxes(self.cfg)), start=(t[0], t[1]))
        except Exception:
            return None

    @property
    def exclude_rects(self):
        return self.locator.exclude_rects if self.locator is not None else []

    @exclude_rects.setter
    def exclude_rects(self, rects):
        """Screen rects to ignore (the HUD window), set by the UI."""
        if self.locator is not None:
            self.locator.exclude_rects = list(rects or [])

    def grab(self):
        """Table image (calibration-sized, so config boxes apply), or None when the table
        isn't visible. Never returns a crop of something else."""
        t0 = time.perf_counter()
        if self.locator is not None:
            img = self.locator.grab()
            st = self.locator.state
            t = self.cfg["table"]
            found = img is not None
            self.status["table_found"] = found
            if found and st is not None:
                self.status["scale"] = round(float(st[2]), 3)
                self.status["moved"] = bool(abs(st[0] - t[0]) > 2 or abs(st[1] - t[1]) > 2 or abs(st[2] - 1) > 0.01)
                self.status["table_rect"] = [int(round(st[0])), int(round(st[1])),
                                             int(round(t[2] * st[2])), int(round(t[3] * st[2]))]
            self.status["grab_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return img
        import mss
        if self._sct is None:
            self._sct = mss.mss()
        t = self.cfg["table"]
        shot = self._sct.grab({"left": t[0], "top": t[1], "width": t[2], "height": t[3]})
        self.status["table_found"] = True
        self.status["grab_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2BGR)

    def close(self):
        if self.locator is not None:
            self.locator.close()
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

    # -------------------------------------------------------------- primitives
    def felt_diff(self, img) -> float:
        if img.size == 0:
            return 0.0
        d = np.linalg.norm(img.astype(np.float32) - self.felt, axis=2)
        return float((d > self.cfg.get("felt_tolerance", 45)).mean())

    @staticmethod
    def card_present(img) -> bool:
        if img.size == 0:
            return False
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        light = (hsv[..., 2] > 170) & (hsv[..., 1] < 70)
        return light.mean() > 0.35

    def _save_unknown(self, img):
        n = self._count_unknown()
        if n >= MAX_UNKNOWN:
            return False
        key = _dedupe_key(img)
        if key in self._seen_unknown:
            return False
        self._seen_unknown.add(key)
        try:
            cv2.imwrite(os.path.join(self.unknown_dir, f"unk_{int(time.time() * 1000)}.png"), img)
            self._n_unknown = n + 1
            self.status["unknown_cards"] = self._n_unknown
        except Exception:
            return False
        return True

    def recognize(self, img, tight=True):
        """(label or None, confidence, info) for a card crop; see CardRecognizer.recognize."""
        if img is None or img.size == 0 or not self.card_present(img):
            return None, 0.0, {"is_card": False, "why": "no card"}
        if tight:
            boxes = card_boxes(img, 1)
            if boxes:
                img = boxes[0]
        label, conf, info = self.rec.recognize(img)
        info["crop"] = img
        return label, conf, info

    def read_card(self, img, save_unknown=True, tight=True, where: str = "card") -> str | None:
        """Card label, or None. Non-cards (results badges, popups) give None silently;
        a real card it isn't sure about is saved to data/unknown_cards for labelling."""
        label, conf, info = self.recognize(img, tight)
        if not info.get("is_card"):
            return None
        crop_img = info.pop("crop", img)
        if label and not info.get("provisional"):
            self._read_count += 1
            return label
        if label:  # read by OCR alone (a rank never labelled): use it, but ask to confirm
            self._read_count += 1
            self._unsure.append((where, f"read as {label} by text recognition only; please confirm it"))
        else:
            self._unsure.append((where, info.get("why", "unsure")))
        if save_unknown:
            self._save_unknown(crop_img)
        return label

    # -------------------------------------------------------------- full read
    def read(self, img) -> TableState:
        c = self.cfg
        _ = self.rec  # make sure the glyph bank is ready
        self._unsure, self._read_count = [], 0
        board = []
        for k, box in enumerate(c["board"]):
            card = self.read_card(fit_card(img, box), where=f"board {k + 1}")
            if card is None:
                break
            board.append(card)
        hero_cards = [self.read_card(crop(img, b), where=f"hero {k + 1}") for k, b in enumerate(c["hero_cards"]) if b]
        hero_cards = hero_cards if len(hero_cards) == 2 and all(hero_cards) else []

        seats, dealer = [], None
        for i, sc in enumerate(c["seats"]):
            name = ocr_text(crop(img, sc["name"])) if sc.get("name") else ""
            stack = ocr_number(crop(img, sc["stack"])) if sc.get("stack") else None
            bet = ocr_number(crop(img, sc["bet"])) if sc.get("bet") else None
            seat = Seat(idx=i, name=name, stack=stack, bet=bet or 0.0)
            if sc.get("cards") and i != c["hero_seat"]:
                cimg = crop(img, sc["cards"])
                seat.in_hand = self.felt_diff(cimg) > c.get("in_hand_threshold", 0.25)
                faces = card_boxes(cimg, 2)  # face-up cards at showdown
                if len(faces) == 2:
                    shown = [self.read_card(f, tight=False, where=f"seat {i} card {k + 1}") for k, f in enumerate(faces)]
                    if all(shown):
                        seat.cards = shown
            elif sc.get("cards"):
                seat.in_hand = self.felt_diff(crop(img, sc["cards"])) > c.get("in_hand_threshold", 0.25)
            if i == c["hero_seat"]:
                seat.in_hand = bool(hero_cards)
            if sc.get("dealer") and self.felt_diff(crop(img, sc["dealer"])) > c.get("dealer_threshold", 0.3):
                dealer = i
            seats.append(seat)

        pot = ocr_number(crop(img, c["pot"])) if c.get("pot") else 0.0
        hero_to_act = None
        if c.get("action_buttons"):
            txt = ocr_text(crop(img, c["action_buttons"])).upper()
            hero_to_act = any(w in txt for w in ("FOLD", "CALL", "CHECK", "RAISE", "BET"))
        self.status["last_unsure"] = list(self._unsure)
        self.status["cards_read"] = self._read_count
        self._update_card_status()
        return TableState(seats=seats, hero_seat=c["hero_seat"], hero_cards=hero_cards, board=board,
                          pot=pot or 0.0, dealer_seat=dealer, bb=c.get("big_blind", 1.0),
                          pot_includes_bets=c.get("pot_includes_bets", False), hero_to_act=hero_to_act)

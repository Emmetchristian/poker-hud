"""Card recognizer that reads the corner of a card: rank glyph + suit pip, separately.

Why: comparing whole cards fails because most of a card is plain white, so every
card looks ~85% like every other card. The corner glyphs are what differ.

Rank and suit are learned independently, so knowing 6s and Jd is enough to read
6d and Js. Known ranks come from labelled cards; 9 is synthesised by rotating a
learned 6 (same glyph upside down). A rank that has never been labelled can be
read by Tesseract alone, but only when two different OCR passes agree; such reads
are marked provisional so the caller keeps the crop for the user to confirm.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np

G = 28  # glyph raster size
RH = 40  # height of the stored raw glyph (for clipped-glyph matching)
RANKS = "23456789TJQKA"
SUITS = "shdc"
SUIT_COLOR = {"s": "black", "c": "black", "h": "red", "d": "red"}
BANK_VERSION = 3
HOLE_PENALTY = 0.15  # learned sample has a different number of enclosed holes than the glyph

FELT_BGR = np.array([104, 157, 87], np.int16)  # overwritten from config


# ------------------------------------------------------------------ segmentation
def _light(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (hsv[..., 2] > 165) & (hsv[..., 1] < 75)


def card_face(img):
    """Crop to the largest light (card-face) region. Returns (crop, hull mask) or (None, None)."""
    face, hull, _ = _face(img)
    return face, hull


def _face(img):
    if img is None or img.size == 0 or img.ndim != 3:
        return None, None, None
    m = _light(img).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, None, None
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, a = st[i]
    if a < 0.2 * img.shape[0] * img.shape[1] or h < 20 or w < 15:
        return None, None, None
    comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(comp)
    cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
    return img[y:y + h, x:x + w], hull.astype(bool), (int(y), int(x))


def _ink(face, inside):
    """Printed pixels (rank, pips): dark in min(G,B), which is true for red AND black ink,
    so both colours get the same stroke width. Returns (ink mask, redness map)."""
    f = face.astype(np.int16)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    m = np.minimum(g, b)
    vals = m[inside] if inside.any() else m.ravel()
    bg = float(np.percentile(vals, 75))
    lo = float(np.percentile(vals, 1))
    thr = bg - max(55.0, 0.5 * (bg - lo))
    felt = np.abs(f - FELT_BGR).sum(axis=2) < 70
    ink = (m < thr) & inside & ~felt
    return ink, (r - np.maximum(g, b))


def _components(mask, min_px):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(lab == i, tuple(int(v) for v in st[i][:4])) for i in range(1, n) if st[i][4] >= min_px]


def _blue_box_fix(face):
    """Winning cards on PokerNow put the rank in a blue box (white glyph). Turn that
    into dark-on-white so the normal path works."""
    f = face.astype(np.int16)
    blue = (f[..., 0] - np.maximum(f[..., 1], f[..., 2]) > 45) & (f[..., 0] > 120)
    if blue.mean() < 0.01:
        return face
    out = face.copy()
    H, W = face.shape[:2]
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8))
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 30 or x > 0.5 * W or y > 0.5 * H or w > 0.6 * W:  # only a rank box in the corner
            continue
        roi = out[y:y + h, x:x + w]
        box = lab[y:y + h, x:x + w] == i
        roi[box] = 255
        roi[~box] = 30
        out[y:y + h, x:x + w] = roi
    return out


def _fit_edge(pts):
    """Robust line fit v = a*u + b over (u, v) points. Returns (a, b, inliers) or None."""
    if len(pts) < 8:
        return None
    u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    keep = np.ones(len(u), bool)
    a = b = 0.0
    for _ in range(3):
        if keep.sum() < 8:
            return None
        a, b = np.polyfit(u[keep], v[keep], 1)
        res = np.abs(v - (a * u + b))
        keep = res <= max(1.5, np.percentile(res, 60))
    if np.abs(v[keep] - (a * u[keep] + b)).mean() > 1.2:
        return None
    return a, b, int(keep.sum())


def card_tilt(img):
    """Rotation of the card in degrees (positive = turned clockwise) and its top-left
    corner, from the top and left edges of the light card face. (0, None) if unsure."""
    m = _light(img).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return 0.0, None
    i = 1 + int(np.argmax(st[1:, 4]))
    x0, y0, w, h, _ = st[i]
    comp = lab == i
    est = []
    cols = np.arange(x0 + int(0.12 * w), x0 + int(0.6 * w))
    tops = np.array([(c, np.argmax(comp[:, c])) for c in cols if comp[:, c].any()])
    if len(tops):
        tops = tops[tops[:, 1] > 0]  # touching the crop top: edge not visible
    top = _fit_edge(tops) if len(tops) else None
    rows = np.arange(y0 + int(0.12 * h), y0 + int(0.6 * h))
    lefts = np.array([(r, np.argmax(comp[r, :])) for r in rows if comp[r, :].any()])
    if len(lefts):
        lefts = lefts[lefts[:, 1] > 0]
    left = _fit_edge(lefts) if len(lefts) else None
    if top:
        est.append((np.degrees(np.arctan(top[0])), top[2]))
    if left:
        est.append((-np.degrees(np.arctan(left[0])), left[2]))
    if not est:
        return 0.0, None
    if len(est) == 2 and abs(est[0][0] - est[1][0]) <= 3:
        ang = (est[0][0] * est[0][1] + est[1][0] * est[1][1]) / (est[0][1] + est[1][1])
    else:
        ang = est[0][0] if top else est[-1][0]
    if abs(ang) > 15:
        return 0.0, None
    corner = None
    if top and left:  # intersect y = a1 x + b1 and x = a2 y + b2
        a1, b1, _ = top
        a2, b2, _ = left
        yc = (a1 * b2 + b1) / max(1e-6, 1 - a1 * a2)
        corner = (a2 * yc + b2, yc)
    return float(ang), corner


def deskew(img, min_deg=1.2):
    """Rotate a tilted card upright. Returns (image, valid mask) where valid marks pixels
    that came from inside the original crop."""
    ang, corner = card_tilt(img)
    valid = np.ones(img.shape[:2], np.uint8)
    if abs(ang) < min_deg:
        return img, valid.astype(bool)
    h, w = img.shape[:2]
    c = corner if corner is not None else (w / 2, h / 2)
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
    felt = tuple(int(v) for v in FELT_BGR)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=felt)
    valid = cv2.warpAffine(valid, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, valid.astype(bool)


def corner_glyphs(img, straighten=True):
    """Returns dict(rank=glyph, suit=glyph, color='red'|'black', ...) or None."""
    if img is None or img.size == 0 or img.ndim != 3:
        return None
    img = _blue_box_fix(img)
    if straighten:
        img, valid = deskew(img)
    else:
        valid = np.ones(img.shape[:2], bool)
    face, inside, org = _face(img)
    if face is None:
        return None
    fy, fx = org
    valid = valid[fy:fy + face.shape[0], fx:fx + face.shape[1]]
    H, W = face.shape[:2]
    inside = inside & valid
    ink, redness = _ink(face, inside)
    comps = _components(ink, max(6, int(H * W * 0.0012)))
    # where a glyph would be cut off: the crop's border, or what rotation brought in from outside
    edge = cv2.dilate((~valid).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if fx <= 1:
        edge[:, :2] = True
    if fy <= 1:
        edge[:2, :] = True
    edge_rot = cv2.dilate((~valid).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # thin band just inside the card outline: shadows of tilted/overlapping cards live here
    band = inside & ~cv2.erode(inside.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    band &= ~edge
    cand = []
    for m, (x, y, w, h) in comps:
        if (m & band).sum() > 0.5 * m.sum():
            continue
        if h > 0.45 * H or w > 0.65 * W:  # table edge or an overlay
            continue
        if x > 0.55 * W or y > 0.6 * H:
            continue
        if y + h >= H - 1 or x + w >= W - 1:  # hangs off the bottom/right: not a corner glyph
            continue
        if h < 0.1 * H or w > 2.5 * h:  # shadow lines along the card edge, badge text
            continue
        cand.append((m, (x, y, w, h)))
    if not cand:
        return None
    # rank = top-most glyph (plus its horizontal neighbours, e.g. "1" + "0")
    cand.sort(key=lambda c: c[1][1])
    top = cand[0][1]
    cand = [(m, b, k) for k, (m, b) in enumerate(cand)]
    rank_parts = [c for c in cand if abs(c[1][1] - top[1]) <= 0.35 * top[3] + 2
                  and c[1][0] < top[0] + 3 * max(top[2], top[3])]
    rmask = np.zeros_like(ink)
    rank_ids = {c[2] for c in rank_parts}
    for m, _, _ in rank_parts:
        rmask |= m
    ys, xs = np.where(rmask)
    rb = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    rw = rb[2] - rb[0]
    below = [c for c in cand if c[2] not in rank_ids and c[1][1] >= rb[3] - 2
             and c[1][0] < rb[2] + 0.5 * rw and c[1][0] + c[1][2] > rb[0] - 0.5 * rw
             and 0.4 <= c[1][2] / max(1, c[1][3]) <= 2.2]  # suit shapes are roughly square
    if not below:
        return None
    below.sort(key=lambda c: c[1][1])
    smask, sb = below[0][0], below[0][1]
    red_r = float(np.median(redness[rmask]))
    red_s = float(np.median(redness[smask]))
    color = "red" if max(red_r, red_s) > 45 else "black"
    raw = rmask[rb[1]:rb[3], rb[0]:rb[2]]
    # clipped by the edge of the crop (or the card face): the face edge is at 0 and the
    # glyph touches it. Real corners have a few px of white margin.
    touch = cv2.dilate(rmask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & edge_rot
    tys, txs = np.where(touch)
    cut_l = bool(rb[0] <= 1 or (len(txs) and txs.min() <= rb[0] + 1))
    cut_t = bool(rb[1] <= 1 or (len(tys) and tys.min() <= rb[1] + 1))
    return {"rank": _norm(rmask), "suit": _norm(smask), "color": color,
            "rank_parts": len(rank_parts), "rank_aspect": rw / max(1, rb[3] - rb[1]),
            "rank_raw": raw, "cut": bool(cut_l or cut_t), "cut_l": bool(cut_l), "cut_t": bool(cut_t),
            "rank_h": (rb[3] - rb[1]) / H, "suit_h": sb[3] / H, "suit_w": sb[2] / max(1, rw),
            "red": max(red_r, red_s),
            "holes": holes(raw), "suit_holes": holes(smask)}


def holes(mask) -> int:
    """Enclosed background regions: 8 has 2, 6/9/A/Q/10 have 1, 2/3/5/7/J/K have 0."""
    m = mask.astype(np.uint8)
    if m.size == 0:
        return 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    inv = cv2.copyMakeBorder(1 - m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    min_a = max(3, 0.012 * m.shape[0] * m.shape[1])
    return sum(1 for i in range(1, n) if st[i][4] >= min_a and lab[0, 0] != i)


def _norm(mask):
    ys, xs = np.where(mask)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    return _norm_tight(m)


def _norm_tight(m):
    h, w = m.shape
    s = max(h, w)
    pad = np.zeros((s, s), np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = m
    g = cv2.resize(pad, (G, G), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return cv2.GaussianBlur(g, (3, 3), 0)


def _raw_std(raw):
    """Raw glyph mask scaled to height RH (aspect kept), uint8 0/255."""
    h, w = raw.shape
    nw = max(1, int(round(w * RH / max(1, h))))
    return cv2.resize(raw.astype(np.uint8) * 255, (nw, RH), interpolation=cv2.INTER_AREA)


def _clip_like(tpl_raw, h_o, w_o, cut_l, cut_t):
    """Clip a complete learned glyph the same way the observed one is clipped.
    Returns a normalized glyph, or None if the shapes can't correspond."""
    th, tw = tpl_raw.shape
    if cut_l and not cut_t:
        s = h_o / th
    elif cut_t and not cut_l:
        s = w_o / tw
    else:
        return None
    t = cv2.resize(tpl_raw, (max(1, int(round(tw * s))), max(1, int(round(th * s)))), interpolation=cv2.INTER_AREA)
    th, tw = t.shape
    if cut_l:
        if tw < w_o - 2:
            return None
        t = t[:, tw - min(tw, w_o):]
    else:
        if th < h_o - 2:
            return None
        t = t[th - min(th, h_o):, :]
    t = (t > 100).astype(np.uint8)
    if t.sum() < 5:
        return None
    ys, xs = np.where(t)
    return _norm_tight(t[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255)


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


_H2 = G // 2
_QUADS = [(slice(0, _H2), slice(0, _H2)), (slice(0, _H2), slice(_H2, G)),
          (slice(_H2, G), slice(0, _H2)), (slice(_H2, G), slice(_H2, G))]


def _sim_many(a, stack):
    """Similarity of glyph `a` to every glyph in `stack` (N,G,G): correlation blended
    with the worst-matching quadrant, so a glyph that differs in one place (6 vs 8,
    3 vs 8, Q vs O) can't score high."""
    if len(stack) == 0:
        return np.zeros(0, np.float32)
    A = a.reshape(-1) - a.mean()
    B = stack.reshape(len(stack), -1)
    B = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt((A * A).sum() * (B * B).sum(axis=1))
    corr = np.where(den > 1e-6, (B @ A) / np.maximum(den, 1e-6), 0.0)
    qs = []
    for ys, xs in _QUADS:
        qa = a[ys, xs]
        qb = stack[:, ys, xs]
        diff = np.abs(qb - qa).mean(axis=(1, 2)) / np.maximum(0.05, (qa.mean() + qb.mean(axis=(1, 2))) / 2)
        qs.append(1 - np.minimum(1.0, diff))
    return 0.5 * corr + 0.5 * np.min(qs, axis=0)


def _sim(a, b):
    return float(_sim_many(a, b[None])[0])


# ------------------------------------------------------------------ built-in glyphs
_FONTS = ["C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/timesbd.ttf", "C:/Windows/Fonts/arialbd.ttf",
          "C:/Windows/Fonts/seguisym.ttf", "C:/Windows/Fonts/segoeuib.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/System/Library/Fonts/Supplemental/Georgia Bold.ttf", "/Library/Fonts/Arial Unicode.ttf"]
SUIT_CH = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}


def _render(ch, font_path, size=64):
    from PIL import Image, ImageDraw, ImageFont
    try:
        f = ImageFont.truetype(font_path, size)
    except Exception:
        return None
    im = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(im).text((size // 3, size // 4), ch, font=f, fill=255)
    a = np.array(im) > 127
    if a.sum() < 30:
        return None
    if ch in "♠♥♦♣":
        n, lab, st, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8))
        if n > 2:
            i = 1 + int(np.argmax(st[1:, 4]))
            a = lab == i
    return _norm(a)


_BUILTIN = None


def builtin_glyphs():
    """Font-rendered suit shapes (used only to decide whether something is a card at
    all, and as a last-resort suit reader)."""
    global _BUILTIN
    if _BUILTIN is None:
        suits = {}
        for fp in _FONTS:
            if not os.path.exists(fp):
                continue
            for s, ch in SUIT_CH.items():
                g = _render(ch, fp)
                if g is not None:
                    suits.setdefault(s, []).append(g)
        _BUILTIN = suits
    return _BUILTIN


# ------------------------------------------------------------------ OCR
_OCR_CACHE: dict = {}


# (glyph height px, tesseract psm, blur sigma); chosen on PokerNow glyphs: each reads ~95% right
_OCR_VARIANTS = {0: (48, 8, 0.0), 1: (32, 8, 1.5), 2: (32, 7, 0.0)}


def _ocr_rank(raw, alt=False, variant=None):
    """Tesseract read of a rank glyph. variant 0 = psm 8 @48px, 1 (= alt) = psm 8 @32px blurred,
    2 = psm 7 @32px. Results are cached per glyph, so a card that stays on screen costs one call."""
    variant = (1 if alt else 0) if variant is None else variant
    key = (raw.shape, raw.tobytes(), variant)
    if key in _OCR_CACHE:
        return _OCR_CACHE[key]
    try:
        import pytesseract
    except Exception:
        return None
    m = (raw.astype(np.uint8) * 255)
    m = cv2.copyMakeBorder(255 - m, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    target, psm, blur = _OCR_VARIANTS[variant]
    k = target / max(1, raw.shape[0])
    m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    if blur:
        m = cv2.GaussianBlur(m, (0, 0), blur)
    try:
        t = pytesseract.image_to_string(m, config=f"--psm {psm} -c tessedit_char_whitelist=23456789JQKA10").strip()
    except Exception:
        return None
    t = t.replace("O", "0").replace("I", "1").replace("l", "1")
    if t in ("10", "1O", "IO"):
        out = "T"
    else:
        out = t if len(t) == 1 and t in RANKS else None
    if len(_OCR_CACHE) > 5000:
        _OCR_CACHE.clear()
    _OCR_CACHE[key] = out
    return out


# ------------------------------------------------------------------ recognizer
class _Bank:
    """label -> list of glyph samples, with a stacked array for fast matching."""

    def __init__(self, d=None):
        self.d: dict[str, list] = d or {}
        self._stack = None

    def add(self, k, sample):
        self.d.setdefault(k, []).append(sample)
        self._stack = None

    def stack(self):
        if self._stack is None:
            labs, arrs = [], []
            for k, v in self.d.items():
                for e in v:
                    labs.append(k)
                    arrs.append(e["n"])
            self._stack = (np.array(labs), np.array(arrs, np.float32).reshape(-1, G, G))
        return self._stack

    def labels(self):
        return {k.rstrip("*") for k in self.d}

    def clean_labels(self):
        """Labels with at least one sample that wasn't clipped by a box edge."""
        return {k.rstrip("*") for k, v in self.d.items() if any(not e.get("cut") for e in v)}

    def scores(self, g, allowed=None, exclude=None):
        labs, arr = self.stack()
        out: dict[str, float] = {}
        if len(labs) == 0:
            return out
        s = _sim_many(g, arr)
        objs = [e for v in self.d.values() for e in v] if exclude is not None else None
        for j, (lab, v) in enumerate(zip(labs, s)):
            if objs is not None and objs[j] is exclude:
                continue
            lab = lab.rstrip("*")
            if allowed is not None and lab not in allowed:
                continue
            if v > out.get(lab, -9):
                out[lab] = float(v)
        return out

    def rank_scores(self, g, exclude=None):
        """Per-label best similarity for a rank glyph, comparing like with like: a glyph
        clipped by the box edge is compared with learned glyphs clipped the same way, and
        a complete glyph with clipped learned samples by clipping it the same way."""
        labs, arr = self.stack()
        out: dict[str, float] = {}
        self.partial: set = set()  # labels whose best score came from a clipped comparison
        if len(labs) == 0:
            return out
        plain = _sim_many(g["rank"], arr)
        cut, cl, ct = g["cut"], g["cut_l"], g["cut_t"]
        raw_o = g["rank_raw"]
        h_o, w_o = raw_o.shape
        obs_std = None
        i = 0
        for k, v in self.d.items():
            lab = k.rstrip("*")
            for e in v:
                sc = float(plain[i])
                i += 1
                if e is exclude:
                    continue
                ecut = bool(e.get("cut"))
                part = cut or ecut
                if cut and not ecut:
                    if cl != ct and e.get("raw") is not None:
                        t = _clip_like(e["raw"], h_o, w_o, cl, ct)
                        if t is not None:
                            sc = max(sc, _sim(g["rank"], t))
                elif ecut and not cut:
                    el, et = bool(e.get("cut_l")), bool(e.get("cut_t"))
                    t = None
                    if e.get("raw") is not None and el != et:
                        obs_std = _raw_std(raw_o) if obs_std is None else obs_std
                        t = _clip_like(obs_std, e["raw"].shape[0], e["raw"].shape[1], el, et)
                    sc = _sim(t, e["n"]) if t is not None else -1.0
                if not part and e.get("holes") is not None and e["holes"] != g.get("holes"):
                    sc -= HOLE_PENALTY  # different topology (8 vs 3, 6 vs 5): can't be the same glyph
                if sc > out.get(lab, -9):
                    out[lab] = sc
                    if part:
                        self.partial.add(lab)
                    else:
                        self.partial.discard(lab)
        return out

    def trim(self, per_label=14):
        for k, v in self.d.items():
            if len(v) > per_label:
                keep = [v[0]]
                for e in v[1:]:
                    if max(_sim(e["n"], kk["n"]) for kk in keep) < 0.97:
                        keep.append(e)
                    if len(keep) >= per_label:
                        break
                self.d[k] = keep
        self._stack = None


def _order(sc):
    o = sorted(sc.items(), key=lambda kv: -kv[1])
    best, bs = o[0] if o else (None, 0.0)
    second = o[1][1] if len(o) > 1 else 0.0
    return best, bs, bs - second


class CardRecognizer:
    """rank/suit nearest-neighbour over learned glyphs, OCR cross-check for doubtful ranks."""

    RANK_OK = 0.86      # learned-glyph similarity needed to accept a rank on its own
    CUT_EXTRA = 0.02    # ... plus this when the glyph is clipped by the box edge
    SUIT_OK = 0.78
    MARGIN = 0.04       # best must beat the runner-up (a different label) by this
    OCR_MIN = 0.58      # OCR + a learned rank scoring at least this (and near the best) = accept
    OCR_NEAR = 0.08
    OCR_MIN_PARTIAL = 0.80  # ... when that score compares clipped glyphs (only part of the shape)
    PARTIAL_DISCOUNT = 0.20  # a clipped comparison of different ranks can reach ~0.79
    NEW_RANK_MAX = 0.84  # a never-labelled rank by OCR alone: no learned rank may score above this
    #                      (a learned rank that really is the card scores >= RANK_OK; tested with
    #                      one and two whole ranks hidden from the bank)
    CARD_SUIT_MIN = 0.62  # suit glyph must look at least this much like some suit to be a card

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.path = os.path.join(data_dir, "glyphs.npz")
        self.ranks = _Bank()
        self.suits = _Bank()
        self.builtin_s = _Bank({k: [{"n": g} for g in v] for k, v in builtin_glyphs().items()})
        self.loaded = False
        if os.path.exists(self.path):
            try:
                z = np.load(self.path, allow_pickle=True)
                if int(z["version"]) == BANK_VERSION:
                    self.ranks = _Bank(z["ranks"].item())
                    self.suits = _Bank(z["suits"].item())
                    self.loaded = True
            except Exception:
                pass

    # ---- learning
    def learn(self, img, label: str, g=None) -> bool:
        g = g or corner_glyphs(img)
        if g is None or len(label) != 2 or label[0] not in RANKS or label[1] not in SUITS:
            return False
        r, s = label[0], label[1]
        if g["color"] != SUIT_COLOR[s]:
            return False  # crop disagrees with label colour: probably mislabelled
        raw = _raw_std(g["rank_raw"])
        self.ranks.add(r, {"n": g["rank"], "raw": raw, "cut": g["cut"], "cut_l": g["cut_l"], "cut_t": g["cut_t"],
                           "holes": g["holes"]})
        self.suits.add(s, {"n": g["suit"]})
        if r in "69":  # a 6 upside down is a 9 in almost every card font
            o = "9" if r == "6" else "6"
            self.ranks.add(o + "*", {"n": np.rot90(g["rank"], 2).copy(), "raw": None if g["cut"] else
                                     np.rot90(raw, 2).copy(), "cut": g["cut"], "holes": g["holes"]})
        return True

    def save(self):
        self.ranks.trim()
        self.suits.trim()
        os.makedirs(self.data_dir, exist_ok=True)
        np.savez_compressed(self.path, version=BANK_VERSION, ranks=np.array(self.ranks.d, dtype=object),
                            suits=np.array(self.suits.d, dtype=object))
        self.loaded = True

    def known(self):
        """(ranks, suits) that can be read from learned glyphs. 9/6 count once the other is learned."""
        return self.ranks.labels(), self.suits.labels()

    def coverage(self):
        """Which of the 52 cards are readable from learned glyphs (rank known and suit known)."""
        kr, ks = self.known()
        cards = {r + s: (r in kr and s in ks) for r in RANKS for s in SUITS}
        return {"ranks": "".join(r for r in RANKS if r in kr), "suits": "".join(s for s in SUITS if s in ks),
                "missing_ranks": "".join(r for r in RANKS if r not in kr),
                "missing_suits": "".join(s for s in SUITS if s not in ks),
                "cards": cards, "readable": sum(cards.values())}

    # ---- recognition
    def _suit_scores(self, g):
        allowed = {s for s in SUITS if SUIT_COLOR[s] == g["color"]}
        return self.suits.scores(g["suit"], allowed), self.builtin_s.scores(g["suit"], allowed)

    def is_card(self, g) -> bool:
        """A crop is a card only if its 'suit' glyph actually looks like a suit symbol of
        the detected colour. Results badges, popup text etc. fail this."""
        if g is None:
            return False
        learned, built = self._suit_scores(g)
        best = max(list(learned.values()) + list(built.values()) + [0.0])
        if best < self.CARD_SUIT_MIN:
            return False
        # glyph proportions: rank glyph is a modest fraction of the face height
        return 0.06 <= g["rank_h"] <= 0.45

    def recognize(self, img):
        """Returns (label or None, confidence 0-1, info dict).

        info["is_card"] False: not a card at all (don't save it anywhere).
        info["provisional"] True: the rank was read by OCR alone (a rank you have never
        labelled); the caller should still save the crop for confirmation.
        """
        g = corner_glyphs(img)
        if g is None:
            return None, 0.0, {"is_card": False, "why": "no corner glyphs found"}
        if not self.is_card(g):
            return None, 0.0, {"is_card": False, "why": "not a card"}
        info = {"is_card": True, "color": g["color"], "provisional": False, "cut": g["cut"]}

        # ---- suit: colour narrows it to two, shape picks one
        learned, built = self._suit_scores(g)
        s, ss, sm = _order(learned)
        if s is None or ss < self.SUIT_OK or sm < self.MARGIN:
            bs, bss, bsm = _order(built)
            if bs and (s is None or bs == s or ss < 0.6) and bss >= 0.7 and bsm >= self.MARGIN:
                s, ss = bs, max(ss, bss)
                info["suit_builtin"] = True
            else:
                return None, ss, dict(info, why=f"suit unsure ({s} {ss:.2f})")

        # ---- rank: learned glyphs, cross-checked with OCR
        sc = self.ranks.rank_scores(g)
        partial = set(self.ranks.partial)
        ten_like = g["rank_parts"] >= 2 and g["rank_aspect"] > 1.05
        if "T" in sc and not ten_like and not g["cut_l"]:
            sc["T"] = 0.0
        if ten_like and "T" in sc:
            sc = {k: (v if k == "T" else 0.0) for k, v in sc.items()}
        r, rs, rm = _order(sc)
        need = self.RANK_OK + (self.CUT_EXTRA if g["cut"] else 0.0)
        info["rank_best"] = (r, round(rs, 3))
        if r is not None and rs >= need and rm >= self.MARGIN:
            return r + s, min(rs, ss), dict(info, rank_score=rs, suit_score=ss)

        ocr = _ocr_rank(g["rank_raw"])
        if ocr is None:
            ocr = _ocr_rank(g["rank_raw"], variant=2)
        info["ocr"] = ocr

        def agrees(c):
            mn = self.OCR_MIN_PARTIAL if c in partial else self.OCR_MIN
            return c is not None and c in sc and sc[c] >= mn and sc[c] >= rs - self.OCR_NEAR

        if agrees(ocr):
            # two independent readers agree
            return ocr + s, min(sc[ocr], ss), dict(info, rank_score=sc[ocr], suit_score=ss, by="ocr+glyph")
        if r is not None and ocr != r and agrees(r):
            # first OCR pass disagrees with the glyph match: let the majority of 3 passes decide
            reads = [_ocr_rank(g["rank_raw"], variant=v) for v in (0, 1, 2)]
            info["ocr_reads"] = reads
            if reads.count(r) >= 2:
                return r + s, min(sc[r], ss), dict(info, rank_score=sc[r], suit_score=ss, by="ocr2of3+glyph")
        others = max([v - (self.PARTIAL_DISCOUNT if k in partial else 0) for k, v in sc.items() if k != ocr] + [0.0])
        if ocr and ocr not in sc and others < self.NEW_RANK_MAX and not g["cut"]:
            reads = [_ocr_rank(g["rank_raw"], variant=v) for v in (0, 1, 2)]
            info["ocr_reads"] = reads
            got = [x for x in reads if x]
            if got.count(ocr) >= 2 and len(set(got)) == 1:
                # a rank never labelled: two OCR passes agree, none disagrees, no learned rank fits
                return ocr + s, 0.6, dict(info, rank_score=0.6, suit_score=ss, provisional=True, by="ocr")
        why = f"rank unsure (best {r} {rs:.2f}, ocr {ocr})"
        if g["cut"]:
            why += "; rank is clipped by the box edge, widen that box"
        return None, min(rs, ss), dict(info, why=why)


def bootstrap(rec: CardRecognizer, template_dir: str, suspect_dir: str | None = None, log=print):
    """Learn glyphs from the old whole-card templates; move ones that look mislabelled aside.
    Returns (number learned, [(file, label, why)] suspects)."""
    files = sorted(glob.glob(os.path.join(template_dir, "*.png")))
    items = []
    for f in files:
        lab = os.path.basename(f).split("_")[0]
        if len(lab) != 2 or lab[0] not in RANKS or lab[1] not in SUITS:
            continue
        img = cv2.imread(f)
        g = corner_glyphs(img) if img is not None else None
        items.append((f, lab, img, g))
    usable = [it for it in items if it[3] is not None]
    bad = []
    # leave-one-out consistency check against everything else, scored the same way
    # recognize() scores (so a glyph clipped by the box edge isn't called mislabelled)
    tmp = CardRecognizer.__new__(CardRecognizer)
    tmp.ranks, tmp.suits = _Bank(), _Bank()
    samples = []
    for f, lab, img, g in usable:
        rs = {"n": g["rank"], "raw": _raw_std(g["rank_raw"]), "cut": g["cut"], "cut_l": g["cut_l"],
              "cut_t": g["cut_t"], "holes": g["holes"]}
        ss = {"n": g["suit"]}
        tmp.ranks.add(lab[0], rs)
        tmp.suits.add(lab[1], ss)
        samples.append((rs, ss))
    for (f, lab, img, g), (rsamp, ssamp) in zip(usable, samples):
        if g["color"] != SUIT_COLOR[lab[1]]:
            bad.append((f, lab, f"colour is {g['color']}"))
            continue
        sc = tmp.ranks.rank_scores(g, exclude=rsamp)
        if len(tmp.ranks.d.get(lab[0], [])) > 1 and lab[0] in sc:
            same_r = sc[lab[0]]
            other_r = max([v for k, v in sc.items() if k != lab[0]] + [0.0])
            if same_r < other_r - 0.05 and same_r < 0.75:
                bad.append((f, lab, f"rank glyph looks more like another rank ({same_r:.2f} vs {other_r:.2f})"))
                continue
        allowed = {x for x in SUITS if SUIT_COLOR[x] == SUIT_COLOR[lab[1]]}
        sv = tmp.suits.scores(g["suit"], allowed, exclude=ssamp)
        if len(tmp.suits.d.get(lab[1], [])) > 1 and lab[1] in sv:
            same_s = sv[lab[1]]
            other_s = max([v for k, v in sv.items() if k != lab[1]] + [0.0])
            if same_s < other_s - 0.05 and same_s < 0.75:
                bad.append((f, lab, f"suit looks more like another suit ({same_s:.2f} vs {other_s:.2f})"))
    bad_files = {b[0] for b in bad}
    n = 0
    for f, lab, img, g in usable:
        if f not in bad_files and rec.learn(img, lab, g):
            n += 1
    if suspect_dir and bad:
        os.makedirs(suspect_dir, exist_ok=True)
        for f, lab, why in bad:
            os.replace(f, os.path.join(suspect_dir, os.path.basename(f)))
    for f, lab, why in bad:
        log(f"  suspect: {os.path.basename(f)} labelled {lab}: {why}")
    log(f"  learned glyphs from {n} of {len(files)} saved cards "
        f"({len(files) - len(usable)} had no readable corner)")
    return n, bad

"""Find the poker table on screen every frame, so moving the Chrome window (or
zooming it) doesn't need a recalibration.

The anchor is a picture of the table taken at calibration time
(data/table_anchor.png). Each frame we:

1. grab a slightly larger area around where the table was last frame and check
   it is still there (cheap: a few ms);
2. if not, grab the whole virtual screen (all monitors) and search it at low
   resolution for the anchor at several sizes (0.6x - 1.5x);
3. pin the exact position and size with a few distinctive patches at full
   resolution, then verify the whole table against the anchor.

The crop handed back is resized to the anchor's size, so every box in
config.json stays valid. When the table can't be confirmed (results screen on
top of it, window minimised, another tab), it returns None instead of a bad crop.

Only parts of the anchor that don't change during play are compared: the boxes
from config.json (cards, chips, names, buttons) are masked out.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

COARSE_W = 110          # anchor width (px) at the coarse search level
SCALES = tuple(float(s) for s in np.geomspace(0.6, 1.5, 17))
VERIFY_W = 192          # verification resolution (anchor width in px)
CORR_OK = 0.80          # masked correlation needed to accept a location
CELL_DIFF_OK = 0.16     # worst grid cell: mean colour difference (0-1) allowed
STILL_DIFF = 6.0        # stationary fast path: mean pixel change allowed in the locked patches
MARGIN = 28             # px searched around the last position each frame
PATCH = 72              # refinement patch size at anchor resolution
FULL_SEARCH_EVERY = 0.0  # s between whole-screen searches while lost (0 = every frame)


def yellow_free(img):
    """Remove the thin yellow calibration boxes drawn on calibration_preview.png."""
    f = img.astype(np.int16)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    yel = ((r > 170) & (g > 170) & (b < 110) & (np.abs(r - g) < 70)).astype(np.uint8)
    if yel.sum() == 0:
        return img
    yel = cv2.dilate(yel, np.ones((3, 3), np.uint8))
    return cv2.inpaint(img, yel, 3, cv2.INPAINT_TELEA)


def box_mask(shape, boxes, pad=4):
    """1 = static pixel (compare it), 0 = inside a box whose content changes."""
    h, w = shape[:2]
    m = np.ones((h, w), np.uint8)
    for b in boxes:
        if not b:
            continue
        x, y, bw, bh = [int(v) for v in b]
        m[max(0, y - pad):max(0, y + bh + pad), max(0, x - pad):max(0, x + bw + pad)] = 0
    return m


def config_boxes(cfg: dict):
    out = list(cfg.get("board") or []) + list(cfg.get("hero_cards") or [])
    for k in ("pot", "action_buttons"):
        if cfg.get(k):
            out.append(cfg[k])
    for s in cfg.get("seats") or []:
        out += [b for b in s.values() if b]
    return out


def _masked_corr(a, b, m):
    """Correlation of a and b (float32, same shape, grey) over mask m (bool)."""
    if m.sum() < 50:
        return 0.0
    x = a[m] - a[m].mean()
    y = b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 1e-6 else 0.0


class Locator:
    def __init__(self, anchor_bgr, mask=None, start=None):
        """anchor_bgr: table picture at calibration; mask: 1 where the anchor is static;
        start: (left, top) absolute screen position at calibration, scale 1."""
        self.anchor = anchor_bgr
        self.H, self.W = anchor_bgr.shape[:2]
        self.mask = np.ones((self.H, self.W), np.uint8) if mask is None else mask.astype(np.uint8)
        self.state = None if start is None else (float(start[0]), float(start[1]), 1.0)
        self.found = False
        self._lock: list = []
        self.last_ms = 0.0
        self.last_how = ""
        self.last_score = 0.0
        self._last_full = 0.0
        self._sct = None
        self.exclude_rects: list = []   # absolute screen rects to ignore (the HUD window)
        # verification level
        self.vk = VERIFY_W / self.W
        self.vsize = (VERIFY_W, max(8, int(round(self.H * self.vk))))
        self.v_anchor = self._grey(cv2.resize(anchor_bgr, self.vsize, interpolation=cv2.INTER_AREA))
        self.v_anchor_c = cv2.resize(anchor_bgr, self.vsize, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.v_mask = cv2.resize(self.mask, self.vsize, interpolation=cv2.INTER_NEAREST).astype(bool)
        # coarse level
        self.ck = COARSE_W / self.W
        a_grey = self._grey(anchor_bgr)
        self.coarse_tpl = {}
        for s in SCALES:
            k = self.ck * s
            tw, th = max(8, int(round(self.W * k))), max(8, int(round(self.H * k)))
            self.coarse_tpl[s] = cv2.resize(a_grey, (tw, th), interpolation=cv2.INTER_AREA)
        self.patches = self._pick_patches(a_grey)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _grey(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _pick_patches(self, grey):
        """Three textured, static patches far apart (top-left, top-right, bottom)."""
        P = min(PATCH, self.W // 4, self.H // 4)
        gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)
        en = np.abs(gx) + np.abs(gy)
        en = en * self.mask
        integ = cv2.integral(en)
        minteg = cv2.integral(1 - self.mask.astype(np.float32))
        step = max(4, P // 4)
        cands = []
        for y in range(0, self.H - P, step):
            for x in range(0, self.W - P, step):
                bad = minteg[y + P, x + P] - minteg[y, x + P] - minteg[y + P, x] + minteg[y, x]
                if bad > 0.02 * P * P:
                    continue
                e = integ[y + P, x + P] - integ[y, x + P] - integ[y + P, x] + integ[y, x]
                cands.append((float(e), x, y))
        if not cands:
            return []
        regions = [lambda x, y: x < self.W / 2 and y < self.H / 2, lambda x, y: x >= self.W / 2 and y < self.H / 2,
                   lambda x, y: y >= self.H / 2 and x < self.W / 2, lambda x, y: y >= self.H / 2 and x >= self.W / 2]
        out = []
        for f in regions:
            best = max((c for c in cands if f(c[1] + P / 2, c[2] + P / 2)), default=None)
            if best and best[0] > 0:
                x, y = best[1], best[2]
                out.append((x, y, P, grey[y:y + P, x:x + P].copy()))
        # keep the 3 most textured, but make sure top and bottom are both present
        out.sort(key=lambda p: -float(np.abs(np.diff(p[3], axis=1)).mean()))
        tops = [p for p in out if p[1] < self.H / 2]
        bots = [p for p in out if p[1] >= self.H / 2]
        pick = (tops[:2] + bots[:1]) if tops and bots else out[:3]
        return pick

    def _screen(self):
        import mss
        if self._sct is None:
            self._sct = mss.mss()
        return self._sct

    def close(self):
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

    def _grab(self, rect):
        """rect = absolute (left, top, w, h), clipped to the virtual screen.
        Returns (image BGR, left, top)."""
        sct = self._screen()
        v = sct.monitors[0]
        l0, t0 = v["left"], v["top"]
        r0, b0 = l0 + v["width"], t0 + v["height"]
        if rect is None:
            l, t, r, b = l0, t0, r0, b0
        else:
            l, t = max(l0, int(rect[0])), max(t0, int(rect[1]))
            r, b = min(r0, int(rect[0] + rect[2])), min(b0, int(rect[1] + rect[3]))
        if r - l < 8 or b - t < 8:
            return None, l, t
        shot = sct.grab({"left": l, "top": t, "width": r - l, "height": b - t})
        return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR), l, t

    # ------------------------------------------------------------ core (works on any image)
    def _cut(self, img, ox, oy, x, y, s, size):
        """Table at absolute (x, y) and scale s, from img whose top-left is absolute (ox, oy),
        resampled to `size`. None if it isn't entirely inside img."""
        lx, ly = int(round(x - ox)), int(round(y - oy))
        w, h = int(round(self.W * s)), int(round(self.H * s))
        if lx < 0 or ly < 0 or lx + w > img.shape[1] or ly + h > img.shape[0] or w < 8 or h < 8:
            return None
        sub = img[ly:ly + h, lx:lx + w]
        if (w, h) == tuple(size):
            return sub.copy()
        interp = cv2.INTER_AREA if size[0] < w else cv2.INTER_CUBIC
        return cv2.resize(sub, tuple(size), interpolation=interp)

    def _excl_mask(self, x, y, s):
        """verification mask with the HUD window (exclude_rects) removed."""
        m = self.v_mask
        if not self.exclude_rects:
            return m
        m = m.copy()
        for (ex, ey, ew, eh) in self.exclude_rects:
            if ew <= 0 or eh <= 0:
                continue
            k = self.vk / s
            x0, y0 = int((ex - x) * k), int((ey - y) * k)
            x1, y1 = int(np.ceil((ex + ew - x) * k)), int(np.ceil((ey + eh - y) * k))
            m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
        return m

    def verify(self, img, ox, oy, x, y, s):
        """(ok, corr, worst cell diff) for the table at (x, y, s)."""
        v = self._cut(img, ox, oy, x, y, s, self.vsize)
        if v is None:
            return False, 0.0, 1.0
        m = self._excl_mask(x, y, s)
        corr = _masked_corr(self._grey(v), self.v_anchor, m)
        if corr < CORR_OK - 0.1:
            return False, corr, 1.0
        diff = np.abs(v.astype(np.float32) - self.v_anchor_c).mean(axis=2) / 255.0
        H, W = m.shape
        worst = 0.0
        gy, gx = 4, 3
        for i in range(gy):
            for j in range(gx):
                sl = (slice(i * H // gy, (i + 1) * H // gy), slice(j * W // gx, (j + 1) * W // gx))
                mm = m[sl]
                if mm.sum() < 0.25 * mm.size:
                    continue
                worst = max(worst, float(diff[sl][mm].mean()))
        return corr >= CORR_OK and worst <= CELL_DIFF_OK, corr, worst

    def _refine(self, img, ox, oy, x, y, s, iters=2):
        """Pin position and scale with the patches at full resolution."""
        if len(self.patches) < 2:
            return x, y, s
        grey = None
        for _ in range(iters):
            src, dst = [], []
            for (px, py, P, tpl) in self.patches:
                Ps = max(8, int(round(P * s)))
                t = cv2.resize(tpl, (Ps, Ps), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                ex, ey = x + px * s - ox, y + py * s - oy  # expected top-left in img
                r = int(10 + 0.03 * max(self.W, self.H) * s)
                x0, y0 = int(max(0, ex - r)), int(max(0, ey - r))
                x1, y1 = int(min(img.shape[1], ex + Ps + r)), int(min(img.shape[0], ey + Ps + r))
                if x1 - x0 <= Ps + 1 or y1 - y0 <= Ps + 1:
                    continue
                if grey is None:
                    grey = self._grey(img)
                res = cv2.matchTemplate(grey[y0:y1, x0:x1], t, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv < 0.6:
                    continue
                # sub-pixel peak
                fx, fy = float(ml[0]), float(ml[1])
                if 0 < ml[0] < res.shape[1] - 1:
                    a, b, c = res[ml[1], ml[0] - 1], res[ml[1], ml[0]], res[ml[1], ml[0] + 1]
                    den = a - 2 * b + c
                    fx += 0.5 * (a - c) / den if abs(den) > 1e-6 else 0
                if 0 < ml[1] < res.shape[0] - 1:
                    a, b, c = res[ml[1] - 1, ml[0]], res[ml[1], ml[0]], res[ml[1] + 1, ml[0]]
                    den = a - 2 * b + c
                    fy += 0.5 * (a - c) / den if abs(den) > 1e-6 else 0
                # patch centre: anchor coords -> absolute screen coords
                src.append((px + P / 2, py + P / 2))
                dst.append((ox + x0 + fx + Ps / 2, oy + y0 + fy + Ps / 2))
            if len(src) < 2:
                return x, y, s
            src, dst = np.array(src), np.array(dst)
            sc, dc = src.mean(0), dst.mean(0)
            ds, dd = src - sc, dst - dc
            s_new = float((ds * dd).sum() / max(1e-6, (ds * ds).sum()))
            if not (0.5 < s_new < 1.7):
                return x, y, s
            # reject if a patch disagrees by more than ~2 px (one patch landed on something else)
            resid = np.abs(dd - s_new * ds).max()
            if resid > 3 + 0.004 * max(self.W, self.H) * s_new:
                return x, y, s
            s = s_new
            x, y = float(dc[0] - s * sc[0]), float(dc[1] - s * sc[1])
        return x, y, s

    def _coarse(self, img, ox, oy, top=3):
        """Whole-image multi-scale search at low resolution. Returns [(score, x, y, s)]."""
        k = self.ck
        small = cv2.resize(self._grey(img), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cands = []
        for s, t in self.coarse_tpl.items():
            if t.shape[0] > small.shape[0] or t.shape[1] > small.shape[1]:
                continue
            res = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv < 0.3:
                    break
                cands.append((float(mv), ox + ml[0] / k, oy + ml[1] / k, s))
                cv2.rectangle(res, (ml[0] - 3, ml[1] - 3), (ml[0] + 3, ml[1] + 3), -1, -1)
        cands.sort(key=lambda c: -c[0])
        # distinct locations only
        out = []
        for c in cands:
            if all(abs(c[1] - o[1]) > 20 / k or abs(c[2] - o[2]) > 20 / k or abs(np.log(c[3] / o[3])) > 0.12
                   for o in out):
                out.append(c)
            if len(out) >= top:
                break
        return out

    def _local(self, img, ox, oy, x, y, s):
        """Small translation search around (x, y) at verification resolution, then refine."""
        k = self.vk / s
        tw, th = self.vsize
        small = cv2.resize(self._grey(img), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        lx, ly = (x - ox) * k, (y - oy) * k
        r = int(MARGIN * k) + 2
        x0, y0 = int(max(0, lx - r)), int(max(0, ly - r))
        x1, y1 = int(min(small.shape[1], lx + tw + r)), int(min(small.shape[0], ly + th + r))
        if x1 - x0 < tw or y1 - y0 < th:
            return None
        res = cv2.matchTemplate(small[y0:y1, x0:x1], self.v_anchor, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv < 0.4:
            return None
        return ox + (x0 + ml[0]) / k, oy + (y0 + ml[1]) / k

    def locate_in(self, img, ox=0, oy=0, allow_full=True):
        """Find the table in `img` (top-left at absolute (ox, oy)). Updates the state.
        Returns (x, y, s) or None."""
        if self.state is not None:
            x, y, s = self.state
            if self._lock and self._still(img, ox, oy):
                ok, corr, _ = self.verify(img, ox, oy, x, y, s)
                if ok:
                    self.last_how, self.last_score = "still", corr
                    return self.state
            p = self._local(img, ox, oy, x, y, s)
            if p is not None:
                x2, y2, s2 = self._refine(img, ox, oy, p[0], p[1], s)
                ok, corr, _ = self.verify(img, ox, oy, x2, y2, s2)
                if ok:
                    self._set(img, ox, oy, (x2, y2, s2))
                    self.last_how, self.last_score = "nudged", corr
                    return self.state
        if not allow_full:
            return None
        best = None
        for _, x, y, s in self._coarse(img, ox, oy):
            x, y, s = self._refine(img, ox, oy, x, y, s, iters=3)
            ok, corr, _ = self.verify(img, ox, oy, x, y, s)
            if ok and (best is None or corr > best[0]):
                best = (corr, x, y, s)
        if best is None:
            return None
        self._set(img, ox, oy, best[1:])
        self.last_how, self.last_score = "searched", best[0]
        return self.state

    def _set(self, img, ox, oy, state):
        """Lock onto a location: remember the exact screen pixels of the static patches,
        so next frame a pixel comparison tells whether the window is still in place."""
        self.state = state
        x, y, s = state
        self._lock = []
        for (px, py, P, _) in self.patches:
            ax, ay = int(round(x + px * s)), int(round(y + py * s))
            Ps = max(8, int(round(P * s)))
            lx, ly = ax - ox, ay - oy
            if lx >= 0 and ly >= 0 and lx + Ps <= img.shape[1] and ly + Ps <= img.shape[0]:
                self._lock.append((ax, ay, img[ly:ly + Ps, lx:lx + Ps].astype(np.int16)))

    def _still(self, img, ox, oy):
        for ax, ay, pix in self._lock:
            lx, ly = ax - ox, ay - oy
            h, w = pix.shape[:2]
            if lx < 0 or ly < 0 or lx + w > img.shape[1] or ly + h > img.shape[0]:
                return False
            if np.abs(img[ly:ly + h, lx:lx + w].astype(np.int16) - pix).mean() > STILL_DIFF:
                return False
        return True

    def crop(self, img, ox, oy, state=None):
        x, y, s = state or self.state
        return self._cut(img, ox, oy, x, y, s, (self.W, self.H))

    # ------------------------------------------------------------ live screen
    def grab(self):
        """Table crop (anchor-sized BGR) from the live screen, or None if not found."""
        t0 = time.perf_counter()
        out = None
        try:
            if self.state is not None:
                x, y, s = self.state
                rect = (x - MARGIN, y - MARGIN, self.W * s + 2 * MARGIN, self.H * s + 2 * MARGIN)
                img, ox, oy = self._grab(rect)
                if img is not None and self.locate_in(img, ox, oy, allow_full=False):
                    out = self.crop(img, ox, oy)
            if out is None and time.perf_counter() - self._last_full >= FULL_SEARCH_EVERY:
                self._last_full = time.perf_counter()
                img, ox, oy = self._grab(None)
                if img is not None and self.locate_in(img, ox, oy, allow_full=True):
                    out = self.crop(img, ox, oy)
        finally:
            self.found = out is not None
            self.last_ms = (time.perf_counter() - t0) * 1000
        return out

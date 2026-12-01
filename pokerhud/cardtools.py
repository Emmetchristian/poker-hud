"""Card-reader commands for the user.

    cmd_cards(root_dir)  - which ranks/suits the reader knows, the 52-card grid, suspects
    cmd_audit(root_dir)  - re-learn from data/card_templates and write data/card_audit.png,
                           a contact sheet of every saved card with what the reader reads
"""
from __future__ import annotations

import glob
import os
import shutil
import sys

import cv2
import numpy as np

from . import recognize as R

SUIT_NAME = {"s": "spades", "h": "hearts", "d": "diamonds", "c": "clubs"}


def _print(*a):
    """print that survives a Windows console without UTF-8 (✓ becomes +)."""
    text = " ".join(str(x) for x in a)
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.replace("✓", "+").replace("·", "."))


def _paths(root_dir):
    data = os.path.join(root_dir, "data")
    return data, os.path.join(data, "card_templates"), os.path.join(data, "suspect_cards"), \
        os.path.join(data, "unknown_cards")


def _set_felt(root_dir):
    try:
        import json
        with open(os.path.join(root_dir, "config.json")) as f:
            R.FELT_BGR = np.array(json.load(f).get("felt_bgr", R.FELT_BGR), np.int16)
    except Exception:
        pass


def load_recognizer(root_dir, log=print) -> R.CardRecognizer:
    """The glyph bank, building it from data/card_templates if it doesn't exist yet."""
    _set_felt(root_dir)
    data, tdir, sdir, _ = _paths(root_dir)
    rec = R.CardRecognizer(data)
    if not rec.loaded and glob.glob(os.path.join(tdir, "*.png")):
        R.bootstrap(rec, tdir, sdir, log=log)
        rec.save()
    return rec


def coverage(root_dir) -> dict:
    """{'ranks': known ranks, 'suits': known suits, 'missing_ranks', 'missing_suits',
    'cards': {card: readable bool for all 52}, 'readable': count}.
    A card is readable when its rank and its suit have both been learned."""
    return load_recognizer(root_dir, log=lambda *a: None).coverage()


def cmd_cards(root_dir: str) -> dict:
    """Print what the card reader knows. Returns the coverage dict."""
    data, tdir, sdir, udir = _paths(root_dir)
    rec = load_recognizer(root_dir)
    cov = rec.coverage()
    _print(f"Card reader: {cov['readable']} of 52 cards readable.")
    _print(f"  Known ranks: {cov['ranks'] or '-'}" + (f"   (never seen: {', '.join(cov['missing_ranks'])})" if cov["missing_ranks"] else ""))
    _print(f"  Known suits: {' '.join(SUIT_NAME[s] for s in cov['suits']) or '-'}"
           + (f"   (never seen: {' '.join(SUIT_NAME[s] for s in cov['missing_suits'])})" if cov["missing_suits"] else ""))
    if "9" in cov["ranks"] and not rec.ranks.d.get("9"):
        _print("  (9 is read from your labelled 6s turned upside down)")
    _print("")
    _print("      " + "  ".join(f"{r:>2}" for r in R.RANKS))
    for s in R.SUITS:
        row = "  ".join(f"{'✓' if cov['cards'][r + s] else '?':>2}" for r in R.RANKS)
        _print(f"  {s}   {row}")
    _print("  ✓ = readable   ? = not yet (label one card with that rank or suit)")
    if cov["missing_ranks"]:
        _print(f"  Cards with a never-seen rank ({', '.join(cov['missing_ranks'])}) may still be read by text recognition; "
               "they are saved for you to confirm with `python -m pokerhud label`.")
    sus = sorted(glob.glob(os.path.join(sdir, "*.png")))
    if sus:
        _print(f"\n{len(sus)} saved card(s) looked mislabelled and were set aside in {sdir}:")
        for p in sus:
            img = cv2.imread(p)
            lab = os.path.basename(p).split("_")[0]
            got = rec.recognize(img)[0] if img is not None else None
            _print(f"  {os.path.basename(p)}: labelled {lab}, reads as {got or '?'}")
        _print("  If a label was right after all, move the file back into card_templates and run `python -m pokerhud audit`.")
    n_unk = len(glob.glob(os.path.join(udir, "*.png")))
    if n_unk:
        _print(f"\n{n_unk} card picture(s) are waiting to be labelled: run `python -m pokerhud label`.")
    return cov


def _tile(img, text, ok, w=96, h=118):
    t = np.full((h + 22, w, 3), 255, np.uint8)
    if img is not None and img.size:
        k = min(w / img.shape[1], h / img.shape[0])
        im = cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
        t[:im.shape[0], :im.shape[1]] = im
    col = (0, 140, 0) if ok else (0, 0, 220)
    cv2.rectangle(t, (0, 0), (w - 1, h + 21), col, 2 if ok else 3)
    cv2.putText(t, text, (3, h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return t


def cmd_audit(root_dir: str) -> str:
    """Re-learn the glyph bank from data/card_templates (setting aside cards that look
    mislabelled) and write data/card_audit.png. Returns the image path."""
    data, tdir, sdir, _ = _paths(root_dir)
    _set_felt(root_dir)
    bank = os.path.join(data, "glyphs.npz")
    if os.path.exists(bank):
        shutil.copyfile(bank, bank + ".bak")
        os.remove(bank)
    rec = R.CardRecognizer(data)
    n, bad = R.bootstrap(rec, tdir, sdir)
    rec.save()
    tiles, flagged = [], 0
    for p in sorted(glob.glob(os.path.join(tdir, "*.png"))):
        img = cv2.imread(p)
        lab = os.path.basename(p).split("_")[0]
        got = rec.recognize(img)[0] if img is not None else None
        ok = got == lab
        flagged += not ok
        tiles.append(_tile(img, f"{lab}" + ("" if ok else f" -> {got or '?'}"), ok))
    for p in sorted(glob.glob(os.path.join(sdir, "*.png"))):
        img = cv2.imread(p)
        lab = os.path.basename(p).split("_")[0]
        got = rec.recognize(img)[0] if img is not None else None
        flagged += 1
        tiles.append(_tile(img, f"SUSPECT {lab}->{got or '?'}", False))
    out = os.path.join(data, "card_audit.png")
    if tiles:
        cols = 12
        th, tw = tiles[0].shape[:2]
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((rows * (th + 4) + 30, cols * (tw + 4), 3), 235, np.uint8)
        cv2.putText(sheet, f"{len(tiles)} saved cards; red = reader disagrees with the label or set aside as suspect",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        for k, t in enumerate(tiles):
            r, c = divmod(k, cols)
            sheet[30 + r * (th + 4):30 + r * (th + 4) + th, c * (tw + 4):c * (tw + 4) + tw] = t
        cv2.imwrite(out, sheet)
    cov = rec.coverage()
    _print(f"Audit: learned from {n} cards, {len(bad)} set aside as suspect, {flagged} flagged in the sheet.")
    _print(f"Readable cards: {cov['readable']} / 52.  Contact sheet: {out}")
    return out


if __name__ == "__main__":  # python -m pokerhud.cardtools [audit] [root]
    args = sys.argv[1:]
    root = args[-1] if args and os.path.isdir(args[-1]) else os.getcwd()
    (cmd_audit if args and args[0] == "audit" else cmd_cards)(root)

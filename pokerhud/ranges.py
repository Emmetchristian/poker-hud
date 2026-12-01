"""Hand classes, range parsing, preflop charts (6-max, ~100bb) and percentile ranges."""
from __future__ import annotations

import itertools
import json
import os
import random

from .cards import EVAL, RANKS, SUITS, Card, equity, hand_class

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
ORDER = RANKS[::-1]  # A K Q ... 2


def all_classes() -> list[str]:
    out = []
    for i, a in enumerate(ORDER):
        for j, b in enumerate(ORDER):
            if i == j:
                out.append(a + b)
            elif i < j:
                out += [a + b + "s", a + b + "o"]
    return out


ALL_CLASSES = all_classes()


def combos(cls: str) -> list[tuple[int, int]]:
    r1, r2 = cls[0], cls[1]
    if r1 == r2:
        pairs = [(r1 + s1, r2 + s2) for s1, s2 in itertools.combinations(SUITS, 2)]
    elif cls[2] == "s":
        pairs = [(r1 + s, r2 + s) for s in SUITS]
    else:
        pairs = [(r1 + s1, r2 + s2) for s1 in SUITS for s2 in SUITS if s1 != s2]
    return [tuple(sorted((Card.new(a), Card.new(b)))) for a, b in pairs]


def n_combos(cls: str) -> int:
    return 6 if len(cls) == 2 else (4 if cls[2] == "s" else 12)


# --------------------------------------------------------------------------- parsing
def _idx(r: str) -> int:
    return RANKS.index(r)


def _expand(tok: str) -> list[str]:
    tok = tok.strip()
    if not tok:
        return []
    if "-" in tok:
        a, b = [t.strip() for t in tok.split("-")]
        if a[0] == a[1]:  # pairs 22-55
            lo, hi = sorted((_idx(a[0]), _idx(b[0])))
            return [RANKS[i] * 2 for i in range(lo, hi + 1)]
        hi_card, suf = a[0], a[2:]
        lo, hi = sorted((_idx(a[1]), _idx(b[1])))
        sufs = [suf] if suf else ["s", "o"]
        return [hi_card + RANKS[i] + s for i in range(lo, hi + 1) for s in sufs]
    plus = tok.endswith("+")
    t = tok.rstrip("+")
    if len(t) == 2 and t[0] == t[1]:
        if plus:
            return [RANKS[i] * 2 for i in range(_idx(t[0]), len(RANKS))]
        return [t]
    hi_card, lo_card, suf = t[0], t[1], t[2:]
    sufs = [suf] if suf else ["s", "o"]
    lows = [RANKS[i] for i in range(_idx(lo_card), _idx(hi_card))] if plus else [lo_card]
    return [hi_card + l + s for l in lows for s in sufs]


def parse_classes(text: str) -> list[str]:
    out = []
    for tok in text.replace(";", ",").split(","):
        for c in _expand(tok):
            if c not in out:
                out.append(c)
    return out


def range_from_classes(classes, weight: float = 1.0) -> dict:
    r = {}
    for cls in classes:
        for c in combos(cls):
            r[c] = weight
    return r


def parse_range(text: str) -> dict:
    return range_from_classes(parse_classes(text))


def range_pct(r: dict) -> float:
    return 100.0 * sum(1 for w in r.values() if w > 0) / 1326


# --------------------------------------------------------------------------- hand ranking
_RANK_FILE = os.path.join(DATA_DIR, "hand_rank.json")
_hand_rank: list[str] | None = None


def compute_hand_rank(iters: int = 2500) -> list[str]:
    """Order the 169 classes by equity vs one random hand."""
    rng = random.Random(7)
    scores = {}
    for cls in ALL_CLASSES:
        hero = list(rng.choice(combos(cls)))
        scores[cls] = equity(hero, [], [None], iters=iters, seed=rng.random())["equity"]
    ranked = sorted(ALL_CLASSES, key=lambda c: -scores[c])
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(_RANK_FILE, "w") as f:
        json.dump(ranked, f)
    return ranked


def hand_rank() -> list[str]:
    global _hand_rank
    if _hand_rank is None:
        if os.path.exists(_RANK_FILE):
            with open(_RANK_FILE) as f:
                _hand_rank = json.load(f)
        else:
            _hand_rank = compute_hand_rank()
    return _hand_rank


def percentile_classes(lo_pct: float, hi_pct: float) -> list[str]:
    """Classes whose cumulative position (in % of all combos) falls in [lo, hi)."""
    out, cum = [], 0.0
    for cls in hand_rank():
        start = cum
        cum += 100.0 * n_combos(cls) / 1326
        mid = (start + cum) / 2
        if lo_pct <= mid < hi_pct:
            out.append(cls)
    return out


def top_range(pct: float, weight: float = 1.0) -> dict:
    return range_from_classes(percentile_classes(0, max(pct, 0.5)), weight)


def class_percentile(cls: str) -> float:
    cum = 0.0
    for c in hand_rank():
        cum += 100.0 * n_combos(c) / 1326
        if c == cls:
            return cum
    return 100.0


# --------------------------------------------------------------------------- charts
OPEN = {
    "UTG": "55+, A2s+, KTs+, QTs+, JTs, T9s, 98s, 87s, AJo+, KQo",
    "HJ": "33+, A2s+, K8s+, Q9s+, J9s+, T9s, 98s, 87s, 76s, ATo+, KJo+, QJo",
    "CO": "22+, A2s+, K5s+, Q8s+, J8s+, T8s+, 97s+, 86s+, 75s+, 65s, 54s, A8o+, KTo+, QTo+, JTo",
    "BTN": "22+, A2s+, K2s+, Q4s+, J6s+, T6s+, 96s+, 85s+, 74s+, 63s+, 53s+, 43s, A2o+, K8o+, Q9o+, J9o+, T8o+, 98o, 87o, 76o",
    "SB": "22+, A2s+, K2s+, Q5s+, J7s+, T7s+, 97s+, 86s+, 75s+, 64s+, 54s, A4o+, K9o+, Q9o+, J9o+, T9o, 98o",
}

# (hero group, opener group) -> (3-bet, call)
VS_OPEN = {
    ("IP", "early"): ("QQ+, AKs, AKo, A5s-A4s",
                      "JJ-22, AQs-ATs, KQs, KJs, QJs, JTs, T9s, 98s, AQo"),
    ("IP", "late"): ("TT+, AQs+, AKo, AQo, A5s-A3s, KQs, KJs, 76s, 65s",
                     "99-22, AJs-A6s, KTs, QTs+, J9s+, T9s, 98s, 87s, AJo, KQo"),
    ("SB", "early"): ("QQ+, AKs, AKo, AQs, A5s-A4s", ""),
    ("SB", "late"): ("99+, ATs+, AJo+, KQo, KTs+, QJs, JTs, T9s, A5s-A2s", ""),
    ("BB", "early"): ("QQ+, AKs, AKo, A5s-A4s",
                      "JJ-22, AQs-A2s, K9s+, Q9s+, J9s+, T8s+, 97s+, 86s+, 75s+, 65s, 54s, AQo-ATo, KJo+, QJo"),
    ("BB", "late"): ("TT+, AJs+, AQo+, A5s-A3s, KQs, K9s, Q9s, J9s, 76s, 65s",
                     "99-22, A2s+, K2s+, Q5s+, J6s+, T6s+, 96s+, 85s+, 74s+, 63s+, 53s+, 43s, A2o+, K7o+, Q8o+, J8o+, T8o+, 97o+, 87o"),
}

VS_3BET = {
    "IP": ("QQ+, AKs, AKo, A5s", "JJ-66, AQs-ATs, KQs, KJs, QJs, JTs, T9s, 98s, AQo"),
    "OOP": ("QQ+, AKs, AKo, A5s-A4s", "JJ-88, AQs-AJs, KQs, AQo"),
}
VS_4BET = ("KK+, AKs", "QQ, AKo")
COLD_4BET = ("QQ+, AKs, AKo", "JJ, AQs")

CHART_POS = {"UTG": "UTG", "UTG+1": "UTG", "UTG+2": "UTG", "LJ": "UTG", "HJ": "HJ",
             "CO": "CO", "BTN": "BTN", "SB": "SB", "BB": "BB"}
EARLY = {"UTG", "HJ"}


def chart_pos(pos: str) -> str:
    return CHART_POS.get(pos, "UTG")


def open_classes(pos: str) -> list[str]:
    return parse_classes(OPEN.get(chart_pos(pos), OPEN["UTG"]))

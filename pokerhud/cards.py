"""Card helpers, Monte Carlo equity, draw detection and board texture."""
from __future__ import annotations

import itertools
import random
from collections import Counter

from treys import Card, Evaluator

EVAL = Evaluator()
RANKS = "23456789TJQKA"
SUITS = "shdc"
DECK = [Card.new(r + s) for r in RANKS for s in SUITS]
RANK_VAL = {r: i for i, r in enumerate(RANKS, start=2)}


def to_int(card) -> int:
    if isinstance(card, int):
        return card
    c = card.strip()
    if c.startswith("10"):
        c = "T" + c[2:]
    return Card.new(c[0].upper() + c[1].lower())


def to_ints(cards) -> list[int]:
    return [to_int(c) for c in (cards or [])]


def to_str(c: int) -> str:
    return Card.int_to_str(c)


def pretty(cards) -> str:
    cards = to_ints(cards)
    return " ".join(to_str(c) for c in cards) if cards else "-"


def rank_char(c: int) -> str:
    return to_str(c)[0]


def suit_char(c: int) -> str:
    return to_str(c)[1]


def hand_class(c1, c2) -> str:
    """'AKs', 'T9o', '77'."""
    a, b = to_int(c1), to_int(c2)
    ra, rb = rank_char(a), rank_char(b)
    if RANK_VAL[ra] < RANK_VAL[rb]:
        a, b, ra, rb = b, a, rb, ra
    if ra == rb:
        return ra + rb
    return ra + rb + ("s" if suit_char(a) == suit_char(b) else "o")


def describe(hero, board) -> str:
    hero, board = to_ints(hero), to_ints(board)
    if len(hero) != 2:
        return "-"
    if len(board) < 3:
        return hand_class(*hero)
    score = EVAL.evaluate(hero, board)
    return EVAL.class_to_string(EVAL.get_rank_class(score))


def strength_score(hero, board) -> int:
    """treys score, lower = stronger (1 = royal flush, 7462 = worst high card)."""
    return EVAL.evaluate(to_ints(hero), to_ints(board))


# --------------------------------------------------------------------------- equity
def equity(hero, board, villain_ranges, iters: int = 3000, seed=None) -> dict:
    """Hero equity vs one or more villains.

    villain_ranges: list with one entry per opponent; each entry is a dict
    {(card_int, card_int): weight} or None for "any two cards".
    """
    rng = random.Random(seed)
    hero, board = to_ints(hero), to_ints(board)
    dead = set(hero) | set(board)
    live = [c for c in DECK if c not in dead]

    prepared = []
    for r in villain_ranges:
        p = None
        if r:
            items = [(c, w) for c, w in r.items()
                     if w > 0 and c[0] not in dead and c[1] not in dead]
            if items:
                p = ([c for c, _ in items], list(itertools.accumulate(w for _, w in items)))
        prepared.append(p)

    need = 5 - len(board)
    total = wins = ties = 0.0
    done = 0
    for _ in range(iters):
        used: set[int] = set()
        hands = []
        ok = True
        for p in prepared:
            hand = None
            for _try in range(40):
                cand = tuple(rng.sample(live, 2)) if p is None else rng.choices(p[0], cum_weights=p[1])[0]
                if cand[0] not in used and cand[1] not in used:
                    hand = cand
                    break
            if hand is None:
                ok = False
                break
            used.update(hand)
            hands.append(list(hand))
        if not ok:
            continue
        full = board
        if need:
            runout = []
            while len(runout) < need:
                c = live[rng.randrange(len(live))]
                if c not in used:
                    used.add(c)
                    runout.append(c)
            full = board + runout
        hs = EVAL.evaluate(hero, full)
        vs = [EVAL.evaluate(h, full) for h in hands]
        best = min(vs)
        if hs < best:
            wins += 1
            total += 1
        elif hs == best:
            ties += 1
            total += 1 / (1 + vs.count(best))
        done += 1
    if not done:
        return {"equity": 0.0, "win": 0.0, "tie": 0.0, "samples": 0}
    return {"equity": total / done, "win": wins / done, "tie": ties / done, "samples": done}


# --------------------------------------------------------------------------- draws
def _straight_ranks(vals: set[int]) -> bool:
    v = set(vals)
    if 14 in v:
        v.add(1)
    return any(all(x in v for x in range(lo, lo + 5)) for lo in range(1, 11))


def _completers(vals: set[int]) -> set[int]:
    out = set()
    for r in range(2, 15):
        if r not in vals and _straight_ranks(vals | {r}):
            out.add(r)
    return out


def draws(hero, board) -> dict:
    hero, board = to_ints(hero), to_ints(board)
    res = {"flush_draw": False, "straight_draw": None, "outs": 0, "desc": []}
    if len(board) not in (3, 4) or len(hero) != 2:
        return res
    cards = hero + board
    suits = Counter(suit_char(c) for c in cards)
    hero_suits = {suit_char(c) for c in hero}
    made_flush = any(n >= 5 for n in suits.values())
    fd = (not made_flush) and any(n == 4 and s in hero_suits for s, n in suits.items())

    vals = {RANK_VAL[rank_char(c)] for c in cards}
    bvals = {RANK_VAL[rank_char(c)] for c in board}
    sd_outs = 0
    if not _straight_ranks(vals):
        mine = _completers(vals) - _completers(bvals)
        if len(mine) >= 2:
            res["straight_draw"] = "open-ended"
            sd_outs = 8
        elif len(mine) == 1:
            res["straight_draw"] = "gutshot"
            sd_outs = 4
    outs = (9 if fd else 0) + sd_outs
    if fd and sd_outs:
        outs -= 2  # overlap
    res["flush_draw"] = fd
    res["outs"] = outs
    if fd:
        res["desc"].append("flush draw")
    if res["straight_draw"]:
        res["desc"].append(res["straight_draw"] + " straight draw")
    return res


# --------------------------------------------------------------------------- texture
def texture(board) -> dict | None:
    b = to_ints(board)
    if len(b) < 3:
        return None
    vals = sorted((RANK_VAL[rank_char(c)] for c in b), reverse=True)
    suits = Counter(suit_char(c) for c in b)
    paired = len(set(vals)) < len(vals)
    max_suit = max(suits.values())
    uniq = sorted(set(vals))
    if 14 in uniq:
        uniq = [1] + uniq
    links = sum(1 for i in range(len(uniq) - 1) if uniq[i + 1] - uniq[i] <= 4)
    connected = links >= 1
    broadway = sum(v >= 10 for v in vals)
    wet = (2 if max_suit >= 3 else 1 if max_suit == 2 else 0) + min(links, 2) + (1 if broadway >= 2 else 0)
    if paired:
        wet -= 1
    label = "dry" if wet <= 1 else "medium" if wet == 2 else "wet"
    notes = []
    if max_suit >= 3:
        notes.append("monotone" if len(b) == 3 else f"{max_suit} to a flush")
    elif max_suit == 2:
        notes.append("two-tone")
    if paired:
        notes.append("paired")
    if connected:
        notes.append("connected")
    return {"label": label, "paired": paired, "max_suit": max_suit, "connected": connected,
            "high": vals[0], "notes": notes}

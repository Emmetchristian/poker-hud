"""Everything the HUD window shows, computed without tkinter.

The worker thread builds a `UIUpdate`; the Tk thread only draws it. Keeping the
formatting here makes it testable headless and keeps the Tk thread cheap.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

STATES = ("starting", "searching", "waiting", "your_turn", "not_your_turn", "not_found",
          "error", "paused", "busy")

MESSAGES = {
    "starting": ("Starting up", "Loading your settings and card library..."),
    "searching": ("Looking for the table",
                  "Open PokerNow in Chrome; it can be anywhere on screen. "
                  "Keep the whole table visible (not minimised or covered)."),
    "waiting": ("Waiting for the next hand", "Advice appears as soon as you're dealt cards."),
    "not_found": ("Table not found",
                  "Can't see a PokerNow table right now. Bring the Chrome window to the front and "
                  "make sure the whole table is visible. If the layout changed, click Recalibrate."),
    "error": ("Something went wrong",
              "The HUD hit a problem reading the table. It keeps retrying on its own."),
    "paused": ("Paused", "Screen reading is off. Press P or click Resume to continue."),
    "busy": ("Working...", ""),
}


@dataclass
class UIUpdate:
    state: str
    title: str = ""
    message: str = ""
    table: object = None        # models.TableState
    advice: object = None       # strategy.Advice
    opponents: list = field(default_factory=list)
    health: dict = field(default_factory=dict)
    error: str | None = None    # technical details (collapsed in the UI)
    ts: float = field(default_factory=time.time)

    def __post_init__(self):
        t, m = MESSAGES.get(self.state, ("", ""))
        self.title = self.title or t
        self.message = self.message or m


# ------------------------------------------------------------------ numbers
def fmt_chips(x) -> str:
    if x is None:
        return "?"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "?"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:,.2f}".rstrip("0").rstrip(".") or "0"


def fmt_bb(x, bb) -> str:
    if x is None or not bb:
        return ""
    v = float(x) / float(bb)
    if v >= 100:
        return f"{v:,.0f} bb"
    return f"{v:.1f}".rstrip("0").rstrip(".") + " bb"


def parse_amount(size: str) -> float | None:
    """First number in a strategy size string: 'to 1,250 (semi-bluff)' -> 1250."""
    if not size:
        return None
    m = re.search(r"\d[\d,]*(?:\.\d+)?", size)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _size_note(size: str) -> str:
    """The bit in brackets, minus anything that's just the size in bb again."""
    m = re.search(r"\(([^)]*)\)", size or "")
    if not m:
        return ""
    note = m.group(1).strip()
    note = re.sub(r"^\d+(?:\.\d+)?\s*bb\s*", "", note).strip()
    return {"open": "standard open", "iso": "isolation raise"}.get(note, note)


# ------------------------------------------------------------------ action line
def action_line(adv, table=None) -> tuple[str, str]:
    """('RAISE to 450', '9 bb  ·  standard open')."""
    if adv is None:
        return "", ""
    act = adv.action or "-"
    bb = getattr(table, "bb", None) or 1.0
    amt = parse_amount(adv.size)
    note = _size_note(adv.size)
    show_bb = bb not in (None, 0, 1, 1.0)

    def sub(amount):
        parts = []
        if amount is not None and show_bb:
            parts.append(fmt_bb(amount, bb))
        elif amount is not None:
            parts.append(f"{fmt_chips(amount)} bb")
        if note:
            parts.append(note)
        return "  ·  ".join(parts)

    if act in ("RAISE", "3-BET", "4-BET"):
        if amt is None:
            return act, note
        return f"{act} to {fmt_chips(amt)}", sub(amt)
    if act == "BET":
        return (f"BET {fmt_chips(amt)}" if amt is not None else "BET"), sub(amt)
    if act == "ALL-IN":
        if amt is None and table is not None:
            hero = _hero(table)
            amt = getattr(hero, "stack", None) if hero else None
        return (f"ALL-IN {fmt_chips(amt)}" if amt else "ALL-IN"), sub(amt)
    if act == "CALL":
        tc = adv.to_call or None
        return (f"CALL {fmt_chips(tc)}" if tc else "CALL"), sub(tc)
    if act == "WAIT":
        return "WAIT", "Not your turn yet"
    if act == "-":
        return "-", "Everyone else folded"
    return act, note


# ------------------------------------------------------------------ equity
def equity_text(adv) -> tuple[str, str]:
    """Plain-language verdict and a colour key ('good' | 'bad' | 'close' | 'info')."""
    if adv is None:
        return "", "info"
    eq, po, tc = adv.equity, adv.pot_odds, adv.to_call or 0
    if eq is None:
        if adv.street == "preflop":
            return "Preflop: play follows the starting-hand chart (no bet to price yet).", "info"
        return "Equity not available.", "info"
    have = f"{eq:.0%}"
    if tc > 0 and po:
        need = f"{po:.0%}"
        if eq >= po + 0.03:
            return f"You need {need}, you have {have}: calling is profitable.", "good"
        if eq >= po - 0.03:
            return f"You need {need}, you have {have}: close, about break-even.", "close"
        return f"You need {need}, you have {have}: calling loses money long-term.", "bad"
    who = "their likely hands"
    return f"No bet to call. You win about {have} of the time against {who}.", "good" if eq >= .5 else "info"


# ------------------------------------------------------------------ reasons
_DROP = (re.compile(r"^Equity \d+% vs estimated"), re.compile(r"^Need \d+% equity to call"))
_REWRITE = [
    (re.compile(r"\bIP\b"), "in position"), (re.compile(r"\bOOP\b"), "out of position"),
    (re.compile(r"\s*\(GTO bluffs[^)]*\)"), ""), (re.compile(r"; MDF \d+%"), ""),
    (re.compile(r"\bMDF\b"), "min. defence"),
]


def short_reasons(adv, limit: int = 4, width: int = 80) -> list[str]:
    if adv is None:
        return []
    out = []
    for r in adv.reasons or []:
        if any(p.search(r) for p in _DROP):
            continue
        for p, rep in _REWRITE:
            r = p.sub(rep, r)
        r = r.strip()
        if r.startswith("Board: "):
            r = "Board is " + r[7:]
        if len(r) > width:
            r = r[: width - 1].rstrip(" ,;:") + "…"
        if r and r not in out:
            out.append(r)
    return out[:limit]


# ------------------------------------------------------------------ opponents
def _hero(table):
    try:
        return table.seats[table.hero_seat]
    except Exception:
        return None


def best_tip(s: dict) -> str:
    for t in (s.get("trends") or []) + (s.get("tips") or []):
        if t.startswith("Small sample"):
            continue
        return t
    n = s.get("hands", 0)
    return f"Only {n} hand{'s' if n != 1 else ''} seen: play standard" if n else "No history yet: play standard"


def opponent_rows(table, tracker) -> list[dict]:
    """One row per opponent still in the hand. Runs in the worker thread."""
    if table is None:
        return []
    rows = []
    for s in getattr(table, "seats", []) or []:
        if s.idx == table.hero_seat or not getattr(s, "in_hand", False) or not s.name:
            continue
        st = {}
        if tracker is not None:
            try:
                st = tracker.stats(s.name)
            except Exception:
                st = {}
        rows.append({
            "name": s.name, "type": st.get("type"), "hands": st.get("hands", 0),
            "vpip": st.get("vpip"), "pfr": st.get("pfr"), "tip": best_tip(st),
            "stack": s.stack, "bet": s.bet,
        })
    return rows


def player_table(tracker) -> list[dict]:
    """Every tracked player, for the stats window."""
    if tracker is None:
        return []
    lock = getattr(tracker, "lock", None)
    if lock is not None:
        with lock:
            names = list(getattr(tracker, "players", {}))
    else:
        names = list(getattr(tracker, "players", {}))
    rows = []
    for n in names:
        try:
            s = tracker.stats(n)
        except Exception:
            continue
        rows.append({"name": n, "hands": s.get("hands", 0), "type": s.get("type"),
                     "vpip": s.get("vpip"), "pfr": s.get("pfr"), "3bet": s.get("3bet"),
                     "af": s.get("af"), "wtsd": s.get("wtsd"), "tip": best_tip(s),
                     "all_notes": (s.get("trends") or []) + (s.get("tips") or []),
                     "showdowns": s.get("showdowns") or []})
    return rows


def pct(x) -> str:
    return "-" if x is None else f"{x:.0f}"


# ------------------------------------------------------------------ what it sees
def parse_card(c):
    """'Ah' / '10h' / 'ah' -> ('A', 'h'); None, '?', '' -> None."""
    if not c or not isinstance(c, str) or "?" in c:
        return None
    c = c.strip()
    if c.startswith("10"):
        c = "T" + c[2:]
    if len(c) != 2:
        return None
    r, s = c[0].upper(), c[1].lower()
    if r not in "23456789TJQKA" or s not in "shdc":
        return None
    return r, s


def _unsure_count(status: dict, prefix: str) -> int:
    """How many cards vision flagged as 'unsure' for e.g. 'board' or 'hero' (free-text where)."""
    n = 0
    for item in (status or {}).get("last_unsure") or []:
        where = str(item[0] if isinstance(item, (list, tuple)) and item else item).lower()
        n += prefix in where
    return n


def card_slots(cards, n: int, status: dict | None = None, prefix: str = "board",
               expect: int | None = None) -> list:
    """List of n items: ('A','h') for a read card, '?' for an unread one, None for empty.

    `cards` may contain None/'?' for cards the reader saw but couldn't identify.
    Each unsure card reported in vision.status for this area fills the next empty
    slot with '?'. `expect` = how many cards should be there (2 hole cards in a hand)."""
    cards = list(cards or [])
    out = []
    for i in range(n):
        if i < len(cards):
            out.append(parse_card(cards[i]) or "?")
        else:
            out.append(None)
    extra = _unsure_count(status or {}, prefix)
    for i in range(n):
        if extra <= 0:
            break
        if out[i] is None:
            out[i] = "?"
            extra -= 1
    if expect:
        for i in range(min(expect, n)):
            if out[i] is None:
                out[i] = "?"
    return out


def seen_strip(table, status: dict | None) -> dict:
    """What the reader saw this frame, for spotting misreads."""
    if table is None:
        return {}
    hero = _hero(table)
    hero_in = bool(getattr(hero, "in_hand", False)) if hero else False
    hero_cards = getattr(table, "hero_cards", []) or []
    seats = []
    for s in getattr(table, "seats", []) or []:
        if not (s.name or s.stack):
            continue
        seats.append({"idx": s.idx, "name": s.name or "?", "stack": s.stack, "bet": s.bet or 0.0,
                      "in_hand": bool(s.in_hand), "hero": s.idx == table.hero_seat,
                      "dealer": s.idx == getattr(table, "dealer_seat", None),
                      "shown": [parse_card(c) or "?" for c in (s.cards or [])]})
    pot = None
    try:
        pot = table.total_pot()
    except Exception:
        pot = getattr(table, "pot", None)
    return {
        "board": card_slots(table.board, 5, status, "board"),
        "hero": card_slots(hero_cards, 2, status, "hero", expect=2 if hero_in or hero_cards else None),
        "pot": pot, "bb": getattr(table, "bb", None), "seats": seats,
        "hero_stack": getattr(hero, "stack", None) if hero else None,
    }


# ------------------------------------------------------------------ health
def health_items(h: dict, sym=None) -> list[tuple[str, str]]:
    """[(text, colour key)] with keys good/bad/warn/dim."""
    ok = getattr(sym, "ok", "OK")
    bad = getattr(sym, "bad", "X")
    items = []
    found = h.get("table_found")
    if found is True:
        t = f"{ok} Table tracked"
        sc = h.get("scale")
        if isinstance(sc, (int, float)) and abs(sc - 1) > 0.03:
            t += f" ({sc:.0%} size)"
        items.append((t, "good"))
    elif found is False:
        items.append((f"{bad} No table", "bad"))
    if h.get("moved"):
        items.append(("table moved, re-found", "warn"))
    known = h.get("known_cards")
    if known is not None:
        items.append((f"Cards {known}/52", "good" if known >= 52 else "dim"))
    unk = h.get("unknown_cards") or 0
    if unk:
        items.append((f"{unk} to label", "warn"))
    ms = h.get("ms")
    if ms is not None:
        items.append((f"{ms:.0f} ms", "dim" if ms < 800 else "warn"))
    hands = h.get("hands")
    if hands:
        items.append((f"{hands} hands logged", "dim"))
    return items


def unsure_note(h: dict) -> str:
    lu = h.get("last_unsure") or []
    if not lu:
        return ""
    parts = []
    for item in lu[:2]:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            parts.append(f"{item[0]} ({item[1]})")
        else:
            parts.append(str(item))
    more = f" +{len(lu) - 2} more" if len(lu) > 2 else ""
    return "Unsure about: " + ", ".join(parts) + more

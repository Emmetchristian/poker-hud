"""Decision engine: GTO-style baseline (charts + equity/pot-odds heuristics) plus exploit notes.

This is an approximation of GTO play, not a solver. Preflop it follows standard
6-max ~100bb charts; postflop it estimates each opponent's range from their
preflop action, their tracked stats and their betting this hand, runs Monte
Carlo equity, and applies pot-odds, MDF and sizing rules of thumb.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import ranges as R
from .cards import describe, draws, equity, hand_class, strength_score, texture, to_ints
from .models import HandRecord, TableState, postflop_rank
from .tracker import MIN_SAMPLE, Tracker

POS_MULT = {"UTG": .55, "UTG+1": .6, "UTG+2": .65, "LJ": .7, "HJ": .85, "CO": 1.1,
            "BTN": 1.6, "SB": 1.3, "BB": 1.0}


@dataclass
class Advice:
    street: str
    hand: str
    made: str
    position: str
    action: str
    size: str = ""
    equity: float | None = None
    pot_odds: float | None = None
    to_call: float = 0.0
    pot: float = 0.0
    spr: float | None = None
    reasons: list[str] = field(default_factory=list)
    villains: list[str] = field(default_factory=list)


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 else f"{x:,.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------- villain ranges
def preflop_kinds(h: HandRecord) -> dict[str, str]:
    """Classify each player's preflop action: open, 3bet, 4bet, call_open, call_3bet, limp, check."""
    kinds: dict[str, str] = {}
    raises = 0
    for a in h.street_actions("preflop"):
        if a.kind == "raise":
            kinds[a.player] = "open" if raises == 0 else "3bet" if raises == 1 else "4bet"
            raises += 1
        elif a.kind == "call":
            k = "limp" if raises == 0 else "call_open" if raises == 1 else "call_3bet"
            if kinds.get(a.player) not in ("open", "3bet", "4bet"):
                kinds[a.player] = k
        elif a.kind == "check":
            kinds.setdefault(a.player, "check")
    return kinds


def preflop_range(name: str, kind: str | None, pos: str, tracker: Tracker | None) -> dict | None:
    s = tracker.stats(name) if tracker else {"hands": 0}
    known = s.get("hands", 0) >= MIN_SAMPLE
    vpip = s.get("vpip") if known else None
    pfr = s.get("pfr") if known else None
    tb = s.get("3bet") if known and s.get("opp", {}).get("3bet", 0) >= 8 else None
    if kind == "open":
        if pfr is not None:
            return R.top_range(_clamp(pfr * POS_MULT.get(pos, 1), 4, 70))
        return R.parse_range(R.OPEN.get(R.chart_pos(pos), R.OPEN["BTN"]))
    if kind == "3bet":
        return R.top_range(_clamp(tb if tb is not None else 7, 2.5, 25))
    if kind == "4bet":
        return R.top_range(3)
    if kind == "call_open":
        lo = tb if tb is not None else 4
        hi = vpip if vpip is not None else 22
        r = R.range_from_classes(R.percentile_classes(lo, max(hi, lo + 5)))
        r.update(R.top_range(lo, 0.25))
        return r
    if kind == "call_3bet":
        r = R.range_from_classes(R.percentile_classes(3, 12))
        r.update(R.top_range(3, 0.3))
        return r
    if kind == "limp":
        lo = pfr if pfr is not None else 5
        hi = vpip if vpip is not None else 40
        r = R.range_from_classes(R.percentile_classes(lo, max(hi, lo + 5)))
        r.update(R.top_range(lo, 0.2))
        return r
    if kind == "check":
        r = R.range_from_classes(R.percentile_classes(15, 100))
        r.update(R.top_range(15, 0.15))
        return r
    if vpip is not None:  # hasn't acted yet: whatever they play
        return R.top_range(_clamp(vpip, 10, 80))
    return None


def narrow_postflop(r: dict | None, name: str, h: HandRecord, tracker: Tracker | None) -> dict | None:
    if r is None:
        r = R.top_range(60)
    s = tracker.stats(name) if tracker else {"hands": 0}
    af = s.get("af") if s.get("hands", 0) >= MIN_SAMPLE else None
    r = dict(r)
    for street in ("flop", "turn", "river"):
        board = h.board_at(street)
        acts = [a.kind for a in h.street_actions(street) if a.player == name]
        if len(board) < 3 or not acts:
            continue
        bset = set(to_ints(board))
        live = [(c, w) for c, w in r.items() if w > 0 and c[0] not in bset and c[1] not in bset]
        if not live:
            continue
        scored = sorted(live, key=lambda cw: strength_score(list(cw[0]), board))
        n = len(scored)
        if "raise" in acts or "bet" in acts:
            f = 0.30 if "raise" in acts else 0.55
            if af is not None:
                f += 0.15 if af >= 3 else -0.15 if af <= 1 else 0
            f = _clamp(f, 0.15, 0.8)
            keep = int(n * f)
            new = {}
            for i, (c, w) in enumerate(scored):
                if i < keep:
                    new[c] = w
                elif street != "river" and draws(list(c), board)["outs"] >= 8:
                    new[c] = w * 0.6
                elif i < keep * 1.6:  # some bluffs
                    new[c] = w * 0.15
            r = new
        elif "call" in acts:
            cut = int(n * 0.65)
            new = {}
            for i, (c, w) in enumerate(scored):
                if i < n * 0.08:
                    new[c] = w * 0.5  # would often have raised
                elif i < cut or draws(list(c), board)["outs"] >= 4:
                    new[c] = w
            r = new
        elif "check" in acts:
            r = {c: (w * 0.5 if i < n * 0.1 else w) for i, (c, w) in enumerate(scored)}
    return r or None


# ---------------------------------------------------------------- main entry
def advise(state: TableState, h: HandRecord, tracker: Tracker | None, iters: int = 2500,
           decide: bool = True) -> Advice | None:
    """decide=False: not hero's turn yet; only equity and opponent notes."""
    hero = state.hero
    if len(state.hero_cards) != 2:
        return None
    hero_name = h.hero
    hero_pos = h.positions.get(hero_name, "?")
    board = state.board
    street = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(len(board), "preflop")
    max_bet = max((s.bet for s in state.seats), default=0)
    to_call = max(0.0, max_bet - hero.bet)
    pot = state.total_pot()
    hero_stack = hero.stack or 0
    opps = [s for s in state.seats if s.idx != state.hero_seat and s.in_hand and s.name]
    kinds = preflop_kinds(h)

    villains, vranges = [], []
    for s in opps:
        pos = h.positions.get(s.name, "?")
        r = preflop_range(s.name, kinds.get(s.name), pos, tracker)
        if street != "preflop":
            r = narrow_postflop(r, s.name, h, tracker)
        vranges.append(r)
        villains.append(s.name)

    adv = Advice(street=street, hand=hand_class(*state.hero_cards),
                 made=describe(state.hero_cards, board), position=hero_pos, action="",
                 to_call=to_call, pot=pot)
    if opps:
        eff = min([hero_stack] + [(s.stack or 0) + s.bet for s in opps]) if hero_stack else 0
        adv.spr = round(eff / pot, 1) if pot else None
        adv.pot_odds = to_call / (pot + to_call) if to_call else 0.0

    if not decide:
        adv.action = "WAIT"
    if street == "preflop":
        if decide:
            _preflop(adv, state, h, kinds, hero_name, hero_pos, max_bet, to_call)
        acted = [r for s, r in zip(opps, vranges) if kinds.get(s.name) in ("open", "3bet", "4bet", "call_open", "limp")]
        if acted:
            adv.equity = equity(state.hero_cards, [], acted[:3], iters=max(800, iters // 2))["equity"]
    else:
        if not opps:
            adv.action = "-"
            return adv
        res = equity(state.hero_cards, board, vranges, iters=iters)
        adv.equity = res["equity"]
        if decide:
            _postflop(adv, state, h, opps, hero_name, hero_pos, to_call, pot, hero_stack, tracker)

    for s in opps:
        if tracker:
            st = tracker.stats(s.name)
            if st.get("hands"):
                line = f"{s.name}: {st['type']}"
                if st.get("vpip") is not None:
                    line += f" | VPIP {st['vpip']:.0f} PFR {st['pfr']:.0f}"
                adv.villains.append(line)
                for t in (st.get("trends", []) + st.get("tips", []))[:3]:
                    adv.villains.append("   - " + t)
    return adv


# ---------------------------------------------------------------- preflop
def _preflop(adv, state, h, kinds, hero_name, hero_pos, max_bet, to_call):
    bb = state.bb or 1
    cls = adv.hand
    acts = h.street_actions("preflop")
    raisers = [a for a in acts if a.kind == "raise"]
    limpers = [a.player for a in acts if a.kind == "call" and not any(r for r in raisers if acts.index(r) < acts.index(a))]
    n_raises = len(raisers)
    hero_raised = any(a.player == hero_name and a.kind == "raise" for a in acts)
    pct = R.class_percentile(cls)
    adv.reasons.append(f"{cls} is top {pct:.0f}% of starting hands")

    def is_in(text):
        return cls in R.parse_classes(text) if text else False

    if n_raises == 0:
        if hero_pos == "BB" and to_call <= 0:
            if limpers and pct <= 12:
                adv.action, adv.size = "RAISE", f"{_fmt((4 + len(limpers)) * bb)} ({4 + len(limpers)}bb)"
                adv.reasons.append("Strong hand vs limps: raise for value")
            else:
                adv.action = "CHECK"
                adv.reasons.append("Take the free flop")
            return
        chart = R.open_classes(hero_pos)
        if limpers:
            # isolate with the stronger ~70% of the open range
            ok = cls in chart and pct <= 0.7 * max(R.class_percentile(c) for c in chart)
            size = 3.5 + len(limpers)
            if ok:
                adv.action, adv.size = "RAISE", f"{_fmt(size * bb)} ({size:g}bb iso)"
                adv.reasons.append(f"In the isolation range vs {len(limpers)} limper(s)")
            else:
                adv.action = "FOLD" if to_call > 0 else "CHECK"
                adv.reasons.append("Not strong enough to isolate limpers")
            return
        size = 3.0 if R.chart_pos(hero_pos) == "SB" else 2.5
        if cls in chart:
            adv.action, adv.size = "RAISE", f"{_fmt(size * bb)} ({size:g}bb open)"
            adv.reasons.append(f"In the {R.chart_pos(hero_pos)} opening range ({R.range_pct(R.parse_range(R.OPEN[R.chart_pos(hero_pos)])):.0f}% of hands)")
        else:
            adv.action = "FOLD"
            adv.reasons.append(f"Outside the {R.chart_pos(hero_pos)} opening range")
        return

    opener = raisers[0]
    opener_pos = h.positions.get(opener.player, "?")
    if n_raises == 1 and not hero_raised:
        group = "BB" if hero_pos == "BB" else "SB" if hero_pos == "SB" else "IP"
        og = "early" if R.chart_pos(opener_pos) in R.EARLY else "late"
        callers = [a for a in acts if a.kind == "call" and acts.index(a) > acts.index(opener)]
        if callers:
            og = "early"  # squeeze spots: tighten up
        tb, call = R.VS_OPEN[(group, og)]
        raise_to = max_bet
        mult = 3.0 if group == "IP" else 4.0
        size = raise_to * mult + raise_to * len(callers)
        if is_in(tb):
            adv.action, adv.size = "3-BET", f"{_fmt(size)} ({size / bb:.1f}bb)"
            adv.reasons.append(f"3-bet range vs {opener_pos} open" + (" (squeeze)" if callers else ""))
        elif is_in(call):
            adv.action = "CALL"
            adv.reasons.append(f"Flatting range vs {opener_pos} open")
        else:
            adv.action = "FOLD"
            adv.reasons.append(f"Not in the continuing range vs {opener_pos}")
        return

    if n_raises == 2 and hero_raised and opener.player == hero_name:
        threebettor = raisers[1].player
        ip = postflop_rank(hero_pos) > postflop_rank(h.positions.get(threebettor, "BB"))
        fb, call = R.VS_3BET["IP" if ip else "OOP"]
        if is_in(fb):
            size = max_bet * 2.2
            adv.action, adv.size = "4-BET", f"{_fmt(size)} ({size / bb:.0f}bb)"
            adv.reasons.append("4-bet range vs a 3-bet")
        elif is_in(call):
            adv.action = "CALL"
            adv.reasons.append(f"Defend vs 3-bet {'in' if ip else 'out of'} position")
        else:
            adv.action = "FOLD"
            adv.reasons.append("Fold to the 3-bet")
        return

    if n_raises == 2:
        jam_or_raise, call = R.COLD_4BET
    else:
        jam_or_raise, call = R.VS_4BET
    if is_in(jam_or_raise):
        adv.action, adv.size = ("ALL-IN", "") if n_raises >= 3 else ("4-BET", f"{_fmt(max_bet * 2.3)}")
        adv.reasons.append("Top of range: re-raise")
    elif is_in(call):
        adv.action = "CALL"
    else:
        adv.action = "FOLD"
        adv.reasons.append("Too many raises for this hand")


# ---------------------------------------------------------------- postflop
def _postflop(adv, state, h, opps, hero_name, hero_pos, to_call, pot, hero_stack, tracker):
    eq = adv.equity
    n = len(opps)
    tex = texture(state.board)
    dr = draws(state.hero_cards, state.board)
    street = adv.street
    aggressor = h.preflop_aggressor()
    hero_ip = all(postflop_rank(hero_pos, n == 1 and len(h.players) == 2) >
                  postflop_rank(h.positions.get(s.name, "?"), n == 1 and len(h.players) == 2) for s in opps)
    value_thr = 0.60 + 0.06 * (n - 1)
    spr = adv.spr or 99

    adv.reasons.append(f"Equity {eq:.0%} vs estimated range{'s' if n > 1 else ''} of {n} opponent{'s' if n > 1 else ''}")
    if tex:
        adv.reasons.append(f"Board: {tex['label']}" + (f" ({', '.join(tex['notes'])})" if tex["notes"] else ""))
    if dr["outs"]:
        adv.reasons.append(f"Drawing: {', '.join(dr['desc'])} (~{dr['outs']} outs)")

    fold_cb = None
    if n == 1 and tracker:
        st = tracker.stats(opps[0].name)
        if st.get("opp", {}).get("fold_cbet", 0) >= 6:
            fold_cb = st["fold_cbet"] / 100

    def bet_size(frac):
        amt = pot * frac
        if amt >= hero_stack * 0.7:
            return "ALL-IN", f"{_fmt(hero_stack)}"
        return "BET", f"{_fmt(amt)} ({frac:.0%} pot)"

    if to_call > 0:
        pot_before = pot - to_call if pot > to_call else pot
        mdf = pot_before / pot if pot else 0
        need = adv.pot_odds
        if street != "river" and dr["outs"] >= 8 and spr > 3:
            need *= 0.8
            adv.reasons.append("Implied odds with a strong draw")
        adv.reasons.append(f"Need {need:.0%} equity to call (pot odds {adv.pot_odds:.0%}); MDF {mdf:.0%}")
        raise_thr = max(0.80, value_thr + 0.15) if street != "river" else 0.88
        if eq >= raise_thr:
            amt = (to_call + adv.pot) * 1.0 + to_call
            if spr < 2 or amt >= hero_stack * 0.6:
                adv.action, adv.size = "ALL-IN", _fmt(hero_stack)
            else:
                adv.action, adv.size = "RAISE", f"to {_fmt(state.hero.bet + amt)}"
            adv.reasons.append("Well ahead of their betting range: raise for value")
        elif eq >= need + 0.02:
            adv.action = "CALL"
            adv.reasons.append("Profitable call by pot odds")
        elif street == "flop" and n == 1 and dr["outs"] >= 9 and spr > 2.5:
            adv.action, adv.size = "RAISE", f"to {_fmt(state.hero.bet + to_call * 3)} (semi-bluff)"
            adv.reasons.append("Strong draw: raising adds fold equity (mix with calls)")
        else:
            adv.action = "FOLD"
            adv.reasons.append("Not enough equity for the price")
        return

    # not facing a bet
    if eq >= value_thr:
        frac = 0.33 if (tex and tex["label"] == "dry" and street == "flop") else 0.66 if street != "river" else 0.75
        if tex and tex["label"] == "wet":
            frac = 0.75
        adv.action, adv.size = bet_size(frac)
        adv.reasons.append("Ahead of their range: bet for value / protection")
    elif dr["outs"] >= 8 and street != "river":
        adv.action, adv.size = bet_size(0.6)
        adv.reasons.append("Semi-bluff: equity plus fold equity")
    elif aggressor == hero_name and street == "flop" and n == 1 and tex and tex["label"] != "wet" \
            and (fold_cb is None or fold_cb >= 0.4):
        adv.action, adv.size = bet_size(0.33)
        adv.reasons.append("Preflop raiser on a board that favors your range: small c-bet with high frequency")
    elif street == "river" and n == 1 and eq < 0.2 and fold_cb is not None and fold_cb >= 0.6:
        adv.action, adv.size = bet_size(0.75)
        adv.reasons.append("They over-fold: a bluff is +EV here (GTO bluffs ~30% of a 75%-pot betting range)")
    else:
        adv.action = "CHECK"
        if eq >= 0.4:
            adv.reasons.append("Medium strength: check to control the pot" + (" and realize equity in position" if hero_ip else ""))
        else:
            adv.reasons.append("Weak: check and give up unless it's free to improve")

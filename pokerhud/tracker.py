"""Opponent tracking: per-player stats, player typing, trends and exploit tips."""
from __future__ import annotations

import json
import os
import threading

from .cards import EVAL, describe, to_ints
from .models import HandRecord

BASE = dict(hands=0, vpip=0, pfr=0, tb_opp=0, tb=0, f3b_opp=0, f3b=0,
            cb_opp=0, cb=0, fcb_opp=0, fcb=0, bets=0, raises=0, calls=0,
            saw_flop=0, wtsd=0, wsd=0, river_bets_shown=0, river_bluffs_shown=0)
RECENT_N = 40
MIN_SAMPLE = 15


def _pct(a, b):
    return 100.0 * a / b if b else None


class Tracker:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.players: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path) as f:
                self.players = json.load(f)

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.players, f, indent=1)
        os.replace(tmp, self.path)

    def _p(self, name: str) -> dict:
        if name not in self.players:
            self.players[name] = dict(BASE, showdowns=[], recent=[])
        return self.players[name]

    # ------------------------------------------------------------------ recording
    def record_hand(self, h: HandRecord):
        names = [n for n in h.players.values() if n]
        if len(names) < 2:
            return
        with self.lock:
            pre = h.street_actions("preflop")
            aggressor = h.preflop_aggressor()
            first_raiser = next((a.player for a in pre if a.kind == "raise"), None)
            for name in names:
                p = self._p(name)
                p["hands"] += 1
                mine = [a for a in pre if a.player == name]
                vpip = any(a.kind in ("call", "raise", "bet") for a in mine)
                pfr = any(a.kind == "raise" for a in mine)
                p["vpip"] += vpip
                p["pfr"] += pfr

                # 3-bet / fold to 3-bet
                raises = 0
                tb_seen = f3b_seen = False
                for a in pre:
                    if a.player == name:
                        if raises == 1 and not tb_seen and first_raiser != name:
                            tb_seen = True
                            p["tb_opp"] += 1
                            p["tb"] += a.kind == "raise"
                        if raises == 2 and first_raiser == name and not f3b_seen:
                            f3b_seen = True
                            p["f3b_opp"] += 1
                            p["f3b"] += a.kind == "fold"
                    if a.kind == "raise":
                        raises += 1

                saw_flop = len(h.board) >= 3 and not any(a.kind == "fold" for a in mine)
                p["saw_flop"] += saw_flop

                # c-bet and fold to c-bet
                flop = h.street_actions("flop")
                if saw_flop and flop:
                    if name == aggressor:
                        first = next((a for a in flop if a.player == name), None)
                        bet_before = any(a.kind == "bet" for a in flop[: flop.index(first)]) if first else True
                        if first and not bet_before:
                            p["cb_opp"] += 1
                            p["cb"] += first.kind == "bet"
                    elif aggressor:
                        cbet_i = next((i for i, a in enumerate(flop) if a.player == aggressor and a.kind == "bet"), None)
                        if cbet_i is not None and not any(a.kind == "bet" for a in flop[:cbet_i]):
                            resp = next((a for a in flop[cbet_i + 1:] if a.player == name), None)
                            if resp:
                                p["fcb_opp"] += 1
                                p["fcb"] += resp.kind == "fold"

                post = [a for a in h.actions if a.player == name and a.street != "preflop"]
                p["bets"] += sum(a.kind == "bet" for a in post)
                p["raises"] += sum(a.kind == "raise" for a in post)
                p["calls"] += sum(a.kind == "call" for a in post)

                net = None
                if name in h.stacks_start and name in h.stacks_end:
                    net = h.stacks_end[name] - h.stacks_start[name]
                if name in h.showdown and saw_flop:
                    p["wtsd"] += 1
                    p["wsd"] += (net or 0) > 0
                    self._record_showdown(p, h, name, post)

                p["recent"].append({"vpip": vpip, "pfr": pfr,
                                    "aggr": sum(a.kind in ("bet", "raise") for a in post),
                                    "calls": sum(a.kind == "call" for a in post),
                                    "net_bb": round(net / h.bb, 1) if (net is not None and h.bb) else None})
                p["recent"] = p["recent"][-RECENT_N:]
            self.save()

    def _record_showdown(self, p, h, name, post):
        cards = h.showdown[name]
        board = h.board
        try:
            desc = describe(cards, board) if len(board) >= 3 else "-"
            cls = EVAL.get_rank_class(EVAL.evaluate(to_ints(cards), to_ints(board))) if len(board) >= 3 else None
        except Exception:
            desc, cls = "?", None
        line = " / ".join(f"{s}: " + ",".join(a.kind for a in post if a.street == s)
                          for s in ("flop", "turn", "river") if any(a.street == s for a in post))
        river_aggr = any(a.street == "river" and a.kind in ("bet", "raise") for a in post)
        bluff = river_aggr and cls is not None and cls >= 9  # high card
        if river_aggr:
            p["river_bets_shown"] += 1
            p["river_bluffs_shown"] += bluff
        p["showdowns"].append({"hand": h.hand_id, "cards": cards, "board": board, "made": desc,
                               "line": line, "river_bluff": bluff})
        p["showdowns"] = p["showdowns"][-25:]

    # ------------------------------------------------------------------ analysis
    def stats(self, name: str) -> dict:
        p = self.players.get(name)
        if not p:
            return {"name": name, "hands": 0}
        af = (p["bets"] + p["raises"]) / p["calls"] if p["calls"] else (
            float(p["bets"] + p["raises"]) if (p["bets"] + p["raises"]) else None)
        s = {
            "name": name, "hands": p["hands"],
            "vpip": _pct(p["vpip"], p["hands"]), "pfr": _pct(p["pfr"], p["hands"]),
            "3bet": _pct(p["tb"], p["tb_opp"]), "fold_3bet": _pct(p["f3b"], p["f3b_opp"]),
            "cbet": _pct(p["cb"], p["cb_opp"]), "fold_cbet": _pct(p["fcb"], p["fcb_opp"]),
            "af": af, "wtsd": _pct(p["wtsd"], p["saw_flop"]), "wsd": _pct(p["wsd"], p["wtsd"]),
            "river_bluffs": (p["river_bluffs_shown"], p["river_bets_shown"]),
            "showdowns": p["showdowns"][-5:],
            "opp": {"3bet": p["tb_opp"], "fold_3bet": p["f3b_opp"], "cbet": p["cb_opp"], "fold_cbet": p["fcb_opp"]},
        }
        s["type"] = classify(s)
        s["trends"] = self.trends(name)
        s["tips"] = exploit_tips(s)
        return s

    def trends(self, name: str) -> list[str]:
        p = self.players.get(name)
        if not p or p["hands"] < 30:
            return []
        rec = p["recent"][-15:]
        notes = []
        r_vpip = 100 * sum(r["vpip"] for r in rec) / len(rec)
        life = 100 * p["vpip"] / p["hands"]
        if r_vpip - life > 12:
            notes.append(f"Loosening up: VPIP {r_vpip:.0f}% last {len(rec)} hands vs {life:.0f}% overall")
        elif life - r_vpip > 12:
            notes.append(f"Tightening up: VPIP {r_vpip:.0f}% last {len(rec)} hands vs {life:.0f}% overall")
        nets = [r["net_bb"] for r in rec[-8:] if r.get("net_bb") is not None]
        if nets and min(nets) <= -40 and r_vpip - life > 8:
            notes.append("Lost a big pot recently and is playing more hands: possible tilt")
        aggr_recent = sum(r["aggr"] for r in rec)
        calls_recent = sum(r["calls"] for r in rec)
        if calls_recent and aggr_recent / calls_recent > 4:
            notes.append("Very aggressive over the last few hands")
        return notes


def classify(s: dict) -> str:
    if s["hands"] < MIN_SAMPLE or s["vpip"] is None:
        return f"Unknown ({s['hands']} hands)"
    v, p, af = s["vpip"], s["pfr"], s["af"] or 0
    if v >= 45 and p >= 30:
        return "Maniac"
    if v >= 38 and p < 15:
        return "Calling station"
    if v >= 30 and p >= 20:
        return "LAG"
    if v <= 15:
        return "Nit"
    if v <= 32 and p >= 14 and p >= 0.6 * v:
        return "TAG"
    if p < 0.4 * v:
        return "Loose-passive" if af < 1.5 else "Passive preflop, aggressive postflop"
    return "Semi-loose"


def exploit_tips(s: dict) -> list[str]:
    if s["hands"] < MIN_SAMPLE:
        return ["Small sample: lean on the GTO baseline until you have ~30+ hands"]
    t = []
    typ = s["type"]
    if typ == "Calling station":
        t.append("Value bet thinner and bigger; cut most bluffs")
    if typ == "Nit":
        t.append("Steal their blinds often; give their raises a lot of credit")
    if typ == "Maniac":
        t.append("Tighten up, trap with strong hands, call down lighter")
    fcb = s["fold_cbet"]
    if fcb is not None and s["opp"]["fold_cbet"] >= 6:
        if fcb >= 60:
            t.append(f"Folds to c-bets {fcb:.0f}%: c-bet small with your whole range")
        elif fcb <= 35:
            t.append(f"Only folds to c-bets {fcb:.0f}%: c-bet for value, check back air")
    f3 = s["fold_3bet"]
    if f3 is not None and s["opp"]["fold_3bet"] >= 5 and f3 >= 65:
        t.append(f"Folds to 3-bets {f3:.0f}%: 3-bet them light")
    tb = s["3bet"]
    if tb is not None and s["opp"]["3bet"] >= 10:
        if tb >= 12:
            t.append(f"3-bets {tb:.0f}%: widen 4-bets and flat more in position")
        elif tb <= 3:
            t.append(f"3-bets only {tb:.0f}%: their 3-bet is usually QQ+/AK")
    af = s["af"]
    if af is not None:
        if af >= 3.5:
            t.append(f"AF {af:.1f}: bluffs a lot postflop, bluff-catch more")
        elif af <= 1.0:
            t.append(f"AF {af:.1f}: postflop bets and raises mean strength")
    wt = s["wtsd"]
    if wt is not None and wt >= 35:
        t.append(f"Goes to showdown {wt:.0f}%: don't triple-barrel bluff")
    b, n = s["river_bluffs"]
    if n >= 3:
        t.append(f"Shown {b}/{n} river bets as pure bluffs")
    return t

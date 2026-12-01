"""Background feeds that produce `UIUpdate`s for the HUD window.

LiveFeed  - screenshots + reads the table, tracks the hand, runs the strategy
            (equity included) in a worker thread. The Tk thread never blocks on it.
DemoFeed  - a scripted fake table that cycles through every window state, for
            `python -m pokerhud uidemo` (no screen capture, no Tesseract needed).
"""
from __future__ import annotations

import os
import queue
import threading
import time
import traceback

from .ui_model import UIUpdate, opponent_rows

NOT_FOUND_AFTER = 8.0      # seconds of "no table" before we say "Table not found"
HEALTH_EVERY = 1.0         # resend health at least this often


class LiveFeed:
    demo = False

    def __init__(self, load_cfg, data_dir: str, players_path: str, log_path: str | None = None):
        self.load_cfg = load_cfg
        self.data_dir = data_dir
        self.players_path = players_path
        self.log_path = log_path
        self.q: queue.Queue = queue.Queue()
        self.stop_ev = threading.Event()
        self.paused = False
        self._reload = "full"     # build on first loop, inside the worker thread
        self.cfg = None
        self.vision = None
        self.ht = None
        self.tracker = None
        self.hands_done = 0
        self._thread = None

    # ---------------------------------------------------------------- control (any thread)
    def start(self):
        from .tracker import Tracker
        self.tracker = Tracker(self.players_path)
        self.q.put(UIUpdate("starting"))
        self._thread = threading.Thread(target=self._run, name="hud-worker", daemon=True)
        self._thread.start()

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def request_reload(self, full: bool = False):
        """Re-read config.json and the card library (after label / calibrate)."""
        self._reload = "full" if full or self._reload == "full" else "vision"

    def stop(self):
        self.stop_ev.set()
        try:
            if self.ht:
                self.ht.finish()
        except Exception:
            pass

    def tool_command(self, name: str):
        import sys
        return [sys.executable, "-m", "pokerhud", name]

    # ---------------------------------------------------------------- worker
    def _on_complete(self, h):
        try:
            self.tracker.record_hand(h)
            self.hands_done += 1
        except Exception:
            self._log(traceback.format_exc())

    def _build(self, full: bool):
        from .hand_tracker import HandTracker
        from .vision import Vision
        self.cfg = self.load_cfg()
        old = self.vision
        self.vision = Vision(self.cfg, self.data_dir)
        for name in ("close", "release"):
            fn = getattr(old, name, None) if old is not None else None
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        if full or self.ht is None:
            if self.ht is not None:
                try:
                    self.ht.finish()
                except Exception:
                    pass
            self.ht = HandTracker(len(self.cfg.get("seats", [])) or 6, self._on_complete)

    def _log(self, text: str):
        if not self.log_path:
            return
        try:
            if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > 1_000_000:
                os.replace(self.log_path, self.log_path + ".old")
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(time.strftime("\n--- %Y-%m-%d %H:%M:%S\n") + text)
        except Exception:
            pass

    def _health(self, ms, found_default=None) -> dict:
        st = getattr(self.vision, "status", None)
        h = dict(st) if isinstance(st, dict) else {}
        if h.get("table_found") is None and found_default is not None:
            h["table_found"] = found_default
        if h.get("unknown_cards") is None:
            try:
                h["unknown_cards"] = len([f for f in os.listdir(os.path.join(self.data_dir, "unknown_cards"))
                                          if f.lower().endswith(".png")])
            except Exception:
                pass
        h["ms"] = ms
        h["hands"] = self.hands_done
        return h

    def _run(self):
        last_sig, stable, last_adv_sig = None, 0, None
        last_upd: UIUpdate | None = None
        last_key, last_sent = None, 0.0
        none_since = None
        err_streak = 0
        was_paused = False

        def send(upd: UIUpdate, key):
            nonlocal last_key, last_sent, last_upd
            now = time.time()
            if key != last_key or now - last_sent >= HEALTH_EVERY:
                self.q.put(upd)
                last_key, last_sent, last_upd = key, now, upd

        while not self.stop_ev.is_set():
            if self.paused:
                if not was_paused:
                    self.q.put(UIUpdate("paused", health=last_upd.health if last_upd else {}))
                    was_paused = True
                time.sleep(0.1)
                continue
            if was_paused:
                was_paused = False
                last_key = None  # force a redraw
            t0 = time.time()
            try:
                if self._reload:
                    full = self._reload == "full"
                    self._reload = None
                    self._build(full)
                    last_sig, stable, last_adv_sig, none_since = None, 0, None, None
                img = self.vision.grab()
                st = self.vision.read(img) if img is not None else None
                if st is None:
                    last_sig, stable = None, 0
                    none_since = none_since or t0
                    state = "searching" if t0 - none_since < NOT_FOUND_AFTER else "not_found"
                    ms = (time.time() - t0) * 1000
                    send(UIUpdate(state, health=self._health(ms, False)), (state,))
                else:
                    none_since = None
                    sig = st.signature()
                    stable = stable + 1 if sig == last_sig else 0
                    last_sig = sig
                    if stable == 1:  # identical on two consecutive frames = not mid-animation
                        hand = self.ht.update(st)
                        adv = None
                        decide = False
                        if st.hero_cards and hand:
                            decide = bool(self.ht.hero_to_act(st))
                            if (sig, decide) != last_adv_sig or last_upd is None or last_upd.advice is None:
                                from .strategy import advise
                                adv = advise(st, hand, self.tracker, self.cfg.get("equity_iters", 2500),
                                             decide=decide)
                                last_adv_sig = (sig, decide)
                            else:
                                adv = last_upd.advice
                        ms = (time.time() - t0) * 1000
                        if adv is not None:
                            state = "your_turn" if decide and adv.action not in ("WAIT", "-", "") else "not_your_turn"
                            upd = UIUpdate(state, table=st, advice=adv,
                                           opponents=opponent_rows(st, self.tracker),
                                           health=self._health(ms, True))
                        else:
                            state = "waiting"
                            upd = UIUpdate(state, table=st, health=self._health(ms, True))
                        send(upd, (state, sig, decide))
                    elif last_upd is not None and last_upd.state in ("your_turn", "not_your_turn", "waiting"):
                        # mid-animation: keep the last advice, refresh health only
                        ms = (time.time() - t0) * 1000
                        upd = UIUpdate(last_upd.state, table=last_upd.table, advice=last_upd.advice,
                                       opponents=last_upd.opponents, health=self._health(ms, True))
                        send(upd, last_key)
                    else:
                        ms = (time.time() - t0) * 1000
                        send(UIUpdate("waiting", table=st, health=self._health(ms, True)), ("waiting-unstable",))
                err_streak = 0
            except Exception as e:
                err_streak += 1
                tb = traceback.format_exc()
                self._log(tb)
                upd = UIUpdate("error", message=friendly_error(e), error=tb,
                               health=self._health((time.time() - t0) * 1000))
                self.q.put(upd)
                last_key, last_upd = ("error", str(e)), upd
                if self.vision is None:
                    self._reload = self._reload or "full"
                time.sleep(min(5.0, 1.0 * err_streak))
            poll = (self.cfg or {}).get("poll_seconds", 0.4)
            time.sleep(max(0.02, poll - (time.time() - t0)))


def friendly_error(e: BaseException) -> str:
    if isinstance(e, ModuleNotFoundError):
        return (f"A required package ({e.name}) isn't installed. In the poker_hud folder run "
                "pip install -r requirements.txt, then start the HUD again.")
    if isinstance(e, FileNotFoundError):
        return "A file the HUD needs is missing. Try Recalibrate; if that doesn't help, see the details below."
    if isinstance(e, (KeyError, IndexError)):
        return ("The saved table setup doesn't match what the HUD expected. Click Recalibrate to "
                "set it up again. It keeps retrying meanwhile.")
    name = type(e).__name__.lower()
    if "tesseract" in name or "tesseract" in str(e).lower():
        return "Tesseract (the text reader) stopped working. Reinstall it, then restart the HUD."
    if "screenshot" in name or "mss" in name:
        return "Couldn't take a screenshot. Is the screen locked? It keeps retrying."
    return "The HUD hit a problem reading the table. It keeps retrying on its own."


# ====================================================================== demo
class _FakeTracker:
    def __init__(self, players: dict):
        self.lock = threading.Lock()
        self.players = players

    def stats(self, name):
        return dict(self.players.get(name, {"name": name, "hands": 0}))


DEMO_PLAYERS = {
    "Dave": dict(hands=142, type="Calling station", vpip=48, pfr=9, **{"3bet": 2.1}, af=0.8, wtsd=41,
                 trends=[], tips=["Value bet thinner and bigger; cut most bluffs",
                                  "AF 0.8: postflop bets and raises mean strength"]),
    "Priya": dict(hands=131, type="TAG", vpip=23, pfr=19, **{"3bet": 8.5}, af=2.9, wtsd=27,
                  trends=[], tips=["Folds to 3-bets 68%: 3-bet them light"]),
    "Marcus": dict(hands=97, type="Maniac", vpip=55, pfr=38, **{"3bet": 17.0}, af=4.6, wtsd=33,
                   trends=["Lost a big pot recently and is playing more hands: possible tilt"],
                   tips=["Tighten up, trap with strong hands, call down lighter"]),
    "Lena": dict(hands=88, type="Nit", vpip=13, pfr=10, **{"3bet": 2.0}, af=1.9, wtsd=22,
                 trends=[], tips=["Steal their blinds often; give their raises a lot of credit"]),
    "Sam": dict(hands=9, type="Unknown (9 hands)", vpip=None, pfr=None, **{"3bet": None}, af=None, wtsd=None,
                trends=[], tips=["Small sample: lean on the GTO baseline until you have ~30+ hands"]),
}


def _demo_frames():
    from .models import Seat, TableState
    from .strategy import Advice

    bb = 50.0

    def table(hero, board, pot, bets, in_hand, stacks=None, dealer=3):
        names = ["You", "Dave", "Priya", "Marcus", "Lena", "Sam"]
        stacks = stacks or [4900, 6120, 3875, 9400, 5000, 2210]
        seats = [Seat(i, n, stacks[i], bets[i], in_hand[i]) for i, n in enumerate(names)]
        return TableState(seats=seats, hero_seat=0, hero_cards=hero, board=board, pot=pot,
                          dealer_seat=dealer, bb=bb)

    def health(**kw):
        h = dict(table_found=True, scale=1.0, moved=False, unknown_cards=3, known_cards=49,
                 last_unsure=[], known_ranks="23456789TJQKA", known_suits="shdc", ms=142, hands=37)
        h.update(kw)
        return h

    F = []
    F.append(UIUpdate("starting", health={}))
    F.append(UIUpdate("searching", health=health(table_found=False, ms=31)))
    t = table([], [], 0, [0, 0, 0, 0, 25, 50], [False] * 6)
    F.append(UIUpdate("waiting", table=t, health=health()))

    # preflop, our turn, open raise
    t = table(["Ah", "Kd"], [], 0, [0, 0, 0, 0, 25, 50], [True, True, True, False, True, True])
    a = Advice("preflop", "AKo", "Ace high", "CO", "RAISE", "125 (2.5bb open)", equity=None, pot_odds=0.0,
               to_call=50, pot=75, spr=None,
               reasons=["AKo is top 3% of starting hands", "In the CO opening range (27% of hands)"])
    F.append(UIUpdate("your_turn", table=t, advice=a, health=health(),
                      opponents=opponent_rows(t, _FakeTracker(DEMO_PLAYERS))))

    # flop, not our turn yet
    t = table(["Ah", "Kd"], ["Qh", "7c", "2d"], 300, [0, 0, 0, 0, 0, 0], [True, True, False, False, False, True])
    a = Advice("flop", "AKo", "Ace high", "CO", "WAIT", equity=0.47, pot_odds=0.0, to_call=0, pot=300, spr=16.3)
    F.append(UIUpdate("not_your_turn", table=t, advice=a, health=health(ms=188),
                      opponents=opponent_rows(t, _FakeTracker(DEMO_PLAYERS))))

    # turn: facing a bet, profitable call, one card unread on the board
    t = table(["Ah", "Kd"], ["Qh", "7c", "2d", "Jh"], 300, [0, 180, 0, 0, 0, 0],
              [True, True, False, False, False, False])
    a = Advice("turn", "AKo", "Ace high, gutshot", "CO", "CALL", equity=0.41, pot_odds=180 / 660, to_call=180,
               pot=480, spr=9.8,
               reasons=["Equity 41% vs estimated range of 1 opponent", "Board: wet (two-tone, connected)",
                        "Drawing: gutshot straight draw, overcards (~10 outs)",
                        "Need 27% equity to call (pot odds 27%); MDF 62%", "Profitable call by pot odds"])
    F.append(UIUpdate("your_turn", table=t, advice=a,
                      health=health(last_unsure=[("board 5", "low match 0.71")]),
                      opponents=opponent_rows(t, _FakeTracker(DEMO_PLAYERS))))

    # river: value bet
    t = table(["Ah", "Kd"], ["Qh", "7c", "2d", "Jh", "Tc"], 840, [0, 0, 0, 0, 0, 0],
              [True, True, False, False, False, False])
    a = Advice("river", "AKo", "Straight, Ace high", "CO", "BET", "630 (75% pot)", equity=0.93, pot_odds=0.0,
               to_call=0, pot=840, spr=5.6,
               reasons=["Equity 93% vs estimated range of 1 opponent", "Board: wet (straight possible)",
                        "Ahead of their range: bet for value / protection"])
    F.append(UIUpdate("your_turn", table=t, advice=a, health=health(ms=210),
                      opponents=opponent_rows(t, _FakeTracker(DEMO_PLAYERS))))

    # facing a big raise with a weak hand: fold
    t = table(["9s", "8s"], ["Ad", "Kc", "4h"], 450, [0, 0, 0, 900, 0, 0], [True, False, False, True, False, False])
    a = Advice("flop", "98s", "Nine high", "BB", "FOLD", equity=0.11, pot_odds=900 / 2250, to_call=900, pot=1350,
               spr=3.6, reasons=["Equity 11% vs estimated range of 1 opponent", "Board: dry (A-high)",
                                 "Need 40% equity to call (pot odds 40%); MDF 33%", "Not enough equity for the price"])
    F.append(UIUpdate("your_turn", table=t, advice=a, health=health(),
                      opponents=opponent_rows(t, _FakeTracker(DEMO_PLAYERS))))

    F.append(UIUpdate("not_found", health=health(table_found=False, ms=28)))
    try:
        raise KeyError("seats")
    except KeyError as e:
        F.append(UIUpdate("error", message=friendly_error(e), error=traceback.format_exc(), health=health()))
    F.append(UIUpdate("paused", health=health()))
    return F


DEMO_STATE_INDEX = {"starting": 0, "searching": 1, "waiting": 2, "preflop": 3, "your_turn": 3,
                    "wait": 4, "not_your_turn": 4, "call": 5, "bet": 6, "fold": 7, "not_found": 8,
                    "error": 9, "paused": 10}


class DemoFeed:
    demo = True

    def __init__(self, seconds: float = 3.5, only: str | None = None):
        self.seconds = seconds
        self.only = only
        self.q: queue.Queue = queue.Queue()
        self.stop_ev = threading.Event()
        self.paused = False
        self.tracker = _FakeTracker(DEMO_PLAYERS)
        self.frames = _demo_frames()
        self._i = 0

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        if self.only is not None:
            self.q.put(self.frames[DEMO_STATE_INDEX.get(self.only, 0)])
            return
        while not self.stop_ev.is_set():
            if not self.paused:
                f = self.frames[self._i % len(self.frames)]
                f.ts = time.time()
                if f.state != "paused":
                    self.q.put(f)
                self._i += 1
            end = time.time() + self.seconds
            while time.time() < end and not self.stop_ev.is_set():
                time.sleep(0.05)

    def pause(self):
        self.paused = True
        self.q.put(UIUpdate("paused", health=self.frames[3].health))

    def resume(self):
        self.paused = False
        if self.only is not None:
            self.q.put(self.frames[DEMO_STATE_INDEX.get(self.only, 0)])
        else:
            self.q.put(self.frames[max(0, self._i - 1) % len(self.frames)])

    def request_reload(self, full=False):
        pass

    def stop(self):
        self.stop_ev.set()

    def tool_command(self, name):
        return None  # simulated in the demo

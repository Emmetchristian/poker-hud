"""Command line entry point.

    python -m pokerhud calibrate   # mark the table regions (once per table layout)
    python -m pokerhud label       # teach it what each card looks like
    python -m pokerhud run         # live overlay
    python -m pokerhud uidemo      # preview the overlay on a fake table (cycles every state)
    python -m pokerhud manual      # type a spot, get advice (no screen reading)
    python -m pokerhud stats       # opponent profiles
    python -m pokerhud demo        # self-test on a synthetic table image
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
CONFIG = os.path.join(ROOT, "config.json")
PLAYERS = os.path.join(DATA, "players.json")


def load_cfg():
    if not os.path.exists(CONFIG):
        sys.exit("No config.json yet. Run:  python -m pokerhud calibrate")
    with open(CONFIG) as f:
        return json.load(f)


# ------------------------------------------------------------------ run
UI_SETTINGS = os.path.join(DATA, "ui_settings.json")
ERROR_LOG = os.path.join(DATA, "hud_errors.log")


def read_cfg():
    """Like load_cfg, but raises instead of exiting (safe inside the worker thread)."""
    if not os.path.exists(CONFIG):
        raise FileNotFoundError("config.json is missing. Click Recalibrate to set up the table.")
    with open(CONFIG) as f:
        return json.load(f)


def _import_tk():
    try:
        import tkinter as tk
        return tk
    except ImportError:
        print("\nThis Python was installed without its window toolkit (tkinter).\n"
              "Windows: re-run the Python installer, choose Modify, and tick 'tcl/tk and IDLE'.\n"
              "Mac: brew install python-tk\n")
        sys.exit(1)


def _startup_checks(root, fonts) -> bool:
    """Friendly dialogs instead of tracebacks. Returns False if the user chose to quit."""
    import subprocess
    import webbrowser

    from .ui_checks import TESSERACT_URL, capture_problem, missing_package_message, tesseract_problem
    from .ui_widgets import ask

    try:  # everything the reader needs
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import treys  # noqa: F401
        from . import strategy, vision  # noqa: F401
    except ModuleNotFoundError as e:
        ask(root, "A helper package is missing", missing_package_message(e), [("Quit", "quit")], fonts)
        return False

    prob = tesseract_problem()
    if prob and prob[0].startswith("A helper package"):
        ask(root, prob[0], prob[1], [("Quit", "quit")], fonts)
        return False
    if prob:
        v = ask(root, prob[0], prob[1], [("Open download page", "open"), ("Continue anyway", "continue"),
                                         ("Quit", "quit")], fonts)
        if v == "open":
            webbrowser.open(TESSERACT_URL)
            return False
        if v != "continue":
            return False

    if not os.path.exists(CONFIG):
        v = ask(root, "First-time setup",
                "The HUD needs to learn what your PokerNow table looks like before it can read it.\n\n"
                "Open the game in Chrome first and make sure the whole table is visible. Then click "
                "\"Set up now\" and follow the steps in the setup window. "
                "It only takes a couple of minutes and you only do it once.",
                [("Set up now", "setup"), ("Quit", "quit")], fonts)
        if v != "setup":
            return False
        try:
            subprocess.call([sys.executable, "-m", "pokerhud", "calibrate"], cwd=ROOT)
        except Exception as e:
            ask(root, "Setup couldn't start", f"Couldn't open the setup window:\n{e}", [("Quit", "quit")], fonts)
            return False
        if not os.path.exists(CONFIG):
            ask(root, "Setup wasn't finished",
                "No table setup was saved, so the HUD can't read the table yet.\n"
                "Start the HUD again whenever you're ready to finish setup.", [("OK", "ok")], fonts)
            return False

    prob = capture_problem()
    if prob:
        v = ask(root, prob[0], prob[1], [("Try anyway", "continue"), ("Quit", "quit")], fonts)
        if v != "continue":
            return False
    return True


def cmd_run(args):
    tk = _import_tk()
    from .ui_checks import set_dpi_aware
    set_dpi_aware()
    root = tk.Tk()
    root.withdraw()
    from . import ui_theme
    fonts = ui_theme.Fonts(root)
    if not _startup_checks(root, fonts):
        root.destroy()
        return

    from .overlay import HudApp
    from .ui_feed import LiveFeed

    feed = LiveFeed(read_cfg, DATA, PLAYERS, log_path=ERROR_LOG)
    root.deiconify()
    app = HudApp(root, feed, UI_SETTINGS, vision_ref=lambda: feed.vision)
    feed.start()
    app.pump()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        feed.stop()


def cmd_uidemo(args):
    """The live window on a scripted fake table: no screen capture, no Tesseract."""
    tk = _import_tk()
    from .ui_checks import load_settings, save_settings, set_dpi_aware
    set_dpi_aware()
    from .overlay import HudApp
    from .ui_feed import DemoFeed

    path = os.path.join(DATA, "ui_settings_demo.json")
    if args.compact is not None:
        s = load_settings(path)
        s["compact"] = args.compact
        save_settings(path, s)
    root = tk.Tk()
    feed = DemoFeed(seconds=args.seconds, only=args.state)
    app = HudApp(root, feed, path, title="Poker HUD (demo)")
    if args.details:
        app.details_open = True
    feed.start()
    app.pump()
    if args.stats:
        root.after(400, app.open_stats)
    if args.quit_after:
        root.after(int(args.quit_after * 1000), app.close)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass


# ------------------------------------------------------------------ manual
MANUAL_HELP = """Describe a spot with key=value pairs, e.g.
  hero=AhKd pos=BTN                                  (unopened pot preflop)
  hero=AhKd pos=BTN vs=CO:open call=2.5             (facing a CO open)
  hero=AhKd pos=BTN vs=BB:call_open board=Qh7c2d pot=6 call=0
  hero=9h8h pos=BB vs=BTN:open board=Th7c2h pot=6 call=4 stack=97
(pot = the pot before the bet you're facing)
villain kinds: open, call_open, 3bet, call_3bet, limp, check.  Use vs= several times for multiway.
Optional: bb=1 (default)  name the villain with vs=CO:open:Dave to use their tracked stats.
Type q to quit."""


def build_manual(kv: dict, vs: list[str]):
    from .models import Action, HandRecord, Seat, TableState
    bb = float(kv.get("bb", 1))
    hero_cards = [kv["hero"][0:2], kv["hero"][2:4]]
    board_s = kv.get("board", "")
    board = [board_s[i:i + 2] for i in range(0, len(board_s), 2)]
    street = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}[len(board)]
    call = float(kv.get("call", 0))
    stack = float(kv.get("stack", 100 * bb))
    seats = [Seat(0, "Hero", stack, 0.0, True)]
    h = HandRecord("manual", None, bb, "Hero", players={0: "Hero"}, positions={"Hero": kv.get("pos", "BTN").upper()},
                   board=board, hero_cards=hero_cards)
    pre: list[Action] = []
    for i, v in enumerate(vs, start=1):
        parts = v.split(":")
        pos, kind = parts[0].upper(), (parts[1] if len(parts) > 1 else "call_open")
        name = parts[2] if len(parts) > 2 else f"V{i}"
        seats.append(Seat(i, name, stack, 0.0, True))
        h.players[i] = name
        h.positions[name] = pos
        if kind == "open":
            pre.append(Action("preflop", name, "raise", max(2.5 * bb, call)))
        elif kind == "call_open":
            pre += [Action("preflop", "Hero", "raise", 2.5 * bb), Action("preflop", name, "call", 2.5 * bb)]
        elif kind == "3bet":
            pre += [Action("preflop", "Hero", "raise", 2.5 * bb), Action("preflop", name, "raise", 9 * bb)]
        elif kind == "call_3bet":
            pre += [Action("preflop", name, "raise", 2.5 * bb), Action("preflop", "Hero", "raise", 9 * bb),
                    Action("preflop", name, "call", 9 * bb)]
        elif kind == "limp":
            pre.append(Action("preflop", name, "call", bb))
        elif kind == "check":
            pre.append(Action("preflop", name, "check", bb))
    seen, dedup = set(), []
    for a in pre:  # hero's open only once
        key = (a.player, a.kind, a.amount)
        if key not in seen:
            seen.add(key)
            dedup.append(a)
    h.actions = dedup
    if street != "preflop" and call > 0 and len(seats) > 1:
        seats[1].bet = call
        h.actions.append(Action(street, seats[1].name, "bet", call))
    elif street == "preflop" and call > 0 and len(seats) > 1:
        seats[1].bet = call
    pot = float(kv.get("pot", 1.5 * bb))  # pot before the bet you're facing
    st = TableState(seats=seats, hero_seat=0, hero_cards=hero_cards, board=board, pot=max(pot, 0),
                    dealer_seat=None, bb=bb, pot_includes_bets=False)
    return st, h


def print_advice(adv):
    print(f"\n  {adv.position} {adv.hand} [{adv.made}]  {adv.street}")
    print(f"  >>> {adv.action} {adv.size}")
    if adv.equity is not None:
        print(f"  equity {adv.equity:.1%}" + (f" | pot odds {adv.pot_odds:.1%}" if adv.to_call else "")
              + (f" | SPR {adv.spr}" if adv.spr is not None else ""))
    for r in adv.reasons:
        print("   -", r)
    for v in adv.villains:
        print("  ", v)
    print()


def cmd_manual(args):
    from .strategy import advise
    from .tracker import Tracker
    tracker = Tracker(PLAYERS)
    print(MANUAL_HELP)
    lines = [" ".join(args.spot)] if args.spot else None
    while True:
        line = lines.pop(0) if lines else (None if lines is not None else input("spot> "))
        if line is None or line.strip().lower() in ("q", "quit", "exit"):
            break
        try:
            kv, vs = {}, []
            for tok in shlex.split(line):
                k, _, v = tok.partition("=")
                if k == "vs":
                    vs.append(v)
                else:
                    kv[k] = v
            st, h = build_manual(kv, vs)
            print_advice(advise(st, h, tracker))
        except Exception as e:
            print("Couldn't read that spot:", e)
        if lines is not None and not lines:
            break


# ------------------------------------------------------------------ stats
def cmd_stats(args):
    from .tracker import Tracker
    t = Tracker(PLAYERS)
    if not t.players:
        print("No players tracked yet.")
        return
    for name in sorted(t.players, key=lambda n: -t.players[n]["hands"]):
        s = t.stats(name)
        f = lambda x: "-" if x is None else f"{x:.0f}"
        af_txt = "-" if s["af"] is None else f"{s['af']:.1f}"
        print(f"\n{name}  [{s['type']}]  hands {s['hands']}")
        print(f"  VPIP {f(s['vpip'])}  PFR {f(s['pfr'])}  3B {f(s['3bet'])}  F3B {f(s['fold_3bet'])}  "
              f"CB {f(s['cbet'])}  FCB {f(s['fold_cbet'])}  AF {af_txt}  "
              f"WTSD {f(s['wtsd'])}  W$SD {f(s['wsd'])}")
        for n in s["trends"] + s["tips"]:
            print("   -", n)
        for sd in s["showdowns"][-3:]:
            print(f"   shown {' '.join(sd['cards'])} on {' '.join(sd['board'])} ({sd['made']}) line: {sd['line']}")


def main():
    ap = argparse.ArgumentParser(prog="pokerhud")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--monitor", type=int, default=1)
    sub.add_parser("label")
    sub.add_parser("run")
    m = sub.add_parser("manual")
    m.add_argument("spot", nargs="*")
    sub.add_parser("stats")
    sub.add_parser("demo")
    sub.add_parser("cards", help="show which of the 52 cards it can read")
    sub.add_parser("audit", help="re-check every learned card and write data/card_audit.png")
    u = sub.add_parser("uidemo", help="preview the HUD window on a fake table")
    u.add_argument("--state", choices=["starting", "searching", "waiting", "preflop", "wait", "call", "bet",
                                       "fold", "not_found", "error", "paused"],
                   help="show just one state instead of cycling")
    u.add_argument("--seconds", type=float, default=3.5, help="seconds per state when cycling")
    u.add_argument("--compact", action="store_true", default=None, help="start in compact mode")
    u.add_argument("--expanded", dest="compact", action="store_false", help="start expanded")
    u.add_argument("--details", action="store_true", help=argparse.SUPPRESS)
    u.add_argument("--stats", action="store_true", help=argparse.SUPPRESS)
    u.add_argument("--quit-after", type=float, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if args.cmd == "calibrate":
        from .calibrate import calibrate
        calibrate(CONFIG, args.monitor)
    elif args.cmd == "label":
        from .calibrate import label_cards
        label_cards(load_cfg(), DATA)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "manual":
        cmd_manual(args)
    elif args.cmd == "stats":
        cmd_stats(args)
    elif args.cmd == "uidemo":
        cmd_uidemo(args)
    elif args.cmd == "cards":
        from .cardtools import cmd_cards
        cmd_cards(ROOT)
    elif args.cmd == "audit":
        from .cardtools import cmd_audit
        print("Wrote", cmd_audit(ROOT))
    elif args.cmd == "demo":
        from .demo import run_demo
        run_demo(os.path.join(ROOT, "demo_output"))


if __name__ == "__main__":
    main()

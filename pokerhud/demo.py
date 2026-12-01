"""Self-test: render a fake 6-max table, read it with the real vision pipeline,
track the hand and print advice. Proves OCR + card reading + table tracking work on
this machine before you point it at a real window.

The card reader is taught only 16 cards (all spades, plus one heart, diamond and
club) and must still read every card in the script: rank and suit are learned
separately. The table tracker must find the table on a fake two-monitor desktop."""
from __future__ import annotations

import copy
import json
import os
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hand_tracker import HandTracker
from .strategy import advise
from .tracker import Tracker
from .locator import Locator, box_mask, config_boxes
from .vision import Vision, card_boxes

W, H = 960, 620
FELT = (34, 110, 60)  # RGB
SUIT_SYM = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
SUIT_COL = {"s": (20, 20, 20), "h": (200, 30, 30), "d": (200, 30, 30), "c": (20, 20, 20)}  # 2-colour deck
SEAT_XY = [(480, 520), (130, 430), (130, 170), (480, 80), (830, 170), (830, 430)]
CW, CH = 46, 64


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
              "C:/Windows/Fonts/seguisym.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_BIG, F_MED, F_CARD = _font(22), _font(18), _font(24)


def _card(d, x, y, card):
    d.rounded_rectangle([x, y, x + CW, y + CH], 5, fill=(250, 250, 250), outline=(120, 120, 120))
    r, s = card[0], card[1]
    d.text((x + 5, y + 3), "10" if r == "T" else r, font=F_CARD, fill=SUIT_COL[s])
    d.text((x + 4, y + 30), SUIT_SYM[s], font=F_CARD, fill=SUIT_COL[s])  # pip under the rank, like PokerNow


def _back(d, x, y):
    d.rounded_rectangle([x, y, x + CW, y + CH], 5, fill=(150, 30, 40), outline=(90, 10, 20))


def render(frame: dict) -> np.ndarray:
    img = Image.new("RGB", (W, H), FELT)
    d = ImageDraw.Draw(img)
    d.ellipse([90, 60, 870, 560], outline=(20, 80, 40), width=8)
    d.text((440, 230), f"Pot: {frame['pot']:g}", font=F_BIG, fill=(255, 255, 255))
    for k, c in enumerate(frame["board"]):
        _card(d, 355 + k * 52, 270, c)
    for i, (x, y) in enumerate(SEAT_XY):
        s = frame["seats"][i]
        d.rectangle([x - 70, y, x + 70, y + 50], fill=(25, 25, 30))
        d.text((x - 60, y + 2), s["name"], font=F_MED, fill=(235, 235, 235))
        d.text((x - 60, y + 25), f"{s['stack']:g}", font=F_MED, fill=(240, 200, 60))
        cy = y - 70
        if i == 0 and frame["hero"]:
            _card(d, x - 50, cy, frame["hero"][0])
            _card(d, x + 4, cy, frame["hero"][1])
        elif s.get("show"):
            _card(d, x - 50, cy, s["show"][0])
            _card(d, x + 4, cy, s["show"][1])
        elif s["in"]:
            _back(d, x - 50, cy)
            _back(d, x + 4, cy)
        bx, by = _bet_xy(i)
        if s["bet"]:
            d.ellipse([bx - 18, by, bx - 4, by + 14], fill=(230, 60, 60))
            d.text((bx, by - 4), f"{s['bet']:g}", font=F_MED, fill=(255, 255, 255))
        if frame["dealer"] == i:
            dx, dy = _dealer_xy(i)
            d.ellipse([dx, dy, dx + 24, dy + 24], fill=(255, 255, 255))
            d.text((dx + 6, dy + 1), "D", font=F_MED, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _bet_xy(i):
    x, y = SEAT_XY[i]
    cx, cy = W / 2, H / 2
    return int(x + (cx - x) * 0.35), int(y + (cy - y) * 0.45 - 10)


def _dealer_xy(i):
    x, y = SEAT_XY[i]
    return x + 80, y + 10


def make_config() -> dict:
    seats = []
    for i, (x, y) in enumerate(SEAT_XY):
        bx, by = _bet_xy(i)
        dx, dy = _dealer_xy(i)
        seats.append({"name": [x - 65, y + 1, 130, 24], "stack": [x - 65, y + 24, 130, 25],
                      "bet": [bx - 2, by - 4, 70, 26], "cards": [x - 52, y - 72, 2 * CW + 12, CH + 4],
                      "dealer": [dx, dy, 24, 24]})
    return {"table": [0, 0, W, H], "hero_seat": 0, "big_blind": 2, "pot_includes_bets": False,
            "felt_bgr": [FELT[2], FELT[1], FELT[0]], "pot": [490, 228, 120, 30],
            "board": [[355 + k * 52, 270, CW, CH] for k in range(5)],
            "hero_cards": [[SEAT_XY[0][0] - 50, SEAT_XY[0][1] - 70, CW, CH],
                           [SEAT_XY[0][0] + 4, SEAT_XY[0][1] - 70, CW, CH]],
            "seats": seats, "card_match_threshold": 0.8, "felt_tolerance": 45,
            "in_hand_threshold": 0.25, "dealer_threshold": 0.3}


def script():
    names = ["Hero", "Alice", "Bob", "Cara", "Dan", "Eve"]
    base = {"pot": 0, "board": [], "hero": ["Ah", "Kd"], "dealer": 3,
            "seats": [{"name": n, "stack": 200, "bet": 0, "in": True} for n in names]}
    frames = []

    def step(note, **chg):
        f = copy.deepcopy(frames[-1][1] if frames else base)
        for k, v in chg.items():
            if k == "seat":
                for i, kv in v.items():
                    f["seats"][i].update(kv)
            else:
                f[k] = v
        frames.append((note, f))

    step("Blinds posted", seat={4: {"bet": 1, "stack": 199}, 5: {"bet": 2, "stack": 198}})
    step("Hero to act UTG")
    step("Hero opens to 5", seat={0: {"bet": 5, "stack": 195}})
    step("Folds, Cara calls, Eve calls", seat={1: {"in": False}, 2: {"in": False}, 3: {"bet": 5, "stack": 195},
                                               4: {"in": False}, 5: {"bet": 5, "stack": 195}})
    step("Flop", board=["Kh", "7c", "2d"], pot=16, seat={i: {"bet": 0} for i in range(6)})
    step("Hero c-bets 6", seat={0: {"bet": 6, "stack": 189}})
    step("Cara folds, Eve calls", seat={3: {"in": False}, 5: {"bet": 6, "stack": 189}})
    step("Turn", board=["Kh", "7c", "2d", "9s"], pot=28, seat={0: {"bet": 0}, 5: {"bet": 0}})
    step("Eve leads 20", seat={5: {"bet": 20, "stack": 169}})
    step("Hero calls", seat={0: {"bet": 20, "stack": 169}})
    step("River", board=["Kh", "7c", "2d", "9s", "3h"], pot=68, seat={0: {"bet": 0}, 5: {"bet": 0}})
    step("Eve bets 50", seat={5: {"bet": 50, "stack": 119}})
    step("Hero calls, Eve shows QsJs", seat={0: {"bet": 50, "stack": 119}, 5: {"show": ["Qs", "Js"]}})
    step("Hero wins 168", pot=0, seat={0: {"bet": 0, "stack": 287}, 5: {"bet": 0}})
    step("Next hand", hero=["9c", "9h"], board=[], dealer=4, pot=0,
         seat={i: {"in": True, "bet": 0, "show": None} for i in range(6)})
    return frames


def run_demo(out_dir: str):
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    cfg = make_config()
    with open(os.path.join(out_dir, "demo_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    v = Vision(cfg, out_dir, locate=False)
    # teach the card reader 16 cards, like `label` does on a real table
    teach = [r + "s" for r in "23456789TJQKA"] + ["Ah", "Ad", "Ac"]
    for card in teach:
        f = {"pot": 0, "board": [card], "hero": [], "dealer": None,
             "seats": [{"name": "", "stack": 0, "bet": 0, "in": False} for _ in range(6)]}
        img = render(f)
        x, y, w, h = cfg["board"][0]
        v.rec.learn(card_boxes(img[y:y + h, x:x + w], 1)[0], card)
    v.rec.save()
    cov = v.rec.coverage()
    print(f"Taught {len(teach)} cards; readable: {cov['readable']} of 52")
    tracking_ok = _tracking_check(cfg, render(script()[0][1]))

    tracker = Tracker(os.path.join(out_dir, "players.json"))
    ht = HandTracker(6, tracker.record_hand)
    errors = 0
    for k, (note, frame) in enumerate(script()):
        img = render(frame)
        cv2.imwrite(os.path.join(out_dir, f"frame_{k:02d}.png"), img)
        st = v.read(img)
        # compare with ground truth
        truth = {"board": frame["board"], "hero": frame["hero"], "pot": frame["pot"],
                 "bets": [s["bet"] for s in frame["seats"]], "stacks": [s["stack"] for s in frame["seats"]],
                 "in": [s["in"] if i else bool(frame["hero"]) for i, s in enumerate(frame["seats"])],
                 "dealer": frame["dealer"], "names": [s["name"] for s in frame["seats"]],
                 "shown": [list(s.get("show") or []) if i else [] for i, s in enumerate(frame["seats"])]}
        got = {"board": st.board, "hero": st.hero_cards, "pot": st.pot, "bets": [s.bet for s in st.seats],
               "stacks": [s.stack for s in st.seats], "in": [s.in_hand for s in st.seats],
               "dealer": st.dealer_seat, "names": [s.name for s in st.seats],
               "shown": [list(s.cards or []) if i else [] for i, s in enumerate(st.seats)]}
        bad = {key: (truth[key], got[key]) for key in truth if truth[key] != got[key]}
        errors += bool(bad)
        hand = ht.update(st)
        print(f"[{k:02d}] {note:32s} read {'OK' if not bad else 'MISMATCH ' + str(bad)}")
        if st.hero_cards and hand and st.seats[0].in_hand:
            turn = ht.hero_to_act(st)
            adv = advise(st, hand, tracker, 2000, decide=turn)
            if adv:
                print(f"      advice: {adv.action} {adv.size}  "
                      + (f"(equity {adv.equity:.0%})" if adv.equity is not None else ""))
    print("\nTracked actions for the finished hand were saved; opponent stats:")
    for name in ("Eve", "Cara", "Hero"):
        s = tracker.stats(name)
        print(f"  {name}: hands {s['hands']} VPIP {s['vpip']:.0f} PFR {s['pfr']:.0f} "
              f"showdowns {[(sd['cards'], sd['made'], sd['river_bluff']) for sd in s['showdowns']]}")
    if not tracking_ok:
        errors += 1
    print(f"\nVision mismatches: {errors} of {len(script())} frames. Images in {out_dir}")
    return errors


def _tracking_check(cfg, table):
    """Put the table on a fake desktop (2 monitors, left one at x<0), moved and zoomed,
    and check the tracker finds it and hands back the calibrated-size crop."""
    rng = np.random.default_rng(7)
    loc = Locator(table, box_mask(table.shape, config_boxes(cfg)), start=(0, 0))
    ok = True
    for (ox, oy), s in (((-1920, 0), 1.0), ((-1920, -40), 1.25), ((0, 0), 0.8)):
        desk = np.full((1200, 3840, 3), 70, np.uint8)
        for _ in range(25):
            x, y = int(rng.integers(0, 3700)), int(rng.integers(0, 1100))
            cv2.rectangle(desk, (x, y), (x + int(rng.integers(50, 600)), y + int(rng.integers(40, 400))),
                          tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
        t = cv2.resize(table, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        px, py = 2200, 150
        desk[py:py + t.shape[0], px:px + t.shape[1]] = t
        loc.state = None
        st = loc.locate_in(desk, ox, oy)
        good = st is not None and abs(st[0] - (ox + px)) <= 1.5 and abs(st[1] - (oy + py)) <= 1.5 \
            and abs(st[2] - t.shape[1] / table.shape[1]) < 0.003
        none = loc.locate_in(np.full((1200, 3840, 3), 70, np.uint8), ox, oy) is None
        loc.state = None
        none &= loc.locate_in(desk[:, :2000].copy(), ox, oy) is None
        ok &= good and none
        print(f"Tracking at {s:.0%} size: {'found' if good else 'NOT FOUND'}; empty desktop: "
              f"{'correctly not found' if none else 'FALSE MATCH'}")
    return ok

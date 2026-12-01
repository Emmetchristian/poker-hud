# Poker HUD (practice / simulation tables)

Reads a Texas Hold'em table from your screen, tracks every player, and shows
equity plus a recommended play in a small always-on-top window.

> Built for practice and simulation games. Real-time assistance tools like this
> are banned on real-money poker sites.

## Setup (one time)

1. Python 3.10+.
2. Install Tesseract OCR:
   - Mac: `brew install tesseract`
   - Windows: install from https://github.com/UB-Mannheim/tesseract/wiki and add it to PATH
3. In this folder: `pip install -r requirements.txt`
4. Mac only: System Settings → Privacy & Security → Screen Recording → allow your Terminal (or VS Code).
5. Check the install: `python -m pokerhud demo`. It renders a fake table, reads it,
   tracks a hand and prints advice. You should see `Vision mismatches: 0`.

## Point it at your table

1. Open the game in Chrome and leave the window where it is. Moving or resizing it means recalibrating.
2. `python -m pokerhud calibrate`
   Drag a box around the table, then mark each region it asks for. You are always seat 0;
   the other seats go clockwise. Do this at showdown if you can, so the board and dealer
   button are visible. Marking your action buttons (Fold/Call/Raise) is optional but
   makes "is it my turn?" exact. `calibration_preview.png` shows what you marked.
3. `python -m pokerhud label`
   Shows every card it doesn't know yet; type `Ah`, `Td`, `7c` and so on. Run it a few
   times while playing (unknown cards get saved during `run`) until it knows all 52.
4. `python -m pokerhud run`

## What you get

- **Recommendation**: FOLD / CHECK / CALL / BET / RAISE with a size, and the reasons.
- **Equity bar** (green) against estimated opponent ranges, with the pot-odds line (gold) when facing a bet.
- **Opponents**: player type, VPIP/PFR and the top tips or trends for each player in the hand.
- `python -m pokerhud stats` prints full profiles: VPIP, PFR, 3-bet, fold to 3-bet,
  c-bet, fold to c-bet, aggression factor, WTSD, W$SD, recent trends (loosening up,
  possible tilt), and the hands they showed down with the line they took.
- `python -m pokerhud manual hero=AhKd pos=BTN vs=CO:open call=2.5` gives advice for a
  typed-in spot, no screen reading needed. Good for studying.

## How the "GTO" part works (and its limits)

True GTO play needs a solver (PioSolver, GTO Wizard). Those take minutes per spot and
can't run live here, so this is an approximation:

- **Preflop**: standard 6-max 100bb charts (open, 3-bet, call, 4-bet) in `pokerhud/ranges.py`. Edit them freely.
- **Postflop**: each opponent's range starts from their preflop action, adjusted by their
  tracked stats, then narrows with their bets, calls and checks this hand. Monte Carlo
  equity against those ranges then feeds pot odds, MDF, board texture, draws and SPR
  rules for the decision and sizing.
- **Exploits**: once a player has ~15+ hands, their stats shift their estimated ranges
  and add specific tips. Below that, it sticks to the baseline.

## Tuning (`config.json`)

| key | what it does |
|---|---|
| `big_blind` | chip value of the big blind |
| `pot_includes_bets` | whether the pot number already counts the current street's bets |
| `card_match_threshold` | lower (e.g. 0.7) if cards aren't recognised, raise if they're misread |
| `in_hand_threshold` | how much of a seat's card area must differ from the felt to count as "has cards" |
| `dealer_threshold` | same idea for the dealer button spot |
| `poll_seconds` | how often the screen is read |
| `equity_iters` | Monte Carlo samples (more = steadier, slower) |

## Known limitations

- Checks don't show on screen, so without the action-button region it treats "you still
  owe an action this street" as your turn.
- Stats like c-bet% come from bet amounts changing between frames. Very fast animations
  can occasionally drop an action. The tool reads each frame twice before trusting it.
- OCR depends on the site's fonts. If stacks or names misread, re-mark the boxes tighter
  around just the text.

## Updating from an older version

Replace only the `pokerhud` folder (and this README). Keep your `config.json`,
`calibration_preview.png` and `data` folder: the first `run` turns your saved
card pictures into the new card reader automatically.

Useful commands:
- `python -m pokerhud cards`: which of the 52 cards it can read
- `python -m pokerhud audit`: re-checks every saved card; writes `data/card_audit.png`
- `python -m pokerhud uidemo`: preview the HUD window on a fake table

## Files

```
pokerhud/
  vision.py        screen capture, OCR, card template matching
  hand_tracker.py  frame-to-frame diff -> actions per street
  tracker.py       player stats, typing, trends, exploit tips (saved to data/players.json)
  strategy.py      decision engine
  ranges.py        range parsing and preflop charts
  cards.py         equity, draws, board texture
  overlay.py       always-on-top window
  calibrate.py     region wizard and card labeller
  demo.py          synthetic-table self-test
```

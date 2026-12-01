"""Turn a stream of table snapshots into a hand history (actions per street)."""
from __future__ import annotations

import time

from .models import Action, HandRecord, TableState, assign_positions, preflop_rank, street_of

EPS = 1e-6


class HandTracker:
    def __init__(self, n_seats: int, on_hand_complete=None):
        self.n_seats = n_seats
        self.on_hand_complete = on_hand_complete
        self.hand: HandRecord | None = None
        self.street = "preflop"
        self.prev_bets: dict[int, float] = {}
        self.max_bet = 0.0
        self.in_hand: dict[int, bool] = {}
        self.acted: set[int] = set()
        self.last_state: TableState | None = None
        self.last_actor: int | None = None

    # ------------------------------------------------------------------ public
    def update(self, s: TableState) -> HandRecord | None:
        street = street_of(len(s.board))
        if street is None:  # board animating (1-2 cards visible)
            return self.hand
        if self._is_new_hand(s):
            if self.hand:
                self.finish()
            self._start(s)
        else:
            if street != self.street:
                self._close_street()
                self.street = street
                self.prev_bets = {i: 0.0 for i in self.prev_bets}
                self.max_bet = 0.0
                self.acted = set()
                self.last_actor = None
            self._diff(s)
        self.hand.board = list(s.board)
        for seat in s.seats:
            name = self.hand.players.get(seat.idx)
            if not name:
                continue
            if seat.cards and seat.idx != s.hero_seat and len(seat.cards) == 2:
                self.hand.showdown[name] = list(seat.cards)
            if seat.stack is not None:
                self.hand.stacks_end[name] = seat.stack + seat.bet
        if s.hero_cards and len(s.hero_cards) == 2:
            self.hand.hero_cards = list(s.hero_cards)
            hero = self.hand.players.get(s.hero_seat)
            if hero:
                self.hand.showdown.pop(hero, None)
        self.last_state = s
        return self.hand

    def finish(self):
        if self.hand and self.on_hand_complete:
            self._close_street()
            if self.hand.street_actions("preflop"):
                self.on_hand_complete(self.hand)
        self.hand = None

    def hero_to_act(self, s: TableState) -> bool:
        """Is it the hero's turn? Uses the action-button region if calibrated, otherwise
        treats "hero still owes an action this street" as hero's turn, since other
        players' checks are invisible on screen."""
        if s.hero_to_act is not None:
            return s.hero_to_act
        if not self.hand or not self.in_hand.get(s.hero_seat) or not s.hero_cards:
            return False
        order = self._action_order(s)
        active = [i for i in order if self.in_hand.get(i)]
        if len(active) < 2:
            return False
        pend = [i for i in active
                if (i not in self.acted or self.prev_bets.get(i, 0.0) + EPS < self.max_bet)
                and (s.seats[i].stack is None or s.seats[i].stack > EPS)]
        return s.hero_seat in pend

    # ------------------------------------------------------------------ internals
    def _is_new_hand(self, s: TableState) -> bool:
        h = self.hand
        if h is None:
            return True
        if s.hero_cards and len(s.hero_cards) == 2 and h.hero_cards and s.hero_cards != h.hero_cards:
            return True
        if len(s.board) < len(h.board):
            return True
        if s.dealer_seat is not None and h.dealer_seat is not None and s.dealer_seat != h.dealer_seat:
            return True
        return False

    def _order(self, seats: list[int], dealer: int | None) -> list[int]:
        if dealer is None or dealer not in seats:
            return sorted(seats)
        n = self.n_seats
        return sorted(seats, key=lambda i: (i - dealer) % n)

    def _start(self, s: TableState):
        occupied = [x.idx for x in s.seats if x.name and (x.in_hand or x.bet > 0 or x.idx == s.hero_seat)]
        order = self._order(occupied, s.dealer_seat)
        pos = assign_positions(order)
        hero = s.seats[s.hero_seat].name or "Hero"
        h = HandRecord(hand_id=time.strftime("%Y%m%d-%H%M%S"), dealer_seat=s.dealer_seat, bb=s.bb, hero=hero)
        for i in occupied:
            name = s.seats[i].name or ("Hero" if i == s.hero_seat else f"Seat{i}")
            h.players[i] = name
            h.positions[name] = pos.get(i, "?")
            h.stacks_start[name] = (s.seats[i].stack or 0) + s.seats[i].bet
        self.hand = h
        self.street = street_of(len(s.board)) or "preflop"
        self.prev_bets = {i: 0.0 for i in occupied}
        self.in_hand = {i: True for i in occupied}
        self.max_bet = 0.0
        self.acted = set()
        self.last_actor = None
        # blinds / straddles visible in the first frame
        if self.street == "preflop":
            for i in self._preflop_order(s):
                b = s.seats[i].bet
                if b > EPS:
                    kind = "post" if b <= s.bb + EPS else "raise"
                    self._add(i, kind, b)
                    if kind != "post":
                        self.acted.add(i)
        self._diff(s)

    def _preflop_order(self, s: TableState) -> list[int]:
        hu = len(self.hand.players) == 2
        return sorted(self.hand.players, key=lambda i: preflop_rank(self.hand.positions.get(self.hand.players[i], ""), hu))

    def _action_order(self, s: TableState) -> list[int]:
        if self.street == "preflop":
            return self._preflop_order(s)
        hu = len(self.hand.players) == 2
        from .models import postflop_rank
        return sorted(self.hand.players, key=lambda i: postflop_rank(self.hand.positions.get(self.hand.players[i], ""), hu))

    def _add(self, seat: int, kind: str, amount: float):
        name = self.hand.players[seat]
        self.hand.actions.append(Action(self.street, name, kind, amount))
        if kind != "post":
            self.last_actor = seat
        if kind in ("bet", "raise", "post"):
            self.max_bet = max(self.max_bet, amount)
        self.prev_bets[seat] = amount

    def _diff(self, s: TableState):
        for i in self._action_order(s):
            seat = s.seats[i]
            if not self.in_hand.get(i):
                continue
            prev = self.prev_bets.get(i, 0.0)
            if seat.bet > prev + EPS:
                if seat.bet > self.max_bet + EPS:
                    kind = "bet" if (self.max_bet <= EPS and self.street != "preflop") else "raise"
                else:
                    kind = "call"
                self._add(i, kind, seat.bet)
                self.acted.add(i)
            if not seat.in_hand and i != s.hero_seat:
                self.in_hand[i] = False
                self._add(i, "fold", seat.bet)
            elif i == s.hero_seat and not s.hero_cards and self.hand.hero_cards:
                self.in_hand[i] = False
                self._add(i, "fold", seat.bet)

    def _close_street(self):
        """Fill in actions we could only infer: calls swept into the pot, checks."""
        if not self.hand:
            return
        order = list(self.hand.players)
        for i in order:
            if not self.in_hand.get(i):
                continue
            prev = self.prev_bets.get(i, 0.0)
            if self.max_bet > EPS and prev + EPS < self.max_bet:
                self._add(i, "call", self.max_bet)
            elif self.street != "preflop" and self.max_bet <= EPS and i not in self.acted:
                self.hand.actions.append(Action(self.street, self.hand.players[i], "check", 0))
            elif self.street == "preflop" and i not in self.acted and prev >= self.max_bet - EPS:
                self.hand.actions.append(Action(self.street, self.hand.players[i], "check", prev))
            self.acted.add(i)

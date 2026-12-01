"""Shared data structures: table snapshot, actions, hand records, positions."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

STREETS = ["preflop", "flop", "turn", "river"]


def street_of(board_len: int) -> str | None:
    return {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(board_len)


@dataclass
class Seat:
    idx: int
    name: str = ""
    stack: float | None = None
    bet: float = 0.0
    in_hand: bool = False
    cards: list[str] | None = None  # shown cards (showdown)

    @property
    def occupied(self) -> bool:
        return bool(self.name) or (self.stack or 0) > 0


@dataclass
class TableState:
    seats: list[Seat]
    hero_seat: int
    hero_cards: list[str]
    board: list[str]
    pot: float  # as displayed
    dealer_seat: int | None
    bb: float
    pot_includes_bets: bool = False
    hero_to_act: bool | None = None
    timestamp: float = field(default_factory=time.time)

    @property
    def hero(self) -> Seat:
        return self.seats[self.hero_seat]

    def total_pot(self) -> float:
        bets = sum(s.bet for s in self.seats)
        return self.pot if self.pot_includes_bets else self.pot + bets

    def signature(self) -> tuple:
        """Used to debounce: only act on states that are stable across frames."""
        return (tuple(self.hero_cards), tuple(self.board), round(self.pot, 2), self.dealer_seat,
                tuple((s.name, round(s.stack or -1, 2), round(s.bet, 2), s.in_hand,
                       tuple(s.cards or ())) for s in self.seats))


@dataclass
class Action:
    street: str
    player: str
    kind: str  # post | fold | check | call | bet | raise
    amount: float = 0.0  # total bet on this street after the action


@dataclass
class HandRecord:
    hand_id: str
    dealer_seat: int | None
    bb: float
    hero: str
    players: dict[int, str] = field(default_factory=dict)        # seat -> name
    positions: dict[str, str] = field(default_factory=dict)      # name -> position
    stacks_start: dict[str, float] = field(default_factory=dict)
    stacks_end: dict[str, float] = field(default_factory=dict)
    actions: list[Action] = field(default_factory=list)
    board: list[str] = field(default_factory=list)
    hero_cards: list[str] = field(default_factory=list)
    showdown: dict[str, list[str]] = field(default_factory=dict)

    def street_actions(self, street: str, include_posts=False) -> list[Action]:
        return [a for a in self.actions if a.street == street and (include_posts or a.kind != "post")]

    def board_at(self, street: str) -> list[str]:
        return self.board[: {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[street]]

    def preflop_aggressor(self) -> str | None:
        raisers = [a.player for a in self.street_actions("preflop") if a.kind == "raise"]
        return raisers[-1] if raisers else None

    def folded(self, name: str) -> bool:
        return any(a.player == name and a.kind == "fold" for a in self.actions)


def assign_positions(seat_order_from_dealer: list[int]) -> dict[int, str]:
    """seat_order_from_dealer: occupied seats in clockwise order starting with the dealer."""
    n = len(seat_order_from_dealer)
    if n < 2:
        return {}
    if n == 2:
        return {seat_order_from_dealer[0]: "BTN", seat_order_from_dealer[1]: "BB"}
    labels = {seat_order_from_dealer[0]: "BTN", seat_order_from_dealer[1]: "SB",
              seat_order_from_dealer[2]: "BB"}
    rest = seat_order_from_dealer[3:]
    names = ["UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO"][-len(rest):] if rest else []
    if len(rest) == 3:
        names = ["UTG", "HJ", "CO"]
    for s, nm in zip(rest, names):
        labels[s] = nm
    return labels


PREFLOP_ORDER = ["UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO", "BTN", "SB", "BB"]
POSTFLOP_ORDER = ["SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO", "BTN"]


def postflop_rank(pos: str, heads_up: bool = False) -> int:
    if heads_up:
        return {"BB": 0, "BTN": 1}.get(pos, 0)
    return POSTFLOP_ORDER.index(pos) if pos in POSTFLOP_ORDER else 0


def preflop_rank(pos: str, heads_up: bool = False) -> int:
    if heads_up:
        return {"BTN": 0, "BB": 1}.get(pos, 0)
    return PREFLOP_ORDER.index(pos) if pos in PREFLOP_ORDER else 0

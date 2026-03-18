"""
2026 competition variant: Short Deck, 5 hole cards, discard 3 keep 2.

Cards: 27 cards = ranks 1–9 (1 = Ace), suits s/h/d (spades, hearts, diamonds).
Ace counts as 1 and as 9 for straights: A2345 and 6789A.
"""

from random import shuffle
from typing import List

RANKS = "123456789"  # 1 = Ace
SUITS = "shd"
DECK_27 = [f"{r}{s}" for r in RANKS for s in SUITS]


def rank_num(card: str) -> int:
    """Numeric rank 1–9. Card format '5h', '1s', etc."""
    return int(card[0])


def suit(card: str) -> str:
    return card[1]


def make_deck() -> List[str]:
    return list(DECK_27)


def shuffle_deck(deck: List[str]) -> None:
    shuffle(deck)


def remaining_cards(used: List[str]) -> List[str]:
    """All cards not in used (for equity/simulation)."""
    used_set = set(used)
    return [c for c in DECK_27 if c not in used_set]

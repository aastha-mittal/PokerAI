"""
Discard strategy for 2026 variant: from 5 cards + 3-card flop, choose 2 to keep (discard 3).

We keep the 2 cards that form the best 5-card hand with the flop (maximize current strength).
"""

from itertools import combinations
from typing import List

from .evaluate import _score_5cards


def choose_discard(five_cards: List[str], flop: List[str]) -> List[str]:
    """
    From 5 hole cards and 3-card flop, return the 3 cards to DISCARD
    (so we keep the best 2). five_cards and flop must be 5 and 3 cards.
    """
    if len(five_cards) != 5 or len(flop) != 3:
        raise ValueError("need 5 hole cards and 3 flop cards")
    best_keep = None
    best_score = -1
    for keep in combinations(five_cards, 2):
        keep = list(keep)
        five_hand = keep + flop
        s = _score_5cards(five_hand)
        if s > best_score:
            best_score = s
            best_keep = keep
    # Discard = all except best_keep
    keep_set = set(best_keep)
    return [c for c in five_cards if c not in keep_set]

"""
5-card hand evaluation for 2026 variant: Short Deck (1–9, 3 suits).

- Best 5 from 7 (2 hole + 5 board).
- Ace (rank 1) makes straights: A2345 and 6789A.
- Hand order: straight flush, quads, full house, flush, straight,
  three of a kind, two pair, one pair, high card.
"""

from itertools import combinations
from typing import List, Tuple

# Card format: "5h", "1s" (rank 1 = Ace)


def rank_num(c: str) -> int:
    return int(c[0])


def _ranks(hand: List[str]) -> List[int]:
    return sorted([rank_num(c) for c in hand], reverse=True)


def _is_straight_5(ranks: List[int]) -> bool:
    """Check if 5 ranks form a straight. Ace = 1 and 9 for 12345 and 6789A."""
    if len(ranks) != 5 or len(set(ranks)) != 5:
        return False
    r = sorted(ranks)
    # 12345
    if r == [1, 2, 3, 4, 5]:
        return True
    # 23456, 34567, 45678, 56789
    if r[4] - r[0] == 4:
        return True
    # 6789A (6,7,8,9,1)
    if r == [1, 6, 7, 8, 9]:
        return True
    return False


def _straight_high(ranks: List[int]) -> int:
    """High card of straight for tiebreak. 12345 -> 5, 6789A -> 9."""
    r = sorted(ranks)
    if r == [1, 6, 7, 8, 9]:
        return 9
    if r == [1, 2, 3, 4, 5]:
        return 5
    return r[4]


def _is_flush_5(hand: List[str]) -> bool:
    return len(set(c[1] for c in hand)) == 1


def _count_ranks(hand: List[str]) -> List[Tuple[int, int]]:
    """List of (count, rank) sorted by count desc then rank desc."""
    from collections import Counter
    r = [rank_num(c) for c in hand]
    cnt = Counter(r)
    return sorted(((count, rank) for rank, count in cnt.items()), key=lambda x: (-x[0], -x[1]))


def _score_5cards(hand: List[str]) -> int:
    """Single score for a 5-card hand. Higher = better. Hand must be 5 cards."""
    if len(hand) != 5:
        raise ValueError("need 5 cards")
    ranks = _ranks(hand)
    flush = _is_flush_5(hand)
    straight = _is_straight_5(ranks)
    counts = _count_ranks(hand)

    # Straight flush
    if flush and straight:
        return 9_000_000 + _straight_high(ranks)
    # Quads
    if counts[0][0] == 4:
        return 8_000_000 + counts[0][1] * 10 + (counts[1][1] if len(counts) > 1 else 0)
    # Full house
    if counts[0][0] == 3 and len(counts) >= 2 and counts[1][0] >= 2:
        return 7_000_000 + counts[0][1] * 10 + counts[1][1]
    # Flush
    if flush:
        return 6_000_000 + sum(r * (10 ** (4 - i)) for i, r in enumerate(ranks))
    # Straight
    if straight:
        return 5_000_000 + _straight_high(ranks)
    # Three of a kind
    if counts[0][0] == 3:
        kickers = [c[1] for c in counts[1:]] + [0] * (2 - len(counts))
        return 4_000_000 + counts[0][1] * 10000 + (kickers[0] or 0) * 100 + (kickers[1] or 0)
    # Two pair
    if counts[0][0] == 2 and len(counts) >= 2 and counts[1][0] == 2:
        k = counts[2][1] if len(counts) > 2 else 0
        return 3_000_000 + counts[0][1] * 10000 + counts[1][1] * 100 + k
    # Pair (tiebreak: pair rank then 3 kickers; keep score < 3M so below two pair)
    if counts[0][0] == 2:
        k = [c[1] for c in counts[1:4]]
        k = (k + [0] * 3)[:3]
        return 2_000_000 + counts[0][1] * 10000 + (k[0] or 0) * 100 + (k[1] if len(k) > 1 else 0) * 10 + (k[2] if len(k) > 2 else 0)
    # High card
    return 1_000_000 + sum(r * (10 ** (4 - i)) for i, r in enumerate(ranks))


def evaluate_hand_7(hole: List[str], board: List[str]) -> int:
    """
    Best 5-card hand from 2 hole + 5 board. Returns score (higher = better).
    """
    if len(hole) != 2 or len(board) != 5:
        raise ValueError("need 2 hole and 5 board cards")
    combined = hole + board
    best = 0
    for five in combinations(combined, 5):
        s = _score_5cards(list(five))
        if s > best:
            best = s
    return best


def evaluate_hand_5(hole: List[str], board: List[str]) -> int:
    """
    Evaluate when we have exactly 2 hole + 3–5 board (e.g. on flop/turn).
    If board has 5 cards, same as evaluate_hand_7. If 3 or 4, only that many cards used.
    """
    h, b = list(hole), list(board)
    if len(h) != 2:
        raise ValueError("need 2 hole cards")
    if len(b) == 5:
        return evaluate_hand_7(h, b)
    if len(b) == 3 or len(b) == 4:
        # Best 5 from 2+3 or 2+4 not defined for hand ranking; return a heuristic (e.g. best 5 from hand+board padded)
        # For equity we'll sample future cards. Here we just need a comparable score: use all 2+len(b) cards as "hand" and score that (only valid for 5 cards). So for 4 cards we can't have a full hand. Return score using the 5 best cards we can form by appending a dummy? Actually for turn we have 6 cards so we can take best 5. For flop we have 5 cards so we have one 5-card hand.
        combined = h + b
        if len(combined) == 5:
            return _score_5cards(combined)
        if len(combined) == 6:
            best = 0
            for five in combinations(combined, 5):
                s = _score_5cards(list(five))
                if s > best:
                    best = s
            return best
        # 2+3 = 5
        return _score_5cards(combined)
    raise ValueError("board must have 3, 4, or 5 cards")


def compare_hands(hole1: List[str], hole2: List[str], board: List[str]) -> int:
    """Returns 1 if hole1 wins, -1 if hole2 wins, 0 if tie."""
    s1 = evaluate_hand_7(hole1, board)
    s2 = evaluate_hand_7(hole2, board)
    if s1 > s2:
        return 1
    if s1 < s2:
        return -1
    return 0

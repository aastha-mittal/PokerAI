"""
Equity estimation for 2026 variant: 2 hole + board (3/4/5 cards).
Opponent has 2 unknown cards from remaining; we sample or enumerate.
"""

import random
from itertools import combinations
from typing import List

from .cards import remaining_cards
from .evaluate import evaluate_hand_7, _score_5cards
from .evaluate import rank_num


def equity_river(my_hole: List[str], board: List[str], remaining: List[str]) -> float:
    """Exact equity on river (5 board). Opponent has 2 from remaining."""
    if len(board) != 5 or len(my_hole) != 2:
        return 0.5
    my_score = evaluate_hand_7(my_hole, board)
    wins, ties = 0, 0
    for opp in combinations(remaining, 2):
        opp = list(opp)
        opp_score = evaluate_hand_7(opp, board)
        if my_score > opp_score:
            wins += 1
        elif my_score == opp_score:
            ties += 1
    n = len(remaining) * (len(remaining) - 1) // 2
    return (wins + 0.5 * ties) / n if n else 0.5


def equity_turn(my_hole: List[str], board: List[str], remaining: List[str], samples: int = 300) -> float:
    """Equity on turn (4 board): sample river card + opponent hands."""
    if len(board) != 4 or len(my_hole) != 2:
        return 0.5
    wins, ties, total = 0, 0, 0
    for _ in range(samples):
        rest = list(remaining)
        random.shuffle(rest)
        river = rest[:1]
        board5 = board + river
        rest = rest[1:]
        if len(rest) < 2:
            continue
        my_score = evaluate_hand_7(my_hole, board5)
        for opp in combinations(rest, 2):
            opp = list(opp)
            opp_score = evaluate_hand_7(opp, board5)
            total += 1
            if my_score > opp_score:
                wins += 1
            elif my_score == opp_score:
                ties += 1
        if total >= samples * 50:  # cap combos per sample
            break
    return (wins + 0.5 * ties) / total if total else 0.5


def equity_flop(my_hole: List[str], board: List[str], remaining: List[str], samples: int = 200) -> float:
    """Equity on flop (3 board): sample turn + river + opponent hands."""
    if len(board) != 3 or len(my_hole) != 2:
        return 0.5
    wins, ties, total = 0, 0, 0
    for _ in range(samples):
        rest = list(remaining)
        random.shuffle(rest)
        turn, river = rest[0], rest[1]
        board5 = board + [turn, river]
        rest = rest[2:]
        if len(rest) < 2:
            continue
        my_score = evaluate_hand_7(my_hole, board5)
        for opp in combinations(rest[:20], 2):  # limit opp combos per sample
            opp = list(opp)
            opp_score = evaluate_hand_7(opp, board5)
            total += 1
            if my_score > opp_score:
                wins += 1
            elif my_score == opp_score:
                ties += 1
    return (wins + 0.5 * ties) / total if total else 0.5


def estimate_equity(
    my_hole: List[str],
    board: List[str],
    opp_discards: List[str],
    samples: int = 250,
) -> float:
    """
    Estimate win probability. my_hole is 2 cards (after discard), board is 3, 4, or 5 cards.
    opp_discards: 3 cards opponent discarded (excluded from their possible holdings).
    """
    used = my_hole + board + opp_discards
    remaining = remaining_cards(used)
    n_board = len(board)
    if n_board == 5:
        return equity_river(my_hole, board, remaining)
    if n_board == 4:
        return equity_turn(my_hole, board, remaining, samples)
    if n_board == 3:
        return equity_flop(my_hole, board, remaining, samples)
    return 0.5

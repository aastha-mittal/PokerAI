"""
Tests for 2026 variant: evaluator, discard, equity, bot.
Run from repo root: python -m pytest tests/test_bot_2026.py -v
Or: python tests/test_bot_2026.py
"""

import sys
import random
sys.path.insert(0, ".")

from variant_2026.evaluate import (
    evaluate_hand_7,
    evaluate_hand_5,
    compare_hands,
    _score_5cards,
)
from variant_2026.cards import remaining_cards, DECK_27
from variant_2026.discard import choose_discard
from variant_2026.equity import estimate_equity, equity_river
from bot_2026 import Bot2026, DiscardAction, CheckAction, FoldAction, CallAction, RaiseAction


def test_straight_ace_low():
    # A2345
    hand = ["1s", "2h", "3d", "4s", "5h"]
    s = _score_5cards(hand)
    assert 5_000_000 <= s < 6_000_000
    assert s == 5000005  # high card of straight = 5


def test_straight_ace_high():
    # 6789A
    hand = ["6h", "7s", "8d", "9h", "1d"]
    s = _score_5cards(hand)
    assert 5_000_000 <= s < 6_000_000
    assert s == 5000009


def test_best_five_from_seven():
    hole = ["1s", "9h"]
    board = ["2d", "3s", "4h", "5d", "8s"]
    # Best 5 = 23456 straight (using 2,3,4,5 from board + 6? we don't have 6). Actually 2,3,4,5 and we have 1,9. So 12345 is possible with 1,2,3,4,5. So A2345.
    s = evaluate_hand_7(hole, board)
    assert s >= 5_000_000


def test_compare_hands():
    # Board with no straight so pair/trips play: trips 9s beat trips 8s
    board = ["2s", "4h", "6d", "8s", "9h"]
    r = compare_hands(["9s", "9h"], ["8s", "8d"], board)
    assert r == 1
    r = compare_hands(["8s", "8d"], ["9s", "9h"], board)
    assert r == -1
    # Tie: same straight (both 9-8-7-6-5)
    r = compare_hands(["6s", "7h"], ["6d", "7d"], ["8h", "9s", "5d", "2s", "3h"])
    assert r == 0


def test_discard_returns_three():
    five = ["1s", "9h", "3d", "4s", "5h"]
    flop = ["2h", "6d", "7s"]
    disc = choose_discard(five, flop)
    assert len(disc) == 3
    assert set(disc) <= set(five)
    keep = [c for c in five if c not in disc]
    assert len(keep) == 2


def test_discard_keep_best_with_flop():
    # If we have a pair in hand that matches flop, we likely keep it
    five = ["9s", "9h", "2d", "3s", "4h"]
    flop = ["9d", "6s", "7h"]
    disc = choose_discard(five, flop)
    keep = [c for c in five if c not in disc]
    # Best 5 = trips 9s: 9s 9h 9d 6 7
    assert "9s" in keep and "9h" in keep


def test_equity_river_bounds():
    my_hole = ["9s", "9h"]
    board = ["2h", "6d", "7s", "3d", "5s"]
    used = my_hole + board
    remaining = remaining_cards(used)
    eq = equity_river(my_hole, board, remaining)
    assert 0 <= eq <= 1


def test_equity_estimate_bounds():
    eq = estimate_equity(["9h", "9s"], ["2h", "6d", "7s"], [], samples=30)
    assert 0 <= eq <= 1
    eq = estimate_equity(["1s", "2h"], ["3d", "4s", "5h"], ["9s", "8h", "7d"], samples=30)
    assert 0 <= eq <= 1


def test_bot_discard_phase():
    bot = Bot2026(equity_samples=20)
    obs = {
        "street": 1,
        "my_cards": ["1s", "9h", "3d", "4s", "5h"],
        "board_cards": ["2h", "6d", "7s"],
        "opp_discards": [],
        "legal_actions": set(),
    }
    a = bot.get_action(obs)
    assert isinstance(a, DiscardAction)
    assert len(a.cards) == 3
    assert set(a.cards) <= set(obs["my_cards"])


def test_bot_betting_check_when_free():
    bot = Bot2026(equity_samples=20)
    obs = {
        "street": 2,
        "my_cards": ["9h", "9s"],
        "board_cards": ["2h", "6d", "7s", "3d"],
        "opp_discards": ["1s", "4s", "5h"],
        "legal_actions": {CheckAction, RaiseAction},
        "my_pip": 0,
        "opp_pip": 0,
        "my_stack": 400,
        "opp_stack": 400,
        "my_bankroll": 0,
        "min_raise": 4,
        "max_raise": 400,
        "starting_stack": 400,
    }
    a = bot.get_action(obs)
    assert isinstance(a, (CheckAction, RaiseAction))


def test_bot_betting_fold_or_call():
    bot = Bot2026(equity_samples=20)
    obs = {
        "street": 4,
        "my_cards": ["2s", "3h"],
        "board_cards": ["9h", "9d", "9s", "8h", "8d"],
        "opp_discards": ["1s", "4s", "5h"],
        "legal_actions": {FoldAction, CallAction},
        "my_pip": 0,
        "opp_pip": 100,
        "my_stack": 300,
        "opp_stack": 300,
        "my_bankroll": 0,
        "min_raise": 200,
        "max_raise": 300,
        "starting_stack": 400,
    }
    a = bot.get_action(obs)
    assert isinstance(a, (FoldAction, CallAction))


def test_deck_27():
    assert len(DECK_27) == 27
    assert all(c[0] in "123456789" and c[1] in "shd" for c in DECK_27)


def test_remaining_cards():
    used = ["1s", "2h", "3d"]
    r = remaining_cards(used)
    assert len(r) == 24
    assert set(r) & set(used) == set()


if __name__ == "__main__":
    # Run without pytest: execute all test_* functions
    import sys
    this = sys.modules[__name__]
    tests = [v for k, v in vars(this).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  OK  {t.__name__}")
        except Exception as e:
            print(f"  FAIL {t.__name__}: {e}")
            failed += 1
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

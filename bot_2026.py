"""
Bot for 2026 CMU Poker AI competition variant.

Variant (from slides): 5 hole cards → preflop → flop (3) → discard 3 keep 2
→ turn → river. Short Deck 27 cards (1–9, s/h/d), Ace = A2345 and 6789A.
Discards revealed to opponent.

Observation format (designed to match competition API when released):
  - street: 0=preflop, 1=discard, 2=flop, 3=turn, 4=river
  - my_cards: list of 5 cards (preflop/discard) or 2 cards (after discard)
  - board_cards: list of 0, 3, 4, or 5 cards
  - opp_discards: list of 0 or 3 cards (opponent's discarded cards, after discard round)
  - legal_actions: set of action types (FoldAction, CallAction, CheckAction, RaiseAction) for betting;
      or street == 1 for discard phase
  - my_pip, opp_pip, my_stack, opp_stack, my_bankroll, min_raise, max_raise (ints)
  - starting_stack: int (e.g. 400)

Action return: for betting, one of FoldAction/CallAction/CheckAction/RaiseAction(amount).
               for discard, return DiscardAction(three_cards).
"""

import random
from typing import Any, List, Optional

# Optional: if running with competition skeleton, use their action types.
try:
    from skeleton.actions import (
        CallAction,
        CheckAction,
        FoldAction,
        RaiseAction,
    )
    HAS_SKELETON = True
except ImportError:
    HAS_SKELETON = False
    from collections import namedtuple
    FoldAction = namedtuple("FoldAction", [])
    CallAction = namedtuple("CallAction", [])
    CheckAction = namedtuple("CheckAction", [])
    RaiseAction = namedtuple("RaiseAction", ["amount"])

# Discard action is variant-specific; not in standard skeleton.
from collections import namedtuple
DiscardAction = namedtuple("DiscardAction", ["cards"])  # cards = list of 3 card strings

from variant_2026.discard import choose_discard
from variant_2026.equity import estimate_equity

# Constants (from slides / typical engine)
STARTING_STACK = 400
BIG_BLIND = 2
SMALL_BLIND = 1


class Bot2026:
    """
    Bot for 2026 variant: handles discard (keep best 2 with flop) and
    equity + pot-odds betting post-discard.
    """

    def __init__(
        self,
        raise_equity_threshold: float = 0.60,
        use_randomization: bool = True,
        equity_samples: int = 250,
    ):
        self.raise_equity_threshold = raise_equity_threshold
        self.use_randomization = use_randomization
        self.equity_samples = equity_samples
        self.log: List[str] = []

    def get_action(self, observation: dict) -> Any:
        """
        Returns either a betting Action (Fold/Call/Check/Raise) or
        DiscardAction([c1, c2, c3]) when street == 1 (discard phase).
        """
        street = observation.get("street", 0)
        my_cards = observation.get("my_cards", [])
        board_cards = observation.get("board_cards", [])

        # --- Discard phase: choose 3 cards to discard ---
        if street == 1:
            if len(my_cards) == 5 and len(board_cards) == 3:
                to_discard = choose_discard(my_cards, board_cards)
                return DiscardAction(to_discard)
            # Fallback: discard first 3 (should not happen)
            return DiscardAction(my_cards[:3])

        # --- Betting: use 2 hole cards (after discard) and current board ---
        # Observation may send my_cards as 2 already after discard; or 5 pre-discard
        if len(my_cards) == 5 and street > 1:
            # Engine might still send 5; we need 2. Use first 2 as placeholder if no discard applied yet (shouldn't happen)
            my_hole = my_cards[:2]
        else:
            my_hole = list(my_cards)[:2]

        opp_discards = observation.get("opp_discards", [])
        legal = observation.get("legal_actions", set())
        my_pip = observation.get("my_pip", 0)
        opp_pip = observation.get("opp_pip", 0)
        my_stack = observation.get("my_stack", STARTING_STACK)
        opp_stack = observation.get("opp_stack", STARTING_STACK)
        starting_stack = observation.get("starting_stack", STARTING_STACK)
        min_raise = observation.get("min_raise", 0)
        max_raise = observation.get("max_raise", my_stack)

        my_contribution = starting_stack - my_stack
        opp_contribution = starting_stack - opp_stack
        pot_size = my_contribution + opp_contribution
        continue_cost = opp_pip - my_pip

        # Equity only makes sense with 2 hole cards and some board
        if len(my_hole) == 2 and len(board_cards) >= 3:
            equity = estimate_equity(
                my_hole, board_cards, opp_discards, samples=self.equity_samples
            )
        else:
            equity = 0.5  # preflop: no board yet

        pot_odds = (
            continue_cost / (pot_size + continue_cost)
            if (pot_size + continue_cost) > 0
            else 0.0
        )

        if continue_cost > BIG_BLIND:
            adjusted = max(0.0, min(1.0, 0.5 + (equity - 0.5) * 0.5))
        else:
            adjusted = equity

        # Prefer check when free
        if CheckAction in legal:
            if continue_cost == 0:
                if (
                    self.use_randomization
                    and RaiseAction in legal
                    and equity >= self.raise_equity_threshold
                    and random.random() < 0.2
                ):
                    amt = min(max(int(pot_size * 0.5), min_raise), max_raise)
                    return RaiseAction(amt)
                return CheckAction()
            if adjusted < pot_odds:
                return FoldAction() if FoldAction in legal else CallAction()
            return CallAction()

        if FoldAction in legal and adjusted < pot_odds:
            return FoldAction()
        if equity >= self.raise_equity_threshold and RaiseAction in legal:
            amt = min(max(int(pot_size * 0.7), min_raise), max_raise)
            amt = max(amt, min_raise)
            return RaiseAction(amt)
        if CallAction in legal:
            return CallAction()
        return FoldAction() if FoldAction in legal else CheckAction()


# For running as main (e.g. when competition provides a runner that imports this)
def get_bot():
    return Bot2026()


if __name__ == "__main__":
    # Quick test: discard and one betting observation
    from variant_2026.discard import choose_discard

    five = ["1s", "9h", "3d", "4s", "5h"]
    flop = ["2h", "6d", "7s"]
    disc = choose_discard(five, flop)
    keep = [c for c in five if c not in disc]
    print("Keep:", keep, "Discard:", disc)

    obs_bet = {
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
    bot = Bot2026(equity_samples=50)
    a = bot.get_action(obs_bet)
    print("Betting action:", a)

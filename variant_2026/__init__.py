# 2026 competition variant: 5 hole cards, flop, discard 3 keep 2, turn, river.
from .cards import DECK_27, make_deck, remaining_cards, shuffle_deck
from .evaluate import evaluate_hand_7, evaluate_hand_5, compare_hands

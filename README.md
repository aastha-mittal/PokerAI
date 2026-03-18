# Poker AI Bot — CMU Poker AI Competition 2026

Bot for the [CMU AI Poker Competition](https://poker.cmudsc.com/) **Spring 2026 variant**: 5 hole cards, Short Deck, **discard 3 keep 2** after the flop, then play as regular Hold’em. Built to work with the competition’s engine when released; runs standalone today.

## 2026 variant (from slides)

- **Deck:** 27 cards — ranks 1–9 (1 = Ace), suits **s** (spades), **h** (hearts), **d** (diamonds).
- **Straights:** Ace counts as 1 and 9: **A2345** and **6789A**.
- **Flow:** Each player dealt **5 cards** → preflop betting → **flop (3 cards)** → **discard round** (each discards 3, keeps 2; discards revealed to opponent) → turn → river. Best 5-card hand from 2 hole + 5 board.
- **Betting:** Standard NLHE (SB/BB, fold/call/check/raise).

## Project layout

```
PokerAI/
├── README.md                    # This file
├── requirements.txt             # Python deps (optional; competition may supply)
├── variant_2026/                # 2026 variant rules and utilities
│   ├── cards.py                 # Deck, 27-card Short Deck
│   ├── evaluate.py              # 5-card hand eval (best 5 from 7), Ace straights
│   ├── discard.py               # Strategy: which 3 to discard (keep best 2 with flop)
│   └── equity.py                # Win probability (equity) estimation
├── bot_2026.py                  # Standalone bot (local tests)
├── poker-engine-2026/           # Official 2026 engine; submission/player.py = PlayerAgent
└── poker-engine-2024/            # 2024 engine (reference only)
```

## Bot for 2026 (`bot_2026.py`)

- **Discard phase:** Keeps the **2 cards** that form the **best 5-card hand with the 3-card flop** (discards the other 3).
- **Betting:** After discard, uses **equity** (win probability vs random opponent hands over the remaining deck) and **pot odds** (call when equity ≥ pot odds; raise when equity is high; otherwise fold/check).
- **Observation format** (designed to match the competition API when released):
  - `street`: 0=preflop, 1=discard, 2=flop, 3=turn, 4=river
  - `my_cards`: 5 cards (preflop/discard) or 2 cards (after discard)
  - `board_cards`: 0, 3, 4, or 5 cards
  - `opp_discards`: 0 or 3 cards (opponent’s discards, after discard)
  - `legal_actions`, `my_pip`, `opp_pip`, `my_stack`, `opp_stack`, `min_raise`, `max_raise`, etc.

- **Actions:** Returns `FoldAction`, `CallAction`, `CheckAction`, `RaiseAction(amount)`, or **`DiscardAction([c1, c2, c3])`** for the discard phase.

## Run the bot

**Official submission (2026 engine):**

```bash
cd poker-engine-2026
pip install -r requirements.txt
python run.py                    # Match vs ProbabilityAgent
python agent_test.py             # Verify submission + short test matches
```

**Standalone (no engine):**

```bash
python bot_2026.py               # Quick test
python tests/test_bot_2026.py    # Full test suite
```

## Competition quick ref

- **Variant:** 5 cards → preflop → flop → discard 3 keep 2 → turn → river. Short Deck 27 cards, Ace = A2345 and 6789A.  
- **Stack / blinds:** Typically 400 stack, SB=1, BB=2 (adjust in `bot_2026.py` if the competition uses different values).  
- **Submission:** Bot deadline and finals — see [aipoker.cmudsc.com](https://aipoker.cmudsc.com) and competition slides.  
- **Support:** Discord, office hours, RL workshop — see opening slides.

## 2024 engine (reference)

The `poker-engine-2024` folder is the **2-card Short Deck** engine (no discard). Our **competition bot is `bot_2026.py`** for the **5-card + discard** variant. To run the 2024-style bot locally:

```bash
cd poker-engine-2024
pip install -r python_skeleton/requirements.txt
python python_skeleton/our_bot.py --port 50051
```

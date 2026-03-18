"""
PlayerAgent for CMU AI Poker 2026 — RL-enhanced edition.

Game: 27-card deck (9 ranks, 3 suits), 5 hole cards → discard to 2 on flop,
5 community cards. Streets: 0=pre-flop, 1=flop (discard then bet), 2=turn, 3=river.
SB acts first pre-flop; BB acts first post-flop (so SB has position post-flop).

RL additions over the base heuristic bot
─────────────────────────────────────────
1. CFR-style regret table
   State: (street, equity_bucket, pot_odds_bucket, position, opp_agg_bucket)
   Actions: FOLD / CALL / RAISE_SMALL / RAISE_BIG
   After every terminal reward the regret for each decision in the hand is
   updated via counterfactual regret (positive-part regret matching).
   Policy = regret-matching distribution → softmax over cumulative regrets.

2. Q-table for bet-sizing
   State: (street, equity_bucket, pot_size_bucket, opp_call_rate_bucket)
   Action: raise fraction index (0.3 / 0.5 / 0.75 / 1.0 × pot)
   Updated with TD(0): Q(s,a) ← Q(s,a) + α(r + γ·max_Q(s') − Q(s,a))

3. Opponent model with decay
   Per-street aggression & call-rate tracked with exponential decay so
   recent hands count more; fed into both tables as feature buckets.

4. Episode memory
   Each hand stores (state_key, action_index, raise_size_index) tuples.
   On terminal reward the hand-level reward is propagated backwards with
   a discount factor so early-street decisions are updated too.

The RL tables are initialised to neutral (uniform) and converge over many
hands.  The heuristic equity/pot-odds logic is preserved as a fallback when
a state hasn't been visited enough (visit_count < BOOTSTRAP_THRESHOLD).
"""

import math
import random
import pickle
import os
from collections import defaultdict

from agents.agent import Agent
from gym_env import PokerEnv, WrappedEval

ActionType   = PokerEnv.ActionType
int_to_card  = PokerEnv.int_to_card
DECK_SIZE    = 27

STREET_PREFLOP, STREET_FLOP, STREET_TURN, STREET_RIVER = 0, 1, 2, 3

# ── RL hyper-parameters ──────────────────────────────────────────────────────
ALPHA            = 0.08    # Q-learning step size
GAMMA            = 0.92    # discount between streets
REGRET_LR        = 1.0     # regret update scale
BOOTSTRAP_THRESH = 20      # min visits before RL overrides heuristic
EPS_START        = 0.18    # initial ε-greedy exploration
EPS_DECAY        = 0.9998  # per-hand decay
EPS_MIN          = 0.04

RAISE_FRACS = [0.30, 0.50, 0.75, 1.00]   # raise sizes as fraction of pot

# ── save/load path (persists across tournament games) ────────────────────────
_SAVE_PATH = os.path.join(os.path.dirname(__file__), "rl_state.pkl")


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers (unchanged from base)
# ─────────────────────────────────────────────────────────────────────────────

def _rank(card_int: int) -> int:
    return card_int % 9


def infer_discard_strength(discarded):
    ranks = [_rank(c) for c in discarded if c != -1]
    if not ranks:
        return "neutral"
    avg = sum(ranks) / len(ranks)
    if avg < 3:
        return "strong"
    if avg > 5:
        return "weak"
    return "medium"


def discard_penalty(opp_cards, discarded_cards):
    discarded_cards = [c for c in discarded_cards if c != -1]
    if not discarded_cards:
        return 1.0
    opp_ranks  = set(_rank(c) for c in opp_cards)
    disc_ranks = set(_rank(c) for c in discarded_cards)
    overlap    = len(opp_ranks & disc_ranks)
    if overlap == 0:
        return 1.0
    return max(0.2, 1.0 - 0.35 * overlap)


def _native_obs(observation):
    if observation is None:
        return {}
    return {
        "street":             int(observation["street"]) if observation.get("street") is not None else 0,
        "acting_agent":       int(observation["acting_agent"]) if observation.get("acting_agent") is not None else 0,
        "my_cards":           [int(c) for c in observation["my_cards"]],
        "community_cards":    [int(c) for c in observation["community_cards"]],
        "my_bet":             int(observation["my_bet"]),
        "opp_bet":            int(observation["opp_bet"]),
        "my_discarded_cards": [int(c) for c in observation["my_discarded_cards"]],
        "opp_discarded_cards":[int(c) for c in observation["opp_discarded_cards"]],
        "min_raise":          int(observation["min_raise"]),
        "max_raise":          int(observation["max_raise"]),
        "valid_actions":      list(observation["valid_actions"]),
        "pot_size":           int(observation["pot_size"]),
        "blind_position":     int(observation.get("blind_position", 0)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Feature bucketing
# ─────────────────────────────────────────────────────────────────────────────

def _eq_bucket(equity: float) -> int:
    """0-7 (8 buckets: <0.25, <0.35, <0.45, <0.52, <0.60, <0.70, <0.82, ≥0.82)"""
    thresholds = [0.25, 0.35, 0.45, 0.52, 0.60, 0.70, 0.82]
    for i, t in enumerate(thresholds):
        if equity < t:
            return i
    return 7


def _po_bucket(pot_odds: float) -> int:
    """0-3: <0.15, <0.25, <0.40, ≥0.40"""
    if pot_odds < 0.15: return 0
    if pot_odds < 0.25: return 1
    if pot_odds < 0.40: return 2
    return 3


def _pot_bucket(pot: int) -> int:
    """0-4: <10, <25, <50, <100, ≥100"""
    if pot < 10:  return 0
    if pot < 25:  return 1
    if pot < 50:  return 2
    if pot < 100: return 3
    return 4


def _agg_bucket(aggression: float) -> int:
    """0-2: passive / balanced / aggressive"""
    if aggression < 0.25: return 0
    if aggression < 0.50: return 1
    return 2


def _cr_bucket(call_rate: float) -> int:
    """0-2: folder / balanced / caller"""
    if call_rate < 0.30: return 0
    if call_rate < 0.55: return 1
    return 2


def _make_cfr_key(street, eq_b, po_b, position, agg_b):
    return (street, eq_b, po_b, int(position), agg_b)


def _make_q_key(street, eq_b, pot_b, cr_b):
    return (street, eq_b, pot_b, cr_b)


# ─────────────────────────────────────────────────────────────────────────────
# CFR regret-matching helpers
# ─────────────────────────────────────────────────────────────────────────────
# Action indices for CFR: 0=FOLD, 1=CALL, 2=RAISE_SMALL, 3=RAISE_BIG
CFR_FOLD, CFR_CALL, CFR_RAISE_S, CFR_RAISE_B = 0, 1, 2, 3
CFR_N_ACTIONS = 4


def _regret_match(regrets):
    """Positive-part regret matching → probability distribution."""
    pos = [max(0.0, r) for r in regrets]
    total = sum(pos)
    if total <= 0:
        return [1.0 / CFR_N_ACTIONS] * CFR_N_ACTIONS
    return [p / total for p in pos]


def _softmax(values, temperature=1.0):
    mx = max(values)
    exps = [math.exp((v - mx) / temperature) for v in values]
    s = sum(exps)
    return [e / s for e in exps]


# ─────────────────────────────────────────────────────────────────────────────
# PlayerAgent
# ─────────────────────────────────────────────────────────────────────────────

class PlayerAgent(Agent):
    def __name__(self):
        return "PlayerAgent"

    def __init__(self, stream: bool = True):
        super().__init__(stream)
        self.action_types = PokerEnv.ActionType
        self.evaluator    = WrappedEval()

        # ── opponent model (exponential-decay smoothing) ──────────────────
        self.opp_stats = {s: {"raises": 0.0, "calls": 0.0}
                          for s in ("flop", "turn", "river")}
        self._last_opp_bet = None
        self._last_my_bet  = None
        self._opp_decay    = 0.92   # weight of old observations

        # ── RL tables ─────────────────────────────────────────────────────
        # cfr_regrets[key]  = list of 4 cumulative regrets (one per CFR action)
        # cfr_visits[key]   = visit count
        # q_table[key]      = list of 4 Q-values (one per RAISE_FRACS index)
        self.cfr_regrets: dict = defaultdict(lambda: [0.0] * CFR_N_ACTIONS)
        self.cfr_visits:  dict = defaultdict(int)
        self.q_table:     dict = defaultdict(lambda: [0.0] * len(RAISE_FRACS))

        # ── episode memory (cleared each hand) ───────────────────────────
        # Each entry: (cfr_key, cfr_action_idx, q_key, raise_frac_idx or None)
        self._episode: list = []
        self._hand_reward: float = 0.0
        self._prev_pot: int = 0

        # ── exploration ───────────────────────────────────────────────────
        self._epsilon: float = EPS_START
        self._hands_played: int = 0

        self._load_state()

    # ── persistence ───────────────────────────────────────────────────────

    def _save_state(self):
        try:
            state = {
                "cfr_regrets":   dict(self.cfr_regrets),
                "cfr_visits":    dict(self.cfr_visits),
                "q_table":       dict(self.q_table),
                "epsilon":       self._epsilon,
                "hands_played":  self._hands_played,
                "opp_stats":     self.opp_stats,
            }
            with open(_SAVE_PATH, "wb") as f:
                pickle.dump(state, f)
        except Exception:
            pass

    def _load_state(self):
        try:
            if os.path.exists(_SAVE_PATH):
                with open(_SAVE_PATH, "rb") as f:
                    state = pickle.load(f)
                self.cfr_regrets.update(state.get("cfr_regrets", {}))
                self.cfr_visits.update(state.get("cfr_visits", {}))
                self.q_table.update(state.get("q_table", {}))
                self._epsilon     = state.get("epsilon",      EPS_START)
                self._hands_played= state.get("hands_played", 0)
                self.opp_stats    = state.get("opp_stats",    self.opp_stats)
        except Exception:
            pass

    # ── equity computation (unchanged logic) ─────────────────────────────

    def _compute_equity(self, my_cards, community_cards, opp_discarded_cards,
                        num_simulations=300):
        shown = set(c for c in my_cards if c != -1)
        for c in community_cards:
            if c != -1: shown.add(c)
        for c in opp_discarded_cards:
            if c != -1: shown.add(c)

        non_shown    = [i for i in range(DECK_SIZE) if i not in shown]
        opp_needed   = 2
        board_needed = 5 - len([c for c in community_cards if c != -1])
        wins = 0; valid = 0
        num_opp_candidates = 8
        visible_board = [c for c in community_cards if c != -1]

        for _ in range(num_simulations):
            sample_size = opp_needed + board_needed
            if sample_size > len(non_shown):
                continue
            sample       = random.sample(non_shown, sample_size)
            board_sample = sample[opp_needed: opp_needed + board_needed]
            full_board   = visible_board + board_sample
            if len(full_board) != 5:
                continue
            board_cards = list(map(int_to_card, full_board))

            remaining = [c for c in non_shown if c not in set(sample)]
            if len(remaining) < opp_needed:
                continue
            candidates = [random.sample(remaining, opp_needed) for _ in range(num_opp_candidates)]
            scored = []
            for hand in candidates:
                opp_hand = list(map(int_to_card, hand))
                rank     = self.evaluator.evaluate(opp_hand, board_cards)
                scored.append((hand, rank))
            weights = [1.0 / (r + 1e-6) for (_, r) in scored]
            for i, (hand, _) in enumerate(scored):
                weights[i] *= discard_penalty(hand, opp_discarded_cards)
            profile = infer_discard_strength(opp_discarded_cards)
            if profile == "strong":
                weights = [w * 1.2 for w in weights]
            elif profile == "weak":
                weights  = [w * 0.8 for w in weights]
            total_w = sum(weights)
            if total_w <= 0:
                continue
            weights = [w / total_w for w in weights]
            total      = self.opp_stats["flop"]["raises"] + self.opp_stats["flop"]["calls"]
            aggression = self.opp_stats["flop"]["raises"] / max(1, total)
            bluff_factor = min(0.5, aggression)
            if random.random() < bluff_factor:
                weights  = [1.0 / (w + 1e-6) for w in weights]
                total_w  = sum(weights)
                if total_w > 0:
                    weights = [w / total_w for w in weights]
            opp_cards = random.choices([h for (h, _) in scored], weights=weights)[0]

            my_hand  = list(map(int_to_card, my_cards))
            opp_hand = list(map(int_to_card, opp_cards))
            my_rank  = self.evaluator.evaluate(my_hand, board_cards)
            opp_rank = self.evaluator.evaluate(opp_hand, board_cards)
            if my_rank < opp_rank:
                wins += 1
            valid += 1

        return wins / valid if valid > 0 else 0.5

    def _preflop_equity(self, five_cards, num_sims_per_combo=60, num_combos=4):
        combos = [(0,1),(0,2),(1,2),(2,3),(3,4)][:num_combos]
        best   = 0.0
        for i, j in combos:
            eq   = self._compute_equity([five_cards[i], five_cards[j]], [], [-1,-1,-1],
                                        num_simulations=num_sims_per_combo)
            best = max(best, eq)
        return best

    # ── opponent model update ─────────────────────────────────────────────

    def _street_key(self, street):
        return ["preflop", "flop", "turn", "river"][street]

    def _update_opp_model(self, street, opp_bet, my_bet):
        key = self._street_key(street)
        if key not in self.opp_stats:
            return
        if self._last_opp_bet is not None and opp_bet > self._last_opp_bet:
            d = self._opp_decay
            if opp_bet == my_bet:
                self.opp_stats[key]["calls"]  = d * self.opp_stats[key]["calls"]  + (1-d)
                self.opp_stats[key]["raises"] = d * self.opp_stats[key]["raises"]
            else:
                self.opp_stats[key]["raises"] = d * self.opp_stats[key]["raises"] + (1-d)
                self.opp_stats[key]["calls"]  = d * self.opp_stats[key]["calls"]

    def _get_opp_rates(self, stats_key):
        total = self.opp_stats[stats_key]["raises"] + self.opp_stats[stats_key]["calls"]
        if total == 0:
            return 0.3, 0.4   # neutral priors
        aggression = self.opp_stats[stats_key]["raises"] / total
        call_rate  = self.opp_stats[stats_key]["calls"]  / total
        return aggression, call_rate

    # ── RL: episode bookkeeping ───────────────────────────────────────────

    def _record_step(self, cfr_key, cfr_action, q_key, rf_idx):
        self._episode.append((cfr_key, cfr_action, q_key, rf_idx))

    def _end_hand(self, terminal_reward: float):
        """Propagate terminal reward through the episode via discounted regret updates."""
        reward = terminal_reward
        for cfr_key, cfr_action, q_key, rf_idx in reversed(self._episode):
            # ── CFR regret update ──────────────────────────────────────
            # Counterfactual regret: how much better would each action have been?
            policy    = _regret_match(self.cfr_regrets[cfr_key])
            ev_policy = sum(p * self.cfr_regrets[cfr_key][a]
                            for a, p in enumerate(policy))
            for a in range(CFR_N_ACTIONS):
                if a == cfr_action:
                    self.cfr_regrets[cfr_key][a] += REGRET_LR * (reward - ev_policy)
                else:
                    self.cfr_regrets[cfr_key][a] -= REGRET_LR * 0.2 * abs(reward)

            # ── Q-table update (only for raise decisions) ──────────────
            if rf_idx is not None:
                q_vals  = self.q_table[q_key]
                best_q  = max(q_vals)
                q_vals[rf_idx] += ALPHA * (reward + GAMMA * best_q - q_vals[rf_idx])

            reward *= GAMMA   # discount backward

        self._episode   = []
        self._hand_reward = 0.0
        self._hands_played += 1
        self._epsilon = max(EPS_MIN, self._epsilon * EPS_DECAY)

        if self._hands_played % 50 == 0:
            self._save_state()

    # ── CFR action selection ──────────────────────────────────────────────

    def _cfr_action(self, cfr_key, valid_actions):
        """
        Sample action from regret-matching policy (or ε-greedy explore).
        Returns CFR action index.  Filters to valid actions only.
        """
        available = []
        if valid_actions[self.action_types.FOLD.value]:  available.append(CFR_FOLD)
        if valid_actions[self.action_types.CALL.value]:  available.append(CFR_CALL)
        if valid_actions[self.action_types.RAISE.value]:
            available.append(CFR_RAISE_S)
            available.append(CFR_RAISE_B)
        if not available:
            return CFR_FOLD

        # ε-greedy exploration
        if random.random() < self._epsilon:
            return random.choice(available)

        regrets  = self.cfr_regrets[cfr_key]
        probs    = _regret_match(regrets)
        # Zero out unavailable actions and renormalise
        masked   = [probs[a] if a in available else 0.0 for a in range(CFR_N_ACTIONS)]
        total    = sum(masked)
        if total <= 0:
            return random.choice(available)
        masked   = [m / total for m in masked]
        r        = random.random()
        cum      = 0.0
        for a, p in enumerate(masked):
            cum += p
            if r <= cum:
                return a
        return available[-1]

    # ── Q-table raise-size selection ─────────────────────────────────────

    def _q_raise_size(self, q_key, pot_size, min_raise, max_raise):
        """
        Choose raise fraction via Q-table (or ε-greedy) and compute amount.
        Returns (raise_amount, frac_index).
        """
        if random.random() < self._epsilon * 0.5:
            fi = random.randrange(len(RAISE_FRACS))
        else:
            q_vals = self.q_table[q_key]
            fi     = q_vals.index(max(q_vals))
        frac     = RAISE_FRACS[fi]
        amount   = max(min_raise, min(max_raise, int(pot_size * frac)))
        amount   = max(amount, min_raise)
        return amount, fi

    # ── heuristic fallback (original logic, extracted) ───────────────────

    def _heuristic_decision(self, equity, pot_odds, continue_cost, pot_size,
                            min_raise, max_raise, valid_actions, street,
                            have_position, aggression, call_rate):
        """Returns (action_type_value, raise_amount)."""
        at = self.action_types

        # ── call margin ──────────────────────────────────────────────
        if continue_cost > 50:
            adjusted    = max(0.0, min(1.0, 0.5 + (equity - 0.5) * 0.26))
            call_margin = 0.24
        elif continue_cost > 30:
            adjusted    = max(0.0, min(1.0, 0.5 + (equity - 0.5) * 0.28))
            call_margin = 0.22
        elif continue_cost > 10:
            adjusted    = max(0.0, min(1.0, 0.5 + (equity - 0.5) * 0.35))
            call_margin = 0.18
        elif continue_cost > 2:
            adjusted    = max(0.0, min(1.0, 0.5 + (equity - 0.5) * 0.5))
            call_margin = 0.05
        else:
            adjusted    = equity
            call_margin = 0.0
        if pot_size > 50  and continue_cost > 0: call_margin += 0.05
        if pot_size > 80  and continue_cost > 0: call_margin += 0.03
        if street in (STREET_TURN, STREET_RIVER) and continue_cost > 15:
            call_margin += 0.02
        if aggression > 0.4: call_margin = max(0.0, call_margin - 0.05)
        if not have_position: call_margin += 0.03

        passive_bonus  = 0.04 if call_rate > 0.55 else 0.0
        is_river       = (street == STREET_RIVER)
        value_threshold = 0.50 if (is_river or have_position) else 0.53
        if is_river and equity >= 0.65: value_threshold = 0.48
        if have_position: value_threshold -= 0.03

        if is_river and equity >= 0.75:  raise_pct = 0.88 + passive_bonus
        elif is_river and equity >= 0.65: raise_pct = 0.72 + passive_bonus
        elif equity >= 0.62:              raise_pct = 0.60 + passive_bonus
        else:                             raise_pct = 0.52
        if call_rate > 0.6:  raise_pct += 0.08
        if aggression > 0.4 and equity < 0.75: raise_pct -= 0.05
        raise_pct = max(0.4, min(1.0, raise_pct))
        if equity >= 0.80: raise_pct = max(raise_pct, 0.92)
        if is_river and equity >= 0.85: raise_pct = 1.0

        raise_amt = min(max(int(pot_size * raise_pct), min_raise), max_raise)
        raise_amt = max(raise_amt, min_raise)

        if adjusted < pot_odds + call_margin:
            if valid_actions[at.FOLD.value]:
                return (at.FOLD.value, 0)
            return (at.CALL.value, 0)
        if equity >= value_threshold and valid_actions[at.RAISE.value]:
            return (at.RAISE.value, raise_amt)
        if valid_actions[at.CALL.value]:
            return (at.CALL.value, 0)
        return (at.FOLD.value, 0)

    # ── main act() ───────────────────────────────────────────────────────

    def act(self, observation, reward, terminated, truncated, info):
        obs = _native_obs(observation)

        # ── hand termination: propagate reward and update RL ─────────────
        if terminated or truncated:
            self._end_hand(float(reward))
            return (self.action_types.FOLD.value, 0, 0, 0)

        my_cards_raw   = obs["my_cards"]
        my_cards       = [c for c in my_cards_raw if c != -1]
        community_cards= [c for c in obs["community_cards"] if c != -1]
        opp_discarded  = list(obs.get("opp_discarded_cards", [-1, -1, -1]))
        valid_actions  = obs["valid_actions"]
        street         = obs["street"]
        blind_position = obs["blind_position"]
        have_position  = (blind_position == 0 and street >= STREET_FLOP)
        opp_bet        = obs["opp_bet"]
        my_bet         = obs["my_bet"]
        pot_size       = obs["my_bet"] + obs["opp_bet"]
        min_raise      = max(0, obs["min_raise"])
        max_raise      = max(0, obs["max_raise"])

        # New hand reset
        if street == STREET_PREFLOP and my_bet <= 2 and opp_bet <= 2:
            self._last_opp_bet  = None
            self._last_my_bet   = None

        # Opponent model update
        self._update_opp_model(street, opp_bet, my_bet)
        self._last_opp_bet = opp_bet
        self._last_my_bet  = my_bet

        stats_key   = self._street_key(street) if street > 0 else "flop"
        aggression, call_rate = self._get_opp_rates(stats_key)

        # ── DISCARD phase ─────────────────────────────────────────────────
        if valid_actions[self.action_types.DISCARD.value]:
            if len(my_cards) != 5:
                return (self.action_types.DISCARD.value, 0, 0, 1)
            best_keep  = (0, 1)
            best_equity = -1.0
            for i in range(5):
                for j in range(i+1, 5):
                    eq = self._compute_equity([my_cards[i], my_cards[j]],
                                             community_cards, opp_discarded,
                                             num_simulations=50)
                    if eq > best_equity:
                        best_equity = eq
                        best_keep   = (i, j)
            return (self.action_types.DISCARD.value, 0, best_keep[0], best_keep[1])

        # ── Equity calculation ────────────────────────────────────────────
        if len(my_cards) == 5 and street == STREET_PREFLOP:
            equity   = self._preflop_equity(my_cards)
            my_cards = my_cards[:2]
        else:
            if len(my_cards) != 2:
                my_cards = my_cards[:2] if len(my_cards) >= 2 else my_cards + [my_cards[0]]
            sims   = 200 if street >= STREET_TURN else 150
            equity = self._compute_equity(my_cards, community_cards, opp_discarded,
                                          num_simulations=sims)

        continue_cost = opp_bet - my_bet
        pot_odds = (continue_cost / (continue_cost + pot_size)
                    if (continue_cost + pot_size) > 0 else 0.0)

        # ── Feature keys for RL tables ────────────────────────────────────
        eq_b    = _eq_bucket(equity)
        po_b    = _po_bucket(pot_odds)
        pot_b   = _pot_bucket(pot_size)
        agg_b   = _agg_bucket(aggression)
        cr_b    = _cr_bucket(call_rate)

        cfr_key = _make_cfr_key(street, eq_b, po_b, int(have_position), agg_b)
        q_key   = _make_q_key(street, eq_b, pot_b, cr_b)

        visits  = self.cfr_visits[cfr_key]
        use_rl  = (visits >= BOOTSTRAP_THRESH)

        # ── Decision ─────────────────────────────────────────────────────
        at = self.action_types

        if use_rl:
            cfr_action = self._cfr_action(cfr_key, valid_actions)
            self.cfr_visits[cfr_key] += 1

            if cfr_action == CFR_FOLD and valid_actions[at.FOLD.value]:
                self._record_step(cfr_key, cfr_action, q_key, None)
                return (at.FOLD.value, 0, 0, 0)

            elif cfr_action == CFR_CALL:
                if continue_cost == 0 and valid_actions[at.CHECK.value]:
                    # treat CHECK as CALL equivalent when no cost
                    self._record_step(cfr_key, cfr_action, q_key, None)
                    return (at.CHECK.value, 0, 0, 0)
                if valid_actions[at.CALL.value]:
                    self._record_step(cfr_key, cfr_action, q_key, None)
                    return (at.CALL.value, 0, 0, 0)
                # fallthrough to raise if call not available

            elif cfr_action in (CFR_RAISE_S, CFR_RAISE_B):
                if valid_actions[at.RAISE.value]:
                    raise_amt, fi = self._q_raise_size(q_key, pot_size, min_raise, max_raise)
                    # Override size bucket: RAISE_S → fracs[0..1], RAISE_B → fracs[2..3]
                    if cfr_action == CFR_RAISE_S:
                        fi2 = random.choice([0, 1]) if random.random() < self._epsilon else (
                            0 if self.q_table[q_key][0] >= self.q_table[q_key][1] else 1)
                    else:
                        fi2 = random.choice([2, 3]) if random.random() < self._epsilon else (
                            2 if self.q_table[q_key][2] >= self.q_table[q_key][3] else 3)
                    amount = max(min_raise, min(max_raise, int(pot_size * RAISE_FRACS[fi2])))
                    self._record_step(cfr_key, cfr_action, q_key, fi2)
                    return (at.RAISE.value, amount, 0, 0)
                # fallthrough to heuristic if raise not valid

            # fallthrough: use heuristic to resolve
            self.cfr_visits[cfr_key] += 1  # still counts as visit

        else:
            # ── Not enough data: heuristic + record for future learning ──
            self.cfr_visits[cfr_key] += 1

        # Heuristic path (bootstrap or fallthrough)
        action_val, raise_amt = self._heuristic_decision(
            equity, pot_odds, continue_cost, pot_size,
            min_raise, max_raise, valid_actions, street,
            have_position, aggression, call_rate
        )

        # Map heuristic decision to CFR action for recording
        if action_val == at.FOLD.value:
            cfr_a = CFR_FOLD; rf_idx = None
        elif action_val == at.CALL.value or action_val == at.CHECK.value:
            cfr_a = CFR_CALL; rf_idx = None
        else:
            cfr_a = CFR_RAISE_B
            frac  = raise_amt / max(pot_size, 1)
            best_fi = min(range(len(RAISE_FRACS)), key=lambda i: abs(RAISE_FRACS[i] - frac))
            rf_idx = best_fi

        self._record_step(cfr_key, cfr_a, q_key, rf_idx)

        if action_val == at.RAISE.value:
            return (at.RAISE.value, raise_amt, 0, 0)
        return (action_val, 0, 0, 0)
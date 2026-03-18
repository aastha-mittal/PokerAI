#!/usr/bin/env python3
"""
Analyze match CSV logs from the poker engine to find trends and improve the bot.

Usage:
  python scripts/analyze_match_logs.py                    # all CSVs in match_logs/
  python scripts/analyze_match_logs.py --input file.csv  # single file
  python scripts/analyze_match_logs.py --our-team 1      # your bot was Team 1

CSV format: hand_number, street, active_team, team_0_bankroll, team_1_bankroll,
  action_type, action_amount, action_keep_1, action_keep_2,
  team_0_cards, team_1_cards, board_cards, team_0_discarded, team_1_discarded,
  team_0_bet, team_1_bet
One row per action; active_team is who took the action.
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path


def load_csv(path: Path, our_team: int):
    """Load one CSV; yield (hand_number, street, active_team, action_type, row, bankrolls)."""
    with open(path, newline="", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            break
        f.seek(0)
        reader = csv.DictReader(f, skipinitialspace=True)
        for line in f:
            if line.startswith("#"):
                continue
            # re-read this line via reader if we consumed it
        f.seek(0)
        for line in f:
            if line.startswith("#"):
                continue
            parts = next(csv.reader([line]))
            if len(parts) < 10:
                continue
            # Reconstruct dict from header
            headers = [
                "hand_number", "street", "active_team", "team_0_bankroll", "team_1_bankroll",
                "action_type", "action_amount", "action_keep_1", "action_keep_2",
                "team_0_cards", "team_1_cards", "board_cards", "team_0_discarded", "team_1_discarded",
                "team_0_bet", "team_1_bet",
            ]
            row = dict(zip(headers, parts + [""] * (len(headers) - len(parts))))
            try:
                hand_num = int(row.get("hand_number", 0))
                active = int(row.get("active_team", 0))
                br0 = int(row.get("team_0_bankroll", 0))
                br1 = int(row.get("team_1_bankroll", 0))
            except (ValueError, TypeError):
                continue
            yield hand_num, row.get("street", ""), active, row.get("action_type", ""), row, (br0, br1)


def load_all_csvs(input_path: Path, our_team: int):
    """Load all CSV rows from a file or directory."""
    rows_by_hand = defaultdict(list)
    if input_path.is_file():
        files = [input_path]
    else:
        files = list(input_path.glob("*.csv"))
    for path in files:
        for hand_num, street, active, action_type, row, bankrolls in load_csv(path, our_team):
            rows_by_hand[hand_num].append((street, active, action_type, row, bankrolls))
    return rows_by_hand


def parse_csv_stream(input_path: Path):
    """Read CSV and return list of dict rows (skip comment line)."""
    with open(input_path, newline="", encoding="utf-8") as f:
        comment = None
        lines = []
        for line in f:
            if line.startswith("#"):
                comment = line.strip()
                continue
            lines.append(line)
    if not lines:
        return [], comment
    reader = csv.DictReader(lines, skipinitialspace=True)
    return list(reader), comment


def analyze(rows: list, our_team: int):
    """Compute stats for our team from flat list of action rows."""
    our_actions = []  # (hand, street, action_type, amount, bankroll_our, bankroll_opp)
    # Bankroll in CSV is "at start of this hand"; so first row of hand N+1 = result after hand N
    hand_final_br = {}
    prev_hand = None
    prev_br = (0, 0)

    for i, row in enumerate(rows):
        try:
            hand_num = int(row.get("hand_number", 0))
            street = row.get("street", "")
            active = int(row.get("active_team", 0))
            action_type = row.get("action_type", "")
            amount = int(row.get("action_amount", 0) or 0)
            br0 = int(row.get("team_0_bankroll", 0))
            br1 = int(row.get("team_1_bankroll", 0))
        except (ValueError, TypeError):
            continue
        our_br = br0 if our_team == 0 else br1
        opp_br = br1 if our_team == 0 else br0

        if hand_num != prev_hand and prev_hand is not None:
            hand_final_br[prev_hand] = (our_br, opp_br)
        prev_hand = hand_num
        prev_br = (our_br, opp_br)

        if active == our_team:
            our_actions.append((hand_num, street, action_type, amount, our_br, opp_br))

    if prev_hand is not None:
        hand_final_br[prev_hand] = prev_br

    # Aggregate
    action_counts = defaultdict(int)
    by_street = defaultdict(lambda: defaultdict(int))
    folds = 0
    raises = 0
    calls = 0
    checks = 0
    discards = 0

    for hand_num, street, action_type, amount, our_br, opp_br in our_actions:
        action_counts[action_type] += 1
        by_street[street][action_type] += 1
        if action_type == "FOLD":
            folds += 1
        elif action_type == "RAISE":
            raises += 1
        elif action_type == "CALL":
            calls += 1
        elif action_type == "CHECK":
            checks += 1
        elif action_type == "DISCARD":
            discards += 1

    total_decisions = folds + raises + calls + checks + discards
    if total_decisions == 0:
        return None

    # Hand outcomes: compare end-of-hand bankroll to previous hand (delta)
    num_hands = len(hand_final_br)
    hands_won = 0
    hands_lost = 0
    sorted_hands = sorted(hand_final_br.keys())
    prev_our = 0
    for h in sorted_hands:
        our_br, opp_br = hand_final_br[h]
        delta = our_br - prev_our
        if delta > 0:
            hands_won += 1
        elif delta < 0:
            hands_lost += 1
        prev_our = our_br

    return {
        "our_actions": our_actions,
        "hand_final_br": hand_final_br,
        "action_counts": dict(action_counts),
        "by_street": {k: dict(v) for k, v in by_street.items()},
        "total_decisions": total_decisions,
        "folds": folds,
        "raises": raises,
        "calls": calls,
        "checks": checks,
        "discards": discards,
        "num_hands": num_hands,
        "hands_won": hands_won,
        "hands_lost": hands_lost,
        "final_our_br": prev_br[0] if hand_final_br else 0,
        "final_opp_br": prev_br[1] if hand_final_br else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze poker match CSV logs")
    parser.add_argument("--input", "-i", default="match_logs", help="CSV file or directory (default: match_logs/)")
    parser.add_argument("--our-team", type=int, default=0, choices=[0, 1], help="Your bot's team (0 or 1)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Path not found: {input_path}")
        print("Create match_logs/ and drop your CSV files there, or use --input path/to/match.csv")
        return

    if input_path.is_file():
        all_rows, comment = parse_csv_stream(input_path)
        files_loaded = [input_path]
    else:
        all_rows = []
        comment = None
        for csv_path in sorted(input_path.glob("*.csv")):
            rows, c = parse_csv_stream(csv_path)
            if c:
                comment = c
            all_rows.extend(rows)
        files_loaded = list(input_path.glob("*.csv"))

    if not all_rows:
        print("No data rows found in the CSV(s).")
        return

    stats = analyze(all_rows, args.our_team)
    if not stats:
        print("Could not compute stats.")
        return

    our_team = args.our_team
    print("=" * 60)
    print("MATCH LOG ANALYSIS")
    print("=" * 60)
    if comment:
        print(comment)
    print(f"Files: {len(files_loaded)}")
    print(f"Your bot: Team {our_team}")
    print()

    print("--- HAND OUTCOMES ---")
    print(f"Hands played: {stats['num_hands']}")
    print(f"Hands won (bankroll): {stats['hands_won']}")
    print(f"Hands lost: {stats['hands_lost']}")
    if stats["num_hands"]:
        print(f"Win rate (by hands): {100 * stats['hands_won'] / stats['num_hands']:.1f}%")
    print(f"Final bankroll (you / opp): {stats['final_our_br']} / {stats['final_opp_br']}")
    print()

    print("--- YOUR ACTION DISTRIBUTION ---")
    total = stats["total_decisions"]
    for action in ["FOLD", "CALL", "CHECK", "RAISE", "DISCARD"]:
        c = stats["action_counts"].get(action, 0)
        pct = 100 * c / total if total else 0
        print(f"  {action}: {c} ({pct:.1f}%)")
    print()

    print("--- BY STREET ---")
    for street in ["Pre-Flop", "Flop", "Turn", "River"]:
        if street not in stats["by_street"]:
            continue
        s = stats["by_street"][street]
        tot = sum(s.values())
        if tot == 0:
            continue
        parts = [f"{a}:{s.get(a,0)}" for a in ["FOLD", "CALL", "CHECK", "RAISE", "DISCARD"] if s.get(a)]
        print(f"  {street}: {', '.join(parts)} (total {tot})")
    print()

    print("--- SUGGESTIONS ---")
    fold_rate = stats["folds"] / total if total else 0
    raise_rate = stats["raises"] / total if total else 0
    call_rate = stats["calls"] / total if total else 0
    suggestions = []
    if fold_rate > 0.35:
        suggestions.append("High fold rate (>35%): consider calling more when pot odds justify it, or tightening preflop so you don’t have to fold as often postflop.")
    elif fold_rate < 0.1 and stats["hands_lost"] > stats["hands_won"]:
        suggestions.append("Low fold rate: you may be calling too often; fold more when equity is below pot odds.")
    if raise_rate < 0.1:
        suggestions.append("Rarely raising: try raising more with strong equity to build the pot.")
    if raise_rate > 0.4:
        suggestions.append("Raising very often: may be bluffing or raising with weak hands; consider more selective raises.")
    if call_rate > 0.5:
        suggestions.append("Calling a lot: consider more check/fold when behind and more raise when ahead.")
    if stats["hands_won"] < stats["hands_lost"] and stats["by_street"].get("Pre-Flop", {}).get("FOLD", 0) == 0:
        suggestions.append("You rarely fold preflop; consider folding weak 5-card hands from bad position.")
    if not suggestions:
        suggestions.append("No strong pattern; review specific losing hands (e.g. filter CSV for hands where your bankroll dropped).")
    for i, s in enumerate(suggestions, 1):
        print(f"  {i}. {s}")
    print()
    print("Next: adjust submission/player.py (equity thresholds, raise sizing, sim counts) and re-run matches.")


if __name__ == "__main__":
    main()

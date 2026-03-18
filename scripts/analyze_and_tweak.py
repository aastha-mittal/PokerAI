#!/usr/bin/env python3
"""
Analyze all match CSVs in a folder (or a single file), aggregate stats,
suggest bot parameter tweaks, and optionally apply them to submission/player.py.

Usage:
  # Analyze and print suggestions only (no file changes)
  python scripts/analyze_and_tweak.py --input match_logs --our-team 0 --tweak

  # Analyze, suggest, and apply tweaks to player.py (creates backup)
  python scripts/analyze_and_tweak.py --input match_logs --our-team 0 --tweak --apply

  # Just aggregate analysis (no tweak suggestions)
  python scripts/analyze_and_tweak.py --input match_logs --our-team 0

Drop match CSVs into match_logs/ (or pass --input path). Get CSVs from:
- Competition dashboard (download after each match)
- Local runs: poker-engine-2026/run.py writes a CSV (set csv_output_path in config)
"""
import argparse
import shutil
from pathlib import Path

# Reuse analysis from the main analyzer (load by path so scripts/ doesn't need to be a package)
import importlib.util
_script_dir = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "analyze_match_logs",
    _script_dir / "analyze_match_logs.py",
)
_analyzer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_analyzer)
parse_csv_stream = _analyzer.parse_csv_stream
analyze = _analyzer.analyze

PLAYER_PY = Path(__file__).resolve().parent.parent / "poker-engine-2026" / "submission" / "player.py"


def load_all_rows(input_path: Path):
    """Load all rows from a file or directory of CSVs."""
    all_rows = []
    if input_path.is_file():
        rows, _ = parse_csv_stream(input_path)
        return rows, [input_path]
    files = sorted(input_path.glob("*.csv"))
    for f in files:
        rows, _ = parse_csv_stream(f)
        all_rows.extend(rows)
    return all_rows, files


def aggregate_stats(rows_by_file: list, our_team: int):
    """Run analyze() on each file's rows and aggregate. rows_by_file = [(rows, path), ...]."""
    combined_rows = []
    for rows, _ in rows_by_file:
        combined_rows.extend(rows)
    if not combined_rows:
        return None
    return analyze(combined_rows, our_team)


def suggest_tweaks(stats: dict) -> list[dict]:
    """Return list of suggested edits: [{"pattern": str, "replacement": str, "reason": str}, ...]."""
    total = stats["total_decisions"]
    if not total:
        return []
    fold_rate = stats["folds"] / total
    raise_rate = stats["raises"] / total
    call_rate = stats["calls"] / total
    final_our = stats["final_our_br"]
    hands_won = stats["hands_won"]
    hands_lost = stats["hands_lost"]
    suggestions = []

    # Rarely raising → increase check-raise probability so we bet more when we have equity
    if raise_rate < 0.10 and final_our <= 0:
        suggestions.append({
            "pattern": "check_raise_prob = 0.35 if have_position_postflop else 0.22",
            "replacement": "check_raise_prob = 0.42 if have_position_postflop else 0.28",
            "reason": "Raise rate is low ({:.1f}%); increasing check-raise prob to build pots when ahead.".format(raise_rate * 100),
        })
        suggestions.append({
            "pattern": "value_threshold = 0.62 if (is_river or have_position_postflop) else 0.65",
            "replacement": "value_threshold = 0.58 if (is_river or have_position_postflop) else 0.62",
            "reason": "Lower value threshold so we raise with slightly weaker (but still good) hands.",
        })

    # Losing chips but winning many hands → extract more value (bigger raise sizes)
    if final_our < 0 and hands_won > hands_lost:
        suggestions.append({
            "pattern": "if is_river and equity >= 0.70:\n            raise_pct = 0.55",
            "replacement": "if is_river and equity >= 0.70:\n            raise_pct = 0.60",
            "reason": "Winning hands but losing chips; sizing up on river to get more value.",
        })

    # High call rate and losing → fold more in big spots
    if call_rate > 0.45 and final_our < 0:
        suggestions.append({
            "pattern": "call_margin = 0.15",
            "replacement": "call_margin = 0.18",
            "reason": "High call rate ({:.1f}%) and losing; folding more when facing big bets.".format(call_rate * 100),
        })

    # Very low fold rate and losing
    if fold_rate < 0.05 and final_our < 0:
        suggestions.append({
            "pattern": "call_margin = 0.10",
            "replacement": "call_margin = 0.12",
            "reason": "Very low fold rate; slightly tighter when facing medium bets.",
        })

    return suggestions


def apply_tweaks(player_path: Path, suggestions: list[dict], dry_run: bool = True) -> bool:
    """Apply suggested edits to player.py. If dry_run, only print what would change. Returns True if applied."""
    if not player_path.exists():
        print(f"Player file not found: {player_path}")
        return False
    text = player_path.read_text(encoding="utf-8")
    modified = text
    for s in suggestions:
        pattern = s["pattern"]
        replacement = s["replacement"]
        if pattern not in modified:
            print(f"  [SKIP] Pattern not found: {pattern[:50]}...")
            continue
        if dry_run:
            print(f"  [WOULD CHANGE] {s['reason']}")
            print(f"    '{pattern[:60]}...' -> '{replacement[:60]}...'")
        else:
            modified = modified.replace(pattern, replacement, 1)
    if not dry_run and modified != text:
        backup = player_path.with_suffix(player_path.suffix + ".bak")
        shutil.copy(player_path, backup)
        player_path.write_text(modified, encoding="utf-8")
        print(f"  Backed up to {backup}")
        print("  Applied tweaks to player.py")
        return True
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Analyze match CSVs, aggregate stats, suggest/apply bot tweaks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", "-i", default="match_logs", help="CSV file or directory (default: match_logs/)")
    parser.add_argument("--our-team", type=int, default=0, choices=[0, 1], help="Your bot's team (0 or 1)")
    parser.add_argument("--tweak", action="store_true", help="Suggest parameter tweaks based on aggregate stats")
    parser.add_argument("--apply", action="store_true", help="Apply suggested tweaks to submission/player.py (creates .bak)")
    parser.add_argument("--player", default=None, help="Path to player.py (default: poker-engine-2026/submission/player.py)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Path not found: {input_path}")
        print("Create match_logs/ and drop your CSV files there, or use --input path/to/file_or_dir")
        return

    # Load all rows (single file or all CSVs in dir)
    if input_path.is_file():
        all_rows, _ = parse_csv_stream(input_path)
        all_rows = list(all_rows)
        files = [input_path]
    else:
        all_rows = []
        files = list(sorted(input_path.glob("*.csv")))
        for csv_path in files:
            rows, _ = parse_csv_stream(csv_path)
            all_rows.extend(rows)

    if not all_rows:
        print("No data rows found in the CSV(s).")
        return

    our_team = args.our_team
    stats = analyze(all_rows, our_team)
    if not stats:
        print("Could not compute stats.")
        return

    total = stats["total_decisions"]
    print("============================================================")
    print("AGGREGATE MATCH ANALYSIS ({} file(s), {} total actions)".format(len(files), total))
    print("============================================================\n")

    print("--- HAND OUTCOMES ---")
    print("Hands played: {}".format(stats["num_hands"]))
    print("Hands won (bankroll): {}".format(stats["hands_won"]))
    print("Hands lost: {}".format(stats["hands_lost"]))
    if stats["num_hands"]:
        print("Win rate (by hands): {:.1f}%".format(100 * stats["hands_won"] / stats["num_hands"]))
    print("Final bankroll (you / opp): {} / {}".format(stats["final_our_br"], stats["final_opp_br"]))
    print()

    print("--- YOUR ACTION DISTRIBUTION ---")
    for action in ["FOLD", "CALL", "CHECK", "RAISE", "DISCARD"]:
        c = stats["action_counts"].get(action, 0)
        pct = 100 * c / total if total else 0
        print("  {}: {} ({:.1f}%)".format(action, c, pct))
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
        print("  {}: {} (total {})".format(street, ", ".join(parts), tot))
    print()

    if args.tweak:
        suggestions = suggest_tweaks(stats)
        print("--- TWEAK SUGGESTIONS ---")
        if not suggestions:
            print("  No automatic tweaks suggested. Keep running matches and re-run with --tweak after more data.")
        else:
            for s in suggestions:
                print("  • {}".format(s["reason"]))
                print("    Pattern: {} -> ...".format(s["pattern"][:55]))
            print()
            player_path = Path(args.player) if args.player else PLAYER_PY
            if args.apply:
                apply_tweaks(player_path, suggestions, dry_run=False)
            else:
                print("To apply these changes, run with --apply (creates a backup of player.py):")
                print("  python scripts/analyze_and_tweak.py --input {} --our-team {} --tweak --apply".format(
                    args.input, args.our_team))
    else:
        print("Run with --tweak to get parameter suggestions, and --apply to apply them to player.py.")

    print()
    print("Tip: Save match CSVs from the competition (or run.py) into match_logs/ and re-run this script after each batch.")


if __name__ == "__main__":
    main()

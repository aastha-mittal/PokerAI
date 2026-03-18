# Match logs

**Drop your match CSV files here** (e.g. from the competition site or from running `python run.py` in `poker-engine-2026`).

Then run the analysis from the repo root:

```bash
python scripts/analyze_match_logs.py
```

To analyze a specific file or folder:

```bash
python scripts/analyze_match_logs.py --input path/to/match.csv
python scripts/analyze_match_logs.py --input match_logs/
```

By default the script assumes **your bot is Team 0**. Use `--our-team 1` if your bot was Team 1 in the match.

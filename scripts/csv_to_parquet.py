"""Convert every raw CSV in data/raw/ to Parquet in data/interim/ (run once).

Usage:  python scripts/csv_to_parquet.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "interim"

# The CSVs write missing values as the string "NA".
def date_cols(stem: str) -> list[str]:
    """Columns to parse as datetimes (every game_tracking_YYYY file has `time`)."""
    if stem.startswith("game_tracking") or stem == "combine_tracking":
        return ["time"]
    return ["birth_date"] if stem == "players" else []

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for csv in sorted(RAW.glob("*.csv")):
        df = pd.read_csv(csv, na_values=["NA"], keep_default_na=True,
                         low_memory=False, parse_dates=date_cols(csv.stem))
        dest = OUT / f"{csv.stem}.parquet"
        df.to_parquet(dest, index=False)
        print(f"{csv.name:32s} {len(df):>10,} rows -> {dest.name} "
              f"({dest.stat().st_size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()

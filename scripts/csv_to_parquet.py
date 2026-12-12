"""Convert every raw CSV in data/raw/ to Parquet in data/interim/

"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "interim"

# The CSVs write missing values as the string "NA".
DATES = {"game_tracking_2023": ["time"], "combine_tracking": ["time"],
         "players": ["birth_date"]}

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for csv in sorted(RAW.glob("*.csv")):
        df = pd.read_csv(csv, na_values=["NA"], keep_default_na=True,
                         low_memory=False, parse_dates=DATES.get(csv.stem, []))
        dest = OUT / f"{csv.stem}.parquet"
        df.to_parquet(dest, index=False)
        print(f"{csv.name:32s} {len(df):>10,} rows -> {dest.name} "
              f"({dest.stat().st_size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()

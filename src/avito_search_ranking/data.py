from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
SUBMISSIONS = ROOT / "data" / "submissions"


def load(split: str) -> pd.DataFrame:
    cache = INTERIM / f"{split}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    INTERIM.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW / f"{split}.csv.gz")
    df = df.sort_values("search_id", kind="stable").reset_index(drop=True)
    df.to_parquet(cache, index=False)
    
    return df
import numpy as np
import pandas as pd


def _dcg(df: pd.DataFrame) -> pd.Series:
    pos = df.groupby("search_id").cumcount()
    gain = df["target"] / np.log2(pos + 2)
    return gain[pos < 10].groupby(df["search_id"]).sum()


def ndcg_at_10(df: pd.DataFrame) -> float:
    ranked = df.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    ideal = df.sort_values(["search_id", "target"], ascending=[True, False])

    dcg = _dcg(ranked)
    idcg = _dcg(ideal)
    return float((dcg / idcg)[idcg > 0].mean())

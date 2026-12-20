"""Train a CatBoost ranker and score it on days 3-4 or write a test submission.

    uv run python -m avito_search_ranking.train validate
    uv run python -m avito_search_ranking.train submit
"""
import argparse

import numpy as np
import pandas as pd
from catboost import CatBoost, Pool

from avito_search_ranking.data import PROCESSED, SUBMISSIONS, load
from avito_search_ranking.features import CATEGORICAL, FEATURES, build_features
from avito_search_ranking.metrics import ndcg_at_10


PARAMS = dict(
    loss_function="YetiRank",
    iterations=1500,
    learning_rate=0.03,
    depth=6,
    thread_count=-1,
    allow_writing_files=False,
    verbose=250,
)
SEEDS = [0, 1, 2]
VALID_DAYS = [3, 4]


def get_features() -> pd.DataFrame:
    cache = PROCESSED / "features.parquet"
    if not cache.exists():
        PROCESSED.mkdir(parents=True, exist_ok=True)
        full = pd.concat([load("train"), load("test")], ignore_index=True)
        build_features(full).to_parquet(cache)
    return pd.read_parquet(cache)


def make_pool(df: pd.DataFrame) -> Pool:
    # rows of one search have to be contiguous
    label = df["target"] if df["target"].notna().all() else None
    return Pool(df[FEATURES], label, group_id=pd.factorize(df["search_id"])[0], cat_features=CATEGORICAL)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> list[np.ndarray]:
    # searches without an action give no pairs to rank
    has_action = train.groupby("search_id")["target"].transform("max") > 0
    train_pool, test_pool = make_pool(train[has_action]), make_pool(test)
    scores = []
    for seed in SEEDS:
        model = CatBoost({**PARAMS, "random_seed": seed})
        model.fit(train_pool)
        scores.append(model.predict(test_pool))
    return scores


def validate(df: pd.DataFrame) -> None:
    train = df[df["day"] < min(VALID_DAYS)]
    valid = df[df["day"].isin(VALID_DAYS)].copy()
    print(f"pctr: {ndcg_at_10(valid.assign(score=valid['pctr'])):.4f}")
    scores = fit_predict(train, valid)
    for seed, score in zip(SEEDS, scores):
        print(f"seed {seed}: {ndcg_at_10(valid.assign(score=score)):.4f}")
    print(f"mean of seeds: {ndcg_at_10(valid.assign(score=np.mean(scores, axis=0))):.4f}")


def submit(df: pd.DataFrame, name: str) -> None:
    train = df[df["target"].notna()]
    test = df[df["target"].isna()].copy()
    test["score"] = np.mean(fit_predict(train, test), axis=0)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    path = SUBMISSIONS / f"{name}.csv"
    test[["search_id", "item_id", "score"]].to_csv(path, index=False)
    print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["validate", "submit"])
    parser.add_argument("--name", default="catboost", help="submission file name")
    args = parser.parse_args()
    df = get_features().sort_values(["search_id", "item_id"], ignore_index=True)
    if args.mode == "validate":
        validate(df)
    else:
        submit(df, args.name)


if __name__ == "__main__":
    main()

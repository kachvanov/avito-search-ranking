import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


WORD = re.compile(r"\w+")
NUMBER = re.compile(r"\d+")
LATIN = re.compile(r"[a-z]")


def normalize(text: pd.Series) -> pd.Series:
    return text.fillna("").str.lower().str.replace("ё", "е")


def word_overlap(query: pd.Series, title: pd.Series) -> pd.DataFrame:
    rows = []
    for q, t in zip(query, title):
        q_words, t_words = WORD.findall(q), WORD.findall(t)
        q_set, t_set = set(q_words), set(t_words)
        # first 4 letters as a rough stemmer for Russian word forms
        q_stems, t_stems = {w[:4] for w in q_words}, {w[:4] for w in t_words}
        q_numbers, t_numbers = set(NUMBER.findall(q)), set(NUMBER.findall(t))
        n_query = max(len(q_set), 1)
        rows.append((
            len(q_set & t_set) / n_query,
            len(q_stems & t_stems) / n_query,
            len(q_set & t_set) / max(len(q_set | t_set), 1),
            len(t_words),
            len(q_words),
            int(bool(q_words) and t_words[:1] == q_words[:1]),
            len(q_numbers),
            len(q_numbers & t_numbers) / len(q_numbers) if q_numbers else -1,
            len(LATIN.findall(t)) / max(len(t), 1),
        ))
    columns = [
        "q_in_title", "q_stem_in_title", "jaccard", "title_len", "query_len", "first_word_match",
        "q_numbers", "q_numbers_in_title", "title_latin_share",
    ]
    return pd.DataFrame(rows, columns=columns, index=query.index)


def tfidf_similarity(query: pd.Series, title: pd.Series, **params) -> np.ndarray:
    vectorizer = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, **params)
    vectorizer.fit(pd.concat([query.drop_duplicates(), title.drop_duplicates()]))
    # rows are L2-normalized, so the dot product is the cosine similarity
    return np.asarray(vectorizer.transform(query).multiply(vectorizer.transform(title)).sum(axis=1)).ravel()


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    query, title = normalize(df["query"]), normalize(df["title"])
    df = df.join(word_overlap(query, title))
    df["tfidf_char"] = tfidf_similarity(query, title, analyzer="char_wb", ngram_range=(3, 3), min_df=5)
    df["tfidf_word"] = tfidf_similarity(query, title, token_pattern=r"\w+", min_df=3)
    return df


def add_item_features(df: pd.DataFrame) -> pd.DataFrame:
    df["period"] = (df["day"] >= 8).astype(int)
    by_item = df.groupby("item_id")
    df["item_shows"] = by_item["search_id"].transform("size")
    df["log_item_shows"] = np.log1p(df["item_shows"])
    df["item_shows_period"] = df.groupby(["item_id", "period"])["search_id"].transform("size")
    df["item_shows_day"] = df.groupby(["item_id", "day"])["search_id"].transform("size")
    df["item_days"] = by_item["day"].transform("nunique")
    df["item_queries"] = by_item["query"].transform("nunique")
    df["item_query_shows"] = df.groupby(["item_id", "query"])["search_id"].transform("size")
    df["item_categories"] = by_item["category"].transform("nunique")
    df["item_locations"] = by_item["location_id"].transform("nunique")
    df["item_mean_search_size"] = by_item["search_size"].transform("mean")
    df["item_seen_share"] = by_item["seen_item"].transform("mean")

    df["item_mean_pctr"] = by_item["pctr"].transform("mean")
    df["item_pctr_std"] = by_item["pctr"].transform("std")
    df["item_pctr_max"] = by_item["pctr"].transform("max")
    df["item_mean_pctr_rank"] = by_item["pctr_rank"].transform("mean")
    df["pctr_vs_item_mean"] = df["pctr"] - df["item_mean_pctr"]
    df["pctr_rank_vs_item"] = df["pctr_rank"] - df["item_mean_pctr_rank"]

    df["item_price_nunique"] = by_item["price"].transform("nunique")
    df["price_vs_item_min"] = df["log_price"] - by_item["log_price"].transform("min")
    df["price_vs_query_median"] = df["log_price"] - df.groupby("query")["log_price"].transform("median")

    df["query_shows"] = df.groupby("query")["search_id"].transform("size")
    df["title_shows"] = df.groupby("title")["search_id"].transform("size")
    df["dup_title_in_search"] = df.groupby(["search_id", "title"])["item_id"].transform("size")
    return df


RELATIVE = [
    "pctr", "log_price", "log_age", "q_in_title", "q_stem_in_title", "jaccard",
    "tfidf_char", "tfidf_word", "log_item_shows", "pctr_vs_item_mean", "price_vs_query_median",
]


def add_search_relative(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    by_search = df.groupby("search_id")
    for col in columns:
        df[f"{col}_rank"] = by_search[col].rank(pct=True)
        df[f"{col}_diff"] = df[col] - by_search[col].transform("mean")
        df[f"{col}_to_max"] = df[col] - by_search[col].transform("max")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # df holds train and test together, the target is never used here
    df = df.copy()
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["log_age"] = np.log1p(df["item_age_days"].clip(lower=0))
    df["search_size"] = df.groupby("search_id")["item_id"].transform("size")
    df["seen_item"] = (df["user_item_views_7d"] > 0).astype(int)
    df["pctr_rank"] = df.groupby("search_id")["pctr"].rank(pct=True)
    df = add_text_features(df)
    df = add_item_features(df)
    df = add_search_relative(df, RELATIVE)
    df["age_vs_search_min"] = df["log_age"] - df.groupby("search_id")["log_age"].transform("min")
    return df


CATEGORICAL = ["category"]

FEATURES = [
    "pctr", "log_price", "log_age", "category", "search_size",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d", "seen_item",
    "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
    "q_in_title", "q_stem_in_title", "jaccard", "title_len", "query_len", "first_word_match",
    "q_numbers", "q_numbers_in_title", "title_latin_share", "tfidf_char", "tfidf_word",
    "item_shows", "item_shows_period", "item_shows_day", "item_days", "item_queries", "item_query_shows",
    "item_categories", "item_locations", "item_mean_search_size", "item_seen_share",
    "item_mean_pctr", "item_pctr_std", "item_pctr_max", "item_mean_pctr_rank", "pctr_vs_item_mean",
    "pctr_rank_vs_item", "item_price_nunique", "price_vs_item_min", "price_vs_query_median",
    "query_shows", "title_shows", "dup_title_in_search", "age_vs_search_min",
    *[f"{col}_{kind}" for col in RELATIVE for kind in ("rank", "diff", "to_max")],
]

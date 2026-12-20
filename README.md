# avito-search-ranking

Ranking listings in Avito search results: within each search, order the shown items so that the ones a user is likely to open or contact come first.

![NDCG@10 by model](docs/img/results.png)

- **Task:** learning-to-rank over searches (`search_id`)
- **Metric:** NDCG@10, averaged over searches with at least one user action
- **Context:** Avito DS Bootcamp: Classic ML + LLM

## Repository layout

```
src/avito_search_ranking/   data loading, features, metric, training
tests/                      tests for the metric and the features
notebooks/                  data check, EDA, pctr baseline
docs/img/                   figures used in this README
```

Run the tests with `uv run pytest`.

## Data

The data is not included in the repository. Put the competition files into `data/raw/`:

```
data/raw/
├── train.csv.gz
├── test.csv.gz
└── sample_submission.csv
```

## Validation

Train covers days 0-4, test days 8-12. Validation is split by time: days 3-4 are held out.

## Run

```bash
uv run python -m avito_search_ranking.train validate                # fit on days 0-2, score days 3-4
uv run python -m avito_search_ranking.train submit --name catboost  # fit on all days, write data/submissions/catboost.csv
```

## Approach

```mermaid
flowchart LR
    A["train + test, no target"] --> B["Features: text match, item statistics, position in search"]
    B --> C["CatBoost YetiRank, mean of 3 seeds"]
    C --> D["score for every search_id, item_id"]
    D --> E["pack_submission.py, then the .txt for the checker"]
```

**Features** (`src/avito_search_ranking/features.py`) are computed on train and test together, the target is never used:

- Text match between query and title: share of query words in the title, exactly and by the first 4 letters as a rough stemmer, Jaccard, share of query numbers found in the title, share of latin letters in the title, TF-IDF cosine on words and on char 3-grams
- Item statistics across all searches where the item was shown: number of shows in total, per day and for the same query, mean, max and std of pctr, how the current pctr differs from the usual one, price changes, price vs the median for the query
- Position within the search: rank and difference from the search mean and max for pctr, price, age, text match and item statistics, since only the order inside one search matters
- Original user history features as is

**Model** (`src/avito_search_ranking/train.py`): CatBoost with the YetiRank ranking loss, 1500 iterations, learning rate 0.03, depth 6. Searches without an action give no pairs to rank and are dropped from training. The final score is the mean of 3 seeds.

**What did not help:** target encoding of items from other days (only about 11% of test items appear in train), other losses (QuerySoftMax, PairLogit, QueryRMSE were within 0.003 of YetiRank), deeper trees. Item statistics gave the largest gain, from 0.297 to 0.327 on validation.

## Limitations

The item statistics are computed on train and test together and over all days, so for a given show they also see later shows of the same item. That is fine for scoring a fixed batch, as in this task, but it cannot be reproduced when ranking a live request. On validation this block raises NDCG@10 from 0.297 to 0.327, so most of the gain over the text-only model depends on it.

## Submission

Write `search_id,item_id,score` for every test pair to `data/submissions/<name>.csv`, then pack it:

```bash
uv run python scripts/pack_submission.py data/submissions/<name>.csv --candidates data/raw/test.csv.gz --output data/submissions/<name>.txt
```

The content of the `.txt` file is the answer for the checker.

## Results

| Model | Validation NDCG@10 (days 3-4) | Test NDCG@10 |
|---|---|---|
| Random | 0.177 | - |
| pctr | 0.263 | 0.262 |
| CatBoost, text features | 0.297 | 0.299 |
| + item statistics, 3 seeds | 0.329 | 0.320 |

The submitted state is the tag `submitted`. Later commits change documentation only.

# avito-search-ranking

Ranking listings in Avito search results: within each search, order the shown items so that the ones a user is likely to open or contact come first.

- **Task:** learning-to-rank over searches (`search_id`)
- **Metric:** NDCG@10, averaged over searches with at least one user action
- **Context:** Avito DS Bootcamp: Classic ML + LLM

## Data

The data is not included in the repository. Put the competition files into `data/raw/`:

```
data/raw/
├── train.csv.gz
├── test.csv.gz
└── sample_submission.csv
```

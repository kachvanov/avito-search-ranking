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

## Validation

Train covers days 0-4, test days 8-12. Validation is split by time: days 3-4 are held out.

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

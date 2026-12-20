import pandas as pd
import pytest

from avito_search_ranking.features import add_search_relative, word_overlap


def test_word_overlap_counts_query_words_in_title():
    query = pd.Series(["iphone 13 pro", "кроссовки"])
    title = pd.Series(["iphone 13 mini", "кроссовок nike"])
    result = word_overlap(query, title)
    assert result.loc[0, "q_in_title"] == pytest.approx(2 / 3)
    assert result.loc[1, "q_in_title"] == 0
    assert result.loc[1, "q_stem_in_title"] == 1


def test_search_relative_is_computed_within_each_search():
    df = pd.DataFrame({
        "search_id": [1, 1, 2, 2],
        "pctr":      [0.1, 0.3, 0.5, 0.5],
    })
    result = add_search_relative(df, ["pctr"])
    assert result["pctr_rank"].tolist() == [0.5, 1.0, 0.75, 0.75]
    assert result["pctr_diff"].tolist() == pytest.approx([-0.1, 0.1, 0.0, 0.0])
    assert result["pctr_to_max"].tolist() == pytest.approx([-0.2, 0.0, 0.0, 0.0])

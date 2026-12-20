import math

import pandas as pd
import pytest

from avito_search_ranking.metrics import ndcg_at_10


def test_perfect_order_gives_one():
    df = pd.DataFrame({
        "search_id": [1, 1, 1],
        "item_id":   [10, 20, 30],
        "target":    [2, 1, 0],
        "score":     [0.9, 0.5, 0.1],
    })
    assert ndcg_at_10(df) == pytest.approx(1.0)


def test_equal_scores_sorted_by_item_id():
    df = pd.DataFrame({
        "search_id": [1, 1, 1],
        "item_id":   [3, 1, 2],
        "target":    [0, 0, 1],
        "score":     [0.5, 0.5, 0.5],
    })
    assert ndcg_at_10(df) == pytest.approx(1 / math.log2(3))


def test_search_without_action_is_ignored():
    df = pd.DataFrame({
        "search_id": [1, 1, 2, 2],
        "item_id":   [10, 20, 30, 40],
        "target":    [1, 0, 0, 0],
        "score":     [0.9, 0.1, 0.9, 0.1],
    })
    assert ndcg_at_10(df) == pytest.approx(1.0)

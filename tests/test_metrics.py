import math

import pytest

from src.metrics import ndcg_at_k, precision_at_k, reciprocal_rank


def test_precision_at_k():
    assert precision_at_k([1, 0, 1, 0], 4) == 0.5
    assert precision_at_k([1, 1, 0, 0], 2) == 1.0
    assert precision_at_k([], 0) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert reciprocal_rank([1, 1]) == 1.0
    assert reciprocal_rank([0, 0]) == 0.0


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k([1, 1, 1], 3, n_relevant=10) == pytest.approx(1.0)
    assert ndcg_at_k([0, 0, 0], 3, n_relevant=10) == 0.0
    assert ndcg_at_k([0, 0, 0], 3, n_relevant=0) == 0.0


def test_ndcg_rewards_earlier_hits():
    early = ndcg_at_k([1, 0, 0], 3, n_relevant=1)
    late = ndcg_at_k([0, 0, 1], 3, n_relevant=1)
    assert early == pytest.approx(1.0)
    assert late == pytest.approx(1 / math.log2(4))
    assert early > late


def test_ndcg_caps_ideal_at_available_relevant():
    # Only one relevant item exists, so finding it first is a perfect score.
    assert ndcg_at_k([1, 0, 0, 0], 4, n_relevant=1) == pytest.approx(1.0)

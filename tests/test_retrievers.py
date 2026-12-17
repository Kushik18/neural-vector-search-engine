import numpy as np
import pytest

from src.retrievers import BM25Retriever, RandomRetriever, TfidfRetriever, _top_k

DOCS = [
    "python programming for beginners",
    "advanced python data science",
    "learn guitar chords fast",
    "piano lessons for adults",
    "stock market investing basics",
]


def test_top_k_orders_best_first():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert _top_k(scores, 3).tolist() == [[1, 3, 2]]


def test_top_k_clamps_k_to_corpus_size():
    assert _top_k(np.array([[0.2, 0.1]]), 5).shape == (1, 2)


@pytest.mark.parametrize("cls", [TfidfRetriever, BM25Retriever])
def test_lexical_retrievers_find_the_obvious_match(cls):
    r = cls().fit(DOCS)
    ranked = r.search(["guitar chords", "python beginners"], 2)
    assert ranked.shape == (2, 2)
    assert ranked[0][0] == 2
    assert ranked[1][0] == 0


def test_random_retriever_is_seeded():
    a = RandomRetriever(seed=1).fit(DOCS).search(["x"], 3)
    b = RandomRetriever(seed=1).fit(DOCS).search(["x"], 3)
    assert a.tolist() == b.tolist()
    assert len(set(a[0])) == 3
